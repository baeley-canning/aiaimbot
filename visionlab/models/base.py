"""The model adapter interface - the only contract between VisionLab and a detection architecture.

Everything else in VisionLab (dataset manager, annotation studio, training centre, detection studio,
tracking, benchmarking, SDK) talks to models exclusively through :class:`DetectorAdapter`. To add a new
architecture, subclass it, fill in :attr:`DetectorAdapter.info`, implement ``load``/``predict`` (and
optionally ``train``/``export``) and register it - see ``docs/MODEL_ADAPTERS.md``.

Conventions
-----------
* Images passed to ``predict`` are ``numpy.uint8`` arrays in **BGR** order (OpenCV convention), HxWx3.
* Boxes returned are absolute pixel ``x1, y1, x2, y2`` in the input image's coordinate space.
* Adapters must never hold more GPU memory than needed and must release it in ``unload``.
"""
from __future__ import annotations

import importlib.util
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, ClassVar, Protocol

import numpy as np


class Capability(str, Enum):
    DETECT = "detect"              # closed-set detection with fixed classes
    OPEN_VOCAB = "open_vocab"      # text-prompted detection (zero-shot)
    TRAIN = "train"                # supports custom training inside VisionLab
    RESUME = "resume"              # can resume training from a checkpoint
    PAUSE = "pause"                # training can be paused in-process
    EXPORT_ONNX = "export_onnx"
    EXPORT_TENSORRT = "export_tensorrt"
    FP16 = "fp16"
    BATCH = "batch"                # efficient batched inference


@dataclass(frozen=True)
class VariantInfo:
    key: str
    label: str
    native_imgsz: int
    params_m: float | None = None
    pretrained_weights: str | None = None
    # Training memory model (AMP), used for VRAM-aware batch sizing.  Measured on an RTX 5060 8 GB and
    # scaled by (imgsz / native_imgsz)^2 for other resolutions.
    train_mem_base_mb: float = 1000.0
    train_mem_per_image_mb: float = 200.0
    imgsz_multiple: int = 32
    notes: str = ""


@dataclass(frozen=True)
class ModelInfo:
    key: str
    name: str
    family: str
    description: str
    variants: tuple[VariantInfo, ...]
    capabilities: frozenset[Capability]
    license: str
    homepage: str
    requires: tuple[str, ...] = ()
    training_note: str = ""
    default_variant: str | None = None
    weight_suffixes: tuple[str, ...] = ()

    def variant(self, key: str | None) -> VariantInfo:
        for v in self.variants:
            if v.key == key:
                return v
        return next((v for v in self.variants if v.key == self.default_variant), self.variants[0])

    def has(self, cap: Capability) -> bool:
        return cap in self.capabilities


# ---------------------------------------------------------------------------------------------- detections
@dataclass
class Detections:
    xyxy: np.ndarray  # (N, 4) float32
    confidence: np.ndarray  # (N,) float32
    class_id: np.ndarray  # (N,) int32
    labels: list[str] = field(default_factory=list)  # per-detection class name

    @classmethod
    def empty(cls) -> "Detections":
        return cls(np.zeros((0, 4), np.float32), np.zeros((0,), np.float32), np.zeros((0,), np.int32), [])

    @classmethod
    def from_arrays(cls, xyxy: Any, conf: Any, cls_id: Any, names: list[str] | dict[int, str]) -> "Detections":
        xyxy = np.asarray(xyxy, dtype=np.float32).reshape(-1, 4)
        conf = np.asarray(conf, dtype=np.float32).reshape(-1)
        cls_id = np.asarray(cls_id, dtype=np.int32).reshape(-1)
        lookup = names if isinstance(names, dict) else dict(enumerate(names))
        labels = [str(lookup.get(int(c), f"class_{int(c)}")) for c in cls_id]
        return cls(xyxy, conf, cls_id, labels)

    def __len__(self) -> int:
        return int(self.xyxy.shape[0])

    def select(self, index: Any) -> "Detections":
        idx = np.asarray(index)
        if idx.dtype == bool:
            idx = np.nonzero(idx)[0]
        return Detections(self.xyxy[idx], self.confidence[idx], self.class_id[idx], [self.labels[i] for i in idx])

    def filter(self, min_conf: float = 0.0, classes: set[int] | None = None, labels: set[str] | None = None) -> "Detections":
        mask = self.confidence >= min_conf
        if classes is not None:
            mask &= np.isin(self.class_id, list(classes))
        if labels is not None:
            mask &= np.array([lb in labels for lb in self.labels], dtype=bool) if len(self) else mask
        return self.select(mask)

    def scale(self, sx: float, sy: float) -> "Detections":
        xyxy = self.xyxy.copy()
        xyxy[:, [0, 2]] *= sx
        xyxy[:, [1, 3]] *= sy
        return Detections(xyxy, self.confidence.copy(), self.class_id.copy(), list(self.labels))

    def to_list(self) -> list[dict[str, Any]]:
        return [
            {"box": [round(float(v), 2) for v in self.xyxy[i]], "confidence": round(float(self.confidence[i]), 4),
             "class_id": int(self.class_id[i]), "label": self.labels[i] if i < len(self.labels) else str(self.class_id[i])}
            for i in range(len(self))
        ]


# ---------------------------------------------------------------------------------------------- training api
@dataclass
class TrainRequest:
    """Everything an adapter needs to run one training job (all paths absolute)."""

    run_dir: Path
    dataset_root: Path
    data_yaml: Path
    class_names: list[str]
    variant: str
    epochs: int = 100
    imgsz: int = 640
    batch: int = 8
    lr: float | None = None
    optimizer: str = "auto"
    weight_decay: float | None = None
    augmentation: dict[str, Any] = field(default_factory=dict)
    patience: int = 0  # 0 disables early stopping
    checkpoint_period: int = 10
    device: str = "cuda:0"
    amp: bool = True
    workers: int = 4
    seed: int = 42
    pretrained: bool = True
    resume_from: str | None = None
    cache_images: bool = False
    grad_accum_steps: int = 1
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        for k in ("run_dir", "dataset_root", "data_yaml"):
            d[k] = str(d[k])
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "TrainRequest":
        d = dict(d)
        for k in ("run_dir", "dataset_root", "data_yaml"):
            d[k] = Path(d[k])
        known = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in d.items() if k in known})


@dataclass
class TrainOutcome:
    status: str  # completed | stopped | failed
    best_weights: str | None = None
    last_checkpoint: str | None = None
    final_metrics: dict[str, Any] = field(default_factory=dict)
    message: str = ""


class TrainReporter(Protocol):
    """Callbacks an adapter uses to stream progress. Standard metric keys:

    ``train_loss, val_loss, precision, recall, map50, map50_95, lr`` - adapters map their native names
    onto these so every architecture is displayed and compared identically.
    """

    def status(self, message: str) -> None: ...
    def log(self, message: str) -> None: ...
    def batch(self, epoch: int, epochs: int, batch: int, batches: int, loss: float | None = None) -> None: ...
    def epoch(self, epoch: int, epochs: int, metrics: dict[str, float]) -> None: ...
    def checkpoint(self, path: str, kind: str = "last") -> None: ...


class TrainControl:
    """Cooperative stop / pause signalling via flag files (works across processes)."""

    def __init__(self, control_dir: Path) -> None:
        self.dir = Path(control_dir)
        self.dir.mkdir(parents=True, exist_ok=True)

    @property
    def stop_requested(self) -> bool:
        return (self.dir / "stop").exists()

    @property
    def pause_requested(self) -> bool:
        return (self.dir / "pause").exists()

    def request_stop(self) -> None:
        (self.dir / "stop").write_text("1")

    def request_pause(self) -> None:
        (self.dir / "pause").write_text("1")

    def request_resume(self) -> None:
        (self.dir / "pause").unlink(missing_ok=True)

    def clear(self) -> None:
        for name in ("stop", "pause"):
            (self.dir / name).unlink(missing_ok=True)

    def wait_while_paused(self, on_pause: Any = None, poll_s: float = 0.5) -> None:
        """Block the training loop while paused (GPU state is kept, so resuming is instant)."""
        announced = False
        while self.pause_requested and not self.stop_requested:
            if not announced and on_pause:
                on_pause()
                announced = True
            time.sleep(poll_s)


# ---------------------------------------------------------------------------------------------- adapter
class DetectorAdapter(ABC):
    """Base class for every detection architecture."""

    info: ClassVar[ModelInfo]

    def __init__(self) -> None:
        self.device: str = "cpu"
        self.precision: str = "fp32"
        self.weights: str | None = None
        self.variant: str | None = None
        self.imgsz: int | None = None
        self._class_names: list[str] = []
        self._loaded = False
        self._lock = threading.Lock()  # adapters are not assumed to be re-entrant

    # ---------------------------------------------------------------- availability
    @classmethod
    def check_available(cls) -> tuple[bool, str]:
        missing = [m for m in cls.info.requires if importlib.util.find_spec(m) is None]
        if missing:
            return False, f"Missing Python package(s): {', '.join(missing)}"
        return True, "ready"

    # ---------------------------------------------------------------- lifecycle
    @abstractmethod
    def load(self, weights: str | None = None, variant: str | None = None, device: str = "cuda:0",
             precision: str = "fp16", **kwargs: Any) -> None:
        """Load weights (``None`` = official pretrained weights for ``variant``) onto ``device``."""

    @abstractmethod
    def _predict(self, image: np.ndarray, conf: float, iou: float, imgsz: int | None, prompt: str | None) -> Detections:
        """Run inference on one BGR image."""

    def predict(self, image: np.ndarray, conf: float = 0.25, iou: float = 0.5, imgsz: int | None = None,
                prompt: str | None = None) -> Detections:
        if not self._loaded:
            raise RuntimeError(f"{self.info.name} is not loaded")
        if image is None or image.ndim != 3:
            raise ValueError("predict() expects an HxWx3 BGR image")
        with self._lock:
            return self._predict(image, conf, iou, imgsz, prompt)

    def predict_batch(self, images: list[np.ndarray], **kwargs: Any) -> list[Detections]:
        return [self.predict(img, **kwargs) for img in images]

    def warmup(self, imgsz: int | None = None, runs: int = 2, *, image_size: tuple[int, int] | None = None) -> None:
        size = imgsz or self.imgsz or 640
        width, height = image_size or (size, size)
        dummy = np.zeros((height, width, 3), np.uint8)
        for _ in range(runs):
            try:
                self.predict(dummy, conf=0.5, imgsz=imgsz, prompt="object" if self.info.has(Capability.OPEN_VOCAB) else None)
            except Exception:
                break

    def unload(self) -> None:
        self._release()
        self._loaded = False
        from visionlab.hardware.gpu import cuda_cleanup

        cuda_cleanup()

    def _release(self) -> None:
        """Drop references to framework objects (override)."""

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def class_names(self) -> list[str]:
        return list(self._class_names)

    def backend(self) -> str:
        """Human-readable description of the execution backend *actually* in use."""
        return f"PyTorch {self.device} {self.precision.upper()}"

    # ---------------------------------------------------------------- training / export
    def train(self, request: TrainRequest, reporter: TrainReporter, control: TrainControl) -> TrainOutcome:
        raise NotImplementedError(self.info.training_note or f"{self.info.name} does not support training in VisionLab")

    def export(self, weights: str, fmt: str, out_dir: Path, imgsz: int | None = None, half: bool = False,
               **kwargs: Any) -> Path:
        raise NotImplementedError(f"{self.info.name} does not support export to {fmt}")

    @classmethod
    def read_class_names(cls, weights: str) -> list[str] | None:
        """Best-effort class-name lookup from a weights file without loading onto the GPU."""
        return None

    def describe(self) -> dict[str, Any]:
        return {
            "architecture": self.info.key, "name": self.info.name, "variant": self.variant, "weights": self.weights,
            "device": self.device, "precision": self.precision, "backend": self.backend() if self._loaded else None,
            "classes": len(self._class_names),
        }
