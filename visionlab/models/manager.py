"""Model lifecycle management: what to load (``ModelSpec``) and keeping GPU memory under control.

By default only **one** model is resident at a time - loading another unloads the previous one and frees
CUDA memory. This prevents two large models silently exhausting 8 GB of VRAM. Set
``AppSettings.keep_multiple_models`` (or pass ``keep_others=True``) for side-by-side comparisons.
"""
from __future__ import annotations

import logging
import threading
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

from visionlab.hardware.gpu import cuda_cleanup, is_oom_error, resolve_device
from visionlab.models.base import DetectorAdapter
from visionlab.models.registry import create_adapter, get_adapter_class

log = logging.getLogger(__name__)


@dataclass
class ModelSpec:
    """A serialisable description of a loadable model."""

    architecture: str
    weights: str | None = None  # None = official pretrained weights of `variant`
    variant: str | None = None
    name: str = ""
    class_names: list[str] = field(default_factory=list)
    imgsz: int | None = None
    model_id: int | None = None  # id in the project's model registry, if any
    source: str = "pretrained"  # pretrained | project | imported
    limit_to_native_size: bool = False
    filter_apex_minimap: bool = False
    mirror_inference: bool = False
    recover_weak_tracks: bool = False
    optimized_1080p_weights: str | None = None
    optimized_1080p_detail_weights: str | None = None
    refine_crowded_frames: bool = False

    @property
    def key(self) -> str:
        return f"{self.architecture}|{self.weights or ''}|{self.variant or ''}"

    @property
    def display_name(self) -> str:
        if self.name:
            return self.name
        cls = get_adapter_class(self.architecture)
        return f"{cls.info.variant(self.variant).label} (pretrained)"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ModelSpec":
        known = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in d.items() if k in known})


class ModelManager:
    def __init__(self) -> None:
        self._loaded: dict[str, DetectorAdapter] = {}
        self._lock = threading.RLock()

    def _resolve_precision(self, precision: str, device: str) -> str:
        if precision in ("fp16", "fp32"):
            return precision if device.startswith("cuda") else "fp32"
        from visionlab.core.settings import get_settings
        from visionlab.hardware.profiles import get_profile

        settings = get_settings()
        if settings.inference_precision in ("fp16", "fp32"):
            pref = settings.inference_precision
        else:
            pref = get_profile(settings.performance_profile).inference_precision
        return pref if device.startswith("cuda") else "fp32"

    def acquire(self, spec: ModelSpec, device: str = "auto", precision: str = "auto",
                keep_others: bool | None = None, allow_cpu_fallback: bool = True) -> DetectorAdapter:
        """Return a loaded adapter for ``spec`` (loading it if needed)."""
        from visionlab.core.settings import get_settings

        dev = resolve_device(device if device != "auto" else get_settings().device)
        prec = self._resolve_precision(precision, dev)
        model_key = (f"{spec.key}|{spec.imgsz}|{spec.limit_to_native_size}|{spec.filter_apex_minimap}"
                     f"|{spec.mirror_inference}|{spec.optimized_1080p_weights}|{spec.optimized_1080p_detail_weights}")
        key = f"{model_key}|{dev}|{prec}"
        with self._lock:
            if key in self._loaded and self._loaded[key].is_loaded:
                return self._loaded[key]
            if keep_others is None:
                keep_others = get_settings().keep_multiple_models
            if not keep_others:
                self.release_all()
            adapter = create_adapter(spec.architecture)
            kwargs: dict[str, Any] = {}
            if spec.class_names:
                kwargs["class_names"] = spec.class_names
            if spec.imgsz:
                kwargs["imgsz"] = spec.imgsz
            if spec.limit_to_native_size:
                kwargs["limit_to_native_size"] = True
            if spec.filter_apex_minimap:
                kwargs["filter_apex_minimap"] = True
            if spec.mirror_inference:
                kwargs["mirror_inference"] = True
            if spec.optimized_1080p_weights:
                kwargs["optimized_1080p_weights"] = spec.optimized_1080p_weights
            if spec.optimized_1080p_detail_weights:
                kwargs["optimized_1080p_detail_weights"] = spec.optimized_1080p_detail_weights
            try:
                adapter.load(spec.weights, spec.variant, dev, prec, **kwargs)
            except Exception as exc:
                if not is_oom_error(exc):
                    raise
                log.warning("Out of GPU memory loading %s - freeing everything and retrying", spec.display_name)
                self.release_all()
                cuda_cleanup()
                try:
                    adapter = create_adapter(spec.architecture)
                    adapter.load(spec.weights, spec.variant, dev, prec, **kwargs)
                except Exception as exc2:
                    if not (is_oom_error(exc2) and allow_cpu_fallback and dev != "cpu"):
                        raise
                    log.warning("Still out of GPU memory - loading %s on the CPU instead", spec.display_name)
                    dev, prec = "cpu", "fp32"
                    adapter = create_adapter(spec.architecture)
                    adapter.load(spec.weights, spec.variant, dev, prec, **kwargs)
                    key = f"{model_key}|{dev}|{prec}"
            self._loaded[key] = adapter
            return adapter

    def release(self, adapter: DetectorAdapter) -> None:
        with self._lock:
            for k, a in list(self._loaded.items()):
                if a is adapter:
                    a.unload()
                    del self._loaded[k]

    def release_all(self) -> None:
        with self._lock:
            for a in self._loaded.values():
                try:
                    a.unload()
                except Exception:
                    log.exception("unload failed")
            self._loaded.clear()
        cuda_cleanup()

    def loaded(self) -> list[dict[str, Any]]:
        with self._lock:
            return [a.describe() for a in self._loaded.values()]


_manager: ModelManager | None = None


def get_model_manager() -> ModelManager:
    global _manager
    if _manager is None:
        _manager = ModelManager()
    return _manager


def pretrained_specs(include_open_vocab: bool = True) -> list[ModelSpec]:
    """Every architecture x variant that ships official weights (COCO detectors and open-vocab models)."""
    from visionlab.models.base import Capability
    from visionlab.models.registry import list_adapters

    specs = []
    for cls in list_adapters():
        if cls.info.key == "onnx":
            continue
        if cls.info.has(Capability.OPEN_VOCAB) and not include_open_vocab:
            continue
        for v in cls.info.variants:
            if v.pretrained_weights:
                specs.append(ModelSpec(cls.info.key, None, v.key, f"{v.label} - pretrained", imgsz=v.native_imgsz))
    apex = Path(__file__).resolve().parents[2] / "resources" / "apex" / "apex_detect_v8n_v2.1.pt"
    if apex.is_file():
        standard = ModelSpec("yolo26", str(apex), "n", "Apex players · YOLOv8 Nano", ["enemy", "mate"],
                             imgsz=1152, limit_to_native_size=True, filter_apex_minimap=True)
        specs.extend([standard, replace(standard, name="Apex players · YOLOv8 Nano (mirrored pair)",
                                        imgsz=960, mirror_inference=True)])
        replay_tuned = apex.with_name("apex_replay_tuned.pt")
        if replay_tuned.is_file():
            optimized = apex.with_name("apex_replay_tuned_1080p_fp16.onnx")
            detail = apex.with_name("apex_replay_tuned_1080p_detail_fp16.onnx")
            specs.append(replace(standard, name="Apex players · Replay tuned", weights=str(replay_tuned),
                                 recover_weak_tracks=True, refine_crowded_frames=True,
                                 optimized_1080p_detail_weights=str(detail) if detail.is_file() else None,
                                 optimized_1080p_weights=str(optimized) if optimized.is_file() else None))
    return specs


def project_specs(project: Any) -> list[ModelSpec]:
    specs = []
    for m in project.list_models():
        specs.append(ModelSpec(m.architecture, m.weights_path, m.variant, m.name, m.class_names, m.imgsz, m.id, "project"))
    return specs
