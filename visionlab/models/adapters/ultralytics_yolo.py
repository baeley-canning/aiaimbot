"""Ultralytics YOLO26 adapter (also loads other Ultralytics detection weights, ONNX and TensorRT engines).

Verified against ultralytics 8.4.218:
* predict precision is selected with ``quantize=16`` (``half=`` is deprecated)
* ``trainer.stop = True`` inside ``on_train_batch_end`` breaks the batch loop, then the trainer validates,
  saves ``last.pt``/``best.pt`` and exits - a safe mid-epoch stop
* per-epoch metrics live in ``trainer.metrics`` under ``metrics/precision(B)`` ... ``metrics/mAP50-95(B)``
"""
from __future__ import annotations

import importlib.util
import logging
import shutil
import time
from pathlib import Path
from threading import current_thread
from typing import Any

import numpy as np

from visionlab.inference.apex_hud import filter_minimap, is_death_recap
from visionlab.inference.crowded_frames import DETAIL_SIZE, SOURCE_SIZE
from visionlab.inference.mirror import merge_mirror
from visionlab.models.adapters.static_onnx import StaticONNXDetector
from visionlab.models.base import (
    Capability,
    Detections,
    DetectorAdapter,
    ModelInfo,
    TrainControl,
    TrainOutcome,
    TrainReporter,
    TrainRequest,
    VariantInfo,
)
from visionlab.models.registry import register

log = logging.getLogger(__name__)


@register
class UltralyticsYOLOAdapter(DetectorAdapter):
    info = ModelInfo(
        key="yolo26",
        name="YOLO26 (Ultralytics)",
        family="CNN one-stage detector, NMS-free capable",
        description=("Ultralytics' 2026 real-time detector. Very fast on GPU and CPU, end-to-end NMS-free head, "
                     "mature training pipeline. Used as the real-time baseline."),
        variants=(
            # memory constants measured on an RTX 5060 8 GB: n b16@640 = 2.83 GB, s b16@640 = 5.02 GB
            VariantInfo("n", "YOLO26 Nano", 640, 2.4, "yolo26n.pt", 600, 140, 32, "COCO mAP50-95 40.9 (vendor figure)"),
            VariantInfo("s", "YOLO26 Small", 640, 9.5, "yolo26s.pt", 700, 270, 32, "COCO mAP50-95 48.6 (vendor figure)"),
            VariantInfo("m", "YOLO26 Medium", 640, 20.4, "yolo26m.pt", 900, 480, 32, "COCO mAP50-95 53.1 (vendor figure); memory estimated"),
        ),
        capabilities=frozenset({Capability.DETECT, Capability.TRAIN, Capability.RESUME, Capability.PAUSE,
                                Capability.EXPORT_ONNX, Capability.EXPORT_TENSORRT, Capability.FP16, Capability.BATCH}),
        license=("AGPL-3.0. Models you train with Ultralytics are AGPL-3.0 by default; closed-source/commercial "
                 "distribution needs an Ultralytics Enterprise licence."),
        homepage="https://docs.ultralytics.com/models/yolo26/",
        requires=("ultralytics", "torch"),
        default_variant="n",
        weight_suffixes=(".pt", ".onnx", ".engine"),
    )

    def __init__(self) -> None:
        super().__init__()
        self.model: Any = None
        self._static_detectors: dict[int, StaticONNXDetector] = {}
        self._unavailable_graphs: set[int] = set()
        self._optimized_model: Any = None
        self._optimized_weights: str | None = None
        self._optimized_detail_weights: str | None = None
        self._using_optimized = False
        self._using_graph = False
        self._format = "pt"

    # ------------------------------------------------------------------ inference
    @staticmethod
    def _pretrained_path(variant: VariantInfo) -> str:
        from visionlab.core.settings import get_settings

        return str(get_settings().model_cache_dir / (variant.pretrained_weights or "yolo26n.pt"))

    def load(self, weights: str | None = None, variant: str | None = None, device: str = "cuda:0",
             precision: str = "fp16", **kwargs: Any) -> None:
        from ultralytics import YOLO

        v = self.info.variant(variant)
        path = weights or self._pretrained_path(v)
        self._format = Path(path).suffix.lower().lstrip(".") or "pt"
        self.model = YOLO(path, task="detect")
        self.weights, self.variant = path, v.key
        self.device = device
        self.precision = "fp16" if precision == "fp16" and device.startswith("cuda") and self._format == "pt" else "fp32"
        if self._format == "engine":
            self.precision = "engine"
        names = self.model.names or {}
        self._class_names = [names[i] for i in sorted(names)] if isinstance(names, dict) else list(names)
        self.imgsz = int(kwargs.get("imgsz") or self._trained_imgsz() or v.native_imgsz)
        self.limit_to_native_size = kwargs.get("limit_to_native_size", False)
        self.filter_apex_minimap = kwargs.get("filter_apex_minimap", False)
        self.mirror_inference = kwargs.get("mirror_inference", False)
        self._optimized_weights = kwargs.get("optimized_1080p_weights") if self.precision == "fp16" else None
        self._optimized_detail_weights = (kwargs.get("optimized_1080p_detail_weights")
                                          if self.precision == "fp16" else None)
        self._static_detectors.clear()
        self._unavailable_graphs.clear()
        self._optimized_model = None
        self._loaded = True
        log.info("Loaded %s (%s) on %s %s", Path(path).name, self._format, device, self.precision)

    def _trained_imgsz(self) -> int | None:
        try:
            args = getattr(self.model, "overrides", {}) or {}
            sz = args.get("imgsz")
            return int(sz) if isinstance(sz, int) else None
        except Exception:
            return None

    def _predict(self, image: np.ndarray, conf: float, iou: float, imgsz: int | None, prompt: str | None) -> Detections:
        if self.filter_apex_minimap and is_death_recap(image):
            return Detections.empty()
        self._using_optimized = False
        self._using_graph = False
        default_size = min(self.imgsz, max(image.shape[:2])) if self.limit_to_native_size else self.imgsz
        size = imgsz or default_size
        kw = self._predict_options(conf, iou, size)
        if not self.mirror_inference and image.shape[:2] == SOURCE_SIZE[::-1]:
            dets = None
            if size == 1152 and self._optimized_weights:
                dets = self._predict_1080p(image, kw)
            elif size == DETAIL_SIZE and self._optimized_detail_weights:
                dets = self._predict_graph(image, conf, iou, size, self._optimized_detail_weights)
            if dets is not None:
                return filter_minimap(image, dets) if self.filter_apex_minimap else dets
        if self.mirror_inference:
            kw["conf"] = min(conf, 0.1)
            first, second = self.model.predict([image, np.ascontiguousarray(image[:, ::-1])], **kw)
            dets = merge_mirror(self._detections(first), self._detections(second), image.shape[1], conf, iou)
        else:
            dets = self._detections(self.model.predict(image, **kw)[0])
        return filter_minimap(image, dets) if self.filter_apex_minimap else dets

    def _predict_graph(self, image: np.ndarray, conf: float, iou: float, size: int, weights: str) -> Detections | None:
        if size in self._unavailable_graphs or image.dtype != np.uint8 or image.shape[2] != 3:
            return None
        try:
            detector = self._static_detectors.get(size)
            if detector is None or detector.thread is not current_thread():
                # ONNX Runtime graph replay is restricted to the thread that captured it.
                self._static_detectors.pop(size, None)
                detector = StaticONNXDetector(weights, self.device, self._class_names, size)
                self._static_detectors[size] = detector
            detections = detector.predict(image, conf, iou)
        except Exception:
            log.info("CUDA graph unavailable at %d px, using the fallback detector", size, exc_info=True)
            self._static_detectors.pop(size, None)
            self._unavailable_graphs.add(size)
            return None
        self._using_graph = True
        return detections

    def _predict_1080p(self, image: np.ndarray, options: dict[str, Any]) -> Detections | None:
        if self._optimized_weights is not None and self._optimized_model is None:
            detections = self._predict_graph(image, options["conf"], options["iou"], 1152, self._optimized_weights)
            if detections is not None:
                return detections
        try:
            opening = self._optimized_model is None
            if opening:
                import onnxruntime
                from ultralytics import YOLO

                if "CUDAExecutionProvider" not in onnxruntime.get_available_providers():
                    self._optimized_weights = None
                    return None
                self._optimized_model = YOLO(self._optimized_weights, task="detect")
            kwargs = {key: value for key, value in options.items() if key != "quantize"}
            result = self._optimized_model.predict(image, **kwargs)[0]
            if opening:
                session = self._optimized_model.predictor.model.backend.session
                if session.get_providers()[0] != "CUDAExecutionProvider":
                    raise RuntimeError("ONNX Runtime selected a provider other than CUDA")
            detections = self._detections(result)
        except Exception:
            log.warning("1080p ONNX inference unavailable, using the PyTorch checkpoint", exc_info=True)
            self._optimized_model = None
            self._optimized_weights = None
            return None
        self._using_optimized = True
        return detections

    def _predict_options(self, conf: float, iou: float, imgsz: int) -> dict[str, Any]:
        kw: dict[str, Any] = dict(conf=conf, iou=iou, imgsz=imgsz, verbose=False)
        if self._format == "pt":
            kw["device"] = self.device
            if self.precision == "fp16":
                kw["quantize"] = 16
        return kw

    @staticmethod
    def _detections(res: Any) -> Detections:
        boxes = res.boxes
        if boxes is None or len(boxes) == 0:
            return Detections.empty()
        return Detections.from_arrays(boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy(), boxes.cls.cpu().numpy(),
                                      res.names)

    def predict_batch(self, images: list[np.ndarray], conf: float = 0.25, iou: float = 0.5, imgsz: int | None = None,
                      prompt: str | None = None) -> list[Detections]:
        if not images:
            return []
        if self.mirror_inference:
            # Two views already share a forward pass. Bound memory even for long video batches.
            return super().predict_batch(images, conf=conf, iou=iou, imgsz=imgsz, prompt=prompt)
        default_size = self.imgsz
        if self.limit_to_native_size and images:
            default_size = min(default_size, max(max(image.shape[:2]) for image in images))
        kw = self._predict_options(conf, iou, imgsz or default_size)
        with self._lock:
            self._using_optimized = False
            self._using_graph = False
            results = self.model.predict(images, batch=len(images), **kw)
        detections = [self._detections(res) for res in results]
        if self.filter_apex_minimap:
            return [Detections.empty() if is_death_recap(img) else filter_minimap(img, det)
                    for img, det in zip(images, detections, strict=True)]
        return detections

    def _release(self) -> None:
        self.model = None
        self._static_detectors.clear()
        self._optimized_model = None
        self._using_optimized = False
        self._using_graph = False

    def backend(self) -> str:
        if self._using_graph:
            return "ONNX Runtime CUDA FP16 (1080p, CUDA graph)"
        if self._using_optimized:
            return "ONNX Runtime CUDA FP16 (1080p)"
        if self._format == "onnx":
            return "ONNX Runtime (via Ultralytics AutoBackend)"
        if self._format == "engine":
            return "TensorRT engine (via Ultralytics AutoBackend)"
        dev = "CUDA" if self.device.startswith("cuda") else "CPU"
        return f"PyTorch {dev} {self.precision.upper()} ({self.device})"

    @classmethod
    def read_class_names(cls, weights: str) -> list[str] | None:
        try:
            from ultralytics import YOLO

            names = YOLO(weights, task="detect").names
            return [names[i] for i in sorted(names)]
        except Exception:
            return None

    # ------------------------------------------------------------------ training
    def train(self, request: TrainRequest, reporter: TrainReporter, control: TrainControl) -> TrainOutcome:
        from ultralytics import YOLO

        v = self.info.variant(request.variant)
        resume = bool(request.resume_from)
        if resume:
            model = YOLO(request.resume_from)
            ck = getattr(model, "ckpt", None) or {}
            # Ultralytics silently starts a *new* default training when asked to resume a finished/stripped checkpoint.
            # Refuse instead, with an explanation.
            if ck.get("epoch", -1) < 0 or ck.get("optimizer") is None:
                raise RuntimeError(
                    f"{Path(request.resume_from).name} is not a resumable checkpoint (training already finalised). "
                    "Resume needs weights/resume.pt, which VisionLab writes after every epoch.")
        elif request.pretrained:
            reporter.status(f"Loading pretrained {v.pretrained_weights} (downloads once)")
            model = YOLO(self._pretrained_path(v))
        else:
            model = YOLO(f"yolo26{v.key}.yaml")

        state: dict[str, Any] = {"batch": 0, "nb": 1, "t_epoch": time.time(), "stopped": False, "reported": set()}

        def on_train_epoch_start(trainer: Any) -> None:
            state["batch"] = 0
            state["t_epoch"] = time.time()
            state["epoch_started"] = trainer.epoch
            try:
                state["nb"] = len(trainer.train_loader)
            except Exception:
                state["nb"] = 1

        def on_train_batch_end(trainer: Any) -> None:
            state["batch"] += 1
            if control.pause_requested:
                reporter.status("paused")
                control.wait_while_paused()
                reporter.status("resumed")
            if control.stop_requested and not state["stopped"]:
                state["stopped"] = True
                reporter.status("stop requested - finishing batch, validating and saving checkpoint")
                trainer.stop = True
            if state["batch"] % 5 == 0 or state["batch"] == state["nb"]:
                loss = None
                try:
                    loss = float(trainer.tloss.sum()) if trainer.tloss is not None else None
                except Exception:
                    pass
                reporter.batch(trainer.epoch + 1, trainer.epochs, state["batch"], state["nb"], loss)

        def on_fit_epoch_end(trainer: Any) -> None:
            # Ultralytics fires this hook once more for the final validation of best.pt, after doing
            # `self.epoch += 1` (trainer.final_eval). A real epoch is always preceded by on_train_epoch_start for the
            # same index, so anything else is the final evaluation - not a new epoch.
            if trainer.epoch != state.get("epoch_started") or trainer.epoch in state["reported"]:
                reporter.status("final validation of best weights complete")
                return
            state["reported"].add(trainer.epoch)
            m = dict(trainer.metrics or {})
            losses = {}
            try:
                losses = trainer.label_loss_items(trainer.tloss, prefix="train")
            except Exception:
                pass
            val_loss = sum(float(v_) for k, v_ in m.items() if k.startswith("val/") and k.endswith("loss")) or None
            metrics = {
                "train_loss": float(sum(float(x) for x in losses.values())) if losses else None,
                "val_loss": val_loss,
                "precision": m.get("metrics/precision(B)"),
                "recall": m.get("metrics/recall(B)"),
                "map50": m.get("metrics/mAP50(B)"),
                "map50_95": m.get("metrics/mAP50-95(B)"),
                "lr": next(iter((trainer.lr or {}).values()), None) if isinstance(getattr(trainer, "lr", None), dict) else None,
                "epoch_time_s": time.time() - state["t_epoch"],
                **{k: float(v_) for k, v_ in losses.items()},
            }
            reporter.epoch(trainer.epoch + 1, trainer.epochs, {k: v_ for k, v_ in metrics.items() if v_ is not None})

        def on_model_save(trainer: Any) -> None:
            # last.pt is stripped (optimizer removed, epoch=-1) by final_eval when training ends or is stopped, which
            # makes it non-resumable. Keep a resumable copy taken right after each epoch's save.
            last = Path(getattr(trainer, "last", "") or "")
            if last.exists():
                dst = last.with_name("resume.pt")
                shutil.copy2(last, dst)
                reporter.checkpoint(str(dst), "last")

        model.add_callback("on_train_epoch_start", on_train_epoch_start)
        model.add_callback("on_train_batch_end", on_train_batch_end)
        model.add_callback("on_fit_epoch_end", on_fit_epoch_end)
        model.add_callback("on_model_save", on_model_save)

        device: Any = 0 if request.device.startswith("cuda") else "cpu"
        if request.device.startswith("cuda:"):
            device = int(request.device.split(":")[1])
        aug = request.augmentation or {}
        kwargs: dict[str, Any] = dict(
            data=str(request.data_yaml), epochs=request.epochs, imgsz=request.imgsz, batch=request.batch, device=device,
            workers=request.workers, project=str(request.run_dir), name="train", exist_ok=True,
            optimizer=request.optimizer or "auto", patience=request.patience if request.patience > 0 else 10**6,
            save_period=request.checkpoint_period if request.checkpoint_period > 0 else -1, amp=request.amp,
            seed=request.seed, cache="ram" if request.cache_images else False, plots=True, val=True, verbose=True,
            deterministic=False,
        )
        if request.lr:
            kwargs["lr0"] = request.lr
        if request.weight_decay is not None:
            kwargs["weight_decay"] = request.weight_decay
        for key in ("hsv_h", "hsv_s", "hsv_v", "degrees", "translate", "scale", "shear", "perspective", "flipud",
                    "fliplr", "mosaic", "mixup", "cutmix", "copy_paste", "close_mosaic"):
            if key in aug:
                kwargs[key] = aug[key]
        if resume:
            # everything else (epochs, save_dir, augmentation...) is restored from the checkpoint by Ultralytics
            kwargs = {"resume": True, "data": str(request.data_yaml), "workers": request.workers}
        reporter.status("training started")
        model.train(**kwargs)
        trainer = model.trainer
        weights_dir = Path(trainer.save_dir) / "weights"
        best = weights_dir / "best.pt"
        last = weights_dir / "resume.pt" if (weights_dir / "resume.pt").exists() else weights_dir / "last.pt"
        final = {}
        try:
            m = trainer.metrics or {}
            final = {"precision": m.get("metrics/precision(B)"), "recall": m.get("metrics/recall(B)"),
                     "map50": m.get("metrics/mAP50(B)"), "map50_95": m.get("metrics/mAP50-95(B)")}
        except Exception:
            pass
        return TrainOutcome(
            status="stopped" if state["stopped"] else "completed",
            best_weights=str(best if best.exists() else last) if (best.exists() or last.exists()) else None,
            last_checkpoint=str(last) if last.exists() else None,
            final_metrics={k: float(v_) for k, v_ in final.items() if v_ is not None},
            message="Training stopped by user (checkpoint saved)" if state["stopped"] else "Training completed",
        )

    # ------------------------------------------------------------------ export
    def export(self, weights: str, fmt: str, out_dir: Path, imgsz: int | None = None, half: bool = False,
               **kwargs: Any) -> Path:
        from ultralytics import YOLO

        fmt = fmt.lower()
        if fmt in ("engine", "tensorrt") and importlib.util.find_spec("tensorrt") is None:
            raise RuntimeError("TensorRT export needs the 'tensorrt' Python package (pip install tensorrt-cu13, "
                               "several GB). ONNX export with the CUDA execution provider works without it.")
        model = YOLO(weights, task="detect")
        args: dict[str, Any] = dict(format="engine" if fmt == "tensorrt" else fmt, imgsz=imgsz or 640, simplify=True,
                                    dynamic=False, device=0 if kwargs.get("device", "cuda").startswith("cuda") else "cpu")
        if half:
            args["quantize"] = 16
        if fmt == "onnx":
            # Embed NMS so the exported graph uses the same (one-to-many + NMS) head as PyTorch inference. Exporting
            # the NMS-free one-to-one head (nms=False) is also possible, but on short trainings the two heads can disagree,
            # which would make PyTorch-vs-ONNX benchmarks misleading. Output: (1, max_det, 6) [x1, y1, x2, y2, conf, cls].
            args["nms"] = bool(kwargs.get("embed_nms", True))
        produced = Path(model.export(**args))
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        dest = out_dir / produced.name
        if produced.resolve() != dest.resolve():
            shutil.copy2(produced, dest)
        return dest
