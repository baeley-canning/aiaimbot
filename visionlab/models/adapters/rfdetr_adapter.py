"""RF-DETR adapter (Roboflow, Apache-2.0 for Nano/Small/Medium).

Verified against rfdetr 1.12.1:
* ``RFDETRNano/Small/Medium(pretrain_weights=..., device=...)``; fine-tuned weights via ``RFDETR.from_checkpoint``
* ``predict`` expects **RGB** input and returns ``supervision.Detections`` (``data['class_name']`` holds labels)
* training is PyTorch-Lightning based; ``rfdetr.training.build_trainer`` accepts ``extra_callbacks`` which we
  use for live metrics, in-process pause and safe stop (``trainer.should_stop``)
* resolution must be divisible by ``patch_size * num_windows`` (= 32 for Nano/Small/Medium)
* logged metrics: ``train/loss``, ``val/loss``, ``val/precision``, ``val/recall``, ``val/mAP_50``, ``val/mAP_50_95``
"""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from visionlab.models.base import (
    Capability,
    DetectorAdapter,
    Detections,
    ModelInfo,
    TrainControl,
    TrainOutcome,
    TrainReporter,
    TrainRequest,
    VariantInfo,
)
from visionlab.models.registry import register

log = logging.getLogger(__name__)

_CLASS_FOR_VARIANT = {"nano": "RFDETRNano", "small": "RFDETRSmall", "medium": "RFDETRMedium"}


def _latest_full_checkpoint(out_dir: Path) -> Path | None:
    """Newest resumable Lightning checkpoint (``last.ckpt``, ``stopped.ckpt`` or ``checkpoint_<epoch>.ckpt``)."""
    cands = [p for p in Path(out_dir).glob("*.ckpt")]
    return max(cands, key=lambda p: p.stat().st_mtime) if cands else None


@register
class RFDETRAdapter(DetectorAdapter):
    info = ModelInfo(
        key="rfdetr",
        name="RF-DETR (Roboflow)",
        family="Real-time detection transformer (DINOv2 backbone)",
        description=("Transformer detector with a DINOv2 backbone. No NMS, strong accuracy at small sizes and "
                     "excellent fine-tuning behaviour on small custom datasets."),
        variants=(
            # measured on an RTX 5060 8 GB: nano b4@384 = 3.22 GB, b8@384 = 5.44 GB -> 1005 + 554/img
            VariantInfo("nano", "RF-DETR Nano", 384, None, "rf-detr-nano.pth", 1000, 555, 32, "COCO AP50:95 48.4 (vendor figure)"),
            VariantInfo("small", "RF-DETR Small", 512, None, "rf-detr-small.pth", 1150, 600, 32, "COCO AP50:95 53.0 (vendor figure); memory estimated"),
            VariantInfo("medium", "RF-DETR Medium", 576, None, "rf-detr-medium.pth", 1300, 680, 32, "larger, slower; memory estimated"),
        ),
        capabilities=frozenset({Capability.DETECT, Capability.TRAIN, Capability.RESUME, Capability.PAUSE,
                                Capability.EXPORT_ONNX, Capability.FP16, Capability.BATCH}),
        license="Apache-2.0 (Nano/Small/Medium/Large). Larger 'plus' variants use PML-1.0 and are not used here.",
        homepage="https://rfdetr.roboflow.com/",
        requires=("rfdetr", "torch"),
        default_variant="nano",
        weight_suffixes=(".pth", ".ckpt"),
    )

    def __init__(self) -> None:
        super().__init__()
        self.model: Any = None
        self._fast: Any = None  # optimised predictor (FP16 snapshot)

    @staticmethod
    def _cache_path(name: str) -> str:
        from visionlab.core.settings import get_settings

        return str(get_settings().model_cache_dir / name)

    def load(self, weights: str | None = None, variant: str | None = None, device: str = "cuda:0",
             precision: str = "fp16", **kwargs: Any) -> None:
        import rfdetr

        v = self.info.variant(variant)
        dev = "cuda" if device.startswith("cuda") else "cpu"
        if weights:
            self.model = rfdetr.RFDETR.from_checkpoint(weights, device=dev)
        else:
            cls = getattr(rfdetr, _CLASS_FOR_VARIANT[v.key])
            self.model = cls(pretrain_weights=self._cache_path(v.pretrained_weights or "rf-detr-nano.pth"), device=dev)
        self.weights, self.variant, self.device = weights, v.key, device
        self.imgsz = int(getattr(self.model.model_config, "resolution", v.native_imgsz))
        names = self.model.class_names
        self._class_names = list(names.values()) if isinstance(names, dict) else list(names)
        self.precision = "fp32"
        self._fast = None
        if precision == "fp16" and dev == "cuda":
            try:
                self._fast = self.model.inference(compile=False, dtype="float16")
                self.precision = "fp16"
            except Exception as exc:  # fall back to the plain FP32 path, but say so
                log.warning("RF-DETR FP16 predictor unavailable (%s); using FP32", exc)
        self._loaded = True

    def _predict(self, image: np.ndarray, conf: float, iou: float, imgsz: int | None, prompt: str | None) -> Detections:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        if imgsz and imgsz != self.imgsz:
            # non-native resolution: eager model with an explicit input shape (multiple of patch*windows = 32)
            s = max(32, int(round(imgsz / 32)) * 32)
            det = self.model.predict(rgb, threshold=conf, shape=(s, s))
        else:
            det = (self._fast or self.model).predict(rgb, threshold=conf)
        return self._convert(det)

    def predict_batch(self, images: list[np.ndarray], conf: float = 0.25, iou: float = 0.5, imgsz: int | None = None,
                      prompt: str | None = None) -> list[Detections]:
        rgbs = [cv2.cvtColor(im, cv2.COLOR_BGR2RGB) for im in images]
        with self._lock:
            out = (self._fast or self.model).predict(rgbs, threshold=conf)
        out = out if isinstance(out, list) else [out]
        return [self._convert(d) for d in out]

    def _convert(self, det: Any) -> Detections:
        if det is None or len(det) == 0:
            return Detections.empty()
        labels = det.data.get("class_name") if hasattr(det, "data") and det.data else None
        if labels is not None and len(labels) == len(det):
            labels = [str(x) for x in labels]
            lookup = {n: i for i, n in enumerate(self._class_names)}
            cls = np.array([lookup.get(lb, -1) for lb in labels], dtype=np.int32)
            return Detections(det.xyxy.astype(np.float32), det.confidence.astype(np.float32), cls, labels)
        return Detections.from_arrays(det.xyxy, det.confidence, det.class_id, self._class_names)

    def _release(self) -> None:
        self._fast = None
        self.model = None

    def backend(self) -> str:
        dev = "CUDA" if self.device.startswith("cuda") else "CPU"
        return f"PyTorch {dev} {self.precision.upper()} ({'optimised predictor' if self._fast else 'eager'})"

    # ------------------------------------------------------------------ training
    def train(self, request: TrainRequest, reporter: TrainReporter, control: TrainControl) -> TrainOutcome:
        import pytorch_lightning as pl
        import rfdetr
        import rfdetr.training as rft

        v = self.info.variant(request.variant)
        out_dir = Path(request.run_dir) / "rfdetr"
        out_dir.mkdir(parents=True, exist_ok=True)
        cls = getattr(rfdetr, _CLASS_FOR_VARIANT[v.key])
        dev = "cuda" if request.device.startswith("cuda") else "cpu"
        init_kwargs: dict[str, Any] = {"device": dev}
        if request.pretrained:
            reporter.status(f"Loading pretrained {v.pretrained_weights} (downloads once)")
            init_kwargs["pretrain_weights"] = self._cache_path(v.pretrained_weights or "rf-detr-nano.pth")
        else:
            init_kwargs["pretrain_weights"] = None
        model = cls(**init_kwargs)

        state = {"t_epoch": time.time(), "stopped": False}

        class VisionLabCallback(pl.Callback):
            def on_train_epoch_start(self, trainer: Any, pl_module: Any) -> None:
                state["t_epoch"] = time.time()

            def on_train_batch_end(self, trainer: Any, pl_module: Any, outputs: Any, batch: Any, batch_idx: int) -> None:
                if control.pause_requested:
                    reporter.status("paused")
                    control.wait_while_paused()
                    reporter.status("resumed")
                if control.stop_requested and not state["stopped"]:
                    state["stopped"] = True
                    reporter.status("stop requested - saving checkpoint")
                    try:
                        trainer.save_checkpoint(str(out_dir / "stopped.ckpt"))
                        reporter.checkpoint(str(out_dir / "stopped.ckpt"), "last")
                    except Exception as exc:
                        reporter.log(f"could not save stop checkpoint: {exc}")
                    trainer.should_stop = True
                nb = trainer.num_training_batches if isinstance(trainer.num_training_batches, int) else 0
                if (batch_idx + 1) % 5 == 0 or batch_idx + 1 == nb:
                    loss = None
                    try:
                        loss_t = outputs["loss"] if isinstance(outputs, dict) else outputs
                        loss = float(loss_t)
                    except Exception:
                        pass
                    reporter.batch(trainer.current_epoch + 1, trainer.max_epochs, batch_idx + 1, max(nb, 1), loss)

            def on_train_epoch_end(self, trainer: Any, pl_module: Any) -> None:
                cm = {k: float(v_) for k, v_ in trainer.callback_metrics.items() if np.ndim(v_.detach().cpu().numpy() if hasattr(v_, "detach") else v_) == 0}
                metrics = {
                    "train_loss": cm.get("train/loss") or cm.get("train/loss_epoch"),
                    "val_loss": cm.get("val/loss"),
                    "precision": cm.get("val/precision"),
                    "recall": cm.get("val/recall"),
                    "map50": cm.get("val/mAP_50"),
                    "map50_95": cm.get("val/mAP_50_95"),
                    "ema_map50_95": cm.get("val/ema_mAP_50_95"),
                    "lr": cm.get("train/lr"),
                    "epoch_time_s": time.time() - state["t_epoch"],
                }
                reporter.epoch(trainer.current_epoch + 1, trainer.max_epochs,
                               {k: v_ for k, v_ in metrics.items() if v_ is not None})
                last = _latest_full_checkpoint(out_dir)
                if last is not None:
                    reporter.checkpoint(str(last), "last")

        original_build = rft.build_trainer

        def build_with_callback(*args: Any, **kwargs: Any) -> Any:
            extra = list(kwargs.pop("extra_callbacks", ()) or ())
            extra.append(VisionLabCallback())
            return original_build(*args, extra_callbacks=extra, **kwargs)

        aug = request.augmentation or {}
        train_kwargs: dict[str, Any] = dict(
            dataset_dir=str(request.dataset_root), output_dir=str(out_dir), epochs=request.epochs,
            batch_size=request.batch, grad_accum_steps=max(1, request.grad_accum_steps), resolution=request.imgsz,
            device=dev, num_workers=request.workers, checkpoint_interval=max(1, request.checkpoint_period),
            early_stopping=request.patience > 0, early_stopping_patience=max(1, request.patience),
            tensorboard=False, seed=request.seed, class_names=list(request.class_names), progress_bar=False,
            amp_dtype="auto" if request.amp and dev == "cuda" else None,
        )
        if request.lr:
            train_kwargs["lr"] = request.lr
        if request.weight_decay is not None:
            train_kwargs["weight_decay"] = request.weight_decay
        if "multi_scale" in aug:
            train_kwargs["multi_scale"] = bool(aug["multi_scale"])
        if request.resume_from:
            train_kwargs["resume"] = request.resume_from
        rft.build_trainer = build_with_callback
        try:
            reporter.status("training started")
            model.train(**train_kwargs)
        finally:
            rft.build_trainer = original_build

        best = next((out_dir / n for n in ("checkpoint_best_total.pth", "checkpoint_best_ema.pth",
                                            "checkpoint_best_regular.pth", "last_ema.pth") if (out_dir / n).exists()), None)
        last = _latest_full_checkpoint(out_dir)
        return TrainOutcome(
            status="stopped" if state["stopped"] else "completed",
            best_weights=str(best) if best else None,
            last_checkpoint=str(last) if last else None,
            message="Training stopped by user (checkpoint saved)" if state["stopped"] else "Training completed",
        )

    # ------------------------------------------------------------------ export
    def export(self, weights: str, fmt: str, out_dir: Path, imgsz: int | None = None, half: bool = False,
               **kwargs: Any) -> Path:
        import rfdetr

        if fmt.lower() != "onnx":
            raise NotImplementedError("VisionLab exports RF-DETR to ONNX (TensorRT conversion needs the TensorRT SDK).")
        model = rfdetr.RFDETR.from_checkpoint(weights, device="cpu")
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        model.export(output_dir=str(out_dir), format="onnx", fp16=half, verbose=False)
        produced = sorted(out_dir.glob("*.onnx"), key=lambda p: p.stat().st_mtime)
        if not produced:
            raise RuntimeError("RF-DETR export finished but no .onnx file was written")
        return produced[-1]

    @classmethod
    def read_class_names(cls, weights: str) -> list[str] | None:
        cfg = Path(weights).parent / "training_config.json"
        if cfg.exists():
            import json

            try:
                data = json.loads(cfg.read_text(encoding="utf-8"))
                names = data.get("class_names") or data.get("train_config", {}).get("class_names")
                if names:
                    return list(names)
            except Exception:
                pass
        return None
