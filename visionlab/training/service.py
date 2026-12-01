"""Training run preparation, launching and finalisation (independent of the UI).

Every run gets its own folder ``<project>/runs/<timestamp>_<name>/`` containing an immutable dataset snapshot
(hard links - no extra disk), ``job.json`` (exact configuration), framework outputs, ``events.jsonl`` (every
metric that was streamed live) and logs. Nothing from a previous run is ever overwritten.
"""
from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from visionlab.core.database import now_iso
from visionlab.core.paths import slugify, unique_path
from visionlab.core.project import Project
from visionlab.datasets.formats import ExportedDataset, build_training_dataset
from visionlab.hardware.gpu import resolve_device
from visionlab.models.base import TrainControl, TrainRequest
from visionlab.models.registry import get_adapter_class
from visionlab.training.protocol import read_events

log = logging.getLogger(__name__)

AUGMENTATION_PRESETS: dict[str, dict[str, Any]] = {
    "none": {"hsv_h": 0.0, "hsv_s": 0.0, "hsv_v": 0.0, "degrees": 0.0, "translate": 0.0, "scale": 0.0,
             "fliplr": 0.0, "flipud": 0.0, "mosaic": 0.0, "mixup": 0.0, "multi_scale": False},
    "light": {"hsv_h": 0.01, "hsv_s": 0.4, "hsv_v": 0.3, "degrees": 0.0, "translate": 0.05, "scale": 0.25,
              "fliplr": 0.5, "flipud": 0.0, "mosaic": 0.5, "mixup": 0.0, "multi_scale": False},
    "default": {"hsv_h": 0.015, "hsv_s": 0.7, "hsv_v": 0.4, "degrees": 0.0, "translate": 0.1, "scale": 0.5,
                "fliplr": 0.5, "flipud": 0.0, "mosaic": 1.0, "mixup": 0.0, "multi_scale": True},
    "heavy": {"hsv_h": 0.02, "hsv_s": 0.8, "hsv_v": 0.5, "degrees": 5.0, "translate": 0.2, "scale": 0.7,
              "fliplr": 0.5, "flipud": 0.0, "mosaic": 1.0, "mixup": 0.15, "multi_scale": True},
}
OPTIMIZERS = ["auto", "AdamW", "SGD", "MuSGD", "Adam", "RMSProp"]


@dataclass
class TrainingConfig:
    name: str
    architecture: str
    variant: str
    epochs: int = 100
    imgsz: int = 640
    batch: int = 8
    grad_accum_steps: int = 1
    lr: float | None = None
    optimizer: str = "auto"
    weight_decay: float | None = None
    augmentation_preset: str = "default"
    augmentation: dict[str, Any] = field(default_factory=dict)
    patience: int = 20
    checkpoint_period: int = 10
    device: str = "auto"
    amp: bool = True
    workers: int = 4
    seed: int = 42
    pretrained: bool = True
    cache_images: bool = False
    include_unverified: bool = False
    split: tuple[float, float, float] = (0.8, 0.15, 0.05)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "TrainingConfig":
        known = set(cls.__dataclass_fields__)
        d = {k: v for k, v in d.items() if k in known}
        if "split" in d:
            d["split"] = tuple(d["split"])
        return cls(**d)

    def validate(self) -> list[str]:
        errors = []
        cls = get_adapter_class(self.architecture)
        from visionlab.models.base import Capability

        if not cls.info.has(Capability.TRAIN):
            errors.append(cls.info.training_note or f"{cls.info.name} cannot be trained in VisionLab.")
        v = cls.info.variant(self.variant)
        if self.imgsz % v.imgsz_multiple:
            errors.append(f"Image size must be a multiple of {v.imgsz_multiple} for {cls.info.name}.")
        if self.epochs < 1:
            errors.append("Epochs must be >= 1.")
        if self.batch < 1:
            errors.append("Batch size must be >= 1.")
        if sum(self.split) <= 0:
            errors.append("Split ratios must be positive.")
        return errors


@dataclass
class PreparedRun:
    run_id: int
    run_dir: Path
    job_file: Path
    request: TrainRequest
    dataset: ExportedDataset | None


def _augmentation(cfg: TrainingConfig) -> dict[str, Any]:
    aug = dict(AUGMENTATION_PRESETS.get(cfg.augmentation_preset, AUGMENTATION_PRESETS["default"]))
    aug.update(cfg.augmentation or {})
    return aug


def prepare_run(project: Project, cfg: TrainingConfig) -> PreparedRun:
    errors = cfg.validate()
    if errors:
        raise ValueError("\n".join(errors))
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = unique_path(project.runs_dir / f"{stamp}_{slugify(cfg.name, 'run')}")
    run_dir.mkdir(parents=True)
    dataset = build_training_dataset(project, run_dir / "dataset", include_unverified=cfg.include_unverified,
                                     split_ratios=cfg.split, seed=cfg.seed)
    device = resolve_device(cfg.device)
    request = TrainRequest(
        run_dir=run_dir, dataset_root=dataset.root, data_yaml=dataset.data_yaml or dataset.root / "data.yaml",
        class_names=dataset.class_names, variant=cfg.variant, epochs=cfg.epochs, imgsz=cfg.imgsz, batch=cfg.batch,
        lr=cfg.lr, optimizer=cfg.optimizer, weight_decay=cfg.weight_decay, augmentation=_augmentation(cfg),
        patience=cfg.patience, checkpoint_period=cfg.checkpoint_period, device=device,
        amp=cfg.amp and device.startswith("cuda"), workers=cfg.workers, seed=cfg.seed, pretrained=cfg.pretrained,
        cache_images=cfg.cache_images, grad_accum_steps=cfg.grad_accum_steps,
    )
    config_record = {**cfg.to_dict(), "resolved_device": device, "dataset": dataset.to_dict()}
    run_id = project.create_run(cfg.name, cfg.architecture, cfg.variant, config_record, run_dir)
    job = {"architecture": cfg.architecture, "run_id": run_id, "request": request.to_dict(), "config": cfg.to_dict()}
    job_file = run_dir / "job.json"
    job_file.write_text(json.dumps(job, indent=2, default=str), encoding="utf-8")
    return PreparedRun(run_id, run_dir, job_file, request, dataset)


def prepare_resume(project: Project, run_id: int) -> PreparedRun:
    """Continue a stopped/failed run from its last full checkpoint, in the same run folder."""
    run = project.get_run(run_id)
    if run is None:
        raise ValueError(f"Run {run_id} not found")
    run_dir = project.resolve(run.run_dir)
    assert run_dir is not None
    ckpt = project.resolve(run.last_checkpoint)
    if ckpt is None or not ckpt.exists() or ckpt.name == "last.pt":
        # resumable checkpoints only: YOLO 'resume.pt' (last.pt is stripped when training ends) or Lightning '*.ckpt'
        candidates = sorted(list(run_dir.rglob("resume.pt")) + list(run_dir.rglob("*.ckpt")),
                            key=lambda p: p.stat().st_mtime)
        ckpt = candidates[-1] if candidates else None
    if ckpt is None:
        raise ValueError("This run has no checkpoint to resume from.")
    job_file = run_dir / "job.json"
    job = json.loads(job_file.read_text(encoding="utf-8"))
    job["request"]["resume_from"] = str(ckpt)
    job_file.write_text(json.dumps(job, indent=2, default=str), encoding="utf-8")
    project.update_run(run_id, status="queued", error=None)
    project.log("training.resume", {"run": run_id, "checkpoint": str(ckpt)})
    return PreparedRun(run_id, run_dir, job_file, TrainRequest.from_dict(job["request"]), None)


def mark_started(project: Project, run_id: int) -> None:
    project.update_run(run_id, status="running", started_at=now_iso())


def best_epoch_metrics(history: list[dict[str, Any]]) -> dict[str, Any]:
    epochs = [e for e in history if e.get("type") == "epoch"]
    if not epochs:
        return {}
    best = max(epochs, key=lambda e: (e["metrics"].get("map50_95") or 0.0, e["metrics"].get("map50") or 0.0))
    return {"best_epoch": best["epoch"], **best["metrics"]}


def finalize_run(project: Project, run_id: int, register_model: bool = True) -> int | None:
    """Read the run's events.jsonl, store results and register the trained model. Returns model id."""
    run = project.get_run(run_id)
    if run is None:
        return None
    run_dir = project.resolve(run.run_dir)
    assert run_dir is not None
    events = read_events(run_dir / "events.jsonl")
    result = next((e for e in reversed(events) if e["type"] == "result"), None)
    error = next((e for e in reversed(events) if e["type"] == "error"), None)
    history = [e for e in events if e["type"] == "epoch"]
    checkpoints = [e for e in events if e["type"] == "checkpoint"]
    metrics = best_epoch_metrics(history)
    fields_: dict[str, Any] = {"history": history, "metrics": metrics, "finished_at": now_iso()}
    if checkpoints:
        fields_["last_checkpoint"] = checkpoints[-1]["path"]
    model_id = None
    if result is not None:
        fields_["status"] = result["status"]
        if result.get("best_weights"):
            fields_["best_weights"] = result["best_weights"]
        if result.get("last_checkpoint"):
            fields_["last_checkpoint"] = result["last_checkpoint"]
        if result.get("final_metrics"):
            metrics = {**metrics, **{f"final_{k}": v for k, v in result["final_metrics"].items()}}
            fields_["metrics"] = metrics
        project.update_run(run_id, **fields_)
        if register_model and result.get("best_weights") and Path(result["best_weights"]).exists():
            cfg = run.config
            existing = [m for m in project.list_models() if m.source_run_id == run_id]
            for m in existing:  # a resumed run replaces its own earlier registration, never another run's
                project.delete_model(m.id)
            model_id = project.register_model(
                name=f"{run.name}" + (" (stopped)" if result["status"] == "stopped" else ""),
                architecture=run.architecture, variant=run.variant, weights_path=result["best_weights"],
                class_names=cfg.get("dataset", {}).get("class_names") or project.class_names(),
                imgsz=cfg.get("imgsz"), metrics=metrics, source_run_id=run_id,
            )
    else:
        fields_["status"] = "failed"
        fields_["error"] = (error or {}).get("explanation") or (error or {}).get("error") or \
            "The training process exited unexpectedly (see worker.log in the run folder)."
        project.update_run(run_id, **fields_)
    project.log("training.finished", {"run": run_id, "status": fields_["status"]})
    return model_id


def control_for(project: Project, run_id: int) -> TrainControl:
    run = project.get_run(run_id)
    assert run is not None and run.run_dir
    run_dir = project.resolve(run.run_dir)
    assert run_dir is not None
    return TrainControl(run_dir / "control")


def run_training_blocking(project: Project, cfg: TrainingConfig, on_event: Any = None, timeout: float | None = None) -> int:
    """Synchronous helper (scripts/tests): prepare, run in a subprocess, finalise. Returns the run id."""
    from visionlab.training.process import WorkerProcess

    prepared = prepare_run(project, cfg)
    mark_started(project, prepared.run_id)
    proc = WorkerProcess("visionlab.training.worker", [str(prepared.job_file)], on_event=on_event,
                         on_log=lambda s: log.debug("[worker] %s", s))
    proc.start()
    proc.wait(timeout)
    finalize_run(project, prepared.run_id)
    return prepared.run_id
