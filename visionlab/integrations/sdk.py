"""VisionLab Python SDK - use trained models from your own Python code or game tooling.

Example::

    from visionlab.integrations.sdk import Perception

    perception = Perception.from_weights("runs/.../best.pt", tracker="bytetrack", predictor="kalman_cv")
    result = perception.process(frame_bgr)          # numpy HxWx3 BGR
    for track in result.tracks:
        print(track.track_id, track.label, track.box, track.velocity)
    payload = result.to_dict()                       # JSON-serialisable

Everything runs in-process. For other languages (C#, C++, GDScript...) use the local API
(:mod:`visionlab.integrations.api_server`).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from visionlab.inference.pipeline import FrameResult, PerceptionPipeline
from visionlab.models.base import DetectorAdapter
from visionlab.models.manager import ModelSpec, get_model_manager
from visionlab.models.registry import guess_architecture
from visionlab.tracking.registry import create_tracker


class Perception:
    """Detector + optional tracker + optional movement predictor behind a single ``process(frame)`` call."""

    def __init__(self, adapter: DetectorAdapter, tracker: str | None = "bytetrack", predictor: str | None = "kalman_cv",
                 conf: float = 0.25, iou: float = 0.5, imgsz: int | None = None, prompt: str | None = None,
                 classes: set[str] | None = None, horizons: list[float] | None = None,
                 tracker_config: dict[str, Any] | None = None, predictor_params: dict[str, Any] | None = None,
                 refine_crowded_frames: bool = False) -> None:
        self.adapter = adapter
        self.pipeline = PerceptionPipeline(
            adapter, conf=conf, iou=iou, imgsz=imgsz, prompt=prompt, classes=classes,
            tracker=create_tracker(tracker, tracker_config) if tracker else None,
            predictor=predictor if tracker else None, predictor_params=predictor_params, horizons=horizons,
            refine_crowded_frames=refine_crowded_frames,
        )
        self._frame = 0

    @classmethod
    def from_spec(cls, spec: ModelSpec, device: str = "auto", precision: str = "auto", **kw: Any) -> "Perception":
        adapter = get_model_manager().acquire(spec, device=device, precision=precision)
        if spec.recover_weak_tracks:
            kw["tracker_config"] = {"recover_weak_tracks": True, **(kw.get("tracker_config") or {})}
        kw.setdefault("refine_crowded_frames", spec.refine_crowded_frames)
        return cls(adapter, **kw)

    @classmethod
    def from_weights(cls, weights: str | Path, architecture: str | None = None, variant: str | None = None,
                     device: str = "auto", precision: str = "auto", **kw: Any) -> "Perception":
        arch = architecture or guess_architecture(str(weights))
        if arch is None:
            raise ValueError(f"Cannot infer the architecture of {weights}; pass architecture=...")
        return cls.from_spec(ModelSpec(arch, str(weights), variant), device, precision, **kw)

    @classmethod
    def pretrained(cls, architecture: str = "yolo26", variant: str | None = None, **kw: Any) -> "Perception":
        return cls.from_spec(ModelSpec(architecture, None, variant), **kw)

    def process(self, frame_bgr: np.ndarray, timestamp: float | None = None) -> FrameResult:
        result = self.pipeline.process(frame_bgr, self._frame, timestamp)
        self._frame += 1
        return result

    def reset(self) -> None:
        self.pipeline.reset()
        self._frame = 0

    @property
    def class_names(self) -> list[str]:
        return self.adapter.class_names

    @property
    def backend(self) -> str:
        return self.adapter.backend()

    def close(self) -> None:
        get_model_manager().release(self.adapter)
