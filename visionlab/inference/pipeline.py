"""The perception pipeline: detector -> (optional) tracker -> (optional) per-track movement prediction.

Detection, tracking and prediction stay decoupled: any adapter can be combined with any tracker and any
predictor. The same class backs the Detection/Tracking studios, the SDK and the local API.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from visionlab.inference.crowded_frames import CrowdedFrameRefiner, SOURCE_SIZE
from visionlab.inference.sources import Frame
from visionlab.models.base import DetectorAdapter, Detections
from visionlab.prediction.base import Prediction, Predictor
from visionlab.prediction.predictors import create_predictor
from visionlab.tracking.base import BaseTracker, TrackOutput


@dataclass
class FrameResult:
    index: int
    timestamp: float
    detections: Detections
    tracks: list[TrackOutput] = field(default_factory=list)
    predictions: dict[int, list[Prediction]] = field(default_factory=dict)
    inference_ms: float = 0.0
    total_ms: float = 0.0
    image_size: tuple[int, int] = (0, 0)  # (w, h)
    detail_pass: bool = False
    backend: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame": self.index, "timestamp": round(self.timestamp, 4),
            "image_size": list(self.image_size),
            "inference_ms": round(self.inference_ms, 2), "total_ms": round(self.total_ms, 2),
            "backend": self.backend,
            "detections": self.detections.to_list(),
            "detail_pass": self.detail_pass,
            "tracks": [
                {**t.to_dict(), "center": [round(float((t.box[0] + t.box[2]) / 2), 2), round(float((t.box[1] + t.box[3]) / 2), 2)],
                 "predictions": [p.to_dict() for p in self.predictions.get(t.track_id, [])]}
                for t in self.tracks
            ],
        }


class PerceptionPipeline:
    def __init__(
        self,
        adapter: DetectorAdapter,
        conf: float = 0.25,
        iou: float = 0.5,
        imgsz: int | None = None,
        prompt: str | None = None,
        classes: set[str] | None = None,
        tracker: BaseTracker | None = None,
        predictor: str | None = None,
        predictor_params: dict[str, Any] | None = None,
        horizons: list[float] | None = None,
        refine_crowded_frames: bool = False,
    ) -> None:
        self.adapter = adapter
        self.conf, self.iou, self.imgsz, self.prompt = conf, iou, imgsz, prompt
        self.classes = classes
        self.tracker = tracker
        self.predictor_key = predictor
        self.predictor_params = predictor_params or {}
        self.horizons = horizons or [0.25, 0.5, 1.0]
        self._predictors: dict[int, Predictor] = {}
        self.refinement = CrowdedFrameRefiner(adapter) if (
            refine_crowded_frames and tracker is not None and adapter.device.startswith("cuda")
            and adapter.precision == "fp16"
        ) else None
        self.inference_budget: float | None = None

    def reset(self) -> None:
        if self.tracker:
            self.tracker.reset()
        self._predictors.clear()
        if self.refinement:
            self.refinement.reset()

    def warmup(self, image_size: tuple[int, int] | None = None) -> None:
        self.adapter.warmup(imgsz=self.imgsz, image_size=image_size, runs=1)
        if self.refinement and self.imgsz is None and image_size == SOURCE_SIZE:
            self.refinement.warmup()

    def process(self, image: np.ndarray, index: int = 0, timestamp: float | None = None) -> FrameResult:
        return self._process(image, index, timestamp, None)

    def process_frame(self, frame: Frame) -> FrameResult:
        return self._process(frame.image, frame.index, frame.timestamp, frame.captured_at)

    def _process(self, image: np.ndarray, index: int, timestamp: float | None,
                 captured_at: float | None) -> FrameResult:
        t0 = time.perf_counter()
        ts = timestamp if timestamp is not None else time.perf_counter()
        dets = self.adapter.predict(image, conf=self.conf if not self.tracker else min(self.conf, 0.1),
                                    iou=self.iou, imgsz=self.imgsz, prompt=self.prompt)
        backend = self.adapter.backend()
        detailed = False
        if self.refinement and self.imgsz is None and (self.classes is None or "enemy" in self.classes):
            tracks = self.tracker.tracks if self.tracker else ()
            dets, detailed = self.refinement.refine(dets, image, ts, t0, iou=self.iou, prompt=self.prompt,
                                                    budget=self.inference_budget, tracks=tracks)
            dets, center_detail = self.refinement.refine_center(
                dets, image, ts, t0, iou=self.iou, prompt=self.prompt, budget=self.inference_budget, tracks=tracks
            )
            detailed |= center_detail
        t1 = time.perf_counter()
        if self.classes is not None:
            dets = dets.filter(labels=self.classes)
        result = FrameResult(index, ts, dets.filter(min_conf=self.conf), inference_ms=(t1 - t0) * 1000,
                             image_size=(image.shape[1], image.shape[0]), detail_pass=detailed, backend=backend)
        if self.tracker is not None:
            # trackers see low-confidence boxes too (ByteTrack's second association needs them)
            if captured_at is None:
                result.tracks = self.tracker.update(dets, index, ts, image)
            else:
                result.tracks = self.tracker.update_frame(dets, index, ts, image, captured_at=captured_at)
            if self.predictor_key:
                alive = set()
                for t in result.tracks:
                    alive.add(t.track_id)
                    pred = self._predictors.get(t.track_id)
                    if pred is None:
                        pred = create_predictor(self.predictor_key, **self.predictor_params)
                        self._predictors[t.track_id] = pred
                    if t.observed:
                        pred.observe(ts, float((t.box[0] + t.box[2]) / 2), float((t.box[1] + t.box[3]) / 2))
                    plist = [p for h in self.horizons if (p := pred.predict(h)) is not None]
                    if plist:
                        result.predictions[t.track_id] = plist
                live_ids = {t.id for t in self.tracker.tracks}
                for tid in list(self._predictors):
                    if tid not in live_ids:
                        del self._predictors[tid]
        result.total_ms = (time.perf_counter() - t0) * 1000
        return result
