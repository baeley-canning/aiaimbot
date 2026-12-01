"""Template for adding your own detection architecture to VisionLab.

Copy this file to ``plugins/my_detector.py`` (files starting with "_" are ignored) and restart VisionLab. The new
architecture then appears in the AI Model Library, Detection/Tracking studios, Benchmark Centre, AI-assisted
annotation and the SDK/API - with no other code changes.

This example is a real (if simple) detector: it finds saturated colour blobs with OpenCV. Replace ``_predict``
with your own network. Implement ``train`` to make the architecture trainable from the Training Centre.
"""
from __future__ import annotations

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


@register
class ColourBlobDetector(DetectorAdapter):
    info = ModelInfo(
        key="colour_blobs",                       # unique id used in project databases and the API
        name="Colour blob detector (example plugin)",
        family="Classical computer vision",
        description="HSV threshold + contours. A minimal, dependency-free example of the adapter interface.",
        variants=(VariantInfo("default", "Default", native_imgsz=640),),
        capabilities=frozenset({Capability.DETECT}),   # add Capability.TRAIN once train() is implemented
        license="MIT (your code)",
        homepage="https://example.invalid",
        requires=("cv2",),                         # import names checked by check_available()
        training_note="This example has no learnable parameters.",
    )

    def load(self, weights: str | None = None, variant: str | None = None, device: str = "cpu",
             precision: str = "fp32", **kwargs: Any) -> None:
        # Load your network here (torch.load / onnxruntime.InferenceSession / ...). Respect `device` and `precision`.
        self._class_names = ["red", "green", "blue"]
        self.device, self.precision, self.variant, self.weights = "cpu", "fp32", "default", weights
        self._loaded = True

    def _predict(self, image: np.ndarray, conf: float, iou: float, imgsz: int | None, prompt: str | None) -> Detections:
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        ranges = {0: [((0, 120, 80), (10, 255, 255)), ((170, 120, 80), (180, 255, 255))],
                  1: [((40, 120, 80), (80, 255, 255))], 2: [((100, 120, 80), (130, 255, 255))]}
        boxes, scores, classes = [], [], []
        for cls, rs in ranges.items():
            mask = np.zeros(image.shape[:2], np.uint8)
            for lo, hi in rs:
                mask |= cv2.inRange(hsv, np.array(lo), np.array(hi))
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for c in contours:
                x, y, w, h = cv2.boundingRect(c)
                fill = cv2.contourArea(c) / max(1, w * h)  # how "solid" the blob is -> pseudo confidence
                if w * h >= 64 and fill >= conf:
                    boxes.append([x, y, x + w, y + h])
                    scores.append(fill)
                    classes.append(cls)
        if not boxes:
            return Detections.empty()
        return Detections.from_arrays(boxes, scores, classes, self._class_names)

    def backend(self) -> str:
        return "OpenCV CPU"

    # Optional: implement training. `request` contains the dataset (YOLO layout + data.yaml), hyper-parameters and the
    # run folder; stream progress through `reporter` and honour `control` (pause/stop) - see the YOLO26 and RF-DETR
    # adapters for complete examples.
    def train(self, request: TrainRequest, reporter: TrainReporter, control: TrainControl) -> TrainOutcome:
        raise NotImplementedError(self.info.training_note)

    def export(self, weights: str, fmt: str, out_dir: Path, imgsz: int | None = None, half: bool = False,
               **kwargs: Any) -> Path:
        raise NotImplementedError("Nothing to export for a classical detector")
