"""Combine detections from a frame and its horizontal reflection."""
from __future__ import annotations

import cv2
import numpy as np

from visionlab.models.base import Detections
from visionlab.tracking.matching import iou_matrix, linear_assignment


def merge_mirror(original: Detections, reflected: Detections, width: int, conf: float, iou: float) -> Detections:
    flipped = reflected.xyxy.copy()
    flipped[:, [0, 2]] = width - flipped[:, [2, 0]]
    boxes = np.concatenate((original.xyxy, flipped))
    if not len(boxes):
        return Detections.empty()
    classes = np.concatenate((original.class_id, reflected.class_id))
    labels = original.labels + reflected.labels
    # A box seen in just one orientation needs stronger evidence to pass the user's threshold.
    scores = 0.65 * np.concatenate((original.confidence, reflected.confidence))
    overlaps = iou_matrix(original.xyxy, flipped)
    overlaps[original.class_id[:, None] != reflected.class_id] = 0
    pairs, _, _ = linear_assignment(1 - overlaps, 0.55)
    keep = np.ones(len(boxes), dtype=bool)
    for first, second in pairs:
        a, b = original.confidence[first], reflected.confidence[second]
        boxes[first] = (original.xyxy[first] * a + flipped[second] * b) / max(a + b, 1e-8)
        scores[first] = max(a, b)
        keep[len(original) + second] = False
    candidates = Detections(boxes, scores, classes, labels).select(keep & (scores >= conf))
    if not len(candidates):
        return candidates
    xywh = candidates.xyxy.copy()
    xywh[:, 2:] -= xywh[:, :2]
    indices = cv2.dnn.NMSBoxesBatched(xywh.tolist(), candidates.confidence.tolist(),
                                     candidates.class_id.tolist(), 0.0, iou)
    return candidates.select(np.asarray(indices, dtype=int).ravel())
