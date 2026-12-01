"""Refine small-player observations at additional scales within the inference budget."""
from __future__ import annotations

import logging
import time
from collections.abc import Sequence

import cv2
import numpy as np

from visionlab.inference.apex_hud import is_death_recap
from visionlab.models.base import Detections, DetectorAdapter
from visionlab.tracking.base import Track, TrackState
from visionlab.tracking.matching import centroid_distance, iou_matrix


DETAIL_SIZE = 1600
RECOVERY_SIZE = 960
SOURCE_SIZE = (1920, 1080)
CENTER_CROP_SIZE = (704, 512)
CENTER_RADIUS = 165
LIVE_INFERENCE_BUDGET = .032
log = logging.getLogger(__name__)


class CrowdedFrameRefiner:
    def __init__(self, adapter: DetectorAdapter) -> None:
        self.adapter = adapter
        self._enabled = True
        self._recovery_enabled = True
        self._center_enabled = True
        self._native_enabled = True
        self.reset()

    def reset(self) -> None:
        self._last_pair = float("-inf")
        self._last_pass = float("-inf")
        self._estimated_seconds = .014
        self._recovery_seconds = .012
        self._last_center_probe = float("-inf")
        self._last_center_detection = float("-inf")
        self._center_seconds = .007
        self._native_seconds = .014

    def warmup(self) -> None:
        self.adapter.warmup(imgsz=DETAIL_SIZE, image_size=SOURCE_SIZE, runs=1)
        self.adapter.warmup(imgsz=RECOVERY_SIZE, image_size=SOURCE_SIZE, runs=1)
        self.adapter.warmup(imgsz=CENTER_CROP_SIZE[0], image_size=CENTER_CROP_SIZE, runs=1)
        self.adapter.warmup(imgsz=SOURCE_SIZE[0], image_size=SOURCE_SIZE, runs=1)

    def refine(self, primary: Detections, image: np.ndarray, timestamp: float, started_at: float, *,
               iou: float, prompt: str | None, budget: float | None,
               tracks: Sequence[Track] = ()) -> tuple[Detections, bool]:
        if not self._enabled or image.shape[:2] != SOURCE_SIZE[::-1]:
            return primary, False
        if timestamp < self._last_pair or timestamp < self._last_pass:
            self.reset()
        if _has_nearby_players(primary):
            self._last_pair = timestamp
        if timestamp - self._last_pass < .045:
            return primary, False
        now = time.perf_counter()
        if budget is not None and now - started_at + self._estimated_seconds > budget:
            return primary, False
        crowded = len(primary) > 0 and timestamp - self._last_pair <= .24
        missing = _missing_observations(primary, tracks, timestamp) if not crowded else None
        if missing is not None and not len(missing):
            return primary, False
        self._last_pass = timestamp
        try:
            detail = self.adapter.predict(image, conf=.26, iou=iou, imgsz=DETAIL_SIZE, prompt=prompt)
        except RuntimeError:
            self._enabled = False
            log.warning("High-detail inference failed, continuing with standard detections", exc_info=True)
            return primary, False
        self._estimated_seconds = .75 * self._estimated_seconds + .25 * (time.perf_counter() - now)
        if missing is not None:
            detail = _match_recovery(detail, missing)
        fused = _merge_observations(primary, detail)
        if crowded and self._recovery_enabled:
            fused = self._recover_pair(fused, image, timestamp, started_at, tracks, iou, prompt, budget)
        return fused, True

    def refine_center(self, detections: Detections, image: np.ndarray, timestamp: float, started_at: float, *,
                      iou: float, prompt: str | None, budget: float | None,
                      tracks: Sequence[Track] = ()) -> tuple[Detections, bool]:
        if not self._center_enabled or image.shape[:2] != SOURCE_SIZE[::-1]:
            return detections, False
        if timestamp < self._last_center_probe:
            self._last_center_probe = self._last_center_detection = float("-inf")
        if timestamp == self._last_center_probe:
            return detections, False
        if timestamp - self._last_center_probe < .10 and timestamp - self._last_center_detection > .17:
            return detections, False
        now = time.perf_counter()
        if budget is not None and now - started_at + self._center_seconds > budget:
            return detections, False
        if _near_center(detections.filter(min_conf=.34, labels={"enemy"}).xyxy).any() or is_death_recap(image):
            return detections, False

        width, height = CENTER_CROP_SIZE
        left, top = (SOURCE_SIZE[0] - width) // 2, (SOURCE_SIZE[1] - height) // 2
        crop = np.ascontiguousarray(image[top:top + height, left:left + width])
        self._last_center_probe = timestamp
        try:
            found = self.adapter.predict(crop, conf=.24, iou=iou, imgsz=width, prompt=prompt)
        except RuntimeError:
            self._center_enabled = False
            log.warning("Center crop inference failed, using the full-frame observations", exc_info=True)
            return detections, False
        self._center_seconds = .75 * self._center_seconds + .25 * (time.perf_counter() - now)
        candidates = found.filter(min_conf=.24, labels={"enemy"})
        widths, heights = (candidates.xyxy[:, 2:] - candidates.xyxy[:, :2]).T
        extra = candidates.select((heights >= 18) & (heights <= 72) & (heights >= .80 * widths))
        extra.xyxy += [left, top, left, top]
        extra = extra.select(_near_center(extra.xyxy))
        if not len(extra):
            recovered = self._recover_at_native_size(detections, image, timestamp, started_at, tracks, iou, prompt, budget)
            return recovered, True
        self._last_center_detection = timestamp
        return _replace_weaker(detections, extra), True

    def _recover_at_native_size(self, detections: Detections, image: np.ndarray, timestamp: float, started_at: float,
                                tracks: Sequence[Track], iou: float, prompt: str | None,
                                budget: float | None) -> Detections:
        if not self._native_enabled or timestamp - self._last_center_detection > .17:
            return detections
        now = time.perf_counter()
        if budget is not None and now - started_at + self._native_seconds > budget:
            return detections
        recent = [track.history[-1].box for track in tracks if track.label == "enemy" and track.hits >= 6
                  and track.state in (TrackState.CONFIRMED, TrackState.LOST)
                  and 0 < timestamp - track.last_t <= .14]
        if not recent:
            return detections
        anchors = np.array(recent)
        heights = anchors[:, 3] - anchors[:, 1]
        current = detections.filter(min_conf=.23, labels={"enemy"})
        missing = (iou_matrix(anchors, current.xyxy) < .35).all(axis=1)
        anchors = anchors[missing & (heights >= 18) & (heights <= 72) & _near_center(anchors)]
        if not len(anchors):
            return detections
        try:
            candidates = self.adapter.predict(image, conf=.18, iou=iou, imgsz=SOURCE_SIZE[0], prompt=prompt)
        except RuntimeError:
            self._native_enabled = False
            log.warning("Native-size retry failed, using the existing observations", exc_info=True)
            return detections
        self._native_seconds = .75 * self._native_seconds + .25 * (time.perf_counter() - now)
        candidates = candidates.filter(labels={"enemy"})
        sizes = np.maximum(anchors[:, 2:] - anchors[:, :2], 1)
        ratios = (candidates.xyxy[:, 2:] - candidates.xyxy[:, :2])[None, :, :] / sizes[:, None, :]
        close = centroid_distance(anchors, candidates.xyxy) <= .58 * np.linalg.norm(sizes, axis=1)[:, None]
        plausible = close & (ratios >= .5).all(axis=2) & (ratios <= 1.65).all(axis=2)
        precise = (iou_matrix(anchors, candidates.xyxy) >= .50).any(axis=0)
        extra = candidates.select(plausible.any(axis=0) & ((candidates.confidence >= .20) | precise))
        return _replace_weaker(detections, extra)

    def _recover_pair(self, fused: Detections, image: np.ndarray, timestamp: float, started_at: float,
                      tracks: Sequence[Track], iou: float, prompt: str | None, budget: float | None) -> Detections:
        now = time.perf_counter()
        if budget is not None and now - started_at + self._recovery_seconds > budget:
            return fused
        recent = [track for track in tracks if track.label == "enemy" and track.hits >= 3
                  and track.state in (TrackState.CONFIRMED, TrackState.LOST)
                  and 0 < timestamp - track.last_t <= .17]
        if len(recent) < 2:
            return fused
        previous = np.asarray([track.history[-1].box for track in recent])
        current = fused.filter(min_conf=.17, labels={"enemy"})
        missing = (iou_matrix(previous, current.xyxy) < .23).all(axis=1)
        if not missing.any():
            return fused
        try:
            alternate = self.adapter.predict(image, conf=.28, iou=iou, imgsz=RECOVERY_SIZE, prompt=prompt)
        except RuntimeError:
            self._recovery_enabled = False
            log.warning("Alternate-scale recovery failed, using the existing observations", exc_info=True)
            return fused
        self._recovery_seconds = .75 * self._recovery_seconds + .25 * (time.perf_counter() - now)

        # At a wider view, a partially obscured player can resolve as a larger silhouette.
        # Only retain observations that agree with an established track's position and size.
        candidates = alternate.filter(min_conf=.28, labels={"enemy"})
        predicted = np.asarray([track.box for track in recent])
        distances = np.minimum(centroid_distance(previous, candidates.xyxy), centroid_distance(predicted, candidates.xyxy))
        sizes = np.maximum(previous[:, 2:] - previous[:, :2], 1)
        ratios = (candidates.xyxy[:, 2:] - candidates.xyxy[:, :2])[None, :, :] / sizes[:, None, :]
        close = distances <= .58 * np.linalg.norm(sizes, axis=1)[:, None]
        plausible = close & (ratios >= .40).all(axis=2) & (ratios <= 1.72).all(axis=2)
        separate = (iou_matrix(previous[~missing], candidates.xyxy) < .28).all(axis=0)
        return _combine(fused, candidates.select(plausible[missing].any(axis=0) & separate), .45)


def _small_players(detections: Detections, score: float, aspect: float) -> Detections:
    candidates = detections.filter(min_conf=score, labels={"enemy"})
    widths, heights = (candidates.xyxy[:, 2:] - candidates.xyxy[:, :2]).T
    return candidates.select((heights >= 20) & (heights <= 115) & (heights >= aspect * widths))


def _near_center(boxes: np.ndarray) -> np.ndarray:
    centers = (boxes[:, :2] + boxes[:, 2:]) / 2
    return np.linalg.norm(centers - np.asarray(SOURCE_SIZE) / 2, axis=1) <= CENTER_RADIUS


def _has_nearby_players(detections: Detections) -> bool:
    boxes = _small_players(detections, score=.22, aspect=.88).xyxy
    if len(boxes) < 2:
        return False
    centers = (boxes[:, :2] + boxes[:, 2:]) / 2
    distance = np.linalg.norm(centers[:, None, :] - centers[None, :, :], axis=2)
    distinct = (distance <= 235) & (iou_matrix(boxes, boxes) < .24)
    return bool(np.triu(distinct, k=1).any())


def _missing_observations(primary: Detections, tracks: Sequence[Track], timestamp: float) -> np.ndarray:
    boxes = np.asarray([track.history[-1].box for track in tracks
                        if track.label == "enemy" and track.hits >= 4
                        and track.state in (TrackState.CONFIRMED, TrackState.LOST)
                        and 0 < timestamp - track.last_t <= .25]).reshape(-1, 4)
    if not len(boxes):
        return boxes
    widths, heights = (boxes[:, 2:] - boxes[:, :2]).T
    centers = (boxes[:, :2] + boxes[:, 2:]) / 2
    central = (np.abs(centers - np.array(SOURCE_SIZE) / 2) < 240).all(axis=1)
    nearby = primary.filter(min_conf=.20, labels={"enemy"})
    missing = (iou_matrix(boxes, nearby.xyxy) < .29).all(axis=1)
    # A broad last observation can include a transient effect around a smaller player.
    return boxes[central & missing & (widths >= .95 * heights) & (heights >= 16) & (heights <= 210)]


def _match_recovery(detail: Detections, missing: np.ndarray) -> Detections:
    candidates = _small_players(detail, score=.36, aspect=1.1)
    enclosed = ((candidates.xyxy[None, :, :2] >= missing[:, None, :2])
                & (candidates.xyxy[None, :, 2:] <= missing[:, None, 2:])).all(axis=2)
    old_heights = missing[:, 3] - missing[:, 1]
    heights = candidates.xyxy[:, 3] - candidates.xyxy[:, 1]
    return candidates.select((enclosed & (heights >= .25 * old_heights[:, None])).any(axis=0))


def _merge_observations(primary: Detections, detail: Detections) -> Detections:
    extra = _small_players(detail, score=.26, aspect=1.1)
    if not len(extra):
        return primary
    previous = primary.filter(labels={"enemy"})
    overlaps = iou_matrix(extra.xyxy, previous.xyxy)
    if len(previous):
        strongest = overlaps.argmax(axis=1)
        duplicate = ((overlaps.max(axis=1) >= .25)
                     & (previous.confidence[strongest] >= extra.confidence))
        extra = extra.select(~duplicate)
    return _combine(primary, extra, .42)


def _append(primary: Detections, extra: Detections) -> Detections:
    return Detections(np.vstack((primary.xyxy, extra.xyxy)), np.r_[primary.confidence, extra.confidence],
                      np.r_[primary.class_id, extra.class_id], primary.labels + extra.labels)


def _replace_weaker(primary: Detections, extra: Detections) -> Detections:
    if not len(extra):
        return primary
    overlap = iou_matrix(primary.xyxy, extra.xyxy)
    same_class = primary.class_id[:, None] == extra.class_id
    stronger = primary.confidence[:, None] < extra.confidence
    remaining = primary.select(~((overlap >= .25) & same_class & stronger).any(axis=1))
    return _append(remaining, extra)


def _combine(primary: Detections, extra: Detections, iou: float) -> Detections:
    if not len(extra):
        return primary
    combined = _append(primary, extra)
    rectangles = combined.xyxy.copy()
    rectangles[:, 2:] -= rectangles[:, :2]
    keep = cv2.dnn.NMSBoxesBatched(rectangles.tolist(), combined.confidence.tolist(), combined.class_id.tolist(),
                                  0.0, iou)
    return combined.select(np.asarray(keep, dtype=int))
