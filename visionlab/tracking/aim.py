"""Select a fresh track and maintain its identity for the duration of a hold."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

from visionlab.tracking.base import PREDICT_SECONDS, TrackOutput


@dataclass(frozen=True)
class AimPoint:
    track_id: int
    x: float
    y: float
    observed: bool
    observed_at: float


class AimLock:
    def __init__(self, reacquire_seconds: float = 0.24, retention_radius_scale: float = 1.20) -> None:
        self.reacquire_seconds = reacquire_seconds
        self.retention_radius_scale = retention_radius_scale
        self.reset()

    def reset(self) -> None:
        self._track_id: int | None = None
        self._last_seen = 0.0

    def choose(
        self, tracks: list[TrackOutput], center: tuple[float, float], radius: float,
        position: float, timestamp: float, held: bool,
    ) -> AimPoint | None:
        if not held or (self._track_id is not None and timestamp - self._last_seen >= self.reacquire_seconds):
            self.reset()
        nearest: AimPoint | None = None
        best_distance = radius ** 2
        retain_distance = (radius * self.retention_radius_scale) ** 2
        cx, cy = center
        retained_present = False
        for track in tracks:
            retained = track.track_id == self._track_id
            retained_present |= retained
            if track.label.casefold() in {"mate", "friendly"}:
                continue
            observed_at = track.last_observed_at
            if track.observed:
                box = track.box
                if not isfinite(observed_at):
                    observed_at = timestamp
            else:
                if not retained:
                    continue
                box = track.predicted_box
                if box is None or not 0 <= timestamp - observed_at < PREDICT_SECONDS:
                    continue
            left, top, right, bottom = box
            x, y = float((left + right) / 2), float(top + (bottom - top) * position)
            distance = (x - cx) ** 2 + (y - cy) ** 2
            point = AimPoint(track.track_id, x, y, track.observed, observed_at)
            if retained and distance <= retain_distance:
                self._last_seen = observed_at
                return point
            if track.observed and distance <= best_distance:
                nearest, best_distance = point, distance
        if nearest is None and self._track_id is not None and not retained_present:
            return None
        self._track_id = nearest.track_id if nearest and held else None
        self._last_seen = nearest.observed_at if self._track_id is not None else 0.0
        return nearest
