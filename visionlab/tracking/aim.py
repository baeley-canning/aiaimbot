"""Select a fresh track and maintain its identity for the duration of a hold."""
from __future__ import annotations

from dataclasses import dataclass

from visionlab.tracking.base import TrackOutput


@dataclass(frozen=True)
class AimPoint:
    track_id: int
    x: float
    y: float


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
        nearest = None
        best_distance = radius ** 2
        retain_distance = (radius * self.retention_radius_scale) ** 2
        cx, cy = center
        for track in tracks:
            if not track.observed or track.label.casefold() in {"mate", "friendly"}:
                continue
            left, top, right, bottom = track.box
            x, y = float((left + right) / 2), float(top + (bottom - top) * position)
            distance = (x - cx) ** 2 + (y - cy) ** 2
            point = AimPoint(track.track_id, x, y)
            if track.track_id == self._track_id and distance <= retain_distance:
                self._last_seen = timestamp
                return point
            if distance <= best_distance:
                nearest, best_distance = point, distance
        if self._track_id is not None:
            return None
        self._track_id = nearest.track_id if nearest and held else None
        self._last_seen = timestamp
        return nearest
