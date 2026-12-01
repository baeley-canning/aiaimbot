"""Tracker registry - add a custom tracker by subclassing BaseTracker and calling ``register_tracker``."""
from __future__ import annotations

from typing import Any

from visionlab.tracking.base import BaseTracker, TrackerConfig
from visionlab.tracking.trackers import BoTSORTTracker, ByteTrackTracker, CentroidTracker, SORTTracker

TRACKERS: dict[str, type[BaseTracker]] = {
    "bytetrack": ByteTrackTracker,
    "botsort": BoTSORTTracker,
    "sort": SORTTracker,
    "centroid": CentroidTracker,
}

TRACKER_LABELS = {
    "bytetrack": "ByteTrack",
    "botsort": "BoT-SORT (GMC + appearance)",
    "sort": "SORT",
    "centroid": "Centroid (no motion model)",
}


def register_tracker(key: str, cls: type[BaseTracker], label: str | None = None) -> None:
    TRACKERS[key] = cls
    TRACKER_LABELS[key] = label or key


def create_tracker(key: str, config: TrackerConfig | dict[str, Any] | None = None) -> BaseTracker:
    if key not in TRACKERS:
        raise KeyError(f"Unknown tracker '{key}'. Available: {', '.join(TRACKERS)}")
    cfg = config if isinstance(config, TrackerConfig) else TrackerConfig.from_dict(config)
    return TRACKERS[key](cfg)
