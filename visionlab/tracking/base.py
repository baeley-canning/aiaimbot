"""Track state, configuration and the tracker base class."""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections import Counter, deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np

from visionlab.models.base import Detections
from visionlab.tracking.kalman import cxcywh_to_xyxy, xyxy_to_cxcywh

PREDICT_SECONDS = 0.180


class TrackState(str, Enum):
    TENTATIVE = "tentative"  # seen, not yet confirmed (min_hits)
    CONFIRMED = "confirmed"  # actively tracked
    LOST = "lost"            # not matched recently; kept alive (predicted) for re-acquisition
    REMOVED = "removed"      # expired


@dataclass
class TrackerConfig:
    high_thresh: float = 0.5        # detections above this are "high confidence" (first association)
    low_thresh: float = 0.1         # ByteTrack: low-confidence detections still used for second association
    new_track_thresh: float = 0.6   # minimum confidence to start a new track
    match_thresh: float = 0.8       # max cost (1 - IoU) accepted in the first association
    second_match_thresh: float = 0.5
    tentative_match_thresh: float = 0.7
    max_lost_frames: int = 30       # track buffer: frames a lost track survives (occlusion handling)
    min_hits: int = 2               # observations before a track is confirmed
    fuse_score: bool = True         # weight IoU by detection confidence (ByteTrack)
    class_aware: bool = True        # penalise associating detections of a different class
    class_penalty: float = 0.3      # cost added for a class mismatch (>= 1.0 = hard gate, never associate)
    reacquire_radius: float = 1.0   # ByteTrack/BoT-SORT fallback association radius in box diagonals (0 = off)
    recover_weak_tracks: bool = False  # confirm repeated small-player detections below the usual birth threshold
    history_len: int = 600          # stored observations per track
    # BoT-SORT
    use_gmc: bool = True            # camera-motion compensation (sparse optical flow)
    use_appearance: bool = True     # colour-histogram appearance re-identification
    proximity_thresh: float = 0.5
    appearance_thresh: float = 0.25
    feature_ema: float = 0.9
    # Centroid / SORT
    max_centroid_distance: float = 80.0

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> "TrackerConfig":
        d = d or {}
        known = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in d.items() if k in known})


@dataclass
class TrackPoint:
    frame: int
    t: float
    box: tuple[float, float, float, float]
    confidence: float

    @property
    def center(self) -> tuple[float, float]:
        return (self.box[0] + self.box[2]) / 2, (self.box[1] + self.box[3]) / 2


@dataclass
class TrackOutput:
    track_id: int
    box: np.ndarray  # xyxy (current Kalman estimate for matched tracks = smoothed position)
    confidence: float
    class_id: int
    label: str
    state: TrackState
    velocity: tuple[float, float]  # pixels / second
    age_frames: int
    observed: bool  # matched to a detection on this frame (False = coasting on prediction)
    last_observed_at: float = float("-inf")
    predicted_box: tuple[float, float, float, float] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "track_id": self.track_id, "box": [round(float(v), 2) for v in self.box],
            "confidence": round(self.confidence, 4), "class_id": self.class_id, "label": self.label,
            "state": self.state.value, "velocity": [round(v, 2) for v in self.velocity], "age_frames": self.age_frames,
            "observed": self.observed,
        }


class Track:
    def __init__(self, track_id: int, box: np.ndarray, score: float, class_id: int, label: str, frame: int,
                 t: float, motion: Any, history_len: int, feature: np.ndarray | None = None) -> None:
        self.id = track_id
        self.motion = motion
        self.mean, self.cov = motion.initiate(xyxy_to_cxcywh(box))
        self.state = TrackState.TENTATIVE
        self.score = float(score)
        self._class_votes: Counter[int] = Counter({int(class_id): 1})
        self._labels: dict[int, str] = {int(class_id): label}
        self.hits = 1
        self.time_since_update = 0
        self.start_frame = frame
        self.last_frame = frame
        self.start_t = t
        self.last_t = t
        self.last_observed_at: float | None = None
        self.lost_events = 0
        self.reacquired = 0
        self.history: deque[TrackPoint] = deque(maxlen=history_len)
        self.history.append(TrackPoint(frame, t, tuple(float(v) for v in box), float(score)))  # type: ignore[arg-type]
        self.feature = feature
        self.observed_this_frame = True
        self.reacquire_from_observed_size = False

    # ---------------------------------------------------------------- properties
    @property
    def class_id(self) -> int:
        return self._class_votes.most_common(1)[0][0]

    @property
    def label(self) -> str:
        return self._labels.get(self.class_id, str(self.class_id))

    @property
    def box(self) -> np.ndarray:
        return cxcywh_to_xyxy(self.mean[:4])

    @property
    def is_active(self) -> bool:
        return self.state in (TrackState.TENTATIVE, TrackState.CONFIRMED)

    @property
    def duration_frames(self) -> int:
        return self.last_frame - self.start_frame + 1

    @property
    def duration_s(self) -> float:
        return self.last_t - self.start_t

    def velocity_px_s(self, frame_dt: float) -> tuple[float, float]:
        if frame_dt <= 0:
            return 0.0, 0.0
        return float(self.mean[4] / frame_dt), float(self.mean[5] / frame_dt)

    # ---------------------------------------------------------------- transitions
    def predict(self) -> None:
        if self.state != TrackState.CONFIRMED:
            self.mean = self.mean.copy()
            self.mean[6:8] = 0.0  # freeze size velocity while not tracked
        self.mean, self.cov = self.motion.predict(self.mean, self.cov)
        self.time_since_update += 1
        self.observed_this_frame = False

    def update(self, box: np.ndarray, score: float, class_id: int, label: str, frame: int, t: float,
               min_hits: int, feature: np.ndarray | None = None, feature_ema: float = 0.9) -> None:
        if self.state == TrackState.LOST:
            self.reacquired += 1
        self.mean, self.cov = self.motion.update(self.mean, self.cov, xyxy_to_cxcywh(box))
        self.score = float(score)
        self._class_votes[int(class_id)] += 1
        self._labels[int(class_id)] = label
        self.hits += 1
        self.time_since_update = 0
        self.last_frame = frame
        self.last_t = t
        self.history.append(TrackPoint(frame, t, tuple(float(v) for v in box), float(score)))  # type: ignore[arg-type]
        if feature is not None:
            if self.feature is None:
                self.feature = feature
            else:
                f = feature_ema * self.feature + (1 - feature_ema) * feature
                self.feature = f / (np.linalg.norm(f) + 1e-12)
        if self.state == TrackState.LOST or self.hits >= min_hits:
            self.state = TrackState.CONFIRMED
        self.observed_this_frame = True

    def mark_lost(self) -> None:
        if self.state == TrackState.CONFIRMED:
            self.lost_events += 1
            self.state = TrackState.LOST

    def mark_removed(self) -> None:
        self.state = TrackState.REMOVED

    def summary(self, frame_dt: float = 1 / 30) -> dict[str, Any]:
        pts = list(self.history)
        speeds = []
        for a, b in zip(pts, pts[1:], strict=False):
            dt = b.t - a.t
            if dt > 0:
                (ax, ay), (bx, by) = a.center, b.center
                speeds.append(float(np.hypot(bx - ax, by - ay) / dt))
        return {
            "track_id": self.id, "label": self.label, "class_id": self.class_id, "state": self.state.value,
            "start_frame": self.start_frame, "last_frame": self.last_frame, "duration_frames": self.duration_frames,
            "duration_s": round(self.duration_s, 3), "observations": self.hits, "lost_events": self.lost_events,
            "reacquired": self.reacquired, "mean_speed_px_s": round(float(np.mean(speeds)), 2) if speeds else 0.0,
            "coverage": round(self.hits / max(1, self.duration_frames), 3),
        }

    def trajectory(self) -> list[tuple[float, float, float]]:
        """(t, cx, cy) points of every observation - feeds the Prediction Laboratory."""
        return [(p.t, *p.center) for p in self.history]


class BaseTracker(ABC):
    name: str = "base"
    description: str = ""

    def __init__(self, config: TrackerConfig | None = None) -> None:
        self.config = config or TrackerConfig()
        self.reset()

    def reset(self) -> None:
        self.tracks: list[Track] = []
        self.finished: list[Track] = []
        self._next_id = 1
        self.frame_idx = -1
        self._last_t: float | None = None
        self.frame_dt = 1 / 30
        self.potential_id_switches = 0

    def _new_id(self) -> int:
        i = self._next_id
        self._next_id += 1
        return i

    def _tick(self, frame_idx: int, t: float) -> None:
        if self._last_t is not None and t > self._last_t:
            dt = (t - self._last_t) / max(1, frame_idx - self.frame_idx)
            self.frame_dt = 0.9 * self.frame_dt + 0.1 * dt if self.frame_idx >= 0 else dt
        self._last_t = t
        self.frame_idx = frame_idx

    @abstractmethod
    def _update(self, dets: Detections, frame: np.ndarray | None) -> None:
        """Associate detections with tracks for the current frame (``self.frame_idx`` is set)."""

    def update(self, dets: Detections, frame_idx: int | None = None, timestamp: float | None = None,
               frame: np.ndarray | None = None) -> list[TrackOutput]:
        self._associate(dets, frame_idx, timestamp, frame)
        return self.outputs()

    def update_frame(self, dets: Detections, frame_idx: int, timestamp: float, frame: np.ndarray, *,
                     captured_at: float) -> list[TrackOutput]:
        self._associate(dets, frame_idx, timestamp, frame)
        for track in self.tracks:
            if track.observed_this_frame and track.last_frame == frame_idx:
                track.last_observed_at = captured_at
        height, width = frame.shape[:2]
        return self._outputs(True, captured_at, (width, height))

    def _associate(self, dets: Detections, frame_idx: int | None, timestamp: float | None,
                   frame: np.ndarray | None) -> None:
        frame_idx = self.frame_idx + 1 if frame_idx is None else frame_idx
        t = timestamp if timestamp is not None else frame_idx * self.frame_dt
        self._tick(frame_idx, t)
        self._t = t
        self._update(dets, frame)
        self._expire()

    def _expire(self) -> None:
        keep: list[Track] = []
        for tr in self.tracks:
            if tr.state == TrackState.LOST and self.frame_idx - tr.last_frame > self.config.max_lost_frames:
                tr.mark_removed()
            if tr.state == TrackState.REMOVED:
                if tr.hits >= self.config.min_hits:
                    self.finished.append(tr)
            else:
                keep.append(tr)
        self.tracks = keep

    def _spawn(self, box: np.ndarray, score: float, class_id: int, label: str, motion: Any,
               feature: np.ndarray | None = None) -> Track:
        # heuristic ID-switch estimate: a new track born right where a recently lost track was
        for tr in self.tracks:
            if tr.state == TrackState.LOST and tr.class_id == class_id and self.frame_idx - tr.last_frame <= self.config.max_lost_frames:
                c_old = (tr.box[:2] + tr.box[2:]) / 2
                c_new = (box[:2] + box[2:]) / 2
                diag = np.hypot(box[2] - box[0], box[3] - box[1])
                if np.hypot(*(c_old - c_new)) < 0.75 * max(diag, 1.0):
                    self.potential_id_switches += 1
                    break
        tr = Track(self._new_id(), box, score, class_id, label, self.frame_idx, self._t, motion,
                   self.config.history_len, feature)
        if self.frame_idx == 0 or self.config.min_hits <= 1:
            tr.state = TrackState.CONFIRMED
        self.tracks.append(tr)
        return tr

    def outputs(self, include_lost: bool = False) -> list[TrackOutput]:
        return self._outputs(include_lost)

    def _outputs(self, include_lost: bool, captured_at: float | None = None,
                 frame_size: tuple[int, int] | None = None) -> list[TrackOutput]:
        out = []
        for tr in self.tracks:
            if tr.state != TrackState.CONFIRMED and (not include_lost or tr.state != TrackState.LOST):
                continue
            observed_at = tr.last_t if captured_at is None else tr.last_observed_at
            if observed_at is None:
                continue
            if captured_at is not None and not tr.observed_this_frame:
                if not 0 <= captured_at - observed_at < PREDICT_SECONDS:
                    continue
            box = tr.box
            prediction = None
            if frame_size is not None and not tr.observed_this_frame:
                width, height = frame_size
                left, top, right, bottom = np.clip(box, 0, [width, height, width, height])
                if left < right and top < bottom:
                    prediction = float(left), float(top), float(right), float(bottom)
            out.append(TrackOutput(tr.id, box, tr.score, tr.class_id, tr.label, tr.state,
                                   tr.velocity_px_s(self.frame_dt), tr.duration_frames, tr.observed_this_frame,
                                   observed_at, prediction))
        return out

    def all_tracks(self) -> list[Track]:
        return self.finished + [t for t in self.tracks if t.hits >= self.config.min_hits]

    def get_track(self, track_id: int) -> Track | None:
        return next((t for t in self.tracks + self.finished if t.id == track_id), None)


def det_arrays(dets: Detections) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    return dets.xyxy.astype(np.float64), dets.confidence, dets.class_id, dets.labels


@dataclass
class TrackingStats:
    tracker: str
    frames: int = 0
    total_tracks: int = 0
    active_tracks: int = 0
    mean_duration_s: float = 0.0
    median_duration_frames: float = 0.0
    lost_events: int = 0
    reacquired: int = 0
    short_tracks: int = 0
    potential_id_switches: int = 0
    mean_coverage: float = 0.0
    stability: float = 0.0
    per_track: list[dict[str, Any]] = field(default_factory=list)
    gt_metrics: dict[str, float] | None = None

    def to_dict(self) -> dict[str, Any]:
        from dataclasses import asdict

        return asdict(self)
