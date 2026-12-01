"""Repeatable crossing and camera response test with exact positions and no OS input."""
from __future__ import annotations

from dataclasses import dataclass
from math import hypot, radians, tan

import numpy as np

from visionlab.integrations.game_mouse import GameMouse
from visionlab.models.base import Detections
from visionlab.tracking.aim import AimLock
from visionlab.tracking.base import TrackOutput
from visionlab.tracking.matching import iou_matrix, linear_assignment
from visionlab.tracking.registry import create_tracker


WIDTH, HEIGHT, FPS = 640, 360, 30
CENTER = WIDTH / 2, HEIGHT / 2


@dataclass
class AimTestFrame:
    players: list[tuple[int, tuple[float, float]]]
    tracks: list[TrackOutput]
    selected: int | None
    status: str
    offset_px: float


@dataclass
class AimTestResult:
    frames: list[AimTestFrame]
    tracked: int
    visible: int
    identity_switches: int
    movement_requests: int
    blocked_requests: int
    initial_error: float
    settled_error: float
    camera_scale: float
    target_height: float


class TestCamera:
    """Implements only the window/input calls used by GameMouse."""

    __test__ = False

    def __init__(self, pixels_per_count: float = 1.6) -> None:
        self.position = np.zeros(2, dtype=float)
        self.focus = True
        self.held = False
        self.requests = 0
        self.pixels_per_count = pixels_per_count

    def GetForegroundWindow(self):
        return 1 if self.focus else 2

    def GetAsyncKeyState(self, _key):
        return 0x8000 if self.held else 0

    def GetClientRect(self, _window, bounds):
        bounds._obj.right, bounds._obj.bottom = WIDTH, HEIGHT
        return True

    def ClientToScreen(self, _window, _origin):
        return True

    def move(self, dx, dy):
        self.requests += 1
        self.position += np.array([dx, dy]) * self.pixels_per_count

    def SendInput(self, count, event, _size):
        command = event._obj.mouse
        self.move(command.dx, command.dy)
        return count


def run_aim_test(
    radius: int, gain: int, pixels_per_count: float | None, *, distance_m: int | None = None, scoped: bool = False,
) -> AimTestResult:
    focal_length = HEIGHT / (2 * tan(radians(28 if scoped else 56) / 2))
    camera = TestCamera(3.2 if scoped else 1.6)
    camera.move(20, 0)
    measured_scale = float(camera.position[0] / 20)
    camera.position[:] = 0
    camera.requests = 0
    count_scale = pixels_per_count if pixels_per_count is not None else measured_scale
    scale = focal_length / distance_m if distance_m is not None else None
    half_box = np.array([19, 21]) if scale is None else np.array([.36, .9]) * scale
    mouse = GameMouse(camera)
    mouse.bind(1)
    tracker = create_tracker("bytetrack")
    selector = AimLock()
    monitor = dict(left=0, top=0, width=WIDTH, height=HEIGHT)
    image = np.empty((HEIGHT, WIDTH, 3), dtype=np.uint8)
    frames = []
    previous_ids = {}
    tracked = visible = switches = blocked_requests = 0
    for index in range(90):
        t = index / FPS
        camera.held = index < 70
        camera.focus = index < 65 or index >= 70
        if scale is None:
            centers = np.array([[418 - t * 48, 156], [122 + t * 133, 218]])
        else:
            # Project two 0.72 × 1.8 m targets at fixed depth into the simulated camera.
            # The offset and speed use the same projection as the boxes.
            centers = np.array([[4 - t * .4, -.2], [-6 + t * 4.4, .8]]) * scale + CENTER
        centers -= camera.position
        # A short occlusion during the crossing tests the retained selection.
        present = [1] if 37 <= index < 40 else [0, 1]
        positions = centers[present]
        boxes = np.column_stack((positions - half_box, positions + half_box))
        detections = Detections.from_arrays(boxes, [0.98] * len(boxes), [0] * len(boxes), ["enemy"])
        tracks = tracker.update_frame(detections, index, t, image, captured_at=t)
        observed = [track for track in tracks if track.observed]
        overlap = iou_matrix(boxes, [track.box for track in observed])
        matches, _, _ = linear_assignment(1 - overlap, 0.55)
        for ground, pred in matches:
            player = present[ground]
            track_id = observed[pred].track_id
            switches += player in previous_ids and previous_ids[player] != track_id
            previous_ids[player] = track_id
        tracked += len(matches)
        visible += len(boxes)

        held = mouse.activation_status(2) is None
        point = selector.choose(tracks, CENTER, radius, 0.5, t, held)
        offset = (point.x - CENTER[0], point.y - CENTER[1]) if point else None
        requests = camera.requests
        stale = distance_m is not None and 29 <= index < 32
        age = t - point.observed_at if point else 0.0
        status = mouse.update(offset, monitor, 2, gain, 1 / FPS, age_seconds=.15 if stale else 0.,
                              pixels_per_count=count_scale, track_id=point.track_id if point else None,
                              observed=point.observed if point else False, prediction_age_seconds=age)
        if status == "Move queued by Windows":
            status = "Simulated camera moved"
        if not held or point is None or stale:
            blocked_requests += camera.requests - requests
        frames.append(AimTestFrame(
            [(player, tuple(centers[player])) for player in present], tracks,
            point.track_id if point else None, status, hypot(*(centers[0] - CENTER)),
        ))
    return AimTestResult(frames, tracked, visible, switches, camera.requests, blocked_requests,
                         frames[0].offset_px, float(np.median([f.offset_px for f in frames[45:65]])), measured_scale,
                         float(2 * half_box[1]))
