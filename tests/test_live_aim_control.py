import numpy as np
import pytest

from visionlab.examples.aim_test import TestCamera
from visionlab.integrations.game_mouse import GameMouse
from visionlab.models.base import Detections
from visionlab.tracking import create_tracker
from visionlab.tracking.aim import AimLock
from visionlab.tracking.base import Track, TrackOutput, TrackState
from visionlab.tracking.kalman import KalmanBoxFilter


REGION = dict(left=0, top=0, width=640, height=360)


def target(track_id, x, *, observed_at=100.0, observed=True, label="enemy"):
    box = (x - 5, 90, x + 5, 110)
    return TrackOutput(track_id, np.asarray(box), .9, 0, label, TrackState.CONFIRMED,
                       (0, 0), 3, observed, last_observed_at=observed_at,
                       predicted_box=None if observed else box)


def mouse_for_test():
    camera = TestCamera()
    camera.held = True
    mouse = GameMouse(camera)
    mouse.bind(1)
    return mouse, camera


def test_retained_target_outside_radius_reselects_during_same_hold():
    lock = AimLock()
    assert lock.choose([target(1, 130)], (100, 100), 40, .5, 100.0, True).track_id == 1
    tracks = [target(1, 150, observed_at=100.03), target(2, 105, observed_at=100.03)]
    assert lock.choose(tracks, (100, 100), 40, .5, 100.03, True).track_id == 2


def test_prediction_keeps_only_selected_id_and_decays_correction():
    lock = AimLock()
    center = (100, 100)
    assert lock.choose([target(1, 130, observed=False)], center, 40, .5, 100.0, True) is None
    lock.choose([target(1, 130)], center, 40, .5, 100.0, True)
    tracks = [target(1, 125, observed=False), target(2, 105, observed_at=100.10)]
    point = lock.choose(tracks, center, 40, .5, 100.10, True)
    assert point.track_id == 1 and not point.observed and point.observed_at == 100.0
    mouse, camera = mouse_for_test()
    mouse.update((100, 0), REGION, 2, 8, .04, track_id=1)
    assert mouse.last_delta == (27, 0)
    ramp = mouse._response_limit
    mouse.update((100, 0), REGION, 2, 8, .04,
                 track_id=point.track_id, observed=point.observed, age_seconds=.01, prediction_age_seconds=.10)
    assert mouse.last_delta == (6, 0)
    assert mouse._response_limit == ramp
    assert mouse.update((270, 0), REGION, 2, 8, .04, track_id=1, observed=False,
                        age_seconds=.025, prediction_age_seconds=.175) == "Move queued by Windows"
    assert mouse.last_delta == (1, 0)
    moves = camera.requests
    assert mouse.update((100, 0), REGION, 2, 8, .04, track_id=1, observed=False,
                        age_seconds=.01, prediction_age_seconds=.181) == "Prediction expired"
    assert camera.requests == moves
    assert lock.choose(tracks, center, 40, .5, 100.181, True).track_id == 2


def test_absent_target_can_reselect_and_excluded_labels_are_ignored():
    lock = AimLock()
    center = (100, 100)
    lock.choose([target(1, 130)], center, 40, .5, 100.0, True)
    tracks = [target(2, 125), target(3, 104, label="mate"), target(4, 103, label="FRIENDLY")]
    assert lock.choose(tracks, center, 40, .5, 100.03, True).track_id == 2


def test_lost_prediction_uses_capture_time_and_is_clipped():
    tracker = create_tracker("bytetrack")
    image = np.zeros((100, 120, 3), np.uint8)
    dets = Detections.from_arrays([[-4, -5, 150, 110]], [.95], [0], ["enemy"])
    observed, = tracker.update_frame(dets, 0, 7.0, image, captured_at=100.0)
    assert observed.last_observed_at == 100.0 and observed.predicted_box is None
    lost, = tracker.update_frame(Detections.empty(), 1, 7.04, image, captured_at=100.12)
    assert lost.state == TrackState.LOST and not lost.observed
    assert lost.track_id == observed.track_id and lost.age_frames == observed.age_frames
    assert lost.last_observed_at == 100.0 and lost.predicted_box == (0, 0, 120, 100)
    assert tracker.update_frame(Detections.empty(), 2, 7.08, image, captured_at=100.181) == []


def test_queued_capture_preserves_lock(qapp, monkeypatch):
    from unittest.mock import Mock

    from visionlab.inference.pipeline import FrameResult
    from visionlab.ui.pages import tracking
    from visionlab.ui.pages.detection import DetectionPage
    from visionlab.ui.state import app_state

    page = tracking.TrackingPage(app_state())
    page.game_mouse = Mock()
    page.game_mouse.activation_status.return_value = None
    page.game_mouse.update.return_value = "Move requested"
    page.last_motion = 99.97
    page._marker, page._marker_id = None, None
    page.screen_boxes.setChecked(False)
    page.monitor_box = dict(left=0, top=0, width=200, height=200)
    page.position.setValue(50)
    now = [100.0]
    monkeypatch.setattr(tracking, "capture_clock", lambda: now[0])
    monkeypatch.setattr(DetectionPage, "_on_frame", lambda *_: None)
    try:
        for i, captured in enumerate((100.0, 100.04)):
            now[0] = captured + (.20 if i else 0)
            tracks = [target(1, 130, observed_at=captured)]
            if i:
                tracks.append(target(2, 105, observed_at=captured))
            result = FrameResult(i, i * .04, Detections.empty(), tracks=tracks, image_size=(200, 200))
            page._on_frame({"main": None, "result": result, "stats": {
                "captured_at": captured,
            }})
        args, kwargs = page.game_mouse.update.call_args
        assert args[0] == (30, 0)
        assert kwargs["track_id"] == 1
        assert kwargs["age_seconds"] == pytest.approx(.20)
    finally:
        page.shutdown()
        page.deleteLater()


def test_target_change_resets_ramp_and_20_fps_uses_full_elapsed():
    mouse, _ = mouse_for_test()
    for _ in range(10):
        mouse.update((100, 0), REGION, 2, 50, .05, track_id=1)
    assert mouse.last_delta == (85, 0)
    mouse.update((100, 0), REGION, 2, 50, .05, track_id=2)
    assert mouse.last_delta == (33, 0)
    for _ in range(10):
        mouse.update((100, 0), REGION, 2, 50, .05, track_id=2)
    assert mouse.last_delta == (85, 0)
    mouse.update(None, REGION, 2, 50, .05)
    mouse.update((100, 0), REGION, 2, 50, .05, track_id=2)
    assert mouse.last_delta == (33, 0)


def test_longer_update_uses_elapsed_above_fifty_milliseconds():
    mouse, _ = mouse_for_test()
    mouse.update((100, 0), REGION, 2, 8, .10, track_id=1)
    assert mouse.last_delta == (55, 0)


def test_fine_scale_does_not_reverse_for_less_than_one_count():
    mouse, _ = mouse_for_test()
    for _ in range(10):
        mouse.update((100, 0), REGION, 2, 50, .05, track_id=1, pixels_per_count=1.6)
    mouse.update((-.97, 0), REGION, 2, 50, .05, track_id=1, pixels_per_count=1.6)
    assert mouse.last_delta is None
    mouse.update((-1.7, 0), REGION, 2, 50, .05, track_id=1, pixels_per_count=1.6)
    assert mouse.last_delta == (-1, 0)


def test_sub_count_error_accumulates_and_target_change_clears_it():
    mouse, camera = mouse_for_test()
    for _ in range(3):
        mouse.update((3, 0), REGION, 2, 8, .05, track_id=1, pixels_per_count=8)
    assert camera.requests == 0
    mouse.update((3, 0), REGION, 2, 8, .05, track_id=2, pixels_per_count=8)
    assert camera.requests == 0
    for _ in range(4):
        mouse.update((3, 0), REGION, 2, 8, .05, track_id=2, pixels_per_count=8)
    assert camera.requests == 1


@pytest.mark.parametrize(("overrides", "status"), [
    ({"age_seconds": float("nan")}, "Waiting for a fresh frame"),
    ({"elapsed": float("nan")}, "Invalid aim response or elapsed time"),
    ({"pixels_per_count": 1e-10}, "Aim correction is out of range"),
])
def test_invalid_inputs_do_not_emit_mouse_movement(overrides, status):
    mouse, camera = mouse_for_test()
    kwargs = {"gain": 8, "elapsed": .05, **overrides}
    assert mouse.update((100, 0), REGION, 2, **kwargs) == status
    assert camera.requests == 0


def test_higher_integrity_is_blocked_and_resolved_only_at_bind(monkeypatch):
    mouse, camera = mouse_for_test()
    levels = []
    monkeypatch.setattr(mouse, "_integrity_level", lambda pid: levels.append(pid) or (8192 if pid is None else 12288))
    camera.GetWindowThreadProcessId = lambda _window, pid: setattr(pid._obj, "value", 17) or 1
    mouse.bind(1, 17)
    for _ in range(2):
        assert mouse.update((100, 0), REGION, 2, 8, .05) == "Game window has higher integrity"
    assert levels == [None, 17] and camera.requests == 0



def test_lost_track_does_not_extrapolate_width_past_zero():
    track = Track(1, np.array([0, 0, 4, 12]), .9, 0, "enemy", 0, 0., KalmanBoxFilter(), 8)
    track.state = TrackState.LOST
    track.mean[6] = -5
    track.predict()
    assert track.box[2] - track.box[0] == 4
