from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from visionlab.integrations.game_mouse import GameMouse
from visionlab.tracking.aim import AimLock
from visionlab.tracking.base import TrackOutput, TrackState


def _target(track_id: int, x: float, observed: bool = True) -> TrackOutput:
    box = np.array([x - 10, -10, x + 10, 10])
    return TrackOutput(track_id, box, .9, 0, "enemy", TrackState.CONFIRMED, (0, 0), 3, observed)


def test_aim_lock_retains_an_observed_target_just_beyond_its_acquisition_radius():
    lock = AimLock()
    center = (0, 0)
    assert lock.choose([_target(1, 115)], center, 100, .5, 0, True) is None
    assert lock.choose([_target(1, 95)], center, 100, .5, .03, True).track_id == 1
    assert lock.choose([_target(2, 20), _target(1, 115)], center, 100, .5, .07, True).track_id == 1
    assert lock.choose([_target(2, 20), _target(1, 121)], center, 100, .5, .10, True) is None


def test_aim_lock_waits_for_observation_and_expires_the_old_selection():
    lock = AimLock()
    center = (0, 0)
    opponent = _target(2, 5)
    assert lock.choose([_target(1, 65)], center, 100, .5, 0, True).track_id == 1
    assert lock.choose([opponent, _target(1, 62, observed=False)], center, 100, .5, .21, True) is None
    assert lock.choose([opponent, _target(1, 60)], center, 100, .5, .23, True).track_id == 1
    assert lock.choose([opponent, _target(1, 60)], center, 100, .5, .48, True).track_id == 2
    assert lock.choose([_target(2, 115)], center, 100, .5, .51, False) is None


def test_hold_to_track_and_release():
    def client_rect(window, pointer):
        pointer._obj.right, pointer._obj.bottom = 1920, 1080
        return True

    move = Mock()
    api = SimpleNamespace(GetForegroundWindow=Mock(return_value=42), GetAsyncKeyState=Mock(return_value=0x8000),
                          GetClientRect=client_rect, ClientToScreen=lambda window, point: True, mouse_event=move)
    mouse = GameMouse(api)
    monitor = dict(left=0, top=0, width=1920, height=1080)
    assert mouse.update((80, -40), monitor, 2, 8, 0.04) == "Select a game window"
    mouse.bind(42)
    assert mouse.update(None, monitor, 2, 8, 0.04) == "No observed track in radius"
    assert mouse.update((80, -40), monitor, 2, 8, 0.04, age_seconds=0.2) == "Waiting for a fresh frame"
    assert mouse.update((80, -40), monitor, 2, 8, 0.04) == "Move requested"
    move.assert_called_once_with(1, 22, -11, 0, 0)
    api.GetAsyncKeyState.return_value = 0
    assert mouse.update((80, -40), monitor, 2, 8, 0.04) == "Waiting for hold key"
    api.GetAsyncKeyState.return_value = 0x8000
    api.GetForegroundWindow.return_value = 43
    assert mouse.update((80, -40), monitor, 2, 8, 0.04) == "Waiting for game focus"
    assert move.call_count == 1


def test_window_handle_reuse_requires_binding_again():
    def get_pid(window, pointer):
        pointer._obj.value = 43

    api = SimpleNamespace(GetForegroundWindow=lambda: 42, GetWindowThreadProcessId=get_pid, mouse_event=Mock())
    mouse = GameMouse(api)
    mouse.bind(42, 99)
    assert mouse.update((80, -40), {}, 2, 8, 0.04) == "Reselect the game window"
    api.mouse_event.assert_not_called()


def test_reports_rejected_input_without_falling_back():
    from visionlab.examples.aim_test import HEIGHT, WIDTH, TestCamera

    api = TestCamera()
    api.held = True
    api.SendInput = Mock(return_value=0)
    mouse = GameMouse(api)
    mouse.bind(1)
    status = mouse.update((20, 10), dict(left=0, top=0, width=WIDTH, height=HEIGHT), 2, 8, 0.04)
    assert status == "Move rejected by Windows"
    args = api.SendInput.call_args.args
    assert args[0] == 1 and args[1]._obj.mouse.dx > 0 and args[1]._obj.mouse.dy > 0
    assert api.requests == 0


def test_higher_response_builds_up_and_restarts_after_release():
    from visionlab.examples.aim_test import HEIGHT, WIDTH, TestCamera

    api = TestCamera()
    api.held = True
    mouse = GameMouse(api)
    mouse.bind(1)
    monitor = dict(left=0, top=0, width=WIDTH, height=HEIGHT)
    for gain, expected in ((24, 55), (50, 81)):
        mouse.update((100, 0), monitor, 2, gain, 1 / 30)
        assert mouse.last_delta == (23, 0)
        for _ in range(12):
            mouse.update((100, 0), monitor, 2, gain, 1 / 30)
        assert mouse.last_delta == (expected, 0)
        api.held = False
        assert mouse.update((100, 0), monitor, 2, gain, 1 / 30) == "Waiting for hold key"
        assert mouse.last_delta is None
        api.held = True


def test_controller_closes_camera_error_and_keeps_one_target_through_crossing():
    from visionlab.examples.aim_test import run_aim_test

    result = run_aim_test(140, 8, 1.0)
    assert result.tracked == result.visible
    assert result.identity_switches == 0
    assert result.movement_requests > 0
    assert result.blocked_requests == 0
    assert result.initial_error > 90
    assert result.settled_error < 10
    original_id = result.frames[0].selected
    assert original_id is not None
    assert all(frame.selected == original_id for frame in result.frames[:37])
    assert all(frame.selected is None for frame in result.frames[37:40])
    assert all(frame.selected == original_id for frame in result.frames[40:65])


@pytest.mark.parametrize("distance", [50, 100, 150])
@pytest.mark.parametrize("scoped", [False, True])
@pytest.mark.parametrize("gain", [8, 24, 50])
@pytest.mark.parametrize("fps", [24, 30])
def test_controller_at_measured_simulated_ranges(distance, scoped, gain, fps, monkeypatch):
    from visionlab.examples import aim_test

    monkeypatch.setattr(aim_test, "FPS", fps)
    result = aim_test.run_aim_test(140, gain, None, distance_m=distance, scoped=scoped)
    assert result.tracked == result.visible
    assert result.identity_switches == result.blocked_requests == 0
    assert result.settled_error < result.initial_error * .25
    assert all(f.status == "Waiting for a fresh frame" for f in result.frames[29:32])
    assert all(f.status == "Waiting for game focus" for f in result.frames[65:70])
    assert all(f.status == "Waiting for hold key" for f in result.frames[70:])
