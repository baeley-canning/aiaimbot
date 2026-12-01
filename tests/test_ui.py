"""UI smoke + interaction tests (offscreen Qt). Every page must construct and refresh without errors, and the
annotation editor must write through to the database with working undo/redo."""
from __future__ import annotations

import pytest
from PySide6.QtCore import QRectF

pytestmark = pytest.mark.ui


@pytest.fixture
def window(qtbot, qapp, labeled_project):
    from visionlab.ui.main_window import NAV, MainWindow
    from visionlab.ui.state import app_state
    from visionlab.ui.theme import apply_theme

    apply_theme(qapp)
    win = MainWindow()
    qtbot.addWidget(win)
    app_state().set_project(labeled_project)
    yield win, NAV, labeled_project
    for page in win.pages.values():
        page.shutdown()
    app_state().project = None


def test_every_page_builds_and_refreshes(window, qtbot):
    win, nav, _ = window
    for key, *_ in nav:
        win.go(key)
        page = win.page(key)
        page.refresh()  # direct call: exceptions surface in the test
        qtbot.wait(20)
        assert win.stack.currentWidget() is page


def test_detection_saves_both_annotations_without_a_preview(window, tmp_path, monkeypatch):
    import numpy as np

    from visionlab.core.project import read_image
    from visionlab.ui.pages.detection import QFileDialog

    win, _, _ = window
    win.show()
    win.go("detection")
    page = win.page("detection")
    page.view2.show()
    first = np.full((24, 32, 3), 40, dtype=np.uint8)
    second = np.full((24, 32, 3), 120, dtype=np.uint8)
    page.last_frame = {"annotated": first, "annotated_compare": second, "stats": {"index": 4}}
    path = tmp_path / "frame_4.png"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_args: (str(path), "PNG"))

    page.save_frame()

    assert np.array_equal(read_image(path), first)
    assert np.array_equal(read_image(tmp_path / "frame_4_compare.png"), second)


def test_tracking_stop_preserves_binding_until_cleared(window):
    from visionlab.integrations.game_mouse import GameMouse

    win, _, _ = window
    page = win.page("tracking")
    page.game_mouse = GameMouse(object())
    page.game_mouse.bind(37, 123)
    page.bind_game.setText("Game: Test window")
    page.stop()
    assert page.game_mouse.window == 37
    assert page.game_mouse.window_pid == 123
    assert page.bind_game.text() == "Game: Test window"
    page.clear_binding.click()
    assert page.game_mouse.window is None
    assert page.bind_game.text() == "Select game window"


def test_tracking_aim_response_can_switch_between_24_and_50(window):
    win, _, _ = window
    gain = win.page("tracking").gain
    assert gain.value() == 8
    assert gain.maximum() == 50
    for value in (24, 50, 24):
        gain.setValue(value)
        assert gain.value() == value


def test_clean_recording_temporarily_disables_screen_overlay(window):
    from visionlab.models.manager import ModelSpec
    from visionlab.ui.media_worker import RunConfig

    win, _, _ = window
    page = win.page("tracking")
    assert page.screen_boxes.isChecked()
    assert page.record_overlay_note.isHidden()
    page.record.setCurrentIndex(page.record.findData("clean"))
    assert not page.record_overlay_note.isHidden()
    page._configure_run(RunConfig(ModelSpec("yolo26"), record_clean=True))
    assert not page.screen_boxes.isEnabled()
    page._set_running(False)
    assert page.screen_boxes.isEnabled()
    assert page.screen_boxes.isChecked()
    page.record.setCurrentIndex(page.record.findData("annotated"))
    assert page.record_overlay_note.isHidden()


def test_game_overlay_displays_only_current_observed_tracks(qtbot):
    import numpy as np
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QPixmap

    from visionlab.inference.pipeline import FrameResult
    from visionlab.models.base import Detections
    from visionlab.tracking.base import TrackOutput, TrackState
    from visionlab.ui.pages.tracking import TrackingOverlay

    overlay = TrackingOverlay()
    qtbot.addWidget(overlay)
    overlay.resize(400, 300)
    confirmed = np.array([210, 160, 245, 232])
    raw = [310, 160, 360, 232]
    stale = np.array([130, 160, 175, 232])
    detections = Detections.from_arrays([confirmed.tolist(), raw], [.9, .70], [0, 0], ["enemy"])
    overlay.result = FrameResult(
        0, 0.0, detections,
        tracks=[
            TrackOutput(1, confirmed, .9, 0, "enemy", TrackState.CONFIRMED, (0, 0), 3, True),
            TrackOutput(2, stale, .9, 0, "enemy", TrackState.LOST, (0, 0), 3, False),
        ],
        image_size=(400, 300),
    )
    surface = QPixmap(400, 300)
    surface.fill(Qt.GlobalColor.transparent)
    overlay.render(surface)
    result = surface.toImage()
    assert result.pixelColor(210, 196).red() > 200
    assert not any(result.pixelColor(x, y).alpha() for x in (129, 130, 131, 309, 310, 311)
                   for y in range(160, 232))

    overlay.focused_id = 1
    surface.fill(Qt.GlobalColor.transparent)
    overlay.render(surface)
    focused = surface.toImage().pixelColor(210, 156)
    assert focused.green() > 190 and focused.green() > focused.red()

    overlay.focused_id = 2
    surface.fill(Qt.GlobalColor.transparent)
    overlay.render(surface)
    assert not surface.toImage().pixelColor(130, 156).alpha()


def test_tracking_compact_mode_keeps_the_session_controls(window):
    win, _, _ = window
    win.go("tracking")
    page = win.page("tracking")
    page.radius.setValue(245)
    page._set_running(True)
    page.compact_btn.click()
    assert win.stack.currentWidget() is page
    assert win.sidebar.isHidden()
    assert page.monitor_panel.isHidden()
    assert not page.session_buttons.isHidden()
    assert page.stop_btn.isEnabled()
    assert page.session_state.text() == "Running"
    assert page.radius.value() == 245

    page.pause_btn.click()
    assert page.session_state.text() == "Paused"
    page.compact_btn.click()
    assert not win.sidebar.isHidden()
    assert not page.monitor_panel.isHidden()
    assert page.pause_btn.isChecked()
    assert page.radius.value() == 245
    page._set_running(False)


def test_tracking_mouse_offset_and_recording_status(window, monkeypatch, tmp_path):
    import csv
    from unittest.mock import Mock

    import numpy as np
    from PySide6.QtCore import QPointF
    from PySide6.QtGui import QImage

    from visionlab.inference.pipeline import FrameResult
    from visionlab.models.base import Detections
    from visionlab.tracking.base import TrackOutput, TrackState
    from visionlab.ui.pages.detection import DetectionPage
    from visionlab.ui.pages import tracking

    win, _, _ = window
    page = win.page("tracking")
    page.game_mouse = Mock()
    page.game_mouse.update.return_value = "Move requested"
    page.game_mouse.last_delta = (24, 0)
    page.screen_boxes.setChecked(False)
    page.monitor_box = dict(left=0, top=0, width=400, height=300)
    page.smoothing.setValue(95)
    page.position.setValue(50)
    page._marker, page._marker_id = QPointF(200, 150), 1
    page.last_motion = 0
    page._open_mouse_trace(str(tmp_path / "example.mp4"))
    monkeypatch.setattr(DetectionPage, "_on_frame", lambda self, data: None)
    monkeypatch.setattr(tracking, "capture_clock", lambda: 1.05)
    track = TrackOutput(1, np.array([280, 130, 320, 170]), 0.9, 0, "enemy", TrackState.CONFIRMED, (0, 0), 2, True)
    result = FrameResult(0, 0, Detections.empty(), tracks=[track], image_size=(400, 300))
    stats = {"recording_time": 1.2, "index": 15, "detections": 1, "tracks": 1,
             "captured_at": 1.0}
    page._on_frame({"main": QImage(400, 300, QImage.Format.Format_RGB32), "result": result, "stats": stats})
    assert page._marker.x() == pytest.approx(205)
    assert page.game_mouse.update.call_args.args[0] == (100, 0)
    page._set_running(False)
    with (tmp_path / "example.mouse.csv").open(encoding="utf-8", newline="") as trace:
        assert list(csv.DictReader(trace)) == [{
            "video_time_s": "1.200", "capture_frame": "15", "detections": "1", "tracks": "1",
            "selected_id": "1", "mouse_status": "Move requested",
            "dx": "24", "dy": "0", "frame_age_ms": "50.0",
        }]


def test_annotation_add_edit_undo_redo(window, qtbot):
    win, _, project = window
    win.go("annotation")
    page = win.page("annotation")
    image = project.list_images(status="unlabeled")[0] if project.list_images(status="unlabeled") else project.list_images()[0]
    page.navigate_to(image.id)
    before = len(project.get_annotations(image.id))
    page._box_drawn(QRectF(20, 20, 40, 30))
    anns = project.get_annotations(image.id)
    assert len(anns) == before + 1
    new = max(anns, key=lambda a: a.id)
    item = next(it for it in page.canvas.box_items() if it.ann.id == new.id)
    page._box_edited(item, QRectF(20, 20, 40, 30), QRectF(30, 25, 50, 35))
    moved = next(a for a in project.get_annotations(image.id) if a.x == 30)
    assert moved.w == 50
    page.undo.undo()  # undo move
    assert any(a.x == 20 for a in project.get_annotations(image.id))
    page.undo.undo()  # undo add
    assert len(project.get_annotations(image.id)) == before
    page.undo.redo()  # redo add (new database id)
    page.undo.redo()  # redo move must follow the re-created box
    assert any(a.x == 30 and a.w == 50 for a in project.get_annotations(image.id))


def test_ai_suggestions_require_review(window, qtbot):
    from visionlab.core.project import Annotation

    win, _, project = window
    img = project.list_images(status="labeled")[0]
    project.add_annotation(Annotation(img.id, project.list_classes()[0].id, 5, 5, 20, 20, source="ai:test", confidence=0.4,
                                      verified=False))
    assert project.get_image(img.id).status == "review"
    win.go("annotation")
    page = win.page("annotation")
    page.navigate_to(img.id)
    page.approve_all()
    assert project.get_image(img.id).status == "labeled"
    page.undo.undo()
    assert project.get_image(img.id).status == "review"
