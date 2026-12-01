"""Tracking Studio: detector-independent multi-object tracking with trajectories, statistics and comparison."""
from __future__ import annotations

import csv
import ctypes
import logging
import os
import sys
from pathlib import Path
from typing import Any

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QPolygonF

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QSlider,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from visionlab.prediction.predictors import PREDICTORS
from visionlab.inference.sources import capture_clock
from visionlab.integrations.game_mouse import MAX_AIM_RESPONSE, GameMouse
from visionlab.tracking.aim import AimLock
from visionlab.tracking.base import TrackerConfig, TrackOutput
from visionlab.tracking.registry import TRACKER_LABELS
from visionlab.ui import theme
from visionlab.ui.media_worker import RunConfig
from visionlab.ui.pages.detection import DetectionPage
from visionlab.ui.widgets import BarChart, SeriesPlot, StatTile, fill_table, make_table, muted, selected_data
from visionlab.ui.workers import run_task


log = logging.getLogger(__name__)


TRACKING_STYLE = """
QWidget#trackingStudio { background: #131615; }
QFrame#trackingHeader, QFrame#trackingControls, QFrame#trackingMonitor {
    background: #1b201e; border: 1px solid #343f39; border-radius: 9px;
}
QLabel#trackingTitle { color: #f0f4ee; font-size: 19pt; font-weight: 700; }
QLabel#trackingState {
    color: #adbbb2; background: #27312c; border-radius: 4px; padding: 4px 9px;
    font-size: 9pt; font-weight: 600;
}
QLabel#trackingState[active="true"] { color: #b4f5c6; background: #263e30; }
QLabel#mouseStatus {
    background: #151a17; border: 1px solid #39483c; border-radius: 5px;
    color: #b9cbbd; padding: 8px 10px;
}
QLabel#trackingValue {
    background: #252e28; color: #d9ecdf; border-radius: 4px; padding: 2px 5px;
}
QWidget#trackingStudio QLabel#muted { color: #a4b1a8; }
QWidget#trackingStudio QPushButton {
    background: #28312c; border-color: #435148; color: #e6eee8; border-radius: 5px;
}
QWidget#trackingStudio QPushButton:hover { background: #354139; border-color: #6d8976; }
QWidget#trackingStudio QPushButton:disabled { background: #242b27; color: #7d8b81; border-color: #323e36; }
QWidget#trackingStudio QPushButton#primary:enabled { background: #b2ebbb; color: #14231a; }
QWidget#trackingStudio QPushButton#primary:hover { background: #cbf7d2; }
QWidget#trackingStudio QComboBox, QWidget#trackingStudio QSpinBox,
QWidget#trackingStudio QDoubleSpinBox, QWidget#trackingStudio QLineEdit {
    background: #171c19; border-color: #435148; border-radius: 5px;
}
QWidget#trackingStudio QTabWidget::pane { border: 1px solid #38453d; background: #191e1b; }
QWidget#trackingStudio QTabBar::tab { color: #abbab0; padding: 7px 13px; }
QWidget#trackingStudio QTabBar::tab:selected { color: #daf9df; border-bottom: 2px solid #a4dcb0; }
QWidget#trackingStudio QSlider::groove:horizontal { background: #3b4940; height: 4px; }
QWidget#trackingStudio QSlider::sub-page:horizontal { background: #80be95; }
QWidget#trackingStudio QSlider::handle:horizontal {
    background: #b4edc1; border: none; width: 13px; margin: -5px 0; border-radius: 6px;
}
QWidget#trackingStudio QCheckBox::indicator:checked { background: #9cd5aa; border-color: #9cd5aa; }
QWidget#trackingStudio QFrame#card { background: #222a25; border-color: #39463e; border-radius: 6px; }
"""


def _paint_track_tag(painter: QPainter, box: QRectF, text: str, color: QColor, frame_width: int) -> None:
    metrics = painter.fontMetrics()
    width, height = metrics.horizontalAdvance(text) + 15, metrics.height() + 6
    left = max(0, min(box.left(), frame_width - width))
    top = box.top() - height - 5
    if top < 0:
        top = box.top() + 5
    tag = QRectF(left, top, width, height)
    painter.fillRect(tag, QColor(15, 22, 19, 232))
    painter.fillRect(QRectF(left, top, 3, height), color)
    painter.setPen(QColor("#f0f6f1"))
    painter.drawText(tag.adjusted(8, 0, -6, 0), Qt.AlignmentFlag.AlignVCenter, text)


def _paint_focused_track(painter: QPainter, track: TrackOutput, frame_width: int, *,
                         marker: QPointF | None, tag: str | None = None) -> None:
    left, top, right, bottom = track.box
    box = QRectF(left, top, right - left, bottom - top)
    frame = box.adjusted(-4, -4, 4, 4)
    arm = max(4.0, min(frame.width() * .25, frame.height() * .25, 14.0))
    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    color = QColor("#b2ebbb")
    painter.setPen(QPen(color, 2.5))
    for x, dx in ((frame.left(), arm), (frame.right(), -arm)):
        for y, dy in ((frame.top(), arm), (frame.bottom(), -arm)):
            painter.drawPolyline(QPolygonF([QPointF(x + dx, y), QPointF(x, y), QPointF(x, y + dy)]))
    if marker is not None and box.contains(marker):
        painter.drawEllipse(marker, 3, 3)
    if tag is not None:
        _paint_track_tag(painter, frame, tag, color, frame_width)
    painter.restore()


class TrackingOverlay(QWidget):
    def __init__(self):
        flags = Qt.WindowType
        super().__init__(None, flags.Tool | flags.FramelessWindowHint | flags.WindowStaysOnTopHint |
                         flags.WindowTransparentForInput | flags.WindowDoesNotAcceptFocus)
        self.setAttribute(Qt.WidgetAttribute.WA_QuitOnClose, False)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.result = None
        self.marker = None
        self.focused_id: int | None = None
        self.hold_active = False
        self.foreground = None

    def present(self, box):
        api = ctypes.windll.user32
        foreground = api.GetForegroundWindow()
        if not self.isVisible() or foreground != self.foreground:
            self.show()
            placed = api.SetWindowPos(ctypes.c_void_p(int(self.winId())), ctypes.c_void_p(-1),
                                      box["left"], box["top"], box["width"], box["height"], 0x10)
            if not placed:
                self.hide()
                return False
            self.foreground = foreground
        self.update()
        return True

    def paintEvent(self, event):
        if self.result is None:
            return
        width, height = self.result.image_size
        if width <= 0 or height <= 0:
            return
        tracks = [track for track in self.result.tracks if track.observed]
        painter = QPainter(self)
        painter.fillRect(12, 12, 270, 26, QColor("#171d35"))
        painter.setPen(QColor("#ffffff"))
        painter.drawText(20, 30, f"VisionLab   ·   {len(tracks)} confirmed tracks")
        painter.scale(self.width() / width, self.height() / height)
        focused = None
        for track in tracks:
            if track.track_id == self.focused_id:
                focused = track
                continue
            color = QColor("#66dfbb" if track.label == "mate" else "#ff434e")
            painter.setPen(QPen(color, 2))
            x, y, right, bottom = track.box
            box = QRectF(x, y, right - x, bottom - y)
            painter.drawRect(box)
            _paint_track_tag(painter, box, f"#{track.track_id}", color, width)
        if focused is not None:
            state = "Locked" if self.hold_active else "Selected"
            tag = f"{state}  ·  {focused.label.capitalize()} #{focused.track_id}"
            _paint_focused_track(painter, focused, width, marker=self.marker, tag=tag)
        painter.end()


class TrackingPage(DetectionPage):
    key = "tracking"
    tracking_mode = True
    compact_requested = Signal(bool)

    def __init__(self, state: Any) -> None:
        self.snapshot: dict[str, Any] = {}
        self.aim_lock = AimLock()
        self._mouse_trace = None
        self._mouse_trace_writer = None
        super().__init__(state)
        self.overlay = TrackingOverlay()
        self.destroyed.connect(self.overlay.deleteLater)
        self._pressed = False
        self.key_timer = QTimer(self)
        self.key_timer.timeout.connect(self._poll_key)
        self.key_timer.setInterval(35)
        self.game_mouse = GameMouse() if sys.platform == "win32" else None
        self.bind_timer = QTimer(self)
        self.bind_timer.setSingleShot(True)
        self.bind_timer.timeout.connect(self._bind_game)

    def _start_binding(self):
        if self.game_mouse:
            self._clear_game_binding()
            self.bind_game.setText("Focus your game (3 seconds)")
            self.bind_timer.start(3000)

    def _clear_game_binding(self):
        self.bind_timer.stop()
        if self.game_mouse:
            self.game_mouse.bind(None)
        self.bind_game.setText("Select game window")
        self.bind_game.setToolTip("Click, then switch to your game within three seconds.")
        self.clear_binding.hide()
        self.mouse_status.setText("Select a game window")

    def _bind_game(self):
        api = self.game_mouse.api
        window = api.GetForegroundWindow()
        pid = ctypes.c_ulong()
        api.GetWindowThreadProcessId(window, ctypes.byref(pid))
        name = ctypes.create_unicode_buffer(256)
        api.GetWindowTextW(window, name, len(name))
        if not window or pid.value == os.getpid() or not name.value:
            self.bind_game.setText("Select game window again")
            return
        self.game_mouse.bind(window, pid.value)
        self.bind_game.setText("Game: " + name.value[:32])
        self.bind_game.setToolTip(name.value)
        self.clear_binding.show()
        self.mouse_status.setText("Window selected")

    def _poll_key(self):
        pressed = bool(ctypes.windll.user32.GetAsyncKeyState(self.key.currentData()) & 0x8000)
        if pressed and not self._pressed and self.screen_boxes.isEnabled():
            self.screen_boxes.toggle()
        self._pressed = pressed

    def _set_running(self, running):
        super()._set_running(running)
        if hasattr(self, "session_state"):
            self._update_session_state()
        if hasattr(self, "overlay") and not running:
            self._close_mouse_trace()
            self.overlay.hide()
            self.screen_boxes.setEnabled(True)
            self.aim_target.hide()
            self.key_timer.stop()
            self.mouse_status.setText("Ready" if self.game_mouse and self.game_mouse.window else "Select a game window")

    def stop(self):
        if self.bind_timer.isActive():
            self._clear_game_binding()
        super().stop()

    def shutdown(self) -> None:
        super().shutdown()
        self._close_mouse_trace()

    def _open_mouse_trace(self, recording_path: str) -> None:
        trace_path = Path(recording_path).with_suffix(".mouse.csv")
        try:
            self._mouse_trace = trace_path.open("x", encoding="utf-8", newline="")
            self._mouse_trace_writer = csv.writer(self._mouse_trace)
            self._mouse_trace_writer.writerow(("video_time_s", "capture_frame", "detections", "tracks",
                                                "selected_id", "mouse_status", "dx", "dy", "frame_age_ms"))
        except OSError:
            log.warning("Could not open mouse diagnostics for %s", recording_path, exc_info=True)
            self._close_mouse_trace()

    def _close_mouse_trace(self) -> None:
        if self._mouse_trace is not None:
            try:
                self._mouse_trace.close()
            except OSError:
                log.warning("Could not close mouse diagnostics", exc_info=True)
        self._mouse_trace = None
        self._mouse_trace_writer = None

    def _update_session_state(self) -> None:
        running = self.stop_btn.isEnabled()
        text = "Paused" if running and self.pause_btn.isChecked() else "Running" if running else "Stopped"
        self.session_state.setText(text)
        self.session_state.setProperty("active", text == "Running")
        self.session_state.style().unpolish(self.session_state)
        self.session_state.style().polish(self.session_state)
        if text == "Paused":
            self.mouse_status.setText("Paused")
            self.aim_target.hide()

    def _build(self) -> None:
        self.setObjectName("trackingStudio")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setStyleSheet(TRACKING_STYLE)
        self._build_controls()
        self.compare.setParent(self)
        self.src_kind.setCurrentText("Screen capture")
        self.run_btn.setText("Start tracking")
        self.run_btn.setIcon(theme.icon("play", "#14231a", 14))
        self.choose_btn.setText("Choose…")
        self.model.setMinimumWidth(0)
        self.model.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.model.setMinimumContentsLength(15)
        self.src_label.setMinimumWidth(0)
        self.src_label.setWordWrap(True)
        self.conf.setToolTip("Minimum confidence shown in Diagnostics → Detections.")

        layout = self.page_layout(16)
        header = QFrame()
        header.setObjectName("trackingHeader")
        self.header_grid = QGridLayout(header)
        self.header_grid.setContentsMargins(14, 8, 12, 8)
        self.header_grid.setColumnStretch(2, 1)
        title = QLabel("Tracking Studio")
        title.setObjectName("trackingTitle")
        self.session_state = QLabel("Stopped")
        self.session_state.setObjectName("trackingState")
        self.header_grid.addWidget(title, 0, 0)
        self.header_grid.addWidget(self.session_state, 0, 1, alignment=Qt.AlignmentFlag.AlignLeft)
        self.session_buttons = QWidget()
        buttons = QHBoxLayout(self.session_buttons)
        buttons.setContentsMargins(0, 0, 0, 0)
        for button in (self.run_btn, self.pause_btn, self.step_btn, self.stop_btn):
            buttons.addWidget(button)
        self.header_grid.addWidget(self.session_buttons, 0, 2, alignment=Qt.AlignmentFlag.AlignRight)
        self.compact_btn = QPushButton("Compact")
        self.compact_btn.setCheckable(True)
        self.compact_btn.toggled.connect(self.compact_requested)
        self.header_grid.addWidget(self.compact_btn, 0, 3)
        self.pause_btn.toggled.connect(self._update_session_state)
        layout.addWidget(header)

        body = QHBoxLayout()
        body.setSpacing(12)
        self.control_panel = QFrame()
        self.control_panel.setObjectName("trackingControls")
        self.control_panel.setMinimumWidth(334)
        self.control_panel.setMaximumWidth(350)
        controls = QVBoxLayout(self.control_panel)
        controls.setContentsMargins(12, 12, 12, 12)
        capture = QFormLayout()
        source = QHBoxLayout()
        source.addWidget(self.src_kind, 1)
        source.addWidget(self.choose_btn)
        capture.addRow("Source", source)
        capture.addRow("", self.src_label)
        capture.addRow("Model", self.model)
        capture.addRow("Record video", self.record)
        self.record_overlay_note = muted("Clean footage pauses the game-screen overlay.")
        self.record_overlay_note.hide()
        self.record.currentIndexChanged.connect(
            lambda: self.record_overlay_note.setVisible(self.record.currentData() == "clean")
        )
        capture.addRow(self.record_overlay_note)
        controls.addLayout(capture)

        tabs = QTabWidget()
        for title, panel in (("Aim", self._build_aim_panel()), ("Overlay", self._build_overlay_panel()),
                             ("Advanced", self._build_tracker_panel())):
            area = QScrollArea()
            area.setFrameShape(QFrame.Shape.NoFrame)
            area.setWidgetResizable(True)
            area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            area.setWidget(panel)
            tabs.addTab(area, title)
        controls.addWidget(tabs, 1)
        control_footer = QHBoxLayout()
        self.compact_stats = muted("No frames processed", wrap=False)
        self.compact_stats.hide()
        control_footer.addWidget(self.compact_stats, 1)
        test = QPushButton("Test aim")
        test.clicked.connect(self._test_aim)
        control_footer.addWidget(test, 0, Qt.AlignmentFlag.AlignRight)
        controls.addLayout(control_footer)
        body.addWidget(self.control_panel, 1)

        self.monitor_panel = QFrame()
        self.monitor_panel.setObjectName("trackingMonitor")
        monitor = QVBoxLayout(self.monitor_panel)
        monitor.setContentsMargins(12, 12, 12, 12)
        tiles = QHBoxLayout()
        self.t_fps = StatTile("FPS", accent="#9cd5aa")
        self.t_lat = StatTile("Inference ms", accent="#82aebd")
        self.t_count = StatTile("Active tracks", accent="#ddb181")
        for tile in (self.t_fps, self.t_lat, self.t_count):
            tiles.addWidget(tile)
        monitor.addLayout(tiles)
        views = QTabWidget()
        views.addTab(self._build_previews(), "Preview")
        self.view.set_placeholder("Choose a source, then start tracking")
        views.addTab(self._build_side(), "Diagnostics")
        monitor.addWidget(views, 1)
        footer = QHBoxLayout()
        self.status = muted("")
        self.status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        footer.addWidget(self.status, 1)
        footer.addWidget(self.save_frame_btn)
        monitor.addLayout(footer)
        body.addWidget(self.monitor_panel, 2)
        layout.addLayout(body, 1)
        self._set_running(False)

    def set_compact(self, enabled: bool) -> None:
        self.compact_btn.blockSignals(True)
        self.compact_btn.setChecked(enabled)
        self.compact_btn.blockSignals(False)
        self.compact_btn.setText("Expand" if enabled else "Compact")
        self.monitor_panel.setVisible(not enabled)
        if self.worker is not None:
            self.worker.set_preview_visible(not enabled)
        self.compact_stats.setVisible(enabled)
        self.control_panel.setMaximumWidth(16777215 if enabled else 350)
        self.header_grid.removeWidget(self.session_buttons)
        if enabled:
            self.header_grid.addWidget(self.session_buttons, 1, 0, 1, 4, Qt.AlignmentFlag.AlignLeft)
        else:
            self.header_grid.addWidget(self.session_buttons, 0, 2, alignment=Qt.AlignmentFlag.AlignRight)

    def _build_aim_panel(self) -> QWidget:
        panel = QWidget()
        form = QFormLayout(panel)
        form.setContentsMargins(12, 14, 12, 12)
        game = QHBoxLayout()
        self.bind_game = QPushButton("Select game window")
        self.bind_game.setToolTip("Click, then switch to your game within three seconds.")
        self.bind_game.clicked.connect(self._start_binding)
        game.addWidget(self.bind_game, 1)
        self.clear_binding = QPushButton("Clear")
        self.clear_binding.setToolTip("Disconnect the selected game window.")
        self.clear_binding.clicked.connect(self._clear_game_binding)
        self.clear_binding.hide()
        game.addWidget(self.clear_binding)
        form.addRow(game)
        self.mouse_status = QLabel("Select a game window" if sys.platform == "win32" else "Mouse control unavailable")
        self.mouse_status.setObjectName("mouseStatus")
        self.mouse_status.setWordWrap(True)
        form.addRow(self.mouse_status)
        self.aim_target = muted("")
        self.aim_target.hide()
        form.addRow(self.aim_target)
        self.hold_key = QComboBox()
        for title, code in (("Right mouse", 2), ("Mouse 4", 5), ("Mouse 5", 6), ("Left Alt", 0xA4)):
            self.hold_key.addItem(title, code)
        form.addRow("Hold to aim", self.hold_key)
        self.radius = self._slider(form, "Aim radius", 10, 600, 140, " px")
        self.radius.setToolTip("Distance allowed to select a new target. While held, an existing lock can retain "
                               "an observed target up to 20% farther out and wait up to 240 ms for it to reappear.")
        self.position = self._slider(form, "Target position", 0, 100, 35, "%")
        self.gain = self._slider(form, "Aim response", 1, MAX_AIM_RESPONSE, 8, "")
        self.gain.setToolTip("Higher values make stronger corrections. The response builds up briefly after pressing the hold key.")
        return panel

    def _test_aim(self) -> None:
        from visionlab.ui.aim_test import AimTestDialog

        AimTestDialog(self, self.radius.value(), self.gain.value(), self.camera_scale.value()).exec()

    def _build_overlay_panel(self) -> QWidget:
        panel = QWidget()
        display = QFormLayout(panel)
        display.setContentsMargins(12, 14, 12, 12)
        self.reticle = QCheckBox("Preview reticle")
        self.reticle.setChecked(True)
        display.addRow(self.reticle)
        self.screen_boxes = QCheckBox("Game screen overlay")
        self.screen_boxes.setToolTip("Shows confirmed tracks. Open Diagnostics → Detections to review raw candidates.")
        self.screen_boxes.setChecked(True)
        self.screen_boxes.toggled.connect(lambda on: None if on else self.overlay.hide())
        display.addRow(self.screen_boxes)
        self.key = QComboBox()
        for n in range(6, 11):
            self.key.addItem(f"F{n}", 0x70 + n - 1)
        display.addRow("Overlay toggle", self.key)
        self.smoothing = self._slider(display, "Marker smoothing", 0, 95, 35, "%")
        display.addRow(self.realtime)
        return panel

    def _build_tracker_panel(self) -> QWidget:
        settings = QWidget()
        form = QFormLayout(settings)
        form.setContentsMargins(10, 10, 10, 10)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.tracker = QComboBox()
        for k, label in TRACKER_LABELS.items():
            self.tracker.addItem(label, k)
        self.tracker.setCurrentIndex(0)
        d = TrackerConfig()
        self.high = self._d(d.high_thresh)
        self.low = self._d(d.low_thresh)
        self.new = self._d(d.new_track_thresh)
        self.match = self._d(d.match_thresh)
        self.lost = QSpinBox()
        self.lost.setRange(1, 600)
        self.lost.setValue(d.max_lost_frames)
        self.hits = QSpinBox()
        self.hits.setRange(1, 30)
        self.hits.setValue(d.min_hits)
        self.class_aware = QCheckBox("class-aware")
        self.class_aware.setChecked(True)
        self.gmc = QCheckBox("camera motion comp.")
        self.gmc.setChecked(True)
        self.appearance = QCheckBox("appearance re-ID")
        self.appearance.setChecked(True)
        self.predictor = QComboBox()
        self.predictor.addItem("(no prediction overlay)", None)
        for k, cls in PREDICTORS.items():
            if not cls.requires_fit:
                self.predictor.addItem(cls.label, k)
        self.horizons = QLineEdit("0.25, 0.5, 1.0")
        for combo in (self.tracker, self.predictor):
            combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(12)
        form.addRow("Tracker", self.tracker)
        for label, widget, tip in (
            ("High confidence", self.high, "Detections above this confidence are used in the first association."),
            ("Low confidence", self.low, "Weak detections can keep an existing track alive."),
            ("New track threshold", self.new, "Minimum confidence to start a track."),
            ("Match threshold", self.match, "Maximum association cost (1 minus IoU)."),
            ("Lost frames", self.lost, "How many frames to keep a lost track in memory."),
            ("Min. hits", self.hits, "Observations required to confirm a track."),
        ):
            widget.setToolTip(tip)
            form.addRow(label, widget)
        for w in (self.class_aware, self.gmc, self.appearance):
            form.addRow(w)
        self.reacquire = QDoubleSpinBox()
        self.reacquire.setRange(0.0, 4.0)
        self.reacquire.setSingleStep(0.25)
        self.reacquire.setValue(TrackerConfig().reacquire_radius)
        tip = ("Match nearby detections when the predicted and detected boxes do not overlap. "
               "Radius is measured in box diagonals and grows while a track is lost. Set to 0 to disable.")
        self.reacquire.setToolTip(tip)
        form.addRow("Reacquire radius", self.reacquire)
        form.addRow("Prediction overlay", self.predictor)
        form.addRow("Horizons (s)", self.horizons)
        confidence = QHBoxLayout()
        confidence.addWidget(self.conf_label)
        confidence.addWidget(self.conf, 1)
        form.addRow(confidence)
        form.addRow("Model input size", self.imgsz)
        self.camera_scale = QDoubleSpinBox()
        self.camera_scale.setRange(0.1, 10)
        self.camera_scale.setValue(1)
        self.camera_scale.setSingleStep(0.1)
        self.camera_scale.setToolTip("Camera movement in screen pixels per mouse count at the active zoom.")
        form.addRow("Camera scale", self.camera_scale)
        self.prompt.setPlaceholderText("Text prompt for open-vocabulary models")
        form.addRow(self.prompt)
        return settings

    @staticmethod
    def _slider(form, title, minimum, maximum, default, unit):
        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setRange(minimum, maximum)
        slider.setValue(default)
        value = QLabel(f"{default}{unit}")
        value.setObjectName("trackingValue")
        value.setMinimumWidth(value.fontMetrics().horizontalAdvance(f"{maximum}{unit}") + 10)
        value.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        slider.valueChanged.connect(lambda n: value.setText(f"{n}{unit}"))
        row = QHBoxLayout()
        row.addWidget(slider, 1)
        row.addWidget(value)
        form.addRow(title, row)
        return slider

    @staticmethod
    def _d(v: float) -> QDoubleSpinBox:
        s = QDoubleSpinBox()
        s.setRange(0.0, 1.0)
        s.setSingleStep(0.05)
        s.setValue(v)
        s.setMaximumWidth(70)
        return s

    def _build_side(self) -> QWidget:
        side = QWidget()
        sl = QVBoxLayout(side)
        sl.setContentsMargins(6, 0, 0, 0)
        tiles = QGridLayout()
        self.t_total = StatTile("Total tracks", accent="#82aebd")
        self.t_reacq = StatTile("Lost / reacquired", accent="#ddb181")
        self.t_stab = StatTile("Stability", accent="#9cd5aa")
        for i, t in enumerate((self.t_total, self.t_reacq, self.t_stab)):
            tiles.addWidget(t, i // 3, i % 3)
        sl.addLayout(tiles)
        self.backend_label = muted("backend: -")
        sl.addWidget(self.backend_label)
        sl.addWidget(QLabel("Target classes"))
        self.class_filter = QListWidget()
        self.class_filter.setMinimumHeight(54)
        self.class_filter.setMaximumHeight(90)
        self.class_filter.itemChanged.connect(self._params_changed)
        sl.addWidget(self.class_filter)
        tabs = QTabWidget()
        tw = QWidget()
        tl = QVBoxLayout(tw)
        tl.setContentsMargins(0, 4, 0, 0)
        self.tracks_table = make_table()
        self.tracks_table.itemSelectionChanged.connect(self._show_track)
        tl.addWidget(self.tracks_table, 1)
        self.track_plot = SeriesPlot("Selected track: position over time", bottom="seconds")
        self.track_plot.setMaximumHeight(144)
        self.tracks_table.setMinimumHeight(100)
        tl.addWidget(self.track_plot)
        tabs.addTab(tw, "Tracks")
        self.det_table = make_table()
        tabs.addTab(self.det_table, "Detections")
        self.history = QListWidget()
        tabs.addTab(self.history, "History")
        sl.addWidget(tabs, 1)
        row = QHBoxLayout()
        save = QPushButton("Save trajectories to project")
        save.clicked.connect(self.save_trajectories)
        cmp = QPushButton("Compare trackers...")
        cmp.setObjectName("primary")
        cmp.clicked.connect(self.compare_trackers)
        row.addWidget(save)
        row.addWidget(cmp)
        sl.addLayout(row)
        return side

    def _tracker_config(self) -> dict[str, Any]:
        return {"high_thresh": self.high.value(), "low_thresh": self.low.value(), "new_track_thresh": self.new.value(),
                "match_thresh": self.match.value(), "max_lost_frames": self.lost.value(), "min_hits": self.hits.value(),
                "class_aware": self.class_aware.isChecked(), "use_gmc": self.gmc.isChecked(),
                "use_appearance": self.appearance.isChecked(), "reacquire_radius": self.reacquire.value()}

    def _configure_run(self, cfg: RunConfig) -> None:
        self._close_mouse_trace()
        cfg.preview_visible = not self.compact_btn.isChecked()
        self.screen_boxes.setEnabled(not cfg.record_clean)
        if cfg.record_clean:
            self.overlay.hide()
        self.aim_lock.reset()
        self._marker = None
        self.last_motion = capture_clock()
        self._marker_id = None
        self.monitor_box = None
        if self.source and self.source.kind == "screen" and sys.platform == "win32":
            from visionlab.inference.sources import ScreenSource

            self.monitor_box = ScreenSource.monitors()[self.source.value - 1]
            self.key_timer.start()
            if cfg.record_path and self.game_mouse:
                self._open_mouse_trace(cfg.record_path)
        cfg.tracker = self.tracker.currentData()
        cfg.tracker_config = self._tracker_config()
        cfg.predictor = self.predictor.currentData()
        try:
            cfg.horizons = [float(x) for x in self.horizons.text().replace(";", ",").split(",") if x.strip()]
        except ValueError:
            cfg.horizons = [0.25, 0.5, 1.0]
        self.snapshot = {}
        self.track_plot.clear()

    def _on_frame(self, data: dict[str, Any]) -> None:
        target = None
        motion_offset = None
        selected_id = None
        focused = None
        point = None
        stats = data.get("stats", {})
        capture_time = stats.get("captured_at")
        paused = self.pause_btn.isChecked()
        hold_key = self.hold_key.currentData()
        controller = self.game_mouse if self.monitor_box is not None and capture_time is not None else None
        held = controller is not None and not paused and controller.activation_status(hold_key) is None
        result = data["result"]
        width, height = result.image_size
        if width and height:
            center = QPointF(width / 2, height / 2)
            radius = self.radius.value()
            observed_time = capture_time if capture_time is not None else result.timestamp
            point = self.aim_lock.choose(result.tracks, (center.x(), center.y()), radius,
                                         self.position.value() / 100, observed_time, held)
            if point is not None:
                selected_id = point.track_id
                target = QPointF(point.x, point.y)
                motion_offset = point.x - center.x(), point.y - center.y()
                if selected_id == self._marker_id and self._marker is not None:
                    target += (self._marker - target) * (self.smoothing.value() / 100)
                if not paused:
                    focused = next((track for track in result.tracks
                                    if track.observed and track.track_id == selected_id), None)
            if (data["main"] is not None and self.view.isVisible()
                    and (self.reticle.isChecked() or focused is not None)):
                image = data["main"].copy()
                painter = QPainter(image)
                painter.scale(image.width() / width, image.height() / height)
                painter.setRenderHint(QPainter.RenderHint.Antialiasing)
                if self.reticle.isChecked():
                    painter.setPen(QPen(QColor(theme.ACCENT), 2))
                    painter.drawEllipse(center, radius, radius)
                if focused is not None:
                    _paint_focused_track(painter, focused, width, marker=target)
                painter.end()
                data = {**data, "main": image}
        now = capture_clock()
        if controller:
            frame_age = now - capture_time
            self.mouse_status.setText("Paused" if paused else controller.update(
                motion_offset, self.monitor_box, hold_key, self.gain.value(), now - self.last_motion,
                age_seconds=frame_age, pixels_per_count=self.camera_scale.value(),
                track_id=selected_id, observed=point.observed if point is not None else False,
                prediction_age_seconds=now - point.observed_at if point is not None and not point.observed else 0.0,
            ))
            if self._mouse_trace_writer is not None:
                recording_time = stats.get("recording_time")
                if recording_time is not None:
                    delta = None if paused else controller.last_delta
                    dx, dy = delta or (None, None)
                    frame_age_ms = f"{frame_age * 1000:.1f}"
                    try:
                        self._mouse_trace_writer.writerow((f"{recording_time:.3f}", stats["index"], stats["detections"],
                                                            stats["tracks"], selected_id, self.mouse_status.text(),
                                                            dx, dy, frame_age_ms))
                    except OSError:
                        log.warning("Could not write mouse diagnostics", exc_info=True)
                        self._close_mouse_trace()
        self.last_motion = now
        self._marker, self._marker_id = target, selected_id
        self.aim_target.setVisible(selected_id is not None and not paused)
        if selected_id is not None:
            self.aim_target.setText(f"Locked on #{selected_id}" if held else f"Preview target #{selected_id}")
        if self.monitor_box and self.screen_boxes.isEnabled() and self.screen_boxes.isChecked():
            self.overlay.result = data["result"]
            self.overlay.marker = target
            self.overlay.focused_id = focused.track_id if focused is not None else None
            self.overlay.hold_active = held
            if not self.overlay.present(self.monitor_box):
                self.screen_boxes.setChecked(False)
                self.state.notify("Windows could not place the overlay on the capture monitor.", "error")
        if self.compact_btn.isChecked():
            if data.get("annotated") is not None:
                self.last_frame = data
            stats = data["stats"]
            self.compact_stats.setText(
                f"{stats['fps']:.1f} FPS  ·  {stats['inference_ms']:.1f} ms  ·  Tracks {stats['tracks']}"
            )
            return
        super()._on_frame(data)
        res = data["result"]
        fill_table(self.tracks_table, ["ID", "Class", "Age (frames)", "Speed px/s", "Conf", "State"],
                   [[t.track_id, t.label, t.age_frames, round(float((t.velocity[0] ** 2 + t.velocity[1] ** 2) ** 0.5), 1),
                     round(t.confidence, 3), "observed" if t.observed else "predicted"] for t in res.tracks],
                   [t.track_id for t in res.tracks])

    def _on_tracking(self, stats: dict[str, Any]) -> None:
        self.snapshot = stats
        if not stats:
            return
        self.t_total.set(stats.get("total_tracks", 0))
        self.t_reacq.set(f"{stats.get('lost_events', 0)} / {stats.get('reacquired', 0)}")
        self.t_stab.set(f"{stats.get('stability', 0):.2f}", f"Stability (est. ID switches {stats.get('potential_id_switches', 0)})")

    def _show_track(self) -> None:
        sel = selected_data(self.tracks_table)
        if not sel or not self.snapshot:
            return
        traj = self.snapshot.get("trajectories", {}).get(sel[0])
        if not traj:
            return
        self.track_plot.clear()
        ts = [p[0] - traj[0][0] for p in traj]
        self.track_plot.set_series(f"#{sel[0]} x", ts, [p[1] for p in traj], theme.ACCENT)
        self.track_plot.set_series(f"#{sel[0]} y", ts, [p[2] for p in traj], theme.ACCENT_2)

    def save_trajectories(self) -> None:
        p = self.require_project()
        if not p:
            return
        trajs = self.snapshot.get("trajectories", {}) if self.snapshot else {}
        labels = self.snapshot.get("labels", {}) if self.snapshot else {}
        trajs = {k: v for k, v in trajs.items() if len(v) >= 10}
        if not trajs:
            QMessageBox.information(self, "Trajectories", "Run tracking first (tracks with at least 10 observations are saved).")
            return
        src = self.source.value if self.source else "live"
        for tid, pts in trajs.items():
            p.save_trajectory(f"track {tid} ({labels.get(tid, '?')}) from {str(src)[-40:]}", pts, source="tracking",
                              class_name=labels.get(tid), meta={"tracker": self.tracker.currentData(), "units": "pixels"})
        self.state.notify(f"Saved {len(trajs)} trajectories for the Prediction Laboratory", "success")

    def compare_trackers(self) -> None:
        spec = self._current_spec()
        if spec is None or self.source is None or self.source.kind != "video":
            QMessageBox.information(self, "Compare trackers", "Choose a model and a video file source first.")
            return
        dlg = QDialog(self)
        dlg.setWindowTitle("Compare trackers")
        form = QFormLayout(dlg)
        checks = {}
        for k, label in TRACKER_LABELS.items():
            cb = QCheckBox(label)
            cb.setChecked(True)
            checks[k] = cb
            form.addRow(cb)
        frames = QSpinBox()
        frames.setRange(10, 100000)
        frames.setValue(600)
        form.addRow("Max frames", frames)
        form.addRow(muted("The detector runs once per frame and every tracker receives identical detections. If a "
                          "<video>.gt.json ground-truth file exists, MOTA / IDF1 / ID switches are computed exactly."))
        go = QPushButton("Run comparison")
        go.setObjectName("primary")
        go.clicked.connect(dlg.accept)
        form.addRow(go)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        keys = [k for k, cb in checks.items() if cb.isChecked()]
        from visionlab.models.manager import get_model_manager
        from visionlab.tracking.compare import compare_trackers

        video, cfg, prompt = self.source.value, self._tracker_config(), self.prompt.text().strip() or None

        def work(progress: Any = None, cancelled: Any = None) -> list[dict[str, Any]]:
            adapter = get_model_manager().acquire(spec)
            return compare_trackers(adapter, video, keys, cfg, det_conf=min(0.1, self.conf.value() / 100),
                                    max_frames=frames.value(), prompt=prompt, progress=progress, cancelled=cancelled)

        run_task(self, work, title="Comparing trackers on identical detections...", on_done=self._show_comparison)

    def _show_comparison(self, rows: list[dict[str, Any]]) -> None:
        dlg = QDialog(self)
        dlg.setWindowTitle("Tracker comparison")
        dlg.resize(1100, 640)
        lay = QVBoxLayout(dlg)
        gt = rows and rows[0].get("ground_truth")
        lay.addWidget(muted("Ground truth available: exact CLEAR-MOT metrics shown." if gt else
                            "No ground truth for this video: only proxy statistics are available (ID-switch counts are "
                            "heuristic estimates)."))
        table = make_table()
        cols = ["tracker", "total_tracks", "mean_duration_s", "lost_events", "reacquired", "potential_id_switches", "stability",
                "tracker_ms_per_frame"] + (["MOTA", "IDF1", "ID_switches", "fragmentations", "MOTP_IoU", "mostly_tracked"] if gt else [])
        fill_table(table, cols, [[r.get(c) for c in cols] for r in rows])
        lay.addWidget(table, 1)
        chart = BarChart("IDF1 / MOTA" if gt else "Stability", "score")
        if gt:
            chart.set_data([r["tracker"] for r in rows], {"IDF1": [r["IDF1"] for r in rows], "MOTA": [r["MOTA"] for r in rows]})
        else:
            chart.set_data([r["tracker"] for r in rows], {"stability": [r["stability"] for r in rows]})
        lay.addWidget(chart, 1)
        dlg.exec()
