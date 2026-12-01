"""Show the controlled crossing test from Tracking Studio."""
from __future__ import annotations

import cv2
import numpy as np
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QComboBox, QDialog, QDialogButtonBox, QLabel, QPushButton, QVBoxLayout

from visionlab.examples.aim_test import CENTER, FPS, HEIGHT, WIDTH, run_aim_test
from visionlab.examples.synthetic import draw_object
from visionlab.ui.widgets import ImageView, muted


class AimTestDialog(QDialog):
    def __init__(self, parent, radius: int, gain: int, scale: float) -> None:
        super().__init__(parent)
        self.setWindowTitle("Aim test")
        self.resize(680, 486)
        self._settings = radius, gain, scale
        self.frame = 0
        layout = QVBoxLayout(self)
        self.scenario = QComboBox()
        self.scenario.setAccessibleName("Simulated camera scenario")
        self.scenario.addItem("Crossing and occlusion", (None, False))
        for distance in (50, 100, 150):
            self.scenario.addItem(f"{distance} m · Hip-fire", (distance, False))
            self.scenario.addItem(f"{distance} m · Scoped", (distance, True))
        layout.addWidget(self.scenario)
        self.view = ImageView()
        layout.addWidget(self.view, 1)
        self.status = QLabel()
        layout.addWidget(self.status)
        self.metrics = muted("")
        layout.addWidget(self.metrics)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        play = QPushButton("Replay test")
        play.clicked.connect(self._play)
        buttons.addButton(play, QDialogButtonBox.ButtonRole.ActionRole)
        layout.addWidget(buttons)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._render_frame)
        self.finished.connect(self.timer.stop)
        self.scenario.currentIndexChanged.connect(self._change_scenario)
        self._change_scenario()

    def _change_scenario(self) -> None:
        radius, gain, scale = self._settings
        distance, scoped = self.scenario.currentData()
        self.result = result = run_aim_test(radius, gain, scale if distance is None else None,
                                           distance_m=distance, scoped=scoped)
        self.metrics.setText(
            f"Simulated camera · {result.camera_scale:.1f} pixels per count\n"
            f"{result.tracked}/{result.visible} player observations · {result.identity_switches} ID switches\n"
            f"Camera error {result.initial_error:.1f} px → {result.settled_error:.1f} px\n"
            f"{result.movement_requests} movement requests · {result.blocked_requests} while blocked"
        )
        self._play()

    def _play(self) -> None:
        self.frame = 0
        self.timer.start(round(1000 / FPS))
        self._render_frame()

    def _render_frame(self) -> None:
        frame = self.result.frames[self.frame]
        img = np.full((HEIGHT, WIDTH, 3), (26, 34, 30), dtype=np.uint8)
        center = tuple(round(value) for value in CENTER)
        cv2.drawMarker(img, center, (224, 233, 224), cv2.MARKER_CROSS, 20, 1, cv2.LINE_AA)
        size = max(2, round(self.result.target_height))
        for _, (x, y) in frame.players:
            draw_object(img, 2, x, y, size)
        for track in frame.tracks:
            left, top, right, bottom = map(round, track.box)
            color = (151, 240, 181) if frame.selected == track.track_id else (208, 184, 128)
            cv2.rectangle(img, (left, top), (right, bottom), color, 2, cv2.LINE_AA)
            cv2.putText(img, f"#{track.track_id}", (left, max(15, top - 6)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.48, color, 1, cv2.LINE_AA)
        self.view.set_image(img)
        self.status.setText(f"{frame.status}  ·  Target offset {frame.offset_px:.1f} px")
        self.frame += 1
        if self.frame == len(self.result.frames):
            self.timer.stop()
