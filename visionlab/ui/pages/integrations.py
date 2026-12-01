"""Integrations: local API server, game ground-truth receiver and SDK reference."""
from __future__ import annotations

import json
import math
import threading
import time
from typing import Any

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QMessageBox, QPlainTextEdit, QPushButton

from visionlab.integrations.api_server import APIServerThread, APIState
from visionlab.integrations.groundtruth import GroundTruthReceiver, GroundTruthSender
from visionlab.models.base import Capability
from visionlab.models.manager import ModelSpec, get_model_manager, pretrained_specs, project_specs
from visionlab.models.registry import get_adapter_class
from visionlab.ui import theme
from visionlab.ui.pages.base import BasePage
from visionlab.ui.widgets import Card, muted, note, page_header
from visionlab.ui.workers import run_task

SDK_SNIPPET = '''from visionlab.integrations.sdk import Perception

perception = Perception.from_weights(r"<project>/runs/<run>/train/weights/best.pt",
                                     tracker="bytetrack", predictor="kalman_cv")
result = perception.process(frame_bgr)        # numpy HxWx3 (BGR)
for t in result.tracks:
    print(t.track_id, t.label, t.box, t.velocity, result.predictions.get(t.track_id))
'''

API_SNIPPET = '''# Python
from visionlab.integrations.client import VisionLabClient
client = VisionLabClient("http://127.0.0.1:{port}")
print(client.track(frame_bgr)["tracks"])

# curl
curl -X POST --data-binary @frame.jpg -H "content-type: image/jpeg" http://127.0.0.1:{port}/detect
'''

GT_SNIPPET = '''// Unity (C#): send ground truth once per frame
var udp = new System.Net.Sockets.UdpClient();
var json = JsonUtility.ToJson(frameMessage);   // {"frame":..,"t":..,"objects":[{"id":..,"class":..,"x":..,"y":..}]}
var bytes = System.Text.Encoding.UTF8.GetBytes(json);
udp.Send(bytes, bytes.Length, "127.0.0.1", {port});
'''


class IntegrationsPage(BasePage):
    key = "integrations"
    topics = ("models",)

    def __init__(self, state: Any) -> None:
        super().__init__(state)
        lay = self.scroll_container()
        lay.addWidget(page_header("Integrations", "Use VisionLab from your own game or tools. Everything is bound to localhost."))
        lay.addWidget(note("Scope: your own games, offline/single-player builds and controlled test environments. VisionLab does not "
                           "inject into other processes, read their memory, bypass anti-cheat or automate input. Do not use it to "
                           "gain an advantage in multiplayer games."))

        api = Card("Local API (HTTP + WebSocket)")
        row = QHBoxLayout()
        self.api_model = QComboBox()
        self.api_model.setMinimumWidth(320)
        self.api_btn = QPushButton("Start API")
        self.api_btn.setObjectName("primary")
        self.api_btn.clicked.connect(self.toggle_api)
        self.api_status = QLabel("stopped")
        row.addWidget(QLabel("Model"))
        row.addWidget(self.api_model)
        row.addWidget(self.api_btn)
        row.addWidget(self.api_status, 1)
        api.add_layout(row)
        self.api_snip = QPlainTextEdit()
        self.api_snip.setReadOnly(True)
        self.api_snip.setMaximumHeight(140)
        self.api_snip.setStyleSheet("font-family: Consolas, monospace; font-size: 9pt;")
        api.add(self.api_snip)
        api.add(muted("Endpoints: GET /health, GET /models, POST /load, POST /detect, POST /track (stateful sessions with "
                      "tracking + prediction), POST /reset, GET /groundtruth, WS /ws. Interactive docs at /docs while running."))
        lay.addWidget(api)

        gt = Card("Game ground-truth feed (separate from computer vision)")
        row2 = QHBoxLayout()
        self.gt_btn = QPushButton("Start receiver")
        self.gt_btn.setObjectName("primary")
        self.gt_btn.clicked.connect(self.toggle_gt)
        test = QPushButton("Send test data")
        test.clicked.connect(self.send_test)
        save = QPushButton("Save trajectories to project")
        save.clicked.connect(self.save_gt)
        clear = QPushButton("Clear")
        clear.clicked.connect(lambda: self.state.gt_receiver.clear() if self.state.gt_receiver else None)
        for w in (self.gt_btn, test, save, clear):
            row2.addWidget(w)
        self.gt_status = QLabel("stopped")
        row2.addWidget(self.gt_status, 1)
        gt.add_layout(row2)
        self.gt_last = QPlainTextEdit()
        self.gt_last.setReadOnly(True)
        self.gt_last.setMaximumHeight(110)
        self.gt_last.setStyleSheet("font-family: Consolas, monospace; font-size: 9pt;")
        gt.add(self.gt_last)
        self.gt_snip = QPlainTextEdit()
        self.gt_snip.setReadOnly(True)
        self.gt_snip.setMaximumHeight(110)
        self.gt_snip.setStyleSheet("font-family: Consolas, monospace; font-size: 9pt;")
        gt.add(self.gt_snip)
        gt.add(muted("Your game sends exact object ids/positions over UDP. Recorded trajectories become ground truth for the "
                     "Prediction Laboratory and for evaluating tracking. See docs/GAME_INTEGRATION.md for Unity, Unreal and Godot."))
        lay.addWidget(gt)

        sdk = Card("Python SDK")
        snip = QPlainTextEdit(SDK_SNIPPET)
        snip.setReadOnly(True)
        snip.setMaximumHeight(150)
        snip.setStyleSheet("font-family: Consolas, monospace; font-size: 9pt;")
        sdk.add(snip)
        lay.addWidget(sdk)
        lay.addStretch(1)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._poll)
        self.timer.start(500)
        self.specs: list[ModelSpec] = []

    def refresh(self) -> None:
        self.specs = (project_specs(self.project) if self.project else []) + \
            [s for s in pretrained_specs() if not get_adapter_class(s.architecture).info.has(Capability.OPEN_VOCAB)]
        self.api_model.clear()
        for s in self.specs:
            self.api_model.addItem(s.display_name)
        port = self.state.settings.api_port
        # plain replace, not str.format: the snippets contain literal JSON braces
        self.api_snip.setPlainText(API_SNIPPET.replace("{port}", str(port)))
        self.gt_snip.setPlainText(GT_SNIPPET.replace("{port}", str(self.state.settings.groundtruth_port)))

    # ------------------------------------------------------------------ API
    def toggle_api(self) -> None:
        srv = self.state.api_server
        if srv is not None and srv.running:
            srv.stop()
            self.state.api_server = None
            self.api_btn.setText("Start API")
            return
        if not self.specs:
            return
        spec = self.specs[self.api_model.currentIndex()]
        port = self.state.settings.api_port

        def start() -> APIServerThread:
            st = APIState()
            st.spec = spec
            st.adapter = get_model_manager().acquire(spec, keep_others=True)
            st.gt_receiver = self.state.gt_receiver
            server = APIServerThread("127.0.0.1", port, st)
            server.start()
            return server

        def done(server: APIServerThread) -> None:
            if not server.running:
                QMessageBox.warning(self, "API", f"The API could not start (is port {port} in use?).")
                return
            self.state.api_server = server
            self.api_btn.setText("Stop API")

        run_task(self, start, title="Loading model and starting API...", on_done=done, cancellable=False)

    # ------------------------------------------------------------------ ground truth
    def toggle_gt(self) -> None:
        rx = self.state.gt_receiver
        if rx is not None and rx.running:
            rx.stop()
            self.gt_btn.setText("Start receiver")
            return
        try:
            rx = GroundTruthReceiver(self.state.settings.groundtruth_port)
            rx.start()
        except OSError as exc:
            QMessageBox.warning(self, "Ground truth", f"Could not listen on UDP port {self.state.settings.groundtruth_port}: {exc}")
            return
        self.state.gt_receiver = rx
        if self.state.api_server is not None:
            self.state.api_server.state.gt_receiver = rx
        self.gt_btn.setText("Stop receiver")

    def send_test(self) -> None:
        if self.state.gt_receiver is None or not self.state.gt_receiver.running:
            self.toggle_gt()
        port = self.state.settings.groundtruth_port

        def emit() -> None:
            tx = GroundTruthSender(port)
            for f in range(180):
                t = f / 60
                tx.send(f, t, [
                    {"id": 1, "class": "Enemy", "x": 300 + 150 * math.cos(t * 2), "y": 250 + 150 * math.sin(t * 2), "w": 30, "h": 40},
                    {"id": 2, "class": "Vehicle", "x": 50 + 120 * t, "y": 400.0, "w": 60, "h": 30, "vx": 120.0, "vy": 0.0},
                ])
                time.sleep(1 / 60)
            tx.close()

        threading.Thread(target=emit, daemon=True).start()
        self.state.notify("Sending 3 s of simulated ground truth (circle + straight line)", "info")

    def save_gt(self) -> None:
        p = self.require_project()
        rx = self.state.gt_receiver
        if p and rx:
            n = rx.save_to_project(p)
            self.state.notify(f"Saved {n} ground-truth trajectories", "success" if n else "warning")

    def _poll(self) -> None:
        srv = self.state.api_server
        if srv is not None and srv.running:
            self.api_status.setText(f"<span style='color:{theme.SUCCESS}'>running at {srv.url}</span>  ·  "
                                    f"{srv.state.adapter.backend() if srv.state.adapter else ''}  ·  docs: {srv.url}/docs")
        else:
            self.api_status.setText("stopped")
        rx = self.state.gt_receiver
        if rx is not None and rx.running:
            last = rx.latest()
            self.gt_status.setText(f"<span style='color:{theme.SUCCESS}'>listening on udp://127.0.0.1:{rx.port}</span> · "
                                   f"{len(rx.frames)} frames · {len(rx.trajectories)} objects · {rx.errors} bad packets")
            if last is not None and self.isVisible():
                self.gt_last.setPlainText(json.dumps({"frame": last.frame, "t": round(last.t, 3), "objects": [o.__dict__ for o in last.objects]},
                                                     indent=1)[:2000])
        else:
            self.gt_status.setText("stopped")
