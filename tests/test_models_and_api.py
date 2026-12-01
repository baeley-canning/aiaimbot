"""Adapter registry, Detections utilities, plugin loading and the local API (with a fake detector)."""
from __future__ import annotations

import textwrap

import cv2
import numpy as np

from visionlab.models.base import Capability, DetectorAdapter, Detections, ModelInfo, VariantInfo
from visionlab.models.registry import get_adapter_class, guess_architecture, list_adapters, load_plugins, register


@register
class FakeAdapter(DetectorAdapter):
    info = ModelInfo("fake", "Fake detector", "test", "returns a fixed box", (VariantInfo("x", "X", 64),),
                     frozenset({Capability.DETECT}), "MIT", "", ())

    def load(self, weights=None, variant=None, device="cpu", precision="fp32", **kw):
        self._class_names = ["thing"]
        self.device, self.precision, self.variant = device, precision, "x"
        self._loaded = True

    def _predict(self, image, conf, iou, imgsz, prompt):
        h, w = image.shape[:2]
        return Detections.from_arrays([[w * 0.25, h * 0.25, w * 0.5, h * 0.5]], [0.9], [0], self._class_names)


def test_builtin_adapters_registered():
    keys = {c.info.key for c in list_adapters()}
    assert {"yolo26", "rfdetr", "grounding_dino", "florence2", "onnx"} <= keys
    assert get_adapter_class("rfdetr").info.has(Capability.TRAIN)
    assert not get_adapter_class("grounding_dino").info.has(Capability.TRAIN)
    assert get_adapter_class("grounding_dino").info.training_note


def test_guess_architecture():
    assert guess_architecture("a/best.pt") == "yolo26"
    assert guess_architecture("a/checkpoint_best_total.pth") == "rfdetr"
    assert guess_architecture("a/model.onnx") == "onnx"


def test_detections_ops():
    d = Detections.from_arrays([[0, 0, 10, 10], [5, 5, 20, 20]], [0.9, 0.3], [0, 1], ["a", "b"])
    assert len(d.filter(min_conf=0.5)) == 1
    assert d.filter(labels={"b"}).labels == ["b"]
    assert d.scale(2, 2).xyxy[1, 2] == 40
    assert d.to_list()[0]["label"] == "a"


def test_plugin_discovery(tmp_path):
    plugin = tmp_path / "my_plugin.py"
    plugin.write_text(textwrap.dedent('''
        from visionlab.models.base import DetectorAdapter, Detections, ModelInfo, VariantInfo, Capability
        from visionlab.models.registry import register

        @register
        class PluginAdapter(DetectorAdapter):
            info = ModelInfo("plugin_demo", "Plugin demo", "test", "", (VariantInfo("v", "V", 32),),
                             frozenset({Capability.DETECT}), "MIT", "")
            def load(self, *a, **k): self._loaded = True
            def _predict(self, image, conf, iou, imgsz, prompt): return Detections.empty()
    '''))
    load_plugins([tmp_path])
    assert get_adapter_class("plugin_demo").info.name == "Plugin demo"


def test_model_manager_single_resident():
    from visionlab.models.manager import ModelManager, ModelSpec

    mm = ModelManager()
    a = mm.acquire(ModelSpec("fake"), device="cpu")
    b = mm.acquire(ModelSpec("fake", variant="x", weights="other"), device="cpu", keep_others=False)
    assert not a.is_loaded and b.is_loaded and len(mm.loaded()) == 1
    mm.release_all()


def test_sdk_pipeline_tracks_and_predicts():
    from visionlab.integrations.sdk import Perception
    from visionlab.models.manager import ModelSpec

    perc = Perception.from_spec(ModelSpec("fake"), device="cpu", tracker="bytetrack", predictor="kalman_cv",
                                tracker_config={"min_hits": 1})
    img = np.zeros((200, 200, 3), np.uint8)
    for i in range(5):
        res = perc.process(img, timestamp=i / 30)
    d = res.to_dict()
    assert d["tracks"][0]["track_id"] == 1 and d["tracks"][0]["predictions"]


def test_local_api_detect_and_track():
    from fastapi.testclient import TestClient

    from visionlab.integrations.api_server import APIState, create_app

    client = TestClient(create_app(APIState()))
    assert client.get("/health").json()["model"] is None
    jpg = cv2.imencode(".jpg", np.zeros((120, 160, 3), np.uint8))[1].tobytes()
    assert client.post("/detect", content=jpg, headers={"content-type": "image/jpeg"}).status_code == 409
    r = client.post("/load", json={"architecture": "fake", "device": "cpu"})
    assert r.status_code == 200 and r.json()["classes"] == ["thing"]
    det = client.post("/detect", content=jpg, headers={"content-type": "image/jpeg"}).json()
    assert det["detections"][0]["label"] == "thing"
    for _ in range(3):
        tr = client.post("/track", params={"session_id": "s1"}, content=jpg, headers={"content-type": "image/jpeg"}).json()
    assert tr["tracks"] and tr["tracks"][0]["track_id"] == 1
    with client.websocket_connect("/ws?tracker=none") as ws:
        ws.send_bytes(jpg)
        assert ws.receive_json()["detections"]


def test_groundtruth_roundtrip():
    import socket
    import time

    from visionlab.integrations.groundtruth import GroundTruthReceiver, GroundTruthSender

    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    rx = GroundTruthReceiver(port)
    rx.start()
    tx = GroundTruthSender(port)
    for f in range(5):
        tx.send(f, f / 60, [{"id": 3, "class": "Enemy", "x": 10.0 + f, "y": 5.0, "w": 4, "h": 4}])
    time.sleep(0.3)
    rx.stop()
    tx.close()
    assert len(rx.snapshot()[3]) == 5 and rx.classes[3] == "Enemy"
