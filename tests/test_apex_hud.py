import cv2
import numpy as np
import pytest

from visionlab.inference.apex_hud import filter_minimap, is_death_recap
from visionlab.models.adapters.ultralytics_yolo import UltralyticsYOLOAdapter
from visionlab.models.base import Detections


@pytest.mark.parametrize("height", [720, 1080, 1440])
def test_only_boxes_mostly_inside_a_visible_map_are_filtered(height):
    image = np.zeros((1080, 1920, 3), np.uint8)
    corners = np.array([[56, 49], [284, 49], [290, 56], [290, 283], [283, 290],
                        [56, 290], [49, 283], [49, 56]], np.int32)
    cv2.polylines(image, [corners], True, (245, 245, 245), 5)
    image = cv2.resize(image, (round(height * 16 / 9), height), interpolation=cv2.INTER_AREA)
    boxes = np.array([[35, 10, 305, 310], [190, 90, 550, 420], [700, 200, 780, 410]]) * height / 1080
    dets = Detections.from_arrays(boxes, [0.9] * 3, [0] * 3, ["enemy"])
    np.testing.assert_allclose(filter_minimap(image, dets).xyxy, boxes[1:], rtol=1e-6)
    assert filter_minimap(np.zeros_like(image), dets) is dets
    assert filter_minimap(np.full_like(image, 255), dets) is dets


def test_square_training_crop_has_no_screen_hud_filter():
    frame = np.zeros((640, 640, 3), np.uint8)
    dets = Detections.from_arrays([[48, 48, 90, 160]], [0.9], [0], ["enemy"])
    assert filter_minimap(frame, dets) is dets


@pytest.mark.parametrize("height", [720, 1080, 1440])
def test_death_recap_requires_both_underlines(height):
    frame = np.full((1080, 1920, 3), 44, np.uint8)
    frame[78:85, 960:1162] = (193, 211, 186)
    size = (round(height * 16 / 9), height)
    assert not is_death_recap(cv2.resize(frame, size, interpolation=cv2.INTER_AREA))
    frame[129:134, 880:1060] = (190, 205, 245)
    recap = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
    assert is_death_recap(recap)
    adapter = UltralyticsYOLOAdapter()
    adapter.filter_apex_minimap = True
    assert not len(adapter._predict(recap, 0.25, 0.5, None, None))
    frame[78:85, 960:1162] = 44
    assert not is_death_recap(cv2.resize(frame, size, interpolation=cv2.INTER_AREA))


@pytest.mark.parametrize("height", [720, 1080, 1440])
def test_extended_results_require_active_summary_and_wide_strip(height):
    frame = np.full((1080, 1920, 3), 41, np.uint8)
    frame[129:134, 560:1360] = (189, 192, 190)
    frame[129:134, 560:760] = (190, 205, 245)
    size = (round(height * 16 / 9), height)
    assert not is_death_recap(cv2.resize(frame, size, interpolation=cv2.INTER_AREA))
    frame[78:85, 960:1162] = (193, 211, 186)
    assert is_death_recap(cv2.resize(frame, size, interpolation=cv2.INTER_AREA))
    frame[129:134, 560:1200] = 41
    assert not is_death_recap(cv2.resize(frame, size, interpolation=cv2.INTER_AREA))


@pytest.mark.parametrize("height", [720, 1080, 1440])
def test_spectating_requires_the_green_live_tab_and_wide_underline(height):
    frame = np.full((1080, 1920, 3), 41, np.uint8)
    frame[40:79, 760:960] = (97, 118, 62)
    size = (round(height * 16 / 9), height)
    assert not is_death_recap(cv2.resize(frame, size, interpolation=cv2.INTER_AREA))
    frame[79:84, 760:960] = (178, 189, 170)
    assert is_death_recap(cv2.resize(frame, size, interpolation=cv2.INTER_AREA))
    frame[40:79, 960:1160] = (97, 118, 62)
    assert not is_death_recap(cv2.resize(frame, size, interpolation=cv2.INTER_AREA))


@pytest.mark.parametrize(("height", "width", "size", "use_optimized"), [
    (1080, 1920, None, True),
    (1080, 1920, 1152, True),
    (1080, 1920, 960, False),
    (720, 1280, None, False),
])
def test_static_onnx_path_preserves_other_capture_sizes(monkeypatch, height, width, size, use_optimized):
    from types import SimpleNamespace
    from unittest.mock import Mock

    adapter = UltralyticsYOLOAdapter()
    adapter.imgsz, adapter.limit_to_native_size = 1152, True
    adapter.filter_apex_minimap = adapter.mirror_inference = False
    adapter.device, adapter.precision = "cuda:0", "fp16"
    adapter._optimized_weights = "1080p.onnx"
    adapter.model = SimpleNamespace(predict=Mock(return_value=[SimpleNamespace(boxes=None)]))
    optimized = Mock(return_value=Detections.empty())
    monkeypatch.setattr(adapter, "_predict_1080p", optimized)
    image = np.zeros((height, width, 3), np.uint8)
    adapter._predict(image, .25, .5, size, None)
    assert optimized.called is use_optimized
    assert adapter.model.predict.called is not use_optimized


def test_failed_1080p_accelerator_uses_normal_checkpoint_and_stops_retrying():
    from types import SimpleNamespace
    from unittest.mock import Mock

    adapter = UltralyticsYOLOAdapter()
    adapter.imgsz, adapter.limit_to_native_size = 1152, True
    adapter.filter_apex_minimap = adapter.mirror_inference = False
    adapter.device, adapter.precision = "cuda:0", "fp16"
    adapter._optimized_weights = "1080p.onnx"
    unavailable = Mock(side_effect=RuntimeError("CUDA unavailable"))
    adapter._optimized_model = SimpleNamespace(predict=unavailable)
    adapter.model = SimpleNamespace(predict=Mock(return_value=[SimpleNamespace(boxes=None)]))
    image = np.zeros((1080, 1920, 3), np.uint8)
    adapter._predict(image, .25, .5, None, None)
    adapter._predict(image, .25, .5, None, None)
    assert unavailable.call_count == 1
    assert adapter.model.predict.call_count == 2
    assert "PyTorch" in adapter.backend()


def test_failed_cuda_graph_keeps_using_the_standard_onnx_export(monkeypatch):
    import sys
    from types import SimpleNamespace
    from unittest.mock import Mock

    from visionlab.models.adapters import ultralytics_yolo

    graph = Mock(side_effect=RuntimeError("CUDA graph capture is unavailable"))
    session = SimpleNamespace(get_providers=lambda: ["CUDAExecutionProvider"])
    backend = SimpleNamespace(session=session)
    standard = SimpleNamespace(
        predictor=SimpleNamespace(model=SimpleNamespace(backend=backend)),
        predict=Mock(return_value=[SimpleNamespace(boxes=None)]),
    )
    monkeypatch.setattr(ultralytics_yolo, "StaticONNXDetector", graph)
    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(get_available_providers=session.get_providers))
    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=lambda *_args, **_kw: standard))
    adapter = UltralyticsYOLOAdapter()
    adapter._optimized_weights = "1080p.onnx"
    adapter.device = "cuda:0"
    image = np.zeros((1080, 1920, 3), np.uint8)

    for _ in range(2):
        result = adapter._predict_1080p(image, {"conf": .25, "iou": .5})
        assert result is not None and len(result) == 0

    assert graph.call_count == 1
    assert standard.predict.call_count == 2
    assert adapter.backend() == "ONNX Runtime CUDA FP16 (1080p)"
