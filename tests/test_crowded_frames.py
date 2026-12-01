from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from visionlab.inference import crowded_frames
from visionlab.inference.crowded_frames import CrowdedFrameRefiner, LIVE_INFERENCE_BUDGET, RECOVERY_SIZE
from visionlab.models.base import Detections
from visionlab.tracking.base import TrackState


def test_refinement_requires_two_distinct_players_and_respects_inference_budget(monkeypatch):
    now = 100.0
    monkeypatch.setattr(crowded_frames, "time", SimpleNamespace(perf_counter=lambda: now))
    adapter = SimpleNamespace(predict=Mock(return_value=Detections.empty()))
    refiner = CrowdedFrameRefiner(adapter)
    image = np.zeros((1080, 1920, 3), np.uint8)
    players = Detections.from_arrays([[600, 360, 632, 430], [745, 360, 780, 430]], [.22, .4], [0, 0], ["enemy"])
    options = dict(iou=.50, prompt=None, budget=LIVE_INFERENCE_BUDGET)

    assert not refiner.refine(players.select([0]), image, 0, now - .010, **options)[1]
    assert not refiner.refine(players, image, .05, now - .025, **options)[1]
    assert refiner.refine(players, image, .10, now - .010, **options)[1]
    assert not refiner.refine(players, image, .12, now - .010, **options)[1]
    assert not refiner.refine(players.select([0]), image, .37, now - .010, **options)[1]
    adapter.predict.assert_called_once_with(image, conf=.26, iou=.50, imgsz=1600, prompt=None)


def test_detail_merges_stronger_observations_and_preserves_other_classes():
    primary = Detections.from_arrays([[600, 360, 634, 431], [745, 360, 780, 430], [485, 355, 522, 445]],
                                     [.57, .32, .41], [0, 0, 1], ["enemy", "mate"])
    detail = Detections.from_arrays([[599, 360, 635, 431], [744, 360, 780, 432], [900, 200, 980, 430]],
                                    [.41, .77, .81], [0, 0, 0], ["enemy", "mate"])
    fused = crowded_frames._merge_observations(primary, detail)
    assert len(fused) == 3
    assert fused.labels == ["enemy", "enemy", "mate"]
    np.testing.assert_allclose(fused.confidence, [.77, .57, .41])


def test_secondary_backend_failure_preserves_primary_detections():
    primary = Detections.from_arrays([[600, 360, 632, 430], [745, 360, 780, 430]], [.23, .4], [0, 0], ["enemy"])
    image = np.zeros((1080, 1920, 3), np.uint8)
    predict = Mock(side_effect=RuntimeError("secondary backend unavailable"))
    refiner = CrowdedFrameRefiner(SimpleNamespace(predict=predict))
    for t in (.1, .2):
        observations, used = refiner.refine(primary, image, t, 0, iou=.5, prompt=None, budget=None)
        assert observations is primary and not used
    assert predict.call_count == 1


def test_detail_pass_recovers_an_established_observation_after_a_detector_miss():
    image = np.zeros((1080, 1920, 3), np.uint8)
    probable = Detections.from_arrays([[910, 530, 936, 579], [381, 525, 408, 579]], [.39, .48],
                                       [0, 0], ["enemy"])
    refiner = CrowdedFrameRefiner(SimpleNamespace(predict=Mock(return_value=probable)))
    track = SimpleNamespace(label="enemy", hits=4, state=TrackState.CONFIRMED, last_t=.08,
                            history=[SimpleNamespace(box=[835, 475, 995, 620])])

    fused, used = refiner.refine(Detections.empty(), image, .14, 0, iou=.50, prompt=None, budget=None, tracks=[track])

    assert used
    np.testing.assert_array_equal(fused.xyxy, probable.xyxy[:1])


def test_alternate_scale_recovers_an_established_player_without_admitting_a_prop():
    image = np.zeros((1080, 1920, 3), np.uint8)
    players = Detections.from_arrays([[600, 360, 640, 430], [745, 360, 780, 430]], [.52, .63], [0, 0], ["enemy"])
    alternate = Detections.from_arrays([[748, 356, 796, 433], [890, 365, 925, 432]], [.35, .48],
                                       [0, 0], ["enemy"])
    predict = Mock(side_effect=lambda _img, *, imgsz, **_kw: alternate if imgsz == RECOVERY_SIZE else Detections.empty())
    refiner = CrowdedFrameRefiner(SimpleNamespace(predict=predict))
    options = {"iou": .50, "prompt": None, "budget": None}
    refiner.refine(players, image, .02, 0, **options)
    tracks = [SimpleNamespace(label="enemy", hits=3, state=TrackState.CONFIRMED, last_t=.02, box=box,
                              history=[SimpleNamespace(box=box)]) for box in players.xyxy]

    fused, _used = refiner.refine(players.select([0]), image, .10, 0, tracks=tracks, **options)

    np.testing.assert_array_equal(fused.xyxy, [players.xyxy[0], alternate.xyxy[0]])


def test_center_crop_replaces_a_weaker_detection_within_budget(monkeypatch):
    monkeypatch.setattr(crowded_frames, "time", SimpleNamespace(perf_counter=lambda: 100.0))
    image = np.zeros((1080, 1920, 3), np.uint8)
    original = Detections.from_arrays([[940, 516, 978, 561], [70, 430, 130, 520]], [.18, .53], [0, 1],
                                      ["enemy", "mate"])
    crop = Detections.from_arrays([[338, 235, 366, 280]], [.47], [0], ["enemy"])
    predict = Mock(return_value=crop)
    refiner = CrowdedFrameRefiner(SimpleNamespace(predict=predict))
    options = {"iou": .50, "prompt": None, "budget": LIVE_INFERENCE_BUDGET}

    unchanged, used = refiner.refine_center(original, image, 0, 99.97, **options)
    assert unchanged is original and not used
    fused, used = refiner.refine_center(original, image, .05, 99.99, **options)

    assert used and predict.call_args.args[0].shape == (512, 704, 3)
    assert fused.labels == ["mate", "enemy"]
    np.testing.assert_array_equal(fused.xyxy[-1], [946, 519, 974, 564])
    np.testing.assert_array_equal(crop.xyxy[0], [338, 235, 366, 280])


def test_native_retry_only_uses_candidates_supported_by_an_established_track():
    image = np.zeros((1080, 1920, 3), np.uint8)
    crop = Detections.from_arrays([[338, 235, 366, 280]], [.47], [0], ["enemy"])
    native = Detections.from_arrays([[947, 520, 976, 565], [1025, 520, 1060, 565]], [.185, .42], [0, 0],
                                    ["enemy"])
    predict = Mock(side_effect=[crop, Detections.empty(), native])
    refiner = CrowdedFrameRefiner(SimpleNamespace(predict=predict))
    options = {"iou": .50, "prompt": None, "budget": None}
    first, _ = refiner.refine_center(Detections.empty(), image, .1, 0, **options)
    track = SimpleNamespace(label="enemy", hits=6, state=TrackState.CONFIRMED, last_t=.1,
                            history=[SimpleNamespace(box=first.xyxy[0])])

    recovered, _ = refiner.refine_center(Detections.empty(), image, .14, 0, tracks=[track], **options)

    assert predict.call_args.kwargs["imgsz"] == 1920
    np.testing.assert_array_equal(recovered.xyxy, native.xyxy[:1])
