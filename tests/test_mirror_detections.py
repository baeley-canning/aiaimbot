import numpy as np

from visionlab.inference.mirror import merge_mirror
from visionlab.models.base import Detections


def detections(boxes, scores, classes):
    return Detections.from_arrays(boxes, scores, classes, ["enemy", "mate"])


def test_mirrored_pair_matches_class_and_preserves_inputs():
    first = detections([[10, 15, 40, 75], [120, 5, 140, 25]], [.9, .3], [0, 0])
    second = detections([[158, 15, 188, 75], [160, 15, 190, 75]], [.8, .7], [0, 1])
    before = second.xyxy.copy()
    result = merge_mirror(first, second, 200, .25, .5)
    assert result.labels == ["enemy", "mate"]
    np.testing.assert_allclose(result.xyxy[0], [10.941176, 15, 40.941176, 75], atol=1e-4)
    np.testing.assert_allclose(result.xyxy[1], [10, 15, 40, 75])
    np.testing.assert_array_equal(second.xyxy, before)


def test_one_view_and_empty_views():
    single = detections([[20, 10, 50, 60]], [.8], [0])
    empty = Detections.empty()
    result = merge_mirror(empty, single, 150, .25, .5)
    np.testing.assert_allclose(result.xyxy, [[100, 10, 130, 60]])
    assert len(merge_mirror(single, empty, 150, .55, .5)) == 0
    assert len(merge_mirror(empty, empty, 150, .25, .5)) == 0
