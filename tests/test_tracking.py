from __future__ import annotations

import numpy as np
import pytest

from visionlab.models.base import Detections
from visionlab.tracking import create_tracker
from visionlab.tracking.metrics import clear_mot, tracking_stats


def scene(n_frames: int = 60, occlude: tuple[int, int] | None = None):
    """Two objects moving in opposite directions; optional occlusion window for object 1."""
    frames = []
    for f in range(n_frames):
        boxes, scores, cls, ids = [], [], [], []
        x1 = 50 + 4 * f
        if not (occlude and occlude[0] <= f < occlude[1]):
            boxes.append([x1, 100, x1 + 40, 140]); scores.append(0.9); cls.append(0); ids.append(1)
        x2 = 400 - 3 * f
        boxes.append([x2, 200, x2 + 50, 260]); scores.append(0.85); cls.append(1); ids.append(2)
        frames.append((Detections.from_arrays(boxes, scores, cls, ["a", "b"]), ids, boxes))
    return frames


@pytest.mark.parametrize("name", ["bytetrack", "botsort", "sort", "centroid"])
def test_ids_are_stable(name):
    tr = create_tracker(name, {"min_hits": 1, "use_gmc": False})
    seen = {}
    for f, (det, gt_ids, _) in enumerate(scene()):
        outs = tr.update(det, f, f / 30)
        for o in outs:
            gx = int(np.argmin([abs((o.box[0] + o.box[2]) / 2 - (b[0] + b[2]) / 2) for b in scene()[f][2]]))
            seen.setdefault(gt_ids[gx], set()).add(o.track_id)
    assert all(len(v) == 1 for v in seen.values()), seen


def test_an_established_track_can_recover_a_contained_smaller_box():
    tracker = create_tracker("bytetrack", {"recover_weak_tracks": True})
    large = Detections.from_arrays([[835, 475, 995, 620]], [.85], [0], ["enemy"])
    for index in range(4):
        tracks = tracker.update(large, index, index / 30)
    identity = tracks[0].track_id
    small = Detections.from_arrays([[910, 530, 936, 579]], [.38], [0], ["enemy"])

    tracks = tracker.update(small, 4, 4 / 30)

    assert len(tracks) == 1 and tracks[0].observed
    assert tracks[0].track_id == identity


@pytest.mark.parametrize("name", ["bytetrack", "botsort"])
def test_occlusion_reacquires_same_id(name):
    tr = create_tracker(name, {"min_hits": 1, "max_lost_frames": 30, "use_gmc": False})
    ids_obj1 = set()
    for f, (det, gt_ids, _) in enumerate(scene(occlude=(20, 30))):
        for o in tr.update(det, f, f / 30):
            if o.label == "a":
                ids_obj1.add(o.track_id)
    assert len(ids_obj1) == 1
    track = tr.get_track(next(iter(ids_obj1)))
    assert track.reacquired == 1 and track.lost_events == 1
    stats = tracking_stats(tr, 60)
    assert stats.reacquired == 1 and stats.total_tracks == 2


def test_class_flicker_does_not_break_tracks():
    """Real detectors flicker between similar classes; the soft class penalty must keep the identity."""
    tr = create_tracker("bytetrack", {"min_hits": 1})
    ids = set()
    for f in range(40):
        cls = 1 if f % 7 == 3 else 0  # occasional label flip
        det = Detections.from_arrays([[10 + 3 * f, 10, 50 + 3 * f, 50]], [0.9], [cls], ["a", "b"])
        ids |= {o.track_id for o in tr.update(det, f, f / 30)}
    assert ids == {1}
    hard = create_tracker("bytetrack", {"min_hits": 1, "class_penalty": 1.0})
    hard_ids = set()
    for f in range(40):
        cls = 1 if f % 7 == 3 else 0
        det = Detections.from_arrays([[10 + 3 * f, 10, 50 + 3 * f, 50]], [0.9], [cls], ["a", "b"])
        hard_ids |= {o.track_id for o in hard.update(det, f, f / 30)}
    assert len(hard_ids) > 1  # documents why the default is soft


def test_motion_reacquisition_of_small_fast_object():
    """A 24 px object moving 6 px/frame is missed for 5 frames while turning 90 degrees. The coasting Kalman box ends
    up with zero overlap, so IoU association alone cannot re-attach it."""
    def run(radius: float) -> set[int]:
        tr = create_tracker("bytetrack", {"min_hits": 1, "reacquire_radius": radius})
        ids: set[int] = set()
        x, y = 0.0, 100.0
        for f in range(40):
            if f < 15:
                x += 6
            else:
                y += 6  # 90-degree turn during the gap
            if 15 <= f < 20:
                tr.update(Detections.empty(), f, f / 30)
                continue
            det = Detections.from_arrays([[x, y, x + 24, y + 24]], [0.9], [0], ["a"])
            ids |= {o.track_id for o in tr.update(det, f, f / 30)}
        return ids

    assert len(run(0.0)) > 1   # original ByteTrack behaviour: identity lost
    assert run(1.5) == {1}     # with motion-gated re-acquisition: same identity


def test_bytetrack_uses_low_confidence_detections():
    tr = create_tracker("bytetrack", {"min_hits": 1})
    for f in range(10):
        conf = 0.9 if f < 5 else 0.2  # object becomes uncertain (e.g. partially occluded)
        det = Detections.from_arrays([[10 + f * 3, 10, 50 + f * 3, 50]], [conf], [0], ["a"])
        outs = tr.update(det, f, f / 30)
    assert len(outs) == 1 and outs[0].track_id == 1  # still tracked thanks to the second association


@pytest.mark.parametrize("name", ["bytetrack", "botsort"])
def test_fast_motion_keeps_one_observed_track(name):
    tracker = create_tracker(name, {"use_gmc": False})
    tracker.update(Detections.empty(), 0)
    track_ids = []
    for frame, (x, score) in enumerate([(0, 0.95), (40, 0.95), (85, 0.95), (128, 0.35), (170, 0.95)], 1):
        detection = Detections.from_arrays([[x, 0, x + 30, 60]], [score], [0], ["a"])
        tracks = tracker.update(detection, frame, frame / 12)
        if frame == 1:
            assert not tracks
        else:
            assert len(tracks) == 1 and tracks[0].observed
            track_ids.append(tracks[0].track_id)
    assert len(set(track_ids)) == 1


def test_adjacent_weak_observation_can_confirm_a_pending_track():
    tracker = create_tracker("bytetrack")
    tracker.update(Detections.empty(), 0, 0)
    first = Detections.from_arrays([[100, 100, 150, 200]], [0.81], [0], ["enemy", "mate"])
    weak = Detections.from_arrays([[106, 100, 156, 200]], [0.37], [0], ["enemy", "mate"])
    assert not tracker.update(first, 1, 0.08)
    tracks = tracker.update(weak, 2, 0.16)
    assert len(tracks) == 1 and tracks[0].track_id == 1


def test_pending_track_cannot_confirm_with_a_weak_observation_of_another_class():
    tracker = create_tracker("bytetrack")
    tracker.update(Detections.empty(), 0, 0)
    first = Detections.from_arrays([[100, 100, 150, 200]], [0.81], [0], ["enemy", "mate"])
    weak = Detections.from_arrays([[106, 100, 156, 200]], [0.37], [1], ["enemy", "mate"])
    assert not tracker.update(first, 1, 0.08)
    assert not tracker.update(weak, 2, 0.16)


def test_repeated_weak_player_observations_confirm_and_reuse_a_recent_id():
    tracker = create_tracker("bytetrack", {"recover_weak_tracks": True})
    frame = np.zeros((720, 1280, 3), np.uint8)
    weak = Detections.from_arrays([[100, 100, 128, 164]], [.29], [0], ["enemy"])
    assert not tracker.update(weak, 0, 0.00, frame)
    assert not tracker.update(weak, 1, 0.04, frame)
    first, = tracker.update(weak, 2, .08, frame)
    assert first.observed and first.confidence == pytest.approx(.29)
    for f in range(3, 6):
        assert not tracker.update(Detections.empty(), f, f * .04, frame)
    assert not tracker.update(weak, 6, .30, frame)
    assert not tracker.update(weak, 7, .33, frame)
    recovered, = tracker.update(weak, 8, .36, frame)
    assert recovered.observed and recovered.track_id == first.track_id


@pytest.mark.parametrize("case", ["large box", "class change", "same timestamp", "stale interval", "disabled"])
def test_weak_evidence_does_not_confirm_without_three_eligible_frames(case):
    tracker = create_tracker("bytetrack", {"recover_weak_tracks": case != "disabled"})
    frame = np.zeros((720, 1280, 3), np.uint8)
    box = [100, 100, 145, 265] if case == "large box" else [100, 100, 128, 164]
    for f in range(3):
        label = int(case == "class change" and f == 1)
        timestamps = (0, .04, .21) if case == "stale interval" else (0, .04, .04 if case == "same timestamp" else .08)
        weak = Detections.from_arrays([box], [.30], [label], ["enemy", "mate"])
        assert not tracker.update(weak, f, timestamps[f], frame)


@pytest.mark.parametrize("same_class", [True, False])
def test_short_dropout_rescues_only_an_overlapping_weak_observation_of_the_same_class(same_class):
    tracker = create_tracker("bytetrack", {"recover_weak_tracks": True})
    frame = np.zeros((720, 1280, 3), np.uint8)
    target = Detections.from_arrays([[100, 100, 128, 164]], [.9], [0], ["enemy", "mate"])
    first, = tracker.update(target, 0, 0.00, frame)
    for f in range(1, 4):
        tracker.update(Detections.empty(), f, f * .04, frame)
    weak = Detections.from_arrays([[106, 100, 134, 164]], [.22], [int(not same_class)], ["enemy", "mate"])
    tracks = tracker.update(weak, 4, .16, frame)
    if same_class:
        assert len(tracks) == 1 and tracks[0].observed and tracks[0].track_id == first.track_id
    else:
        assert not tracks


@pytest.mark.parametrize(("companion", "min_hits", "second_confirmed"), [
    (True, 2, True), (False, 2, False), (True, 3, False),
])
def test_distinct_secondary_player_can_confirm_from_two_corroborating_frames(companion, min_hits, second_confirmed):
    tracker = create_tracker("bytetrack", {"recover_weak_tracks": True, "min_hits": min_hits})
    image = np.zeros((720, 1280, 3), np.uint8)
    primary = [[600, 120, 630, 180]] if companion else []
    confidences = [.92] if companion else []
    if companion:
        tracker.update(Detections.from_arrays(primary, confidences, [0], ["enemy"]), 0, 0.0, image)
    for frame, box, score in ((1, [200, 100, 232, 150], .28), (2, [185, 90, 255, 158], .46)):
        detections = Detections.from_arrays(primary + [box], confidences + [score], [0] * (len(primary) + 1), ["enemy"])
        outputs = tracker.update(detections, frame, frame * .05, image)
        weak_tracks = [track for track in outputs if track.confidence < .60]
        assert bool(weak_tracks) is (frame == 2 and second_confirmed)
    if second_confirmed:
        secondary = tracker.get_track(weak_tracks[0].track_id)
        assert secondary.hits == 2 and secondary.reacquire_from_observed_size


def test_two_player_reacquisition_prefers_supported_player_box_over_a_close_small_box():
    tracker = create_tracker("bytetrack", {"recover_weak_tracks": True})
    frame = np.zeros((720, 1280, 3), np.uint8)
    companion = [300, 100, 324, 160]
    first = Detections.from_arrays([[100, 100, 145, 148], companion], [.9, .9], [0, 0], ["enemy"])
    tracked, _ = tracker.update(first, 0, 0.0, frame)
    ambiguous = Detections.from_arrays(
        [[119, 112, 149, 138], [143, 100, 170, 158], companion], [.205, .42, .9], [0, 0, 0], ["enemy"],
    )
    outputs = tracker.update(ambiguous, 1, .04, frame)
    recovered = next(track for track in outputs if track.track_id == tracked.track_id)
    assert recovered.observed and recovered.confidence == pytest.approx(.42)


def test_motion_fallback_does_not_attach_a_different_size_or_weak_stale_detection():
    tracker = create_tracker("bytetrack", {"min_hits": 1})
    initial = Detections.from_arrays([[100, 100, 130, 160]], [0.95], [0], ["a"])
    old_id = tracker.update(initial, 0)[0].track_id
    tracker.update(Detections.empty(), 1)
    tracker.update(Detections.empty(), 2)
    assert not tracker.update(Detections.empty(), 3)
    weak = Detections.from_arrays(initial.xyxy, [0.35], initial.class_id, ["a"])
    assert not tracker.update(weak, 4)
    large = Detections.from_arrays([[60, 30, 170, 230]], [0.95], [0], ["a"])
    assert tracker.update(large, 5)[0].track_id != old_id


def test_velocity_estimate():
    tr = create_tracker("bytetrack", {"min_hits": 1})
    for f in range(30):
        det = Detections.from_arrays([[100 + 5 * f, 100, 140 + 5 * f, 140]], [0.9], [0], ["a"])
        outs = tr.update(det, f, f / 30.0)
    vx, vy = outs[0].velocity
    assert vx == pytest.approx(150, rel=0.15) and abs(vy) < 10  # 5 px/frame * 30 fps


def test_clear_mot_perfect_and_switch():
    gt = [[(1, [0, 0, 10, 10]), (2, [50, 50, 60, 60])] for _ in range(10)]
    perfect = [[(7, [0, 0, 10, 10]), (8, [50, 50, 60, 60])] for _ in range(10)]
    m = clear_mot(gt, perfect)
    assert m["MOTA"] == 1.0 and m["IDF1"] == 1.0 and m["ID_switches"] == 0
    switched = [[(7 if f < 5 else 9, [0, 0, 10, 10]), (8, [50, 50, 60, 60])] for f in range(10)]
    m2 = clear_mot(gt, switched)
    assert m2["ID_switches"] == 1 and m2["IDF1"] < 1.0
    missing = [[(8, [50, 50, 60, 60])] for _ in range(10)]
    m3 = clear_mot(gt, missing)
    assert m3["false_negatives"] == 10 and m3["mostly_lost"] == 1
