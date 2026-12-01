import numpy as np

from scripts.product_replay import assign_points, replay_gates


def test_overlapping_players_need_distinct_tracks_to_count():
    players = np.array([[24, 20], [29, 20]])
    one_box = [[12, 10, 40, 33]]
    assert len(assign_points(one_box, players)) == 1
    assert assign_points([[12, 10, 25, 32], [26, 10, 40, 32]], players) == [(0, 0), (1, 1)]
    assert not assign_points([], players)
    assert not assign_points(one_box, [])


def test_replay_gates_reject_a_shared_id_and_false_results_screen_track():
    def scene(*, visible=0, tracked=0, ids=None):
        return {
            "visible_marks": visible, "tracked": tracked, "track_ids": ids or {},
            "false_tracks_on_props": 0, "tracks_on_empty_frames": 0,
            "prop_marks": 0, "empty_frames": 0,
            "multi_player_frames": 0, "all_players_tracked": 0,
        }

    holdout = scene(visible=10, tracked=9, ids={"player": {"1": 9}})
    crossing = scene(visible=20, tracked=20, ids={"left": {"1": 10}, "right": {"2": 10}})
    crossing.update(multi_player_frames=10, all_players_tracked=10, prop_marks=1)
    results = scene()
    results["empty_frames"] = 1
    report = {"holdout player": holdout, "two-player fight": crossing, "results screen": results}
    assert all(replay_gates(report).values())

    crossing["track_ids"]["right"] = {"1": 10}
    results["tracks_on_empty_frames"] = 1
    assert replay_gates(report) == {
        "holdout_coverage": True,
        "holdout_id_continuity": True,
        "two_player_continuity": False,
        "known_false_targets": False,
    }


def test_replay_gates_require_negative_and_crossing_samples():
    report = {"holdout clean solo": {"visible_marks": 3, "tracked": 3, "track_ids": {"p": {"1": 3}},
                                    "multi_player_frames": 0, "prop_marks": 0, "empty_frames": 0}}
    assert replay_gates(report) == {
        "holdout_coverage": True,
        "holdout_id_continuity": True,
        "two_player_continuity": False,
        "known_false_targets": False,
    }
