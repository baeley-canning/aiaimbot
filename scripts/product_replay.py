"""Measure one-to-one player coverage and track continuity on the local recordings."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

import av
import numpy as np

from visionlab.inference.crowded_frames import SOURCE_SIZE
from visionlab.integrations.sdk import Perception
from visionlab.models.manager import ModelSpec, pretrained_specs
from visionlab.tracking.matching import linear_assignment

SUITE = Path(__file__).resolve().parents[1] / "resources" / "apex" / "replay_suite.json"


def assign_points(boxes: np.ndarray, marks: np.ndarray) -> list[tuple[int, int]]:
    boxes = np.asarray(boxes).reshape(-1, 4)
    marks = np.asarray(marks).reshape(-1, 2)
    sizes = np.maximum(boxes[:, 2:] - boxes[:, :2], 1)
    centers = (boxes[:, :2] + boxes[:, 2:]) / 2
    offset = marks[:, None, :] - centers
    inside = (np.abs(offset) <= sizes / 2).all(axis=2)
    distance = np.linalg.norm(offset, axis=2) / np.maximum(1, np.linalg.norm(sizes, axis=1))
    matches, _, _ = linear_assignment(np.where(inside, distance, np.inf), 1.0)
    return matches


def score_scene(model: Perception, path: Path, scene: dict, *, details: bool = False) -> dict:
    model.reset()
    players = {int(key): val for key, val in scene.get("players", {}).items()}
    props = {int(key): val for key, val in scene.get("props", {}).items()}
    empty_frames = set(scene.get("empty_frames", []))
    marked_times = players.keys() | props.keys() | empty_frames
    total = sum(len(frame) for frame in players.values())
    detected = tracker_inputs = tracked = false_tracks = empty_tracks = both = pair_frames = detail_passes = 0
    ids: dict[str, Counter] = defaultdict(Counter)
    missed_in_a_row: Counter[str] = Counter()
    first_mark_ms: dict[str, int] = {}
    first_match_ms: dict[str, int] = {}
    misses_before_first_match = misses_after_first_match = 0
    longest_gap = 0
    center_errors = []
    frame_marks = {}
    timings = []
    seen = set()
    left, top, right, bottom = scene["crop"]
    origin = np.array([left, top])
    scale = np.array([right - left, bottom - top]) / scene["preview"]
    end = max(marked_times)
    with av.open(str(path)) as clip:
        stream = clip.streams.video[0]
        clip.seek(int(scene["start"] / stream.time_base), stream=stream)
        for frame in clip.decode(video=0):
            if frame.time < scene["start"]:
                continue
            index = round(frame.time * 1000)
            if index > end:
                break
            image = frame.to_ndarray(format="bgr24")
            start = time.perf_counter()
            result = model.process(image, frame.time)
            detail_passes += int(result.detail_pass)
            timings.append((time.perf_counter() - start) * 1000)
            if index not in marked_times:
                continue
            seen.add(index)
            if index in empty_frames:
                empty_tracks += len(result.tracks)
            marks = players.get(index, {})
            points = np.asarray(list(marks.values())).reshape(-1, 2) * scale + origin
            candidates = result.detections.filter(labels={"enemy"})
            observed = [track for track in result.tracks if track.observed and track.label == "enemy"]
            boxes = np.array([track.box for track in observed]).reshape(-1, 4)
            input_hits = dict(assign_points(candidates.xyxy, points))
            detected += len(assign_points(candidates.filter(min_conf=.25).xyxy, points))
            tracker_inputs += len(input_hits)
            matches = assign_points(boxes, points)
            tracked += len(matches)
            if len(marks) > 1:
                pair_frames += 1
                both += len(matches) == len(marks)
            names = list(marks)
            matched_players = {i for i, _ in matches}
            for i, name in enumerate(names):
                first_mark_ms.setdefault(name, index)
                if i in matched_players:
                    first_match_ms.setdefault(name, index)
                    missed_in_a_row[name] = 0
                    continue
                if name in first_match_ms:
                    misses_after_first_match += 1
                else:
                    misses_before_first_match += 1
                missed_in_a_row[name] += 1
                longest_gap = max(longest_gap, missed_in_a_row[name])
            for i, j in matches:
                ids[names[i]][observed[j].track_id] += 1
                box = boxes[j]
                center_errors.append(float(np.linalg.norm((box[:2] + box[2:]) / 2 - points[i])))
            if details and marks:
                track_hits = dict(matches)
                frame_marks[index] = {
                    name: {
                        "input_confidence": round(float(candidates.confidence[input_hits[i]]), 4) if i in input_hits else None,
                        "track_id": observed[track_hits[i]].track_id if i in track_hits else None,
                    }
                    for i, name in enumerate(names)
                }
            used = {j for _, j in matches}
            prop_points = np.asarray(props.get(index, [])).reshape(-1, 2) * scale + origin
            other_boxes = [box for j, box in enumerate(boxes) if j not in used]
            false_tracks += len(assign_points(other_boxes, prop_points))
    if seen != marked_times:
        raise ValueError(f"Missing marked timestamps in {path.name}: {sorted(marked_times - seen)}")
    summary = {
        "visible_marks": total, "marked_players": len({name for frame in players.values() for name in frame}),
        "detected": detected, "tracker_input_marks": tracker_inputs, "tracked": tracked,
        "prop_marks": sum(len(frame) for frame in props.values()), "false_tracks_on_props": false_tracks,
        "empty_frames": len(empty_frames), "tracks_on_empty_frames": empty_tracks,
        "multi_player_frames": pair_frames, "all_players_tracked": both,
        "detail_passes": detail_passes,
        "misses_before_first_match": misses_before_first_match,
        "misses_after_first_match": misses_after_first_match,
        "first_match_delay_ms": {name: first_match_ms[name] - first if name in first_match_ms else None
                                 for name, first in first_mark_ms.items()},
        "longest_gap_in_marked_observations": longest_gap,
        "matched_center_error_px_median_p95": (
            np.round(np.percentile(center_errors, (50, 95)), 1).tolist() if center_errors else None
        ),
        "track_ids": {name: dict(counts) for name, counts in ids.items()},
        "processing_ms_median_p95": np.round(np.percentile(timings[3:] or timings, (50, 95)), 1).tolist(),
    }
    if details:
        summary["frame_marks"] = frame_marks
    return summary


def replay_gates(report: dict) -> dict[str, bool]:
    encounters = [values for name, values in report.items() if name.startswith("holdout") and values["visible_marks"]]
    marked = sum(values["visible_marks"] for values in encounters)
    tracked = sum(values["tracked"] for values in encounters)
    consistent = sum(len(v["track_ids"]) == v.get("marked_players", 2 if v["multi_player_frames"] else 1)
                     and len({next(iter(ids)) for ids in v["track_ids"].values() if len(ids) == 1}) == len(v["track_ids"])
                     for v in encounters)
    crossings = [v for v in report.values() if v["multi_player_frames"]]
    pairs = sum(v["multi_player_frames"] for v in crossings)
    complete_pairs = sum(v["all_players_tracked"] for v in crossings)
    stable_ids = True
    for crossing in crossings:
        identities = [next(iter(ids)) for ids in crossing["track_ids"].values() if len(ids) == 1]
        stable_ids &= len(set(identities)) == len(crossing["track_ids"]) >= 2
    return {
        "holdout_coverage": marked > 0 and tracked >= 0.90 * marked,
        "holdout_id_continuity": bool(encounters) and consistent >= 0.90 * len(encounters),
        "two_player_continuity": pairs > 0 and complete_pairs >= 0.90 * pairs and stable_ids,
        "known_false_targets": (
            any(v["prop_marks"] for v in report.values()) and any(v["empty_frames"] for v in report.values())
            and all(v["false_tracks_on_props"] == 0 and v["tracks_on_empty_frames"] == 0 for v in report.values())
        ),
    }


def evaluate(specs: list[ModelSpec], recordings: Path, suite: Path = SUITE, *, details: bool = False,
             input_size: int | None = None) -> dict:
    scenes = json.loads(suite.read_text(encoding="utf-8"))
    files = {scene["file"]: scene["sha256"] for scene in scenes.values()}
    for name, expected in files.items():
        with (recordings / name).open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != expected:
                raise ValueError(f"{name} differs from the annotated recording")
    report = {}
    for spec in specs:
        # The normal tracking pipeline receives the same .10 confidence floor. Retain that
        # input in the report and apply the preview threshold when counting display detections.
        model = Perception.from_spec(spec, tracker="bytetrack", predictor=None, conf=.10, imgsz=input_size)
        try:
            model.pipeline.warmup(SOURCE_SIZE if model.pipeline.refinement else None)
            data = report[spec.display_name] = {}
            for name, scene in scenes.items():
                metrics = score_scene(model, recordings / scene["file"], scene, details=details)
                data[name] = metrics
                print(spec.display_name, name, json.dumps({k: v for k, v in metrics.items() if k != "frame_marks"}),
                      flush=True)
        finally:
            model.close()
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recordings", type=Path, default=Path.home())
    parser.add_argument("--suite", type=Path, default=SUITE, help="Manifest of verified recordings and marks")
    parser.add_argument("--model", metavar="MODEL", help="Evaluate only the preset whose name ends with MODEL")
    parser.add_argument("--input-size", type=int, metavar="PIXELS", help="Override the detector input size for replay")
    parser.add_argument("--candidate", type=Path, help="Local checkpoint to compare with the bundled presets")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--details", action="store_true", help="Include per-player frame diagnostics in the report")
    parser.add_argument("--require", metavar="MODEL", help="Exit unsuccessfully if this model fails a replay gate")
    args = parser.parse_args()
    if args.input_size is not None and args.input_size <= 0:
        parser.error("--input-size must be positive")
    specs = [spec for spec in pretrained_specs() if spec.filter_apex_minimap]
    if args.candidate:
        specs.append(replace(specs[0], name="Candidate", weights=str(args.candidate.resolve())))
    if args.model:
        specs = [spec for spec in specs if spec.display_name.endswith(args.model)]
        if len(specs) != 1:
            parser.error("--model must uniquely identify a preset")
    report = evaluate(specs, args.recordings, args.suite, details=args.details, input_size=args.input_size)
    if args.report:
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.require:
        matches = [result for name, result in report.items() if name.endswith(args.require)]
        if len(matches) != 1:
            parser.error("--require must uniquely identify one evaluated model")
        gates = replay_gates(matches[0])
        print(json.dumps(gates, indent=2))
        if not all(gates.values()):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
