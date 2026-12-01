"""Fair tracker comparison: detect once per frame, feed the *same* detections to every tracker.

If ``<video>.gt.json`` exists (written by the example generator or exported from your own game's ground-truth
feed), CLEAR-MOT / IDF1 against ground truth are reported too.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import cv2

from visionlab.models.base import DetectorAdapter
from visionlab.tracking.metrics import clear_mot, tracking_stats
from visionlab.tracking.registry import create_tracker


def load_ground_truth(video_path: str | Path) -> list[list[tuple[int, list[float]]]] | None:
    gt_file = Path(video_path).with_suffix(".gt.json")
    if not gt_file.exists():
        return None
    data = json.loads(gt_file.read_text(encoding="utf-8"))
    return [[(int(o[0]), list(o[2])) for o in frame] for frame in data["frames"]]


def compare_trackers(adapter: DetectorAdapter, video_path: str, tracker_keys: list[str], tracker_config: dict[str, Any] | None = None,
                     det_conf: float = 0.1, max_frames: int = 1000, prompt: str | None = None,
                     progress: Any = None, cancelled: Any = None) -> list[dict[str, Any]]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or max_frames)
    n_total = min(total, max_frames)
    trackers = {k: create_tracker(k, tracker_config) for k in tracker_keys}
    outputs: dict[str, list[list[tuple[int, list[float]]]]] = {k: [] for k in tracker_keys}
    timing: dict[str, float] = {k: 0.0 for k in tracker_keys}
    det_ms = 0.0
    f = 0
    try:
        while f < max_frames:
            if cancelled and cancelled():
                break
            ok, img = cap.read()
            if not ok:
                break
            t0 = time.perf_counter()
            dets = adapter.predict(img, conf=det_conf, prompt=prompt)
            det_ms += (time.perf_counter() - t0) * 1000
            for k, tr in trackers.items():
                t1 = time.perf_counter()
                outs = tr.update(dets, f, f / fps, img)
                timing[k] += (time.perf_counter() - t1) * 1000
                outputs[k].append([(o.track_id, [float(v) for v in o.box]) for o in outs])
            f += 1
            if progress and f % 10 == 0:
                progress(f, n_total, f"frame {f}")
    finally:
        cap.release()
    gt = load_ground_truth(video_path)
    if gt is not None:
        gt = gt[:f]
    rows = []
    for k, tr in trackers.items():
        st = tracking_stats(tr, f).to_dict()
        st.pop("per_track", None)
        row: dict[str, Any] = {"tracker": k, "frames": f, "tracker_ms_per_frame": round(timing[k] / max(1, f), 3),
                               "detector_ms_per_frame": round(det_ms / max(1, f), 2), **st}
        if gt is not None and len(gt) == len(outputs[k]):
            row.update(clear_mot(gt, outputs[k]))
            row["ground_truth"] = True
        else:
            row["ground_truth"] = False
        rows.append(row)
    return rows
