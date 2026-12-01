"""Tracking statistics (no ground truth needed) and CLEAR-MOT / IDF1 evaluation against ground truth."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

from visionlab.tracking.base import BaseTracker, TrackingStats
from visionlab.tracking.matching import iou_matrix

FrameBoxes = Sequence[tuple[int, Sequence[float]]]  # [(object_id, xyxy), ...] for one frame


def tracking_stats(tracker: BaseTracker, frames: int, short_threshold: int = 5) -> TrackingStats:
    tracks = tracker.all_tracks()
    summaries = [t.summary(tracker.frame_dt) for t in tracks]
    durations_s = [s["duration_s"] for s in summaries]
    durations_f = [s["duration_frames"] for s in summaries]
    coverage = [s["coverage"] for s in summaries]
    lost = sum(s["lost_events"] for s in summaries)
    reacq = sum(s["reacquired"] for s in summaries)
    short = sum(1 for d in durations_f if d < short_threshold)
    n = len(tracks)
    # stability: long, well-covered tracks with few interruptions -> 1.0; many fragments -> 0
    frag_penalty = (lost - reacq) / max(1, n)
    stability = float(np.clip(np.mean(coverage) * (1 - short / max(1, n)) * (1 - 0.5 * np.clip(frag_penalty, 0, 1)), 0, 1)) if n else 0.0
    return TrackingStats(
        tracker=tracker.name, frames=frames, total_tracks=n,
        active_tracks=sum(1 for t in tracker.tracks if t.is_active),
        mean_duration_s=round(float(np.mean(durations_s)), 3) if n else 0.0,
        median_duration_frames=float(np.median(durations_f)) if n else 0.0,
        lost_events=lost, reacquired=reacq, short_tracks=short,
        potential_id_switches=tracker.potential_id_switches,
        mean_coverage=round(float(np.mean(coverage)), 3) if n else 0.0,
        stability=round(stability, 3), per_track=summaries,
    )


def clear_mot(gt_frames: Sequence[FrameBoxes], pred_frames: Sequence[FrameBoxes], iou_thresh: float = 0.5) -> dict[str, float]:
    """CLEAR-MOT (MOTA/MOTP/ID switches/fragmentation) and identity metrics (IDF1/IDP/IDR).

    ``gt_frames[k]`` and ``pred_frames[k]`` list ``(id, xyxy)`` pairs for frame ``k``.
    """
    if len(gt_frames) != len(pred_frames):
        raise ValueError("gt_frames and pred_frames must have the same length")
    last_match: dict[int, int] = {}  # gt id -> pred id (most recent match ever)
    prev_frame_match: dict[int, int] = {}
    tp = fp = fn = idsw = frag = 0
    iou_sum = 0.0
    total_gt = total_pred = 0
    gt_tracked_frames: dict[int, int] = defaultdict(int)
    gt_total_frames: dict[int, int] = defaultdict(int)
    was_tracked: dict[int, bool] = {}
    pair_counts: dict[tuple[int, int], int] = defaultdict(int)
    gt_det_count: dict[int, int] = defaultdict(int)
    pred_det_count: dict[int, int] = defaultdict(int)

    for gts, preds in zip(gt_frames, pred_frames, strict=True):
        g_ids = [g for g, _ in gts]
        p_ids = [p for p, _ in preds]
        g_boxes = np.array([b for _, b in gts], dtype=np.float64).reshape(-1, 4)
        p_boxes = np.array([b for _, b in preds], dtype=np.float64).reshape(-1, 4)
        total_gt += len(g_ids)
        total_pred += len(p_ids)
        for g in g_ids:
            gt_total_frames[g] += 1
            gt_det_count[g] += 1
        for p in p_ids:
            pred_det_count[p] += 1
        ious = iou_matrix(g_boxes, p_boxes)
        # identity counts for IDF1 (all pairs above threshold)
        for gi, pi in zip(*np.nonzero(ious >= iou_thresh), strict=True):
            pair_counts[(g_ids[gi], p_ids[pi])] += 1

        matches: dict[int, int] = {}
        # keep previous correspondences when still valid
        for gi, g in enumerate(g_ids):
            p_prev = prev_frame_match.get(g)
            if p_prev is not None and p_prev in p_ids:
                pi = p_ids.index(p_prev)
                if ious[gi, pi] >= iou_thresh and pi not in matches.values():
                    matches[gi] = pi
        free_g = [i for i in range(len(g_ids)) if i not in matches]
        free_p = [j for j in range(len(p_ids)) if j not in matches.values()]
        if free_g and free_p:
            sub = 1.0 - ious[np.ix_(free_g, free_p)]
            rows, cols = linear_sum_assignment(sub)
            for r, c in zip(rows, cols, strict=True):
                if sub[r, c] <= 1.0 - iou_thresh:
                    matches[free_g[r]] = free_p[c]
        cur_match: dict[int, int] = {}
        for gi, pi in matches.items():
            g, p = g_ids[gi], p_ids[pi]
            if g in last_match and last_match[g] != p:
                idsw += 1
            if g in was_tracked and not was_tracked[g]:
                frag += 1
            last_match[g] = p
            cur_match[g] = p
            iou_sum += ious[gi, pi]
            gt_tracked_frames[g] += 1
        for g in g_ids:
            tracked = g in cur_match
            if g in was_tracked or tracked:
                was_tracked[g] = tracked
        tp += len(matches)
        fn += len(g_ids) - len(matches)
        fp += len(p_ids) - len(matches)
        prev_frame_match = cur_match

    # IDF1: one-to-one assignment between gt and predicted identities maximising co-occurrence
    g_list = sorted(gt_det_count)
    p_list = sorted(pred_det_count)
    idtp = 0
    if g_list and p_list:
        m = np.zeros((len(g_list), len(p_list)))
        gi_of = {g: i for i, g in enumerate(g_list)}
        pi_of = {p: j for j, p in enumerate(p_list)}
        for (g, p), c in pair_counts.items():
            m[gi_of[g], pi_of[p]] = c
        r, c = linear_sum_assignment(-m)
        idtp = int(m[r, c].sum())
    ratios = [gt_tracked_frames[g] / gt_total_frames[g] for g in gt_total_frames]
    return {
        "MOTA": round(1.0 - (fn + fp + idsw) / max(1, total_gt), 4),
        "MOTP_IoU": round(iou_sum / max(1, tp), 4),
        "IDF1": round(2 * idtp / max(1, total_gt + total_pred), 4),
        "IDP": round(idtp / max(1, total_pred), 4),
        "IDR": round(idtp / max(1, total_gt), 4),
        "ID_switches": idsw,
        "fragmentations": frag,
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "gt_objects": len(gt_total_frames),
        "mostly_tracked": sum(1 for x in ratios if x >= 0.8),
        "mostly_lost": sum(1 for x in ratios if x < 0.2),
    }
