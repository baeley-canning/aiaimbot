"""COCO-style detection metrics computed identically for every architecture.

Each framework ships its own validator with subtly different conventions (interpolation, max detections,
confidence floors). For a fair comparison VisionLab evaluates *all* models with this single implementation:
101-point interpolated AP per class at IoU 0.50:0.05:0.95, matching by class **name** (so a COCO-pretrained
model is scored honestly - it simply finds nothing of your custom classes).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from visionlab.models.base import Detections
from visionlab.tracking.matching import iou_matrix

IOU_THRESHOLDS = np.round(np.linspace(0.5, 0.95, 10), 2)
RECALL_POINTS = np.linspace(0.0, 1.0, 101)


@dataclass
class GroundTruth:
    boxes: np.ndarray  # (N, 4) xyxy
    labels: list[str]


@dataclass
class EvalResult:
    map50: float
    map50_95: float
    map75: float
    precision: float
    recall: float
    f1: float
    conf_threshold: float
    n_images: int
    n_gt: int
    n_pred: int
    per_class: dict[str, dict[str, float]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _ap(tp: np.ndarray, scores: np.ndarray, n_gt: int) -> float:
    if n_gt == 0:
        return float("nan")
    if len(tp) == 0:
        return 0.0
    order = np.argsort(-scores, kind="stable")
    tp = tp[order]
    ctp = np.cumsum(tp)
    cfp = np.cumsum(1 - tp)
    recall = ctp / n_gt
    precision = ctp / np.maximum(ctp + cfp, 1e-12)
    # precision envelope
    for i in range(len(precision) - 2, -1, -1):
        precision[i] = max(precision[i], precision[i + 1])
    idx = np.searchsorted(recall, RECALL_POINTS, side="left")
    sampled = np.where(idx < len(precision), precision[np.minimum(idx, len(precision) - 1)], 0.0)
    return float(np.mean(sampled))


def _match(pred_boxes: np.ndarray, pred_scores: np.ndarray, gt_boxes: np.ndarray, thr: float) -> np.ndarray:
    """Greedy COCO matching for one image/class. Returns TP flags aligned with pred order given."""
    tp = np.zeros(len(pred_boxes))
    if len(pred_boxes) == 0 or len(gt_boxes) == 0:
        return tp
    order = np.argsort(-pred_scores, kind="stable")
    ious = iou_matrix(pred_boxes, gt_boxes)
    taken = np.zeros(len(gt_boxes), bool)
    for i in order:
        cand = np.where(~taken, ious[i], -1.0)
        j = int(np.argmax(cand))
        if cand[j] >= thr:
            taken[j] = True
            tp[i] = 1.0
    return tp


def evaluate(gts: list[GroundTruth], preds: list[Detections], class_names: list[str] | None = None,
             conf_threshold: float = 0.25) -> EvalResult:
    if len(gts) != len(preds):
        raise ValueError("gts and preds must have equal length")
    norm = lambda s: s.strip().lower()  # noqa: E731
    names = sorted({norm(lb) for g in gts for lb in g.labels} | {norm(c) for c in (class_names or [])})
    per_class: dict[str, dict[str, float]] = {}
    ap_table = np.full((len(names), len(IOU_THRESHOLDS)), np.nan)
    for ci, cname in enumerate(names):
        n_gt = 0
        all_tp = [[] for _ in IOU_THRESHOLDS]
        all_scores: list[np.ndarray] = []
        for g, p in zip(gts, preds, strict=True):
            gmask = np.array([norm(lb) == cname for lb in g.labels], bool)
            gboxes = g.boxes[gmask] if len(g.labels) else np.zeros((0, 4))
            n_gt += int(gmask.sum())
            pmask = np.array([norm(lb) == cname for lb in p.labels], bool) if len(p) else np.zeros(0, bool)
            pboxes, pscores = p.xyxy[pmask], p.confidence[pmask]
            all_scores.append(pscores)
            for ti, thr in enumerate(IOU_THRESHOLDS):
                all_tp[ti].append(_match(pboxes, pscores, gboxes, float(thr)))
        scores = np.concatenate(all_scores) if all_scores else np.zeros(0)
        for ti in range(len(IOU_THRESHOLDS)):
            ap_table[ci, ti] = _ap(np.concatenate(all_tp[ti]) if all_tp[ti] else np.zeros(0), scores, n_gt)
        if n_gt:
            per_class[cname] = {"ap50": round(float(ap_table[ci, 0]), 4),
                                "ap50_95": round(float(np.nanmean(ap_table[ci])), 4), "gt": n_gt,
                                "pred": int(len(scores))}
    valid = ~np.isnan(ap_table[:, 0])
    map50 = float(np.mean(ap_table[valid, 0])) if valid.any() else 0.0
    map75 = float(np.mean(ap_table[valid, 5])) if valid.any() else 0.0
    map50_95 = float(np.mean(ap_table[valid])) if valid.any() else 0.0

    # operating point: precision / recall at the confidence threshold, IoU 0.5, class-aware, micro-averaged
    tp_total = fp_total = 0
    n_gt_total = sum(len(g.labels) for g in gts)
    for g, p in zip(gts, preds, strict=True):
        p_conf = p.filter(min_conf=conf_threshold)
        for cname in {norm(lb) for lb in p_conf.labels}:
            pmask = np.array([norm(lb) == cname for lb in p_conf.labels], bool)
            gmask = np.array([norm(lb) == cname for lb in g.labels], bool) if g.labels else np.zeros(0, bool)
            tp = _match(p_conf.xyxy[pmask], p_conf.confidence[pmask], g.boxes[gmask] if gmask.size else np.zeros((0, 4)), 0.5)
            tp_total += int(tp.sum())
            fp_total += int(len(tp) - tp.sum())
    precision = tp_total / max(1, tp_total + fp_total)
    recall = tp_total / max(1, n_gt_total)
    f1 = 2 * precision * recall / max(1e-12, precision + recall)
    return EvalResult(round(map50, 4), round(map50_95, 4), round(map75, 4), round(precision, 4), round(recall, 4),
                      round(f1, 4), conf_threshold, len(gts), n_gt_total, int(sum(len(p) for p in preds)), per_class)
