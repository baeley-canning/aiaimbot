"""AI-assisted annotation.

A model (open-vocabulary like Grounding DINO / Florence-2, or any trained detector) proposes boxes that are
stored as **unverified suggestions** (``verified = 0``, ``source = 'ai:<model>'``). Images with suggestions get
status ``review`` and are excluded from training until a human approves, rejects or edits every suggestion
in the Annotation Studio. Uncertain AI output is never silently treated as ground truth.

Quality checks applied before a suggestion is stored:
* confidence threshold (models without scores, e.g. Florence-2, are flagged ``confidence = NULL``)
* duplicate suppression against existing annotations (any class) and between prompts (class-agnostic NMS)
* plausible box size (relative area bounds) and aspect ratio
* maximum suggestions per image
"""
from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from visionlab.core.project import Annotation, Project
from visionlab.models.base import Capability, DetectorAdapter, Detections
from visionlab.tracking.matching import iou_matrix

log = logging.getLogger(__name__)


@dataclass
class PromptMapping:
    phrase: str      # text given to the model, e.g. "human character wearing armour"
    class_id: int    # project class the resulting boxes are assigned to


@dataclass
class AssistConfig:
    mappings: list[PromptMapping] = field(default_factory=list)  # open-vocab models
    label_map: dict[str, int] = field(default_factory=dict)      # closed-set: model label -> project class id
    conf: float = 0.3
    dup_iou_existing: float = 0.6
    nms_iou: float = 0.7
    min_area_frac: float = 0.0001
    max_area_frac: float = 0.9
    max_aspect: float = 15.0
    max_per_image: int = 50
    skip_images_with_annotations: bool = False
    replace_pending_suggestions: bool = True


@dataclass
class AssistReport:
    images: int = 0
    suggestions: int = 0
    removed_duplicates: int = 0
    removed_size: int = 0
    removed_cap: int = 0
    per_class: Counter[str] = field(default_factory=Counter)
    errors: list[str] = field(default_factory=list)

    def summary(self) -> str:
        cls = ", ".join(f"{k}: {v}" for k, v in self.per_class.most_common())
        return (f"{self.suggestions} suggestions on {self.images} images ({cls or 'none'}); filtered "
                f"{self.removed_duplicates} duplicates, {self.removed_size} implausible sizes, {self.removed_cap} over cap")


def _class_agnostic_nms(det: Detections, iou: float) -> np.ndarray:
    """Indices (sorted) of boxes kept by class-agnostic NMS."""
    if len(det) <= 1:
        return np.arange(len(det))
    order = np.argsort(-det.confidence)
    ious = iou_matrix(det.xyxy, det.xyxy)
    keep: list[int] = []
    suppressed = np.zeros(len(det), bool)
    for i in order:
        if suppressed[i]:
            continue
        keep.append(int(i))
        suppressed |= ious[i] >= iou
    return np.array(sorted(keep), dtype=int)


def suggest_for_image(project: Project, adapter: DetectorAdapter, image_id: int, cfg: AssistConfig,
                      report: AssistReport) -> list[Annotation]:
    rec = project.get_image(image_id)
    if rec is None:
        return []
    img = project.load_image(rec)
    if img is None:
        report.errors.append(f"could not read {rec.file_name}")
        return []
    open_vocab = adapter.info.has(Capability.OPEN_VOCAB)
    has_scores = getattr(adapter, "provides_scores", True)
    if open_vocab:
        if not cfg.mappings:
            raise ValueError("Open-vocabulary models need at least one text prompt mapped to a class")
        prompt = ". ".join(m.phrase for m in cfg.mappings)
        det = adapter.predict(img, conf=cfg.conf, iou=cfg.nms_iou, prompt=prompt)
        phrase_to_class = {m.phrase.strip().lower(): m.class_id for m in cfg.mappings}
        class_ids = [phrase_to_class.get(lb.strip().lower()) for lb in det.labels]
    else:
        det = adapter.predict(img, conf=cfg.conf, iou=cfg.nms_iou)
        lm = {k.lower(): v for k, v in cfg.label_map.items()}
        class_ids = [lm.get(lb.lower()) for lb in det.labels]
    keep_mask = np.array([c is not None for c in class_ids], bool) if len(det) else np.zeros(0, bool)
    det = det.select(keep_mask)
    class_ids = [c for c in class_ids if c is not None]
    if len(det) == 0:
        return []
    # implausible sizes
    area = (det.xyxy[:, 2] - det.xyxy[:, 0]) * (det.xyxy[:, 3] - det.xyxy[:, 1]) / float(rec.width * rec.height)
    w = np.maximum(det.xyxy[:, 2] - det.xyxy[:, 0], 1e-6)
    h = np.maximum(det.xyxy[:, 3] - det.xyxy[:, 1], 1e-6)
    aspect = np.maximum(w / h, h / w)
    ok = (area >= cfg.min_area_frac) & (area <= cfg.max_area_frac) & (aspect <= cfg.max_aspect)
    report.removed_size += int((~ok).sum())
    det = det.select(ok)
    class_ids = [c for c, k in zip(class_ids, ok, strict=True) if k]
    # cross-prompt duplicates
    keep_idx = _class_agnostic_nms(det, cfg.nms_iou)
    if len(keep_idx) < len(det):
        report.removed_duplicates += len(det) - len(keep_idx)
        class_ids = [class_ids[i] for i in keep_idx]
        det = det.select(keep_idx)
    # duplicates of existing human annotations
    existing = [a for a in project.get_annotations(image_id) if a.verified]
    if existing and len(det):
        ex = np.array([[a.x, a.y, a.x + a.w, a.y + a.h] for a in existing])
        dup = iou_matrix(det.xyxy, ex).max(axis=1) >= cfg.dup_iou_existing
        report.removed_duplicates += int(dup.sum())
        det = det.select(~dup)
        class_ids = [c for c, d in zip(class_ids, dup, strict=True) if not d]
    # cap
    if len(det) > cfg.max_per_image:
        order = np.argsort(-det.confidence)[: cfg.max_per_image]
        report.removed_cap += len(det) - cfg.max_per_image
        class_ids = [class_ids[i] for i in order]
        det = det.select(order)
    src = f"ai:{adapter.info.key}/{adapter.variant or 'custom'}"
    names = {c.id: c.name for c in project.list_classes()}
    out = []
    for i in range(len(det)):
        x1, y1, x2, y2 = (float(v) for v in det.xyxy[i])
        x1, y1 = max(0.0, x1), max(0.0, y1)
        x2, y2 = min(float(rec.width), x2), min(float(rec.height), y2)
        out.append(Annotation(image_id, class_ids[i], x1, y1, x2 - x1, y2 - y1, source=src,
                              confidence=float(det.confidence[i]) if has_scores else None, verified=False))
        report.per_class[names.get(class_ids[i], "?")] += 1
    return out


def run_assist(project: Project, adapter: DetectorAdapter, image_ids: list[int], cfg: AssistConfig,
               progress: Callable[[int, int, str], None] | None = None,
               cancelled: Callable[[], bool] | None = None) -> AssistReport:
    report = AssistReport()
    for n, image_id in enumerate(image_ids):
        if cancelled and cancelled():
            break
        try:
            if cfg.skip_images_with_annotations and any(a.verified for a in project.get_annotations(image_id)):
                continue
            if cfg.replace_pending_suggestions:
                for a in project.get_annotations(image_id):
                    if not a.verified and a.source.startswith("ai:") and a.id is not None:
                        project.delete_annotation(a.id)
            anns = suggest_for_image(project, adapter, image_id, cfg, report)
            if anns:
                project.add_annotations(anns)
                report.suggestions += len(anns)
            report.images += 1
        except Exception as exc:
            log.exception("assist failed on image %s", image_id)
            report.errors.append(f"image {image_id}: {exc}")
        if progress:
            progress(n + 1, len(image_ids), f"{report.suggestions} suggestions")
    project.log("annotation.ai_assist", {"model": adapter.info.key, "images": report.images,
                                         "suggestions": report.suggestions})
    return report


def review_queue(project: Project) -> list[int]:
    return [im.id for im in project.list_images(status="review")]


def suggestion_stats(project: Project) -> dict[str, Any]:
    rows = project.db.query(
        "SELECT source, COUNT(*), AVG(confidence) FROM annotations WHERE verified=0 GROUP BY source"
    )
    return {r[0]: {"count": int(r[1]), "mean_conf": (round(float(r[2]), 3) if r[2] is not None else None)} for r in rows}
