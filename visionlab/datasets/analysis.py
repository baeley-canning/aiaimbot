"""Dataset statistics, near-duplicate detection, splitting and annotation validation."""
from __future__ import annotations

import random
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from visionlab.core.project import Annotation, Project, hamming


# ---------------------------------------------------------------------------------------------- statistics
def dataset_statistics(project: Project) -> dict[str, Any]:
    images = project.list_images()
    anns = project.all_annotations()
    classes = project.list_classes()
    names = {c.id: c.name for c in classes}
    per_class_boxes: Counter[str] = Counter()
    per_class_images: dict[str, set[int]] = defaultdict(set)
    per_split_boxes: dict[str, Counter[str]] = defaultdict(Counter)
    rel_areas: list[float] = []
    aspect: list[float] = []
    boxes_per_image: list[int] = []
    split_of = {im.id: im.split for im in images}
    size_of = {im.id: (im.width, im.height) for im in images}
    for image_id, lst in anns.items():
        boxes_per_image.append(len(lst))
        w_img, h_img = size_of.get(image_id, (1, 1))
        for a in lst:
            name = names.get(a.class_id, "?")
            per_class_boxes[name] += 1
            per_class_images[name].add(image_id)
            per_split_boxes[split_of.get(image_id, "unassigned")][name] += 1
            rel_areas.append((a.w * a.h) / max(1.0, w_img * h_img))
            aspect.append(a.w / max(1e-6, a.h))
    resolutions = Counter(f"{im.width}x{im.height}" for im in images)
    return {
        "images": len(images),
        "annotations": sum(per_class_boxes.values()),
        "status": project.image_status_counts(),
        "splits": project.split_counts(),
        "class_boxes": {c.name: per_class_boxes.get(c.name, 0) for c in classes},
        "class_images": {c.name: len(per_class_images.get(c.name, ())) for c in classes},
        "split_class_boxes": {k: dict(v) for k, v in per_split_boxes.items()},
        "box_rel_area": rel_areas,
        "box_aspect": aspect,
        "boxes_per_image_mean": float(np.mean(boxes_per_image)) if boxes_per_image else 0.0,
        "small_boxes": int(sum(1 for a in rel_areas if a < 0.001)),
        "top_resolutions": resolutions.most_common(5),
        "unverified": int(project.db.scalar("SELECT COUNT(*) FROM annotations WHERE verified=0") or 0),
    }


# ---------------------------------------------------------------------------------------------- duplicates
def find_near_duplicates(project: Project, max_distance: int = 5) -> list[list[int]]:
    """Group images whose perceptual hashes differ by at most ``max_distance`` bits.

    O(n^2) over 64-bit integers vectorised with numpy - fine for tens of thousands of images.
    """
    rows = project.db.query("SELECT id, dhash FROM images WHERE dhash IS NOT NULL ORDER BY id")
    if not rows:
        return []
    ids = np.array([r[0] for r in rows])
    hashes = np.array([int(r[1], 16) for r in rows], dtype=np.uint64)
    parent = list(range(len(ids)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(ids)):
        xor = np.bitwise_xor(hashes[i + 1:], hashes[i])
        # popcount via byte view
        bits = np.unpackbits(xor.view(np.uint8).reshape(-1, 8), axis=1).sum(axis=1) if len(xor) else np.array([])
        for j in np.nonzero(bits <= max_distance)[0]:
            a, b = find(i), find(i + 1 + int(j))
            if a != b:
                parent[b] = a
    groups: dict[int, list[int]] = defaultdict(list)
    for i in range(len(ids)):
        groups[find(i)].append(int(ids[i]))
    return [g for g in groups.values() if len(g) > 1]


def exact_duplicate_groups(project: Project) -> list[list[int]]:
    rows = project.db.query(
        "SELECT GROUP_CONCAT(id) FROM images GROUP BY sha1 HAVING COUNT(*) > 1"
    )
    return [[int(x) for x in r[0].split(",")] for r in rows]


# ---------------------------------------------------------------------------------------------- splitting
def assign_splits(
    project: Project, train: float = 0.8, val: float = 0.15, test: float = 0.05, seed: int = 42,
    only_unassigned: bool = True, include_unlabeled: bool = False,
) -> dict[str, int]:
    """Randomly assign images to train/val/test, stratified by the image's rarest class.

    Stratifying on the rarest class keeps minority classes represented in validation, which matters a
    lot for small hand-labelled datasets.
    """
    total = train + val + test
    if total <= 0:
        raise ValueError("Split ratios must be positive")
    train, val, test = train / total, val / total, test / total
    images = project.list_images()
    if only_unassigned:
        images = [im for im in images if im.split == "unassigned"]
    if not include_unlabeled:
        images = [im for im in images if im.status in ("labeled", "negative", "review")]
    anns = project.all_annotations()
    class_freq: Counter[int] = Counter(a.class_id for lst in anns.values() for a in lst)
    buckets: dict[Any, list[int]] = defaultdict(list)
    for im in images:
        cls_ids = {a.class_id for a in anns.get(im.id, [])}
        key = min(cls_ids, key=lambda c: class_freq[c]) if cls_ids else "negative"
        buckets[key].append(im.id)
    rng = random.Random(seed)
    assigned: dict[str, list[int]] = {"train": [], "val": [], "test": []}
    for ids in buckets.values():
        rng.shuffle(ids)
        n = len(ids)
        n_val = round(n * val)
        n_test = round(n * test)
        if n >= 3 and val > 0 and n_val == 0:
            n_val = 1
        n_train = max(0, n - n_val - n_test)
        assigned["train"] += ids[:n_train]
        assigned["val"] += ids[n_train:n_train + n_val]
        assigned["test"] += ids[n_train + n_val:]
    for split, ids in assigned.items():
        if ids:
            project.set_split(ids, split)
    project.log("dataset.split", {k: len(v) for k, v in assigned.items()})
    return {k: len(v) for k, v in assigned.items()}


# ---------------------------------------------------------------------------------------------- validation
@dataclass
class ValidationIssue:
    image_id: int
    annotation_id: int | None
    severity: str  # error | warning | info
    message: str


@dataclass
class ValidationReport:
    issues: list[ValidationIssue] = field(default_factory=list)

    @property
    def errors(self) -> int:
        return sum(1 for i in self.issues if i.severity == "error")

    @property
    def warnings(self) -> int:
        return sum(1 for i in self.issues if i.severity == "warning")


def box_iou(a: Annotation, b: Annotation) -> float:
    ax1, ay1, ax2, ay2 = a.xyxy
    bx1, by1, bx2, by2 = b.xyxy
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    union = a.w * a.h + b.w * b.h - inter
    return inter / union if union > 0 else 0.0


def validate_annotations(
    project: Project, image_ids: list[int] | None = None, min_size: float = 3.0, dup_iou: float = 0.9,
) -> ValidationReport:
    """Check boxes for out-of-bounds coordinates, degenerate sizes, duplicates and unverified AI labels."""
    report = ValidationReport()
    images = {im.id: im for im in project.list_images()}
    class_ids = {c.id for c in project.list_classes()}
    all_anns = project.all_annotations()
    targets = image_ids if image_ids is not None else list(images)
    for image_id in targets:
        im = images.get(image_id)
        if im is None:
            continue
        anns = all_anns.get(image_id, [])
        for a in anns:
            if a.class_id not in class_ids:
                report.issues.append(ValidationIssue(image_id, a.id, "error", "annotation references a deleted class"))
            if a.w < min_size or a.h < min_size:
                report.issues.append(ValidationIssue(image_id, a.id, "warning", f"tiny box {a.w:.1f}x{a.h:.1f}px"))
            x1, y1, x2, y2 = a.xyxy
            if x1 < -1 or y1 < -1 or x2 > im.width + 1 or y2 > im.height + 1:
                report.issues.append(ValidationIssue(image_id, a.id, "error", "box extends outside the image"))
            if not a.verified:
                report.issues.append(ValidationIssue(image_id, a.id, "info", "AI suggestion awaiting review"))
        for i in range(len(anns)):
            for j in range(i + 1, len(anns)):
                if anns[i].class_id == anns[j].class_id and box_iou(anns[i], anns[j]) >= dup_iou:
                    report.issues.append(ValidationIssue(image_id, anns[j].id, "warning", "duplicate box (IoU >= 0.9)"))
    return report


def clamp_annotations_to_image(project: Project) -> int:
    """Clip every box to its image bounds; removes boxes that become degenerate. Returns #changed."""
    changed = 0
    images = {im.id: im for im in project.list_images()}
    with project.db.transaction():
        for image_id, anns in project.all_annotations().items():
            im = images.get(image_id)
            if im is None:
                continue
            for a in anns:
                x1, y1, x2, y2 = a.xyxy
                nx1, ny1 = max(0.0, x1), max(0.0, y1)
                nx2, ny2 = min(float(im.width), x2), min(float(im.height), y2)
                if (nx1, ny1, nx2, ny2) != (x1, y1, x2, y2):
                    changed += 1
                    if nx2 - nx1 < 1 or ny2 - ny1 < 1:
                        project.delete_annotation(a.id)  # type: ignore[arg-type]
                    else:
                        a.x, a.y, a.w, a.h = nx1, ny1, nx2 - nx1, ny2 - ny1
                        project.update_annotation(a)
    return changed


def hamming_distance(a: str, b: str) -> int:
    return hamming(a, b)
