"""Conversion between VisionLab's internal representation and YOLO / COCO on-disk formats.

The training layout produced by :func:`build_training_dataset` is::

    <root>/data.yaml
    <root>/train/images/*.jpg   <root>/train/labels/*.txt
    <root>/valid/images/...     <root>/valid/labels/...
    <root>/test/images/...      <root>/test/labels/...   (only when a test split exists)

This single layout is read natively by Ultralytics (labels are found by replacing ``/images/`` with
``/labels/``) and by RF-DETR's YOLO loader (``data.yaml`` + ``train/images``), so no architecture needs its
own copy of the data. Images are hard-linked from the project when possible (no extra disk use).
"""
from __future__ import annotations

import json
import logging
import os
import random
import shutil
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from visionlab.core.project import IMPORTABLE_IMAGE_EXTS, Annotation, ImageRecord, ImportResult, Project, read_image

log = logging.getLogger(__name__)

SPLIT_DIRS = {"train": "train", "val": "valid", "test": "test"}


class DatasetError(RuntimeError):
    """Raised when a dataset cannot be exported for training (with a human readable reason)."""


@dataclass
class ExportedDataset:
    root: Path
    format: str
    class_names: list[str]
    counts: dict[str, int]
    boxes: dict[str, int]
    data_yaml: Path | None = None
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "root": str(self.root), "format": self.format, "class_names": self.class_names,
            "counts": self.counts, "boxes": self.boxes,
            "data_yaml": str(self.data_yaml) if self.data_yaml else None, "warnings": self.warnings,
        }


def _link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _yolo_line(a: Annotation, cls_index: int, w: int, h: int) -> str:
    x1 = min(max(a.x, 0.0), w)
    y1 = min(max(a.y, 0.0), h)
    x2 = min(max(a.x + a.w, 0.0), w)
    y2 = min(max(a.y + a.h, 0.0), h)
    cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
    bw, bh = (x2 - x1) / w, (y2 - y1) / h
    return f"{cls_index} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"


def _eligible(project: Project, include_unverified: bool) -> list[ImageRecord]:
    statuses = {"labeled", "negative"} | ({"review"} if include_unverified else set())
    return [im for im in project.list_images() if im.status in statuses]


# ---------------------------------------------------------------------------------------------- training
def build_training_dataset(
    project: Project,
    out_dir: Path | None = None,
    include_unverified: bool = False,
    split_ratios: tuple[float, float, float] = (0.8, 0.15, 0.05),
    seed: int = 42,
    progress: Callable[[int, int, str], None] | None = None,
) -> ExportedDataset:
    """Materialise the project's verified annotations in the shared YOLO layout used for training."""
    from visionlab.datasets.analysis import assign_splits

    classes = project.list_classes()
    if not classes:
        raise DatasetError("The project has no classes. Add at least one class in the Dataset Manager.")
    images = _eligible(project, include_unverified)
    if not images:
        raise DatasetError(
            "No images are ready for training. Images must be 'labeled' (verified boxes) or confirmed "
            "'negative'. AI suggestions must be reviewed in the Annotation Studio first."
        )
    warnings: list[str] = []
    review_count = project.image_status_counts().get("review", 0)
    if review_count and not include_unverified:
        warnings.append(f"{review_count} image(s) with unreviewed AI suggestions were excluded.")
    unlabeled = project.image_status_counts().get("unlabeled", 0)
    if unlabeled:
        warnings.append(f"{unlabeled} unlabeled image(s) were excluded.")

    if any(im.split == "unassigned" for im in images):
        assign_splits(project, *split_ratios, seed=seed, only_unassigned=True)
        images = _eligible(project, include_unverified)

    by_split: dict[str, list[ImageRecord]] = {"train": [], "val": [], "test": []}
    for im in images:
        by_split.setdefault(im.split, []).append(im)
    if not by_split["train"]:
        raise DatasetError("The training split is empty. Assign images to 'train' in the Dataset Manager.")
    if not by_split["val"]:
        rng = random.Random(seed)
        pool = list(by_split["train"])
        rng.shuffle(pool)
        n_val = max(1, round(len(pool) * 0.15))
        if len(pool) < 2:
            by_split["val"] = list(pool)  # tiny dataset: validate on the single training image
            warnings.append("Only one training image: validation reuses it (metrics will be optimistic).")
        else:
            by_split["val"] = pool[:n_val]
            by_split["train"] = pool[n_val:]
            warnings.append(f"Validation split was empty; {n_val} training image(s) were used for validation.")

    names = [c.name for c in classes]
    index_map = project.class_index_map()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    root = Path(out_dir) if out_dir else project.root / "datasets_cache" / f"yolo_{stamp}"
    if root.exists():
        shutil.rmtree(root)
    all_anns = project.all_annotations()
    counts: dict[str, int] = {}
    boxes: dict[str, int] = {}
    total = sum(len(v) for v in by_split.values())
    done = 0
    for split, recs in by_split.items():
        if not recs:
            continue
        sdir = root / SPLIT_DIRS[split]
        (sdir / "images").mkdir(parents=True, exist_ok=True)
        (sdir / "labels").mkdir(parents=True, exist_ok=True)
        n_boxes = 0
        for im in recs:
            src = project.image_path(im)
            dst = sdir / "images" / im.file_name
            _link_or_copy(src, dst)
            lines = [
                _yolo_line(a, index_map[a.class_id], im.width, im.height)
                for a in all_anns.get(im.id, [])
                if (a.verified or include_unverified) and a.class_id in index_map and a.w > 0 and a.h > 0
            ]
            n_boxes += len(lines)
            (sdir / "labels" / (Path(im.file_name).stem + ".txt")).write_text(
                "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
            )
            done += 1
            if progress:
                progress(done, total, im.file_name)
        counts[split] = len(recs)
        boxes[split] = n_boxes
    data = {
        "path": str(root.resolve()).replace("\\", "/"),
        "train": "train/images",
        "val": "valid/images",
        "nc": len(names),
        "names": names,
    }
    if by_split.get("test"):
        data["test"] = "test/images"
    data_yaml = root / "data.yaml"
    data_yaml.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
    (root / "visionlab_export.json").write_text(
        json.dumps({"project": project.name, "created": stamp, "counts": counts, "boxes": boxes,
                    "include_unverified": include_unverified, "warnings": warnings}, indent=2),
        encoding="utf-8",
    )
    log.info("Training dataset exported to %s: %s", root, counts)
    return ExportedDataset(root=root, format="yolo", class_names=names, counts=counts, boxes=boxes,
                           data_yaml=data_yaml, warnings=warnings)


# ---------------------------------------------------------------------------------------------- generic exports
def export_yolo(project: Project, out_dir: Path, include_unverified: bool = False) -> ExportedDataset:
    """User-facing YOLO export (same layout as training; does not auto-modify splits of the project)."""
    return build_training_dataset(project, out_dir, include_unverified=include_unverified)


def export_coco(project: Project, out_dir: Path, include_unverified: bool = False) -> ExportedDataset:
    """Export to COCO JSON, one ``_annotations.coco.json`` per split folder (Roboflow-style layout).

    Category ids are 1-based (COCO convention). Images without a split are written to ``train``.
    """
    out_dir = Path(out_dir)
    classes = project.list_classes()
    if not classes:
        raise DatasetError("The project has no classes.")
    images = _eligible(project, include_unverified)
    if not images:
        raise DatasetError("No labeled or negative images to export.")
    cat_id = {c.id: i + 1 for i, c in enumerate(classes)}
    categories = [{"id": cat_id[c.id], "name": c.name, "supercategory": "object"} for c in classes]
    all_anns = project.all_annotations()
    counts: dict[str, int] = {}
    boxes: dict[str, int] = {}
    groups: dict[str, list[ImageRecord]] = {}
    for im in images:
        split = im.split if im.split in SPLIT_DIRS else "train"
        groups.setdefault(split, []).append(im)
    for split, recs in groups.items():
        sdir = out_dir / SPLIT_DIRS[split]
        sdir.mkdir(parents=True, exist_ok=True)
        coco: dict[str, Any] = {
            "info": {"description": f"VisionLab export of {project.name}", "date_created": datetime.now().isoformat()},
            "licenses": [], "categories": categories, "images": [], "annotations": [],
        }
        ann_id = 1
        for im in recs:
            _link_or_copy(project.image_path(im), sdir / im.file_name)
            coco["images"].append({"id": im.id, "file_name": im.file_name, "width": im.width, "height": im.height})
            for a in all_anns.get(im.id, []):
                if not (a.verified or include_unverified) or a.class_id not in cat_id:
                    continue
                coco["annotations"].append({
                    "id": ann_id, "image_id": im.id, "category_id": cat_id[a.class_id],
                    "bbox": [round(a.x, 2), round(a.y, 2), round(a.w, 2), round(a.h, 2)],
                    "area": round(a.w * a.h, 2), "iscrowd": 0, "segmentation": [],
                })
                ann_id += 1
        (sdir / "_annotations.coco.json").write_text(json.dumps(coco), encoding="utf-8")
        counts[split] = len(recs)
        boxes[split] = ann_id - 1
    project.record_export("coco", out_dir, {"counts": counts})
    return ExportedDataset(root=out_dir, format="coco", class_names=[c.name for c in classes], counts=counts, boxes=boxes)


# ---------------------------------------------------------------------------------------------- imports
def _class_ids_for(project: Project, names: list[str]) -> list[int]:
    ids = []
    for n in names:
        rec = project.class_by_name(n) or project.add_class(n)
        ids.append(rec.id)
    return ids


def import_yolo_dataset(
    project: Project, dataset_dir: Path, verified: bool = True, progress: Callable[[int, int, str], None] | None = None,
) -> ImportResult:
    """Import a YOLO-format dataset (``data.yaml``/``classes.txt`` + images + labels).

    Split membership is preserved when the folder layout reveals it (train/val/valid/test).
    """
    dataset_dir = Path(dataset_dir)
    names: list[str] = []
    yaml_file = next((p for p in (dataset_dir / "data.yaml", dataset_dir / "dataset.yaml") if p.exists()), None)
    if yaml_file:
        data = yaml.safe_load(yaml_file.read_text(encoding="utf-8")) or {}
        raw = data.get("names", [])
        names = [raw[k] for k in sorted(raw)] if isinstance(raw, dict) else list(raw)
    elif (dataset_dir / "classes.txt").exists():
        names = [ln.strip() for ln in (dataset_dir / "classes.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not names:
        raise DatasetError("No class names found (expected data.yaml with 'names' or classes.txt).")
    class_ids = _class_ids_for(project, names)
    image_files = [p for p in dataset_dir.rglob("*") if p.suffix.lower() in IMPORTABLE_IMAGE_EXTS and p.is_file()]
    result = ImportResult()
    with project.db.transaction():
        for i, img_path in enumerate(sorted(image_files)):
            parts = [s.lower() for s in img_path.relative_to(dataset_dir).parts]
            split = next((("val" if s in ("val", "valid") else s) for s in parts if s in ("train", "val", "valid", "test")), None)
            label_path = _yolo_label_for(img_path)
            image_id, reason = project.add_image_file(img_path, source=f"yolo:{dataset_dir.name}")
            if image_id is None:
                if reason == "duplicate":
                    result.duplicates.append(str(img_path))
                else:
                    result.failed.append((str(img_path), reason))
                continue
            rec = project.get_image(image_id)
            assert rec is not None
            anns: list[Annotation] = []
            if label_path and label_path.exists():
                for line in label_path.read_text(encoding="utf-8").splitlines():
                    parts_ = line.split()
                    if len(parts_) < 5:
                        continue
                    ci = int(float(parts_[0]))
                    if not 0 <= ci < len(class_ids):
                        continue
                    cx, cy, bw, bh = (float(v) for v in parts_[1:5])
                    w, h = bw * rec.width, bh * rec.height
                    anns.append(Annotation(image_id, class_ids[ci], cx * rec.width - w / 2, cy * rec.height - h / 2, w, h,
                                           source="import:yolo", verified=verified))
            if anns:
                project.add_annotations(anns)
            elif label_path and label_path.exists():
                project.mark_negative(image_id)  # an existing empty label file means "no objects"
            if split:
                project.set_split([image_id], split)
            result.added.append(image_id)
            if progress:
                progress(i + 1, len(image_files), img_path.name)
    project.log("dataset.imported", {"format": "yolo", "added": len(result.added)})
    return result


def _yolo_label_for(img_path: Path) -> Path | None:
    parts = list(img_path.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i].lower() == "images":
            parts[i] = "labels"
            return Path(*parts).with_suffix(".txt")
    same_dir = img_path.with_suffix(".txt")
    return same_dir if same_dir.exists() else None


def import_coco_dataset(
    project: Project, json_path: Path, images_dir: Path | None = None, verified: bool = True,
    split: str | None = None, progress: Callable[[int, int, str], None] | None = None,
) -> ImportResult:
    """Import a COCO detection JSON. ``images_dir`` defaults to the JSON's folder."""
    json_path = Path(json_path)
    images_dir = Path(images_dir) if images_dir else json_path.parent
    coco = json.loads(json_path.read_text(encoding="utf-8"))
    cats = sorted(coco.get("categories", []), key=lambda c: c["id"])
    used_cat_ids = {a["category_id"] for a in coco.get("annotations", [])}
    # Roboflow exports include an unused "parent" category - skip categories with no annotations if others exist
    cats = [c for c in cats if c["id"] in used_cat_ids] or cats
    cat_map = dict(zip([c["id"] for c in cats], _class_ids_for(project, [c["name"] for c in cats]), strict=True))
    anns_by_image: dict[int, list[dict[str, Any]]] = {}
    for a in coco.get("annotations", []):
        anns_by_image.setdefault(a["image_id"], []).append(a)
    result = ImportResult()
    imgs = coco.get("images", [])
    if split is None:
        lowered = json_path.parent.name.lower()
        split = {"valid": "val", "val": "val", "train": "train", "test": "test"}.get(lowered)
    with project.db.transaction():
        for i, im in enumerate(imgs):
            path = images_dir / im["file_name"]
            if not path.exists():
                path = images_dir / Path(im["file_name"]).name
            image_id, reason = project.add_image_file(path, source=f"coco:{json_path.name}")
            if image_id is None:
                if reason == "duplicate":
                    result.duplicates.append(str(path))
                else:
                    result.failed.append((str(path), reason))
                continue
            rec = project.get_image(image_id)
            assert rec is not None
            sx = rec.width / im.get("width", rec.width) if im.get("width") else 1.0
            sy = rec.height / im.get("height", rec.height) if im.get("height") else 1.0
            new = [
                Annotation(image_id, cat_map[a["category_id"]], a["bbox"][0] * sx, a["bbox"][1] * sy,
                           a["bbox"][2] * sx, a["bbox"][3] * sy, source="import:coco", verified=verified)
                for a in anns_by_image.get(im["id"], []) if a["category_id"] in cat_map and not a.get("iscrowd", 0)
            ]
            if new:
                project.add_annotations(new)
            else:
                project.mark_negative(image_id)
            if split:
                project.set_split([image_id], split)
            result.added.append(image_id)
            if progress:
                progress(i + 1, len(imgs), path.name)
    project.log("dataset.imported", {"format": "coco", "added": len(result.added)})
    return result


def image_size(path: Path) -> tuple[int, int] | None:
    img = read_image(path)
    return None if img is None else (img.shape[1], img.shape[0])
