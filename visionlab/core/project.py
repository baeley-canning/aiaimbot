"""Project service: the single entry point for reading and writing a project's data.

Annotation geometry is stored as absolute pixel ``x, y, w, h`` (top-left origin) - a representation that
is independent of every model's training format. Exporters in :mod:`visionlab.datasets.formats` convert to
YOLO / COCO on demand.

Image status semantics
----------------------
``unlabeled``  never reviewed - excluded from training (we cannot know whether objects are missing)
``labeled``    has >=1 verified box and no unverified boxes
``negative``   explicitly confirmed to contain no objects (a valid background/negative example)
``review``     has at least one AI-generated box that a human has not verified yet - excluded from training
"""
from __future__ import annotations

import hashlib
import json
import logging
import shutil
import uuid
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from visionlab import __version__
from visionlab.core.database import ProjectDB, now_iso
from visionlab.core.paths import slugify, unique_path

log = logging.getLogger(__name__)

PROJECT_FILE = "project.sqlite"
IMAGE_STATUSES = ("unlabeled", "labeled", "negative", "review")
SPLITS = ("unassigned", "train", "val", "test")
# formats every supported training framework can read directly
NATIVE_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
IMPORTABLE_IMAGE_EXTS = NATIVE_IMAGE_EXTS | {".gif", ".jfif", ".ppm", ".pgm"}

DEFAULT_COLORS = [
    "#5b8cff", "#9b6bff", "#ff6b8b", "#3ddc97", "#ffb347", "#4dd0e1", "#f06292", "#aed581",
    "#ffd54f", "#ba68c8", "#4fc3f7", "#ff8a65", "#81c784", "#e57373", "#7986cb", "#fff176",
    "#a1887f", "#90a4ae", "#64ffda", "#ea80fc",
]


# ---------------------------------------------------------------------------------------------- records
@dataclass
class ClassRecord:
    id: int
    name: str
    color: str
    sort_order: int


@dataclass
class ImageRecord:
    id: int
    file_name: str
    original_name: str | None
    sha1: str
    dhash: str | None
    width: int
    height: int
    split: str
    status: str
    source: str | None
    added_at: str


@dataclass
class Annotation:
    image_id: int
    class_id: int
    x: float
    y: float
    w: float
    h: float
    source: str = "manual"
    confidence: float | None = None
    verified: bool = True
    id: int | None = None

    @property
    def xyxy(self) -> tuple[float, float, float, float]:
        return self.x, self.y, self.x + self.w, self.y + self.h


@dataclass
class TrainingRunRecord:
    id: int
    name: str
    architecture: str
    variant: str | None
    status: str
    config: dict[str, Any]
    metrics: dict[str, Any]
    history: list[dict[str, Any]]
    run_dir: str | None
    best_weights: str | None
    last_checkpoint: str | None
    error: str | None
    created_at: str
    started_at: str | None
    finished_at: str | None


@dataclass
class ModelRecord:
    id: int
    name: str
    architecture: str
    variant: str | None
    weights_path: str
    format: str
    class_names: list[str]
    imgsz: int | None
    metrics: dict[str, Any]
    source_run_id: int | None
    notes: str | None
    created_at: str


@dataclass
class ImportResult:
    added: list[int] = field(default_factory=list)
    duplicates: list[str] = field(default_factory=list)
    failed: list[tuple[str, str]] = field(default_factory=list)

    def summary(self) -> str:
        return f"{len(self.added)} added, {len(self.duplicates)} duplicates skipped, {len(self.failed)} failed"


def _loads(text: str | None, default: Any) -> Any:
    if not text:
        return default
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return default


def read_image(path: Path | str) -> np.ndarray | None:
    """Unicode-safe image read (cv2.imread fails on some non-ASCII Windows paths). Returns BGR."""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    if data.size == 0:
        return None
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    return img


def write_image(path: Path | str, image: np.ndarray, quality: int = 95) -> bool:
    path = Path(path)
    ext = path.suffix.lower() or ".png"
    params: list[int] = []
    if ext in (".jpg", ".jpeg"):
        params = [cv2.IMWRITE_JPEG_QUALITY, quality]
    ok, buf = cv2.imencode(ext, image, params)
    if not ok:
        return False
    buf.tofile(str(path))
    return True


def dhash(image: np.ndarray, hash_size: int = 8) -> str:
    """64-bit difference hash used for near-duplicate detection."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    small = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = small[:, 1:] > small[:, :-1]
    value = 0
    for bit in diff.flatten():
        value = (value << 1) | int(bit)
    return f"{value:016x}"


def hamming(a: str, b: str) -> int:
    return bin(int(a, 16) ^ int(b, 16)).count("1")


# ---------------------------------------------------------------------------------------------- project
class Project:
    """A VisionLab project rooted at a folder on disk."""

    SUBDIRS = ("images", "runs", "models", "exports", "benchmarks", "media", "datasets_cache", "training_material")

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        if not (self.root / PROJECT_FILE).exists():
            raise FileNotFoundError(f"Not a VisionLab project: {self.root}")
        self.db = ProjectDB(self.root / PROJECT_FILE)
        for sub in self.SUBDIRS:
            (self.root / sub).mkdir(exist_ok=True)
        self._listeners: list[Callable[[str, Any], None]] = []

    # ------------------------------------------------------------------ lifecycle
    @classmethod
    def create(
        cls, parent_dir: Path, name: str, description: str = "", classes: Iterable[str] = ()
    ) -> "Project":
        parent_dir = Path(parent_dir)
        parent_dir.mkdir(parents=True, exist_ok=True)
        root = unique_path(parent_dir / slugify(name, "project"))
        root.mkdir(parents=True)
        ProjectDB(root / PROJECT_FILE).close()
        project = cls(root)
        project.set_meta(
            name=name,
            description=description,
            created_at=now_iso(),
            uuid=uuid.uuid4().hex,
            app_version=__version__,
        )
        for cls_name in classes:
            if cls_name.strip():
                project.add_class(cls_name.strip())
        project.log("project.created", name)
        return project

    @classmethod
    def open(cls, root: Path | str) -> "Project":
        return cls(Path(root))

    @staticmethod
    def is_project_dir(path: Path | str) -> bool:
        return (Path(path) / PROJECT_FILE).exists()

    def close(self) -> None:
        self.db.close()

    # ------------------------------------------------------------------ change notification
    def subscribe(self, callback: Callable[[str, Any], None]) -> None:
        self._listeners.append(callback)

    def unsubscribe(self, callback: Callable[[str, Any], None]) -> None:
        if callback in self._listeners:
            self._listeners.remove(callback)

    def _emit(self, topic: str, payload: Any = None) -> None:
        for cb in list(self._listeners):
            try:
                cb(topic, payload)
            except Exception:  # listeners must never break storage operations
                log.exception("project listener failed for %s", topic)

    # ------------------------------------------------------------------ directories
    @property
    def images_dir(self) -> Path:
        return self.root / "images"

    @property
    def runs_dir(self) -> Path:
        return self.root / "runs"

    @property
    def models_dir(self) -> Path:
        return self.root / "models"

    @property
    def exports_dir(self) -> Path:
        return self.root / "exports"

    @property
    def benchmarks_dir(self) -> Path:
        return self.root / "benchmarks"

    @property
    def media_dir(self) -> Path:
        return self.root / "media"

    def rel(self, path: Path | str) -> str:
        """Store paths relative to the project root when possible (keeps projects relocatable)."""
        p = Path(path)
        try:
            return p.resolve().relative_to(self.root.resolve()).as_posix()
        except ValueError:
            return str(p)

    def resolve(self, stored: str | None) -> Path | None:
        if not stored:
            return None
        p = Path(stored)
        return p if p.is_absolute() else self.root / p

    # ------------------------------------------------------------------ meta
    def set_meta(self, **values: Any) -> None:
        with self.db.transaction() as conn:
            for k, v in values.items():
                conn.execute(
                    "INSERT INTO meta(key, value) VALUES(?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                    (k, json.dumps(v)),
                )
        self._emit("meta")

    def get_meta(self, key: str, default: Any = None) -> Any:
        row = self.db.query_one("SELECT value FROM meta WHERE key=?", (key,))
        if row is None:
            return default
        return _loads(row[0], default)

    @property
    def name(self) -> str:
        return self.get_meta("name", self.root.name)

    @property
    def description(self) -> str:
        return self.get_meta("description", "")

    # ------------------------------------------------------------------ history
    def log(self, action: str, details: Any = "") -> None:
        if not isinstance(details, str):
            details = json.dumps(details, default=str)
        self.db.execute("INSERT INTO history(ts, action, details) VALUES(?,?,?)", (now_iso(), action, details))

    def history(self, limit: int = 300) -> list[dict[str, Any]]:
        rows = self.db.query("SELECT ts, action, details FROM history ORDER BY id DESC LIMIT ?", (limit,))
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------ classes
    def list_classes(self) -> list[ClassRecord]:
        rows = self.db.query("SELECT id, name, color, sort_order FROM classes ORDER BY sort_order, id")
        return [ClassRecord(**dict(r)) for r in rows]

    def class_names(self) -> list[str]:
        return [c.name for c in self.list_classes()]

    def class_by_name(self, name: str) -> ClassRecord | None:
        row = self.db.query_one("SELECT id, name, color, sort_order FROM classes WHERE name=?", (name,))
        return ClassRecord(**dict(row)) if row else None

    def class_index_map(self) -> dict[int, int]:
        """Database class id -> contiguous 0-based training index (in display order)."""
        return {c.id: i for i, c in enumerate(self.list_classes())}

    def add_class(self, name: str, color: str | None = None) -> ClassRecord:
        name = name.strip()
        if not name:
            raise ValueError("Class name cannot be empty")
        if self.class_by_name(name):
            raise ValueError(f"Class '{name}' already exists")
        count = self.db.scalar("SELECT COUNT(*) FROM classes") or 0
        color = color or DEFAULT_COLORS[count % len(DEFAULT_COLORS)]
        order = (self.db.scalar("SELECT MAX(sort_order) FROM classes") or 0) + 1
        cur = self.db.execute(
            "INSERT INTO classes(name, color, sort_order, created_at) VALUES(?,?,?,?)",
            (name, color, order, now_iso()),
        )
        self.log("class.added", name)
        self._emit("classes")
        return ClassRecord(int(cur.lastrowid), name, color, order)

    def rename_class(self, class_id: int, new_name: str) -> None:
        new_name = new_name.strip()
        existing = self.class_by_name(new_name)
        if not new_name or (existing and existing.id != class_id):
            raise ValueError(f"Invalid or duplicate class name '{new_name}'")
        self.db.execute("UPDATE classes SET name=? WHERE id=?", (new_name, class_id))
        self.log("class.renamed", {"id": class_id, "name": new_name})
        self._emit("classes")

    def set_class_color(self, class_id: int, color: str) -> None:
        self.db.execute("UPDATE classes SET color=? WHERE id=?", (color, class_id))
        self._emit("classes")

    def reorder_classes(self, ordered_ids: list[int]) -> None:
        with self.db.transaction() as conn:
            for i, cid in enumerate(ordered_ids):
                conn.execute("UPDATE classes SET sort_order=? WHERE id=?", (i, cid))
        self._emit("classes")

    def delete_class(self, class_id: int) -> int:
        """Delete a class and all its annotations. Returns number of annotations removed."""
        affected = [r[0] for r in self.db.query("SELECT DISTINCT image_id FROM annotations WHERE class_id=?", (class_id,))]
        n = self.db.scalar("SELECT COUNT(*) FROM annotations WHERE class_id=?", (class_id,)) or 0
        with self.db.transaction() as conn:
            conn.execute("DELETE FROM annotations WHERE class_id=?", (class_id,))
            conn.execute("DELETE FROM classes WHERE id=?", (class_id,))
            for image_id in affected:
                self._recompute_status(image_id)
        self.log("class.deleted", {"id": class_id, "annotations_removed": n})
        self._emit("classes")
        self._emit("annotations", None)
        return int(n)

    def annotation_counts_by_class(self, verified_only: bool = False) -> dict[str, int]:
        join_extra = "AND a.verified=1" if verified_only else ""
        rows = self.db.query(
            f"SELECT c.name, COUNT(a.id) FROM classes c LEFT JOIN annotations a ON a.class_id=c.id "
            f"{join_extra} GROUP BY c.id ORDER BY c.sort_order, c.id"
        )
        return {r[0]: int(r[1]) for r in rows}

    # ------------------------------------------------------------------ images
    def _row_to_image(self, row: Any) -> ImageRecord:
        d = dict(row)
        d.pop("updated_at", None)
        return ImageRecord(**d)

    def image_path(self, rec: ImageRecord) -> Path:
        return self.images_dir / rec.file_name

    def load_image(self, rec: ImageRecord) -> np.ndarray | None:
        return read_image(self.image_path(rec))

    def get_image(self, image_id: int) -> ImageRecord | None:
        row = self.db.query_one("SELECT * FROM images WHERE id=?", (image_id,))
        return self._row_to_image(row) if row else None

    def list_images(
        self, status: str | None = None, split: str | None = None, search: str | None = None,
        class_id: int | None = None,
    ) -> list[ImageRecord]:
        sql = "SELECT * FROM images"
        clauses: list[str] = []
        params: list[Any] = []
        if status:
            clauses.append("status=?")
            params.append(status)
        if split:
            clauses.append("split=?")
            params.append(split)
        if search:
            clauses.append("(original_name LIKE ? OR file_name LIKE ? OR source LIKE ?)")
            params += [f"%{search}%"] * 3
        if class_id is not None:
            clauses.append("id IN (SELECT image_id FROM annotations WHERE class_id=?)")
            params.append(class_id)
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY id"
        return [self._row_to_image(r) for r in self.db.query(sql, params)]

    def image_ids(self) -> list[int]:
        return [r[0] for r in self.db.query("SELECT id FROM images ORDER BY id")]

    def has_sha1(self, sha1: str) -> bool:
        return self.db.query_one("SELECT 1 FROM images WHERE sha1=?", (sha1,)) is not None

    def _insert_image(
        self, file_name: str, original_name: str | None, sha1: str, dh: str | None, width: int, height: int,
        source: str | None,
    ) -> int:
        cur = self.db.execute(
            "INSERT INTO images(file_name, original_name, sha1, dhash, width, height, source, added_at) "
            "VALUES(?,?,?,?,?,?,?,?)",
            (file_name, original_name, sha1, dh, width, height, source, now_iso()),
        )
        return int(cur.lastrowid)

    def add_image_array(
        self, image: np.ndarray, original_name: str, source: str | None = None, dedup: bool = True,
        resize_max: int | None = None, ext: str = ".jpg",
    ) -> tuple[int | None, str]:
        """Add an in-memory BGR image (e.g. an extracted video frame). Returns (image_id|None, reason)."""
        if image is None or image.size == 0:
            return None, "empty image"
        image = self._maybe_resize(image, resize_max)
        ok, buf = cv2.imencode(ext, image, [cv2.IMWRITE_JPEG_QUALITY, 95] if ext == ".jpg" else [])
        if not ok:
            return None, "encode failed"
        data = buf.tobytes()
        sha1 = hashlib.sha1(data).hexdigest()
        if dedup and self.has_sha1(sha1):
            return None, "duplicate"
        file_name = self._unique_file_name(sha1, ext)
        (self.images_dir / file_name).write_bytes(data)
        h, w = image.shape[:2]
        image_id = self._insert_image(file_name, original_name, sha1, dhash(image), w, h, source)
        self._emit("images", [image_id])
        return image_id, "added"

    def add_image_file(
        self, path: Path | str, source: str | None = None, dedup: bool = True, resize_max: int | None = None,
    ) -> tuple[int | None, str]:
        """Copy an image file into the project. Returns (image_id|None, reason)."""
        path = Path(path)
        ext = path.suffix.lower()
        if ext not in IMPORTABLE_IMAGE_EXTS:
            return None, f"unsupported format {ext}"
        try:
            raw = path.read_bytes()
        except OSError as exc:
            return None, f"read error: {exc}"
        sha1 = hashlib.sha1(raw).hexdigest()
        if dedup and self.has_sha1(sha1):
            return None, "duplicate"
        image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            return None, "not a decodable image"
        needs_reencode = ext not in NATIVE_IMAGE_EXTS or (
            resize_max is not None and max(image.shape[:2]) > resize_max
        )
        if needs_reencode:
            image = self._maybe_resize(image, resize_max)
            out_ext = ".jpg" if ext in (".jpg", ".jpeg", ".jfif") else ".png"
            file_name = self._unique_file_name(sha1, out_ext)
            if not write_image(self.images_dir / file_name, image):
                return None, "write failed"
        else:
            file_name = self._unique_file_name(sha1, ".jpg" if ext == ".jpeg" else ext)
            (self.images_dir / file_name).write_bytes(raw)
        h, w = image.shape[:2]
        image_id = self._insert_image(file_name, path.name, sha1, dhash(image), w, h, source or "import")
        self._emit("images", [image_id])
        return image_id, "added"

    def _unique_file_name(self, sha1: str, ext: str) -> str:
        name = f"{sha1[:16]}{ext}"
        i = 1
        while (self.images_dir / name).exists() or self.db.query_one("SELECT 1 FROM images WHERE file_name=?", (name,)):
            name = f"{sha1[:16]}_{i}{ext}"
            i += 1
        return name

    @staticmethod
    def _maybe_resize(image: np.ndarray, resize_max: int | None) -> np.ndarray:
        if not resize_max:
            return image
        h, w = image.shape[:2]
        scale = resize_max / max(h, w)
        if scale >= 1.0:
            return image
        return cv2.resize(image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)

    def resize_image_in_place(self, image_id: int, max_side: int) -> bool:
        """Downscale a stored image and scale its annotations accordingly."""
        rec = self.get_image(image_id)
        if rec is None:
            return False
        img = self.load_image(rec)
        if img is None or max(img.shape[:2]) <= max_side:
            return False
        scale = max_side / max(img.shape[:2])
        small = self._maybe_resize(img, max_side)
        write_image(self.image_path(rec), small)
        h, w = small.shape[:2]
        with self.db.transaction() as conn:
            conn.execute("UPDATE images SET width=?, height=?, updated_at=? WHERE id=?", (w, h, now_iso(), image_id))
            conn.execute(
                "UPDATE annotations SET x=x*?, y=y*?, w=w*?, h=h*?, updated_at=? WHERE image_id=?",
                (scale, scale, scale, scale, now_iso(), image_id),
            )
        self._emit("images", [image_id])
        return True

    def delete_images(self, image_ids: Iterable[int]) -> int:
        ids = list(image_ids)
        n = 0
        with self.db.transaction() as conn:
            for image_id in ids:
                rec = self.get_image(image_id)
                if rec is None:
                    continue
                conn.execute("DELETE FROM images WHERE id=?", (image_id,))
                try:
                    self.image_path(rec).unlink(missing_ok=True)
                except OSError:
                    log.warning("Could not delete %s", rec.file_name)
                n += 1
        if n:
            self.log("images.deleted", {"count": n})
            self._emit("images", ids)
        return n

    def set_split(self, image_ids: Iterable[int], split: str) -> None:
        if split not in SPLITS:
            raise ValueError(f"Unknown split {split}")
        ids = list(image_ids)
        with self.db.transaction() as conn:
            conn.executemany("UPDATE images SET split=? WHERE id=?", [(split, i) for i in ids])
        self._emit("images", ids)

    def image_status_counts(self) -> dict[str, int]:
        counts = {s: 0 for s in IMAGE_STATUSES}
        for r in self.db.query("SELECT status, COUNT(*) FROM images GROUP BY status"):
            counts[r[0]] = int(r[1])
        return counts

    def split_counts(self) -> dict[str, int]:
        counts = {s: 0 for s in SPLITS}
        for r in self.db.query("SELECT split, COUNT(*) FROM images GROUP BY split"):
            counts[r[0]] = int(r[1])
        return counts

    # ------------------------------------------------------------------ annotations
    def _row_to_ann(self, row: Any) -> Annotation:
        return Annotation(
            id=row["id"], image_id=row["image_id"], class_id=row["class_id"], x=row["x"], y=row["y"],
            w=row["w"], h=row["h"], source=row["source"], confidence=row["confidence"],
            verified=bool(row["verified"]),
        )

    def get_annotations(self, image_id: int) -> list[Annotation]:
        rows = self.db.query("SELECT * FROM annotations WHERE image_id=? ORDER BY id", (image_id,))
        return [self._row_to_ann(r) for r in rows]

    def all_annotations(self) -> dict[int, list[Annotation]]:
        out: dict[int, list[Annotation]] = {}
        for r in self.db.query("SELECT * FROM annotations ORDER BY image_id, id"):
            out.setdefault(r["image_id"], []).append(self._row_to_ann(r))
        return out

    def add_annotation(self, ann: Annotation, recompute: bool = True) -> int:
        cur = self.db.execute(
            "INSERT INTO annotations(image_id, class_id, x, y, w, h, source, confidence, verified, created_at) "
            "VALUES(?,?,?,?,?,?,?,?,?,?)",
            (ann.image_id, ann.class_id, ann.x, ann.y, ann.w, ann.h, ann.source, ann.confidence,
             int(ann.verified), now_iso()),
        )
        ann.id = int(cur.lastrowid)
        if recompute:
            self._recompute_status(ann.image_id)
            self._emit("annotations", ann.image_id)
        return ann.id

    def add_annotations(self, anns: list[Annotation]) -> None:
        with self.db.transaction():
            images = set()
            for a in anns:
                self.add_annotation(a, recompute=False)
                images.add(a.image_id)
            for image_id in images:
                self._recompute_status(image_id)
        for image_id in images:
            self._emit("annotations", image_id)

    def update_annotation(self, ann: Annotation) -> None:
        if ann.id is None:
            raise ValueError("annotation has no id")
        self.db.execute(
            "UPDATE annotations SET class_id=?, x=?, y=?, w=?, h=?, source=?, confidence=?, verified=?, updated_at=? "
            "WHERE id=?",
            (ann.class_id, ann.x, ann.y, ann.w, ann.h, ann.source, ann.confidence, int(ann.verified), now_iso(), ann.id),
        )
        self._recompute_status(ann.image_id)
        self._emit("annotations", ann.image_id)

    def delete_annotation(self, ann_id: int) -> None:
        row = self.db.query_one("SELECT image_id FROM annotations WHERE id=?", (ann_id,))
        if row is None:
            return
        self.db.execute("DELETE FROM annotations WHERE id=?", (ann_id,))
        self._recompute_status(row[0])
        self._emit("annotations", row[0])

    def replace_annotations(self, image_id: int, anns: list[Annotation]) -> None:
        with self.db.transaction() as conn:
            conn.execute("DELETE FROM annotations WHERE image_id=?", (image_id,))
            for a in anns:
                a.image_id = image_id
                self.add_annotation(a, recompute=False)
            self._recompute_status(image_id)
        self._emit("annotations", image_id)

    def set_verified(self, ann_ids: Iterable[int], verified: bool = True) -> None:
        ids = list(ann_ids)
        if not ids:
            return
        images: set[int] = set()
        with self.db.transaction() as conn:
            for ann_id in ids:
                row = conn.execute("SELECT image_id FROM annotations WHERE id=?", (ann_id,)).fetchone()
                if row:
                    images.add(row[0])
                    conn.execute("UPDATE annotations SET verified=?, updated_at=? WHERE id=?", (int(verified), now_iso(), ann_id))
            for image_id in images:
                self._recompute_status(image_id)
        for image_id in images:
            self._emit("annotations", image_id)

    def verify_image(self, image_id: int) -> None:
        """Approve every AI suggestion on an image (human confirmed)."""
        ids = [a.id for a in self.get_annotations(image_id) if not a.verified and a.id is not None]
        self.set_verified(ids, True)
        if not ids:
            self._recompute_status(image_id)

    def mark_negative(self, image_id: int, clear_existing: bool = False) -> None:
        """Confirm that an image contains no objects of interest (a negative / background example)."""
        with self.db.transaction() as conn:
            if clear_existing:
                conn.execute("DELETE FROM annotations WHERE image_id=?", (image_id,))
            n = conn.execute("SELECT COUNT(*) FROM annotations WHERE image_id=?", (image_id,)).fetchone()[0]
            if n:
                raise ValueError("Image still has annotations; delete them first or pass clear_existing=True")
            conn.execute("UPDATE images SET status='negative', updated_at=? WHERE id=?", (now_iso(), image_id))
        self._emit("annotations", image_id)

    def mark_unlabeled(self, image_id: int) -> None:
        self.db.execute(
            "UPDATE images SET status='unlabeled', updated_at=? WHERE id=? AND status='negative'", (now_iso(), image_id)
        )
        self._emit("annotations", image_id)

    def _recompute_status(self, image_id: int) -> str:
        row = self.db.query_one(
            "SELECT COUNT(*), COALESCE(SUM(CASE WHEN verified=0 THEN 1 ELSE 0 END),0) FROM annotations WHERE image_id=?",
            (image_id,),
        )
        total, unverified = (int(row[0]), int(row[1])) if row else (0, 0)
        current = self.db.scalar("SELECT status FROM images WHERE id=?", (image_id,))
        if unverified > 0:
            status = "review"
        elif total > 0:
            status = "labeled"
        else:
            status = "negative" if current == "negative" else "unlabeled"
        if status != current:
            self.db.execute("UPDATE images SET status=?, updated_at=? WHERE id=?", (status, now_iso(), image_id))
        return status

    def annotation_total(self) -> int:
        return int(self.db.scalar("SELECT COUNT(*) FROM annotations") or 0)

    # ------------------------------------------------------------------ training runs
    def _row_to_run(self, r: Any) -> TrainingRunRecord:
        return TrainingRunRecord(
            id=r["id"], name=r["name"], architecture=r["architecture"], variant=r["variant"], status=r["status"],
            config=_loads(r["config_json"], {}), metrics=_loads(r["metrics_json"], {}),
            history=_loads(r["history_json"], []), run_dir=r["run_dir"], best_weights=r["best_weights"],
            last_checkpoint=r["last_checkpoint"], error=r["error"], created_at=r["created_at"],
            started_at=r["started_at"], finished_at=r["finished_at"],
        )

    def create_run(self, name: str, architecture: str, variant: str | None, config: dict[str, Any], run_dir: Path) -> int:
        cur = self.db.execute(
            "INSERT INTO training_runs(name, architecture, variant, status, config_json, run_dir, created_at) "
            "VALUES(?,?,?,?,?,?,?)",
            (name, architecture, variant, "created", json.dumps(config, default=str), self.rel(run_dir), now_iso()),
        )
        self.log("training.created", {"name": name, "architecture": architecture, "variant": variant})
        self._emit("runs")
        return int(cur.lastrowid)

    def update_run(self, run_id: int, **fields_: Any) -> None:
        mapping = {"config": "config_json", "metrics": "metrics_json", "history": "history_json"}
        sets, params = [], []
        for key, value in fields_.items():
            col = mapping.get(key, key)
            if key in mapping:
                value = json.dumps(value, default=str)
            if key in ("best_weights", "last_checkpoint", "run_dir") and value:
                value = self.rel(value)
            sets.append(f"{col}=?")
            params.append(value)
        if not sets:
            return
        params.append(run_id)
        self.db.execute(f"UPDATE training_runs SET {', '.join(sets)} WHERE id=?", params)
        self._emit("runs")

    def list_runs(self) -> list[TrainingRunRecord]:
        return [self._row_to_run(r) for r in self.db.query("SELECT * FROM training_runs ORDER BY id DESC")]

    def get_run(self, run_id: int) -> TrainingRunRecord | None:
        r = self.db.query_one("SELECT * FROM training_runs WHERE id=?", (run_id,))
        return self._row_to_run(r) if r else None

    def delete_run(self, run_id: int, delete_files: bool = False) -> None:
        run = self.get_run(run_id)
        if run is None:
            return
        self.db.execute("DELETE FROM training_runs WHERE id=?", (run_id,))
        if delete_files and run.run_dir:
            path = self.resolve(run.run_dir)
            if path and path.exists() and self.runs_dir in path.resolve().parents:
                shutil.rmtree(path, ignore_errors=True)
        self.log("training.deleted", {"id": run_id, "files_deleted": delete_files})
        self._emit("runs")

    # ------------------------------------------------------------------ models
    def _row_to_model(self, r: Any) -> ModelRecord:
        return ModelRecord(
            id=r["id"], name=r["name"], architecture=r["architecture"], variant=r["variant"],
            weights_path=str(self.resolve(r["weights_path"])), format=r["format"],
            class_names=_loads(r["class_names_json"], []), imgsz=r["imgsz"], metrics=_loads(r["metrics_json"], {}),
            source_run_id=r["source_run_id"], notes=r["notes"], created_at=r["created_at"],
        )

    def register_model(
        self, name: str, architecture: str, variant: str | None, weights_path: Path | str, class_names: list[str],
        imgsz: int | None = None, metrics: dict[str, Any] | None = None, source_run_id: int | None = None,
        fmt: str = "native", notes: str | None = None,
    ) -> int:
        cur = self.db.execute(
            "INSERT INTO models(name, architecture, variant, weights_path, format, class_names_json, imgsz, "
            "metrics_json, source_run_id, notes, created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
            (name, architecture, variant, self.rel(weights_path), fmt, json.dumps(class_names), imgsz,
             json.dumps(metrics or {}, default=str), source_run_id, notes, now_iso()),
        )
        self.log("model.registered", {"name": name, "architecture": architecture, "format": fmt})
        self._emit("models")
        return int(cur.lastrowid)

    def list_models(self) -> list[ModelRecord]:
        return [self._row_to_model(r) for r in self.db.query("SELECT * FROM models ORDER BY id DESC")]

    def get_model(self, model_id: int) -> ModelRecord | None:
        r = self.db.query_one("SELECT * FROM models WHERE id=?", (model_id,))
        return self._row_to_model(r) if r else None

    def update_model(self, model_id: int, **kw: Any) -> None:
        sets, params = [], []
        for key, value in kw.items():
            if key == "metrics":
                key, value = "metrics_json", json.dumps(value, default=str)
            sets.append(f"{key}=?")
            params.append(value)
        params.append(model_id)
        self.db.execute(f"UPDATE models SET {', '.join(sets)} WHERE id=?", params)
        self._emit("models")

    def delete_model(self, model_id: int) -> None:
        self.db.execute("DELETE FROM models WHERE id=?", (model_id,))
        self.log("model.deleted", {"id": model_id})
        self._emit("models")

    # ------------------------------------------------------------------ benchmarks / exports
    def save_benchmark(self, name: str, config: dict[str, Any], results: Any) -> int:
        cur = self.db.execute(
            "INSERT INTO benchmarks(name, config_json, results_json, created_at) VALUES(?,?,?,?)",
            (name, json.dumps(config, default=str), json.dumps(results, default=str), now_iso()),
        )
        self.log("benchmark.saved", name)
        self._emit("benchmarks")
        return int(cur.lastrowid)

    def list_benchmarks(self) -> list[dict[str, Any]]:
        rows = self.db.query("SELECT * FROM benchmarks ORDER BY id DESC")
        return [
            {"id": r["id"], "name": r["name"], "config": _loads(r["config_json"], {}),
             "results": _loads(r["results_json"], []), "created_at": r["created_at"]}
            for r in rows
        ]

    def record_export(self, kind: str, path: Path | str, details: dict[str, Any] | None = None) -> None:
        self.db.execute(
            "INSERT INTO exports(kind, path, details_json, created_at) VALUES(?,?,?,?)",
            (kind, self.rel(path), json.dumps(details or {}, default=str), now_iso()),
        )
        self.log(f"export.{kind}", str(path))
        self._emit("exports")

    def list_exports(self) -> list[dict[str, Any]]:
        rows = self.db.query("SELECT * FROM exports ORDER BY id DESC")
        return [
            {"id": r["id"], "kind": r["kind"], "path": str(self.resolve(r["path"])),
             "details": _loads(r["details_json"], {}), "created_at": r["created_at"]}
            for r in rows
        ]

    # ------------------------------------------------------------------ trajectories
    def save_trajectory(
        self, name: str, points: list[tuple[float, float, float]], source: str = "tracking",
        class_name: str | None = None, meta: dict[str, Any] | None = None,
    ) -> int:
        cur = self.db.execute(
            "INSERT INTO trajectories(name, source, class_name, data_json, meta_json, created_at) VALUES(?,?,?,?,?,?)",
            (name, source, class_name, json.dumps([list(map(float, p)) for p in points]),
             json.dumps(meta or {}, default=str), now_iso()),
        )
        self._emit("trajectories")
        return int(cur.lastrowid)

    def list_trajectories(self) -> list[dict[str, Any]]:
        rows = self.db.query("SELECT id, name, source, class_name, data_json, meta_json, created_at FROM trajectories ORDER BY id")
        return [
            {"id": r["id"], "name": r["name"], "source": r["source"], "class_name": r["class_name"],
             "points": _loads(r["data_json"], []), "meta": _loads(r["meta_json"], {}), "created_at": r["created_at"]}
            for r in rows
        ]

    def delete_trajectories(self, ids: Iterable[int]) -> None:
        with self.db.transaction() as conn:
            conn.executemany("DELETE FROM trajectories WHERE id=?", [(i,) for i in ids])
        self._emit("trajectories")

    # ------------------------------------------------------------------ summary
    def summary(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "path": str(self.root),
            "classes": len(self.list_classes()),
            "images": int(self.db.scalar("SELECT COUNT(*) FROM images") or 0),
            "annotations": self.annotation_total(),
            "status": self.image_status_counts(),
            "splits": self.split_counts(),
            "runs": int(self.db.scalar("SELECT COUNT(*) FROM training_runs") or 0),
            "models": int(self.db.scalar("SELECT COUNT(*) FROM models") or 0),
            "created_at": self.get_meta("created_at"),
        }


def as_dict(obj: Any) -> dict[str, Any]:
    return asdict(obj)
