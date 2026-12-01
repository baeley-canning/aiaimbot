"""Project export / import / backup as self-contained ``.vlproj`` zip archives."""
from __future__ import annotations

import logging
import zipfile
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from visionlab.core.paths import slugify, unique_path
from visionlab.core.project import PROJECT_FILE, Project

log = logging.getLogger(__name__)

ARCHIVE_SUFFIX = ".vlproj"
# folders that are regenerated on demand and only bloat archives
_ALWAYS_SKIP = {"datasets_cache", "__pycache__"}


def export_project(
    project: Project,
    dest: Path,
    include_runs: bool = True,
    include_media: bool = False,
    progress: Callable[[int, int], None] | None = None,
) -> Path:
    """Write the whole project (database, images, models, optionally training runs) to a zip archive."""
    project.db.checkpoint()
    dest = Path(dest)
    if dest.suffix.lower() not in (ARCHIVE_SUFFIX, ".zip"):
        dest = dest.with_suffix(ARCHIVE_SUFFIX)
    dest = unique_path(dest)
    skip = set(_ALWAYS_SKIP)
    if not include_runs:
        skip.add("runs")
    if not include_media:
        skip.add("media")
    files = [
        p for p in project.root.rglob("*")
        if p.is_file() and not (set(p.relative_to(project.root).parts) & skip)
        and not p.name.endswith(("-wal", "-shm"))
    ]
    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED, allowZip64=True) as zf:
        for i, f in enumerate(files):
            rel = f.relative_to(project.root).as_posix()
            # images and weights are already compressed - store them to save time
            compress = zipfile.ZIP_STORED if f.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".pt", ".pth", ".onnx", ".mp4"} else zipfile.ZIP_DEFLATED
            zf.write(f, rel, compress_type=compress)
            if progress:
                progress(i + 1, len(files))
    project.log("project.exported", str(dest))
    log.info("Exported project %s to %s (%d files)", project.name, dest, len(files))
    return dest


def import_project(archive: Path, projects_dir: Path, progress: Callable[[int, int], None] | None = None) -> Project:
    """Extract an archive into ``projects_dir`` (never overwriting an existing project) and open it."""
    archive = Path(archive)
    with zipfile.ZipFile(archive) as zf:
        names = zf.namelist()
        if PROJECT_FILE not in names:
            raise ValueError(f"{archive.name} is not a VisionLab project archive (missing {PROJECT_FILE})")
        target = unique_path(Path(projects_dir) / slugify(archive.stem, "imported_project"))
        target.mkdir(parents=True)
        root_resolved = target.resolve()
        for i, name in enumerate(names):
            dest = (target / name).resolve()
            if root_resolved not in dest.parents and dest != root_resolved:
                raise ValueError(f"Unsafe path in archive: {name}")  # zip-slip protection
            zf.extract(name, target)
            if progress:
                progress(i + 1, len(names))
    project = Project.open(target)
    project.log("project.imported", str(archive))
    return project


def backup_project(project: Project, backups_dir: Path) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    dest = Path(backups_dir) / f"{slugify(project.name)}_{stamp}{ARCHIVE_SUFFIX}"
    return export_project(project, dest, include_runs=True, include_media=False)
