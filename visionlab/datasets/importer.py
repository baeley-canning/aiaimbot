"""Bulk image, folder, image-sequence and video imports."""
from __future__ import annotations

import logging
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from math import floor
from pathlib import Path

import cv2

from visionlab.core.project import IMPORTABLE_IMAGE_EXTS, ImportResult, Project

log = logging.getLogger(__name__)

ProgressFn = Callable[[int, int, str], None]
CancelFn = Callable[[], bool]
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".wmv", ".m4v", ".mpg", ".mpeg"}


def _noop_progress(_done: int, _total: int, _msg: str) -> None:
    pass


def _never() -> bool:
    return False


def find_images(folder: Path, recursive: bool = True) -> list[Path]:
    pattern = "**/*" if recursive else "*"
    return sorted(p for p in Path(folder).glob(pattern) if p.is_file() and p.suffix.lower() in IMPORTABLE_IMAGE_EXTS)


def import_images(
    project: Project,
    paths: Iterable[Path | str],
    dedup: bool = True,
    resize_max: int | None = None,
    source: str = "import",
    progress: ProgressFn = _noop_progress,
    cancelled: CancelFn = _never,
) -> ImportResult:
    paths = [Path(p) for p in paths]
    result = ImportResult()
    with project.db.transaction():
        for i, path in enumerate(paths):
            if cancelled():
                break
            image_id, reason = project.add_image_file(path, source=source, dedup=dedup, resize_max=resize_max)
            if image_id is not None:
                result.added.append(image_id)
            elif reason == "duplicate":
                result.duplicates.append(str(path))
            else:
                result.failed.append((str(path), reason))
            progress(i + 1, len(paths), path.name)
    project.log("images.imported", {"source": source, **{"added": len(result.added), "duplicates": len(result.duplicates), "failed": len(result.failed)}})
    return result


def import_folder(
    project: Project, folder: Path | str, recursive: bool = True, **kw,
) -> ImportResult:
    folder = Path(folder)
    return import_images(project, find_images(folder, recursive), source=f"folder:{folder.name}", **kw)


def import_sequence(project: Project, folder: Path | str, step: int = 1, **kw) -> ImportResult:
    """Import an ordered image sequence (e.g. exported game frames), keeping every ``step``-th frame.

    Images are sorted naturally by file name so frame order is preserved in the project.
    """
    import re

    def natural_key(p: Path) -> list:
        return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", p.name)]

    folder = Path(folder)
    files = sorted(find_images(folder, recursive=False), key=natural_key)[:: max(1, step)]
    return import_images(project, files, source=f"sequence:{folder.name}", **kw)


@dataclass
class VideoInfo:
    path: str
    frames: int
    fps: float
    width: int
    height: int

    @property
    def duration_s(self) -> float:
        return self.frames / self.fps if self.fps else 0.0


def probe_video(path: Path | str) -> VideoInfo:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video {path}")
    try:
        return VideoInfo(
            path=str(path),
            frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            fps=float(cap.get(cv2.CAP_PROP_FPS) or 0.0),
            width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )
    finally:
        cap.release()


def import_video(
    project: Project,
    video_path: Path | str,
    every_n_frames: int | None = None,
    target_fps: float | None = None,
    start_s: float = 0.0,
    end_s: float | None = None,
    max_frames: int | None = None,
    resize_max: int | None = None,
    dedup: bool = True,
    skip_similar: int | None = 4,
    progress: ProgressFn = _noop_progress,
    cancelled: CancelFn = _never,
) -> ImportResult:
    """Extract frames from a video into the project.

    ``target_fps`` samples by presentation time and takes precedence over ``every_n_frames``.
    ``skip_similar`` drops frames whose perceptual hash is within this Hamming distance of the previously
    kept frame - very effective for static game menus / paused footage. ``None`` disables it.
    """
    from visionlab.core.project import dhash, hamming

    video_path = Path(video_path)
    info = probe_video(video_path)
    fps = info.fps or 30.0
    start_s = max(0.0, start_s)
    step = max(1, every_n_frames or 1)
    span = (end_s or info.duration_s) - start_s
    total_expected = max(1, round(max(0, span) * (target_fps or fps / step)))
    if max_frames:
        total_expected = min(total_expected, max_frames)

    result = ImportResult()
    cap = cv2.VideoCapture(str(video_path))
    frame_idx = -1
    in_range = 0
    last_bucket = -1
    last_hash: str | None = None
    try:
        with project.db.transaction():
            # Grab first and convert only selected frames. Keeping the decode index also keeps
            # names stable when a variable-rate recording is imported in separate intervals.
            while cap.grab():
                if cancelled() or (max_frames and len(result.added) >= max_frames):
                    break
                frame_idx += 1
                timestamp = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
                if timestamp == 0 and frame_idx > 0:
                    timestamp = frame_idx / fps
                if timestamp + 1e-8 < start_s:
                    continue
                if end_s and timestamp + 1e-8 >= end_s:
                    break
                if target_fps:
                    bucket = floor((timestamp - start_s) * target_fps + 1e-7)
                    if bucket <= last_bucket:
                        continue
                    last_bucket = bucket
                else:
                    in_range += 1
                    if (in_range - 1) % step:
                        continue
                ok, frame = cap.retrieve()
                if not ok:
                    break
                h = dhash(frame)
                if skip_similar is not None and last_hash is not None and hamming(h, last_hash) <= skip_similar:
                    result.duplicates.append(f"frame {frame_idx} (near-identical)")
                else:
                    name = f"{video_path.stem}_f{frame_idx:07d}.jpg"
                    image_id, reason = project.add_image_array(
                        frame, name, source=f"video:{video_path.name}@{frame_idx}", dedup=dedup,
                        resize_max=resize_max,
                    )
                    if image_id is not None:
                        result.added.append(image_id)
                        last_hash = h
                    elif reason == "duplicate":
                        result.duplicates.append(name)
                    else:
                        result.failed.append((name, reason))
                progress(min(len(result.added) + len(result.duplicates), total_expected), total_expected,
                         f"frame {frame_idx}")
    finally:
        cap.release()
    project.log("video.imported", {"video": video_path.name, "added": len(result.added), "step": step,
                                   "target_fps": target_fps})
    return result
