"""Frame sources: images, image sequences, video files, webcams and (permitted) screen capture.

Screen capture is intended for footage you own or have permission to analyse (your own game, recordings,
offline test environments). VisionLab only *reads pixels*; it never injects into or modifies other software.
"""
from __future__ import annotations

import ctypes
import logging
import re
import sys
import time
from abc import ABC, abstractmethod
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from threading import Condition, Lock, Thread
from typing import Any

import cv2
import numpy as np

from visionlab.core.project import IMPORTABLE_IMAGE_EXTS, read_image

log = logging.getLogger(__name__)
_desktop_duplication_lock = Lock()


def _capture_clock():
    if sys.platform != "win32":
        return time.monotonic
    kernel = ctypes.WinDLL("kernel32")
    counter = kernel.QueryPerformanceCounter
    frequency = kernel.QueryPerformanceFrequency
    counter.argtypes = frequency.argtypes = (ctypes.POINTER(ctypes.c_int64),)
    ticks_per_second = ctypes.c_int64()
    if not frequency(ctypes.byref(ticks_per_second)) or ticks_per_second.value <= 0:
        return time.monotonic

    def now() -> float:
        ticks = ctypes.c_int64()
        counter(ctypes.byref(ticks))
        return ticks.value / ticks_per_second.value

    return now


capture_clock = _capture_clock()


@dataclass
class Frame:
    image: np.ndarray
    index: int
    timestamp: float  # seconds (media time for files, wall-clock for live sources)
    source_name: str = ""
    captured_at: float | None = None


class FrameSource(ABC):
    name: str = "source"
    is_live: bool = False

    @abstractmethod
    def read(self) -> Frame | None:
        """Next frame, or None when exhausted."""

    def close(self) -> None:  # noqa: B027
        pass

    def set_paused(self, paused: bool) -> None:  # noqa: B027
        pass

    @property
    def fps(self) -> float:
        return 30.0

    @property
    def total_frames(self) -> int | None:
        return None

    def seek(self, index: int) -> None:  # noqa: B027
        pass

    def __enter__(self) -> "FrameSource":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


def _natural_key(p: Path) -> list[Any]:
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", p.name)]


class ImageListSource(FrameSource):
    def __init__(self, paths: list[Path | str], fps: float = 30.0, name: str = "images") -> None:
        self.paths = [Path(p) for p in paths]
        self._i = 0
        self._fps = fps
        self.name = name

    @classmethod
    def from_folder(cls, folder: Path | str, fps: float = 30.0) -> "ImageListSource":
        folder = Path(folder)
        files = sorted((p for p in folder.iterdir() if p.suffix.lower() in IMPORTABLE_IMAGE_EXTS), key=_natural_key)
        return cls(files, fps, name=folder.name)

    def read(self) -> Frame | None:
        while self._i < len(self.paths):
            p = self.paths[self._i]
            idx = self._i
            self._i += 1
            img = read_image(p)
            if img is not None:
                return Frame(img, idx, idx / self._fps, p.name)
        return None

    def seek(self, index: int) -> None:
        self._i = max(0, min(index, len(self.paths)))

    @property
    def fps(self) -> float:
        return self._fps

    @property
    def total_frames(self) -> int:
        return len(self.paths)


class VideoFileSource(FrameSource):
    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.cap = cv2.VideoCapture(str(self.path))
        if not self.cap.isOpened():
            raise ValueError(f"Cannot open video: {self.path}")
        self._fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 30.0) or 30.0
        self._n = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self._i = 0
        self.name = self.path.name

    def read(self) -> Frame | None:
        ok, img = self.cap.read()
        if not ok:
            return None
        f = Frame(img, self._i, self._i / self._fps, self.name)
        self._i += 1
        return f

    def seek(self, index: int) -> None:
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        self._i = index

    def close(self) -> None:
        self.cap.release()

    @property
    def fps(self) -> float:
        return self._fps

    @property
    def total_frames(self) -> int:
        return self._n


class WebcamSource(FrameSource):
    is_live = True

    def __init__(self, index: int = 0, width: int | None = 1280, height: int | None = 720) -> None:
        backend = cv2.CAP_DSHOW if hasattr(cv2, "CAP_DSHOW") else cv2.CAP_ANY
        self.cap = cv2.VideoCapture(index, backend)
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(index)
        if not self.cap.isOpened():
            raise ValueError(f"Cannot open webcam {index}")
        if width and height:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self._i = 0
        self._t0 = time.perf_counter()
        self.name = f"webcam {index}"

    def read(self) -> Frame | None:
        ok, img = self.cap.read()
        if not ok:
            return None
        f = Frame(img, self._i, time.perf_counter() - self._t0, self.name)
        self._i += 1
        return f

    def close(self) -> None:
        self.cap.release()

    @property
    def fps(self) -> float:
        return float(self.cap.get(cv2.CAP_PROP_FPS) or 30.0)


def _open_desktop_duplication(box: dict[str, int]) -> Any:
    if sys.platform != "win32":
        return None
    try:
        import dxcam

        # MSS reports desktop coordinates. DXcam identifies outputs by size and
        # primary status. Use GDI when a monitor cannot be identified uniquely.
        is_primary = box.get("is_primary", (box["left"], box["top"]) == (0, 0))
        outputs = re.findall(r"Device\[(\d+)\] Output\[(\d+)\]: Res:\((\d+),\s*(\d+)\) Rot:(\d+) Primary:(True|False)",
                             dxcam.output_info())
        matches = [(int(device), int(output), int(rotation))
                   for device, output, width, height, rotation, primary in outputs
                   if (int(width), int(height), primary == "True") == (box["width"], box["height"], is_primary)]
        if len(matches) == 1 and matches[0][2] == 0:
            device, output, _rotation = matches[0]
            return dxcam.create(device_idx=device, output_idx=output, output_color="BGR")
    except ImportError:
        pass
    except Exception:
        log.info("Desktop Duplication initialization failed. Using MSS screen capture.", exc_info=True)
    return None


class ScreenSource(FrameSource):
    """Prefetch one screen frame while the consumer processes the previous one."""

    is_live = True

    def __init__(self, monitor: int = 1, region: tuple[int, int, int, int] | None = None, max_fps: float = 60.0) -> None:
        self._max_fps = max_fps
        self._interval = 1.0 / max_fps
        self._i = 0
        self._t0 = capture_clock()
        self.name = f"screen {monitor}" if not region else f"region {region}"
        self._condition = Condition()
        self._latest: tuple[np.ndarray, float, str] | None = None
        self.capture_backend = "MSS"
        self._image_size: tuple[int, int] | None = None
        self._error: Exception | None = None
        self._paused = True
        self._closed = False
        self._generation = 0
        self._thread = Thread(target=self._capture, args=(monitor, region), name="visionlab-screen", daemon=True)
        self._thread.start()

    @staticmethod
    def monitors() -> list[dict[str, int]]:
        import mss

        with mss.mss() as s:
            return list(s.monitors[1:])

    def _capture(self, monitor: int, region: tuple[int, int, int, int] | None) -> None:
        try:
            import mss

            with mss.mss() as screen, ExitStack() as capture_resources:
                camera = None
                if region:
                    box = dict(zip(("left", "top", "width", "height"), region, strict=True))
                else:
                    monitors = screen.monitors
                    box = monitors[monitor if monitor < len(monitors) else 1]
                    # DXcam shares a camera per output. Keep its ownership on one capture thread.
                    if _desktop_duplication_lock.acquire(blocking=False):
                        capture_resources.callback(_desktop_duplication_lock.release)
                        camera = _open_desktop_duplication(box)
                        if camera is None:
                            capture_resources.close()
                        else:
                            capture_resources.callback(camera.release)
                width, height = box["width"], box["height"]
                with self._condition:
                    self._image_size = width, height
                    self._condition.notify_all()
                next_capture = 0.0
                last_dxgi_frame = capture_clock()
                while True:
                    with self._condition:
                        self._condition.wait_for(lambda: self._closed or (not self._paused and self._latest is None))
                        if self._closed:
                            return
                        now = capture_clock()
                        if now < next_capture:
                            self._condition.wait(next_capture - now)
                            continue
                        generation = self._generation
                    next_capture = now + self._interval
                    image = None
                    backend = "DXGI"
                    if camera is not None:
                        try:
                            image = camera.grab()
                            if image is not None:
                                if image.shape != (height, width, 3):
                                    raise ValueError("Desktop Duplication output dimensions changed")
                                last_dxgi_frame = capture_clock()
                        except Exception:
                            log.info("Desktop Duplication interrupted. Using MSS screen capture.", exc_info=True)
                            capture_resources.close()
                            camera, image = None, None
                        if image is None and camera is not None and now - last_dxgi_frame < .10:
                            continue
                    if image is None:
                        shot = screen.grab(box)
                        timestamp = capture_clock() - self._t0
                        image = cv2.cvtColor(np.asarray(shot), cv2.COLOR_BGRA2BGR)
                        backend = "MSS"
                    else:
                        timestamp = last_dxgi_frame - self._t0
                    with self._condition:
                        if not self._closed and generation == self._generation:
                            self._latest = image, timestamp, backend
                            self._condition.notify_all()
        except Exception as exc:
            with self._condition:
                self._error = exc
                self._condition.notify_all()

    @property
    def fps(self) -> float:
        return self._max_fps

    @property
    def image_size(self) -> tuple[int, int] | None:
        """Wait for capture geometry without starting the stream."""
        with self._condition:
            self._condition.wait_for(lambda: self._image_size is not None or self._error is not None or self._closed)
            if self._error is not None:
                raise self._error
            return self._image_size

    def read(self) -> Frame | None:
        self.set_paused(False)
        with self._condition:
            while True:
                self._condition.wait_for(lambda: self._latest is not None or self._error is not None or self._closed)
                if self._closed:
                    return None
                if self._error is not None:
                    raise self._error
                image, timestamp, backend = self._latest
                self._latest = None
                self._condition.notify_all()
                if capture_clock() - self._t0 - timestamp <= max(0.10, 2 * self._interval):
                    self.capture_backend = backend
                    frame = Frame(image, self._i, timestamp, self.name, captured_at=self._t0 + timestamp)
                    self._i += 1
                    return frame

    def set_paused(self, paused: bool) -> None:
        with self._condition:
            if self._paused != paused:
                self._paused = paused
                self._generation += 1
                self._latest = None
                self._condition.notify_all()

    def close(self) -> None:
        with self._condition:
            self._closed = True
            self._latest = None
            self._condition.notify_all()
        self._thread.join(timeout=2)


def open_source(kind: str, value: Any = None, **kw: Any) -> FrameSource:
    if kind == "image":
        return ImageListSource([value])
    if kind == "images":
        return ImageListSource(list(value))
    if kind == "folder":
        return ImageListSource.from_folder(value, kw.get("fps", 30.0))
    if kind == "video":
        return VideoFileSource(value)
    if kind == "webcam":
        return WebcamSource(int(value or 0))
    if kind == "screen":
        return ScreenSource(int(value or 1), kw.get("region"), kw.get("max_fps", 60.0))
    raise ValueError(f"Unknown source kind {kind}")
