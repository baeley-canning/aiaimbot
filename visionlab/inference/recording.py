"""Timestamped live MP4 recording with a bounded background encoder."""
from __future__ import annotations

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from fractions import Fraction
from time import perf_counter

import av
import cv2
import numpy as np


class LiveRecorder:
    """One producer submits immutable BGR frames. Encoding and flushing share a worker thread."""

    time_base = Fraction(1, 1000)

    def __init__(self, path: str):
        self.path = path
        self.skipped = 0
        self.frames_written = 0
        self.encode_ms: deque[float] = deque(maxlen=300)
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="live-mp4")
        self._pending: deque[Future] = deque()
        self._container = None
        self._stream = None
        self._start = None
        self._last_pts = -1

    def submit(self, main: np.ndarray, compare: np.ndarray | None, timestamp: float) -> None:
        while self._pending and self._pending[0].done():
            self._pending.popleft().result()
        if len(self._pending) >= 3:
            self.skipped += 1
            return
        self._pending.append(self._worker.submit(self._encode, main, compare, timestamp))

    def _encode(self, main: np.ndarray, compare: np.ndarray | None, timestamp: float) -> None:
        if self._start is None:
            self._start = timestamp
        pts = round(1000 * (timestamp - self._start))
        if pts <= self._last_pts:
            return  # A paused frame may be reprocessed when the user changes a control.
        started = perf_counter()
        image = main if compare is None else np.hstack((main, compare))
        h, w = image.shape[:2]
        if h % 2 or w % 2:
            image = cv2.copyMakeBorder(image, 0, h % 2, 0, w % 2, cv2.BORDER_REPLICATE)
        if self._container is None:
            self._container = av.open(self.path, "w")
            self._stream = self._container.add_stream("libx264", rate=30)
            self._stream.height, self._stream.width = image.shape[:2]
            self._stream.pix_fmt = "yuv420p"
            self._stream.codec_context.time_base = self.time_base
            self._stream.codec_context.thread_count = 4
            # Recording can buffer a few frames inside x264 while the preview keeps moving.
            self._stream.options = {
                "preset": "ultrafast", "tune": "zerolatency", "crf": "20", "x264-params": "sliced-threads=0",
            }
        yuv = cv2.cvtColor(image, cv2.COLOR_BGR2YUV_I420)
        frame = av.VideoFrame.from_ndarray(yuv, format="yuv420p")
        frame.time_base = self.time_base
        frame.pts = pts
        for packet in self._stream.encode(frame):
            self._container.mux(packet)
        self._last_pts = pts
        self.frames_written += 1
        self.encode_ms.append((perf_counter() - started) * 1000)

    @property
    def recorded_fps(self) -> float | None:
        return (self.frames_written - 1) * 1000 / self._last_pts if self._last_pts > 0 else None

    def _finish(self) -> None:
        if self._container is not None:
            try:
                if self._stream is not None:
                    for packet in self._stream.encode():
                        self._container.mux(packet)
            finally:
                self._container.close()

    def close(self) -> None:
        try:
            for future in self._pending:
                future.result()
        finally:
            try:
                self._worker.submit(self._finish).result()
            finally:
                self._worker.shutdown()
