"""Ground-truth feed from your own game engine - deliberately separate from the vision pipeline.

Your game sends what it *knows* (object ids, classes, positions, velocities) as small JSON datagrams over UDP
to ``127.0.0.1:<port>``. VisionLab records them so you can (a) evaluate tracking/prediction against exact
ground truth and (b) build trajectory datasets for the Prediction Laboratory - without any computer vision.

Datagram format (one JSON object per packet, UTF-8)::

    {"frame": 1234, "t": 20.56, "space": "screen",          # "screen" pixels or "world" units
     "objects": [{"id": 7, "class": "Enemy", "x": 410.0, "y": 220.5, "w": 32, "h": 48,
                  "vx": 120.0, "vy": -3.5}]}

``x, y`` are the object's centre; ``w, h`` (optional) its box size; ``vx, vy`` optional velocities.
A tiny sender for Python is included (:class:`GroundTruthSender`); see docs/GAME_INTEGRATION.md for C# (Unity),
C++ (Unreal) and GDScript (Godot) snippets.
"""
from __future__ import annotations

import json
import logging
import socket
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any

log = logging.getLogger(__name__)


@dataclass
class GTObject:
    id: int
    cls: str
    x: float
    y: float
    w: float | None = None
    h: float | None = None
    vx: float | None = None
    vy: float | None = None

    @property
    def box(self) -> list[float] | None:
        if self.w is None or self.h is None:
            return None
        return [self.x - self.w / 2, self.y - self.h / 2, self.x + self.w / 2, self.y + self.h / 2]


@dataclass
class GTFrame:
    frame: int
    t: float
    space: str
    objects: list[GTObject] = field(default_factory=list)
    received: float = 0.0


def parse_message(data: bytes | str) -> GTFrame:
    msg = json.loads(data)
    objs = [GTObject(int(o["id"]), str(o.get("class", "object")), float(o["x"]), float(o["y"]),
                     _f(o.get("w")), _f(o.get("h")), _f(o.get("vx")), _f(o.get("vy")))
            for o in msg.get("objects", [])]
    return GTFrame(int(msg.get("frame", 0)), float(msg.get("t", time.time())), str(msg.get("space", "screen")), objs,
                   time.time())


def _f(v: Any) -> float | None:
    return None if v is None else float(v)


class GroundTruthReceiver:
    """Background UDP listener (localhost only) that buffers frames and per-object trajectories."""

    def __init__(self, port: int = 9876, host: str = "127.0.0.1", max_frames: int = 100_000) -> None:
        self.host, self.port = host, port
        self.frames: deque[GTFrame] = deque(maxlen=max_frames)
        self.trajectories: dict[int, list[tuple[float, float, float]]] = defaultdict(list)
        self.classes: dict[int, str] = {}
        self._sock: socket.socket | None = None
        self._thread: threading.Thread | None = None
        self._running = False
        self.errors = 0
        self._lock = threading.Lock()

    def start(self) -> None:
        if self._running:
            return
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.bind((self.host, self.port))
        self._sock.settimeout(0.5)
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True, name="gt-receiver")
        self._thread.start()
        log.info("Ground-truth receiver listening on udp://%s:%d", self.host, self.port)

    def _loop(self) -> None:
        assert self._sock is not None
        while self._running:
            try:
                data, _ = self._sock.recvfrom(65535)
            except TimeoutError:
                continue
            except OSError:
                break
            try:
                fr = parse_message(data)
            except Exception:
                self.errors += 1
                continue
            with self._lock:
                self.frames.append(fr)
                for o in fr.objects:
                    self.trajectories[o.id].append((fr.t, o.x, o.y))
                    self.classes[o.id] = o.cls

    def stop(self) -> None:
        self._running = False
        if self._sock:
            self._sock.close()
        if self._thread:
            self._thread.join(1.0)
        self._sock = None

    @property
    def running(self) -> bool:
        return self._running

    def latest(self) -> GTFrame | None:
        with self._lock:
            return self.frames[-1] if self.frames else None

    def snapshot(self) -> dict[int, list[tuple[float, float, float]]]:
        with self._lock:
            return {k: list(v) for k, v in self.trajectories.items()}

    def clear(self) -> None:
        with self._lock:
            self.frames.clear()
            self.trajectories.clear()
            self.classes.clear()

    def save_to_project(self, project: Any, min_points: int = 10, prefix: str = "game") -> int:
        n = 0
        for oid, pts in self.snapshot().items():
            if len(pts) >= min_points:
                project.save_trajectory(f"{prefix} object {oid}", pts, source="game_gt",
                                        class_name=self.classes.get(oid), meta={"object_id": oid})
                n += 1
        return n


class GroundTruthSender:
    """Minimal sender for Python-based games/tools (other engines: see docs/GAME_INTEGRATION.md)."""

    def __init__(self, port: int = 9876, host: str = "127.0.0.1") -> None:
        self.addr = (host, port)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def send(self, frame: int, t: float, objects: list[dict[str, Any]], space: str = "screen") -> None:
        self.sock.sendto(json.dumps({"frame": frame, "t": t, "space": space, "objects": objects}).encode(), self.addr)

    def close(self) -> None:
        self.sock.close()
