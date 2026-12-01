"""Line-based JSON protocol between worker subprocesses (training, benchmarking) and the UI."""
from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path
from typing import Any

PREFIX = "@@VL@@"


def encode(event: dict[str, Any]) -> str:
    return PREFIX + json.dumps(event, default=str)


def decode(line: str) -> dict[str, Any] | None:
    line = line.strip()
    if not line.startswith(PREFIX):
        return None
    try:
        return json.loads(line[len(PREFIX):])
    except json.JSONDecodeError:
        return None


class EventWriter:
    """Writes protocol events to stdout (for the UI) and appends them to an events.jsonl file (for history)."""

    def __init__(self, events_file: Path | None = None) -> None:
        self.events_file = events_file
        self._lock = threading.Lock()
        # keep a handle on the real stdout: frameworks (Lightning, tqdm) may wrap sys.stdout later
        self._out = sys.__stdout__ or sys.stdout

    def emit(self, type_: str, **payload: Any) -> None:
        event = {"type": type_, "ts": time.time(), **payload}
        line = encode(event)
        with self._lock:
            try:
                self._out.write("\n" + line + "\n")
                self._out.flush()
            except Exception:
                pass
            if self.events_file:
                with open(self.events_file, "a", encoding="utf-8") as f:
                    f.write(json.dumps(event, default=str) + "\n")


def read_events(events_file: Path) -> list[dict[str, Any]]:
    if not events_file.exists():
        return []
    out = []
    for line in events_file.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out
