"""Run a worker subprocess and stream its protocol events (Qt-independent, used by the UI and tests)."""
from __future__ import annotations

import logging
import os
import subprocess
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from visionlab.core.paths import REPO_ROOT
from visionlab.training.protocol import decode

log = logging.getLogger(__name__)
CREATE_NO_WINDOW = 0x08000000


def python_executable() -> str:
    """Console python next to the running interpreter (pythonw cannot be relied on for worker pipes)."""
    exe = Path(sys.executable)
    if exe.name.lower() == "pythonw.exe":
        candidate = exe.with_name("python.exe")
        if candidate.exists():
            return str(candidate)
    return str(exe)


def worker_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONPATH"] = str(REPO_ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env.setdefault("TQDM_DISABLE", "0")
    if extra:
        env.update(extra)
    return env


class WorkerProcess:
    def __init__(
        self,
        module: str,
        args: list[str],
        on_event: Callable[[dict[str, Any]], None] | None = None,
        on_log: Callable[[str], None] | None = None,
        on_exit: Callable[[int], None] | None = None,
        env: dict[str, str] | None = None,
        cwd: str | Path | None = None,
    ) -> None:
        self.cmd = [python_executable(), "-u", "-m", module, *args]
        # Never run workers inside the repository: frameworks write default outputs (e.g. ./runs) relative to the
        # working directory, and the repo may live in a OneDrive-synced folder. Default: the job file's folder.
        job_dir = Path(args[0]).parent if args and Path(args[0]).exists() else None
        self.cwd = Path(cwd) if cwd else (job_dir or Path.home())
        self.on_event = on_event or (lambda e: None)
        self.on_log = on_log or (lambda s: None)
        self.on_exit = on_exit or (lambda c: None)
        self.env = worker_env(env)
        self.proc: subprocess.Popen[str] | None = None
        self._thread: threading.Thread | None = None
        self.returncode: int | None = None

    def start(self) -> None:
        flags = CREATE_NO_WINDOW if sys.platform == "win32" else 0
        log.info("Starting worker: %s", " ".join(self.cmd))
        self.proc = subprocess.Popen(
            self.cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, text=True,
            encoding="utf-8", errors="replace", bufsize=1, cwd=str(self.cwd), env=self.env, creationflags=flags,
        )
        self._thread = threading.Thread(target=self._pump, daemon=True, name="worker-reader")
        self._thread.start()

    def _pump(self) -> None:
        assert self.proc is not None and self.proc.stdout is not None
        buffer = ""
        while True:
            chunk = self.proc.stdout.read(1)
            if not chunk:
                break
            if chunk in "\r\n":
                if buffer:
                    self._handle_line(buffer)
                buffer = ""
            else:
                buffer += chunk
        if buffer:
            self._handle_line(buffer)
        self.returncode = self.proc.wait()
        try:
            self.on_exit(self.returncode)
        except Exception:
            log.exception("on_exit callback failed")

    def _handle_line(self, line: str) -> None:
        evt = decode(line)
        try:
            if evt is not None:
                self.on_event(evt)
            elif line.strip():
                self.on_log(line.rstrip())
        except Exception:
            log.exception("worker callback failed")

    @property
    def running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    @property
    def pid(self) -> int | None:
        return self.proc.pid if self.proc else None

    def kill(self) -> None:
        if self.proc and self.proc.poll() is None:
            if sys.platform == "win32":
                # terminate the whole tree (data-loader workers are child processes)
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(self.proc.pid)], capture_output=True,
                               creationflags=CREATE_NO_WINDOW)
            else:
                self.proc.kill()

    def wait(self, timeout: float | None = None) -> int | None:
        if self._thread:
            self._thread.join(timeout)
        return self.returncode
