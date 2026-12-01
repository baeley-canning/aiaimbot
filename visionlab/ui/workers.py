"""Background execution helpers so the UI thread never blocks.

* :func:`run_task` - run a Python callable on a QThread with progress/cancel support
* :class:`ProcessBridge` - Qt signals for a :class:`~visionlab.training.process.WorkerProcess` subprocess
"""
from __future__ import annotations

import inspect
import logging
import traceback
from collections.abc import Callable
from typing import Any

from PySide6.QtCore import QObject, QThread, Signal, Slot
from PySide6.QtWidgets import QMessageBox, QProgressDialog, QWidget

from visionlab.training.process import WorkerProcess

log = logging.getLogger(__name__)
_alive: set[Any] = set()  # keep threads/workers referenced until they finish


class FunctionWorker(QObject):
    progress = Signal(int, int, str)
    finished = Signal(object)
    failed = Signal(str, str)

    def __init__(self, fn: Callable[..., Any], args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        super().__init__()
        self.fn, self.args, self.kwargs = fn, args, kwargs
        self._cancel = False

    def cancel(self) -> None:
        self._cancel = True

    def is_cancelled(self) -> bool:
        return self._cancel

    @Slot()
    def run(self) -> None:
        try:
            params = inspect.signature(self.fn).parameters
            var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
            kw = dict(self.kwargs)
            if ("progress" in params or var_kw) and "progress" not in kw:
                kw["progress"] = lambda d, t, m="": self.progress.emit(int(d), int(t), str(m))
            if ("cancelled" in params or var_kw) and "cancelled" not in kw:
                kw["cancelled"] = self.is_cancelled
            result = self.fn(*self.args, **kw)
            self.finished.emit(result)
        except Exception as exc:  # noqa: BLE001
            log.exception("Background task failed")
            self.failed.emit(f"{type(exc).__name__}: {exc}", traceback.format_exc())


class _Relay(QObject):
    """Lives in the UI thread. Worker signals connect to *its* slots, so Qt queues every callback onto the UI
    thread. (Connecting a worker signal straight to a plain Python function would run it in the worker thread,
    and touching widgets from there crashes Qt.)"""

    def __init__(self, on_progress: Callable[..., None], on_done: Callable[..., None], on_error: Callable[..., None]) -> None:
        super().__init__()
        self._p, self._d, self._e = on_progress, on_done, on_error

    @Slot(int, int, str)
    def progress(self, d: int, t: int, m: str) -> None:
        self._p(d, t, m)

    @Slot(object)
    def done(self, result: Any) -> None:
        self._d(result)

    @Slot(str, str)
    def error(self, msg: str, tb: str) -> None:
        self._e(msg, tb)


class TaskHandle:
    def __init__(self, thread: QThread, worker: FunctionWorker, dialog: QProgressDialog | None, relay: _Relay) -> None:
        self.thread, self.worker, self.dialog, self.relay = thread, worker, dialog, relay

    def cancel(self) -> None:
        self.worker.cancel()


def run_task(
    parent: QWidget | None,
    fn: Callable[..., Any],
    *args: Any,
    on_done: Callable[[Any], None] | None = None,
    on_error: Callable[[str, str], None] | None = None,
    on_progress: Callable[[int, int, str], None] | None = None,
    title: str | None = None,
    cancellable: bool = True,
    **kwargs: Any,
) -> TaskHandle:
    """Run ``fn`` in a background thread. If ``title`` is given, a non-blocking progress dialog is shown."""
    thread = QThread()
    worker = FunctionWorker(fn, args, kwargs)
    worker.moveToThread(thread)
    dialog: QProgressDialog | None = None
    if title:
        dialog = QProgressDialog(title, "Cancel" if cancellable else "", 0, 0, parent)
        dialog.setWindowTitle("VisionLab")
        dialog.setMinimumDuration(400)
        dialog.setMinimumWidth(420)
        dialog.setAutoClose(False)
        dialog.setAutoReset(False)
        if not cancellable:
            dialog.setCancelButton(None)
        dialog.canceled.connect(worker.cancel)

    def progress(d: int, t: int, m: str) -> None:
        if dialog:
            dialog.setMaximum(max(t, 1))
            dialog.setValue(min(d, max(t, 1)))
            if m:
                dialog.setLabelText(f"{title}\n{m}")
        if on_progress:
            on_progress(d, t, m)

    def cleanup() -> None:
        if dialog:
            dialog.close()
        thread.quit()

    def done(result: Any) -> None:
        cleanup()
        if on_done:
            on_done(result)

    def error(msg: str, tb: str) -> None:
        cleanup()
        if on_error:
            on_error(msg, tb)
        else:
            show_error(parent, msg, tb)

    relay = _Relay(progress, done, error)  # created here, i.e. in the UI thread
    worker.progress.connect(relay.progress)
    worker.finished.connect(relay.done)
    worker.failed.connect(relay.error)
    thread.started.connect(worker.run)
    handle = TaskHandle(thread, worker, dialog, relay)
    _alive.add(handle)
    thread.finished.connect(lambda: _alive.discard(handle))
    thread.start()
    return handle


def show_error(parent: QWidget | None, message: str, details: str | None = None) -> None:
    box = QMessageBox(parent)
    box.setIcon(QMessageBox.Icon.Critical)
    box.setWindowTitle("VisionLab - error")
    box.setText(message)
    if details:
        box.setDetailedText(details)
    box.exec()


class ProcessBridge(QObject):
    """Exposes a worker subprocess through Qt signals (emitted from the reader thread, queued to the UI)."""

    event = Signal(dict)
    log = Signal(str)
    exited = Signal(int)

    def __init__(self, module: str, args: list[str], parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.proc = WorkerProcess(module, args, on_event=self.event.emit, on_log=self.log.emit, on_exit=self.exited.emit)

    def start(self) -> None:
        self.proc.start()

    def kill(self) -> None:
        self.proc.kill()

    @property
    def running(self) -> bool:
        return self.proc.running
