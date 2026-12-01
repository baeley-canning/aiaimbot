"""Central logging configuration: rotating file log + console + optional in-app sink."""
from __future__ import annotations

import logging
import logging.handlers
from collections.abc import Callable

from visionlab.core.paths import logs_dir

_FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"
_configured = False


class CallbackHandler(logging.Handler):
    """Forwards formatted records to a callable (the UI log console subscribes through this)."""

    def __init__(self, callback: Callable[[str, int], None]) -> None:
        super().__init__()
        self._callback = callback
        self.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s", "%H:%M:%S"))

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self._callback(self.format(record), record.levelno)
        except Exception:  # never let logging break the app
            pass


def configure_logging(level: str = "INFO", filename: str = "visionlab.log") -> None:
    global _configured
    if _configured:
        logging.getLogger().setLevel(level)
        return
    root = logging.getLogger()
    root.setLevel(level)
    file_handler = logging.handlers.RotatingFileHandler(
        logs_dir() / filename, maxBytes=5_000_000, backupCount=3, encoding="utf-8"
    )
    file_handler.setFormatter(logging.Formatter(_FORMAT))
    root.addHandler(file_handler)
    console = logging.StreamHandler()
    console.setFormatter(logging.Formatter(_FORMAT))
    root.addHandler(console)
    # third-party libraries are chatty at INFO
    for noisy in ("PIL", "matplotlib", "urllib3", "httpx", "h5py", "numba"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    _configured = True
