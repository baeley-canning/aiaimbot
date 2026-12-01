"""Application-wide state shared by all pages (current project, change notifications, GPU samples)."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, Signal

from visionlab.core.project import Project
from visionlab.core.settings import get_settings

log = logging.getLogger(__name__)


class AppState(QObject):
    projectChanged = Signal(object)        # Project | None
    dataChanged = Signal(str, object)      # topic, payload (emitted from any thread -> queued to the UI thread)
    gpuSample = Signal(object)             # GPUSample | None
    navigate = Signal(str, object)         # page key, optional argument (e.g. image id)
    message = Signal(str, str)             # level, text  (status-bar notifications)

    def __init__(self) -> None:
        super().__init__()
        self.project: Project | None = None
        self.settings = get_settings()
        self.api_server: Any = None
        self.gt_receiver: Any = None

    def _forward(self, topic: str, payload: Any) -> None:
        self.dataChanged.emit(topic, payload)

    def open_project(self, path: str | Path) -> Project:
        project = Project.open(path)
        self.set_project(project)
        return project

    def set_project(self, project: Project | None) -> None:
        if self.project is not None:
            self.project.unsubscribe(self._forward)
            if project is None or Path(project.root) != Path(self.project.root):
                self.project.close()
        self.project = project
        if project is not None:
            project.subscribe(self._forward)
            self.settings.add_recent_project(str(project.root))
            self.settings.save()
        self.projectChanged.emit(project)

    def notify(self, text: str, level: str = "info") -> None:
        log.log(logging.WARNING if level in ("warning", "error") else logging.INFO, text)
        self.message.emit(level, text)


_state: AppState | None = None


def app_state() -> AppState:
    global _state
    if _state is None:
        _state = AppState()
    return _state
