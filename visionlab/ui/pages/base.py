"""Base class for pages: project awareness, debounced refresh on data changes, navigation arguments."""
from __future__ import annotations

from typing import Any

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QMessageBox, QScrollArea, QVBoxLayout, QWidget

from visionlab.core.project import Project
from visionlab.ui.state import AppState


class BasePage(QWidget):
    key = "base"
    title = ""
    topics: tuple[str, ...] = ()  # data-change topics that should trigger a refresh

    def __init__(self, state: AppState, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("page")
        self.state = state
        self._dirty = True
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(200)
        self._timer.timeout.connect(self._do_refresh)
        state.projectChanged.connect(self._on_project_changed)
        state.dataChanged.connect(self._on_data_changed)

    # ------------------------------------------------------------------ helpers
    @property
    def project(self) -> Project | None:
        return self.state.project

    def require_project(self) -> Project | None:
        if self.state.project is None:
            QMessageBox.information(self, "VisionLab", "Open or create a project first (Projects page).")
            self.state.navigate.emit("projects", None)
            return None
        return self.state.project

    def scroll_container(self, margins: int = 22) -> QVBoxLayout:
        """Wrap the page in a scroll area; returns the inner layout to populate."""
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        area = QScrollArea()
        area.setWidgetResizable(True)
        inner = QWidget()
        inner.setObjectName("page")
        lay = QVBoxLayout(inner)
        lay.setContentsMargins(margins, margins, margins, margins)
        lay.setSpacing(14)
        area.setWidget(inner)
        outer.addWidget(area)
        return lay

    def page_layout(self, margins: int = 22) -> QVBoxLayout:
        lay = QVBoxLayout(self)
        lay.setContentsMargins(margins, margins, margins, margins)
        lay.setSpacing(12)
        return lay

    # ------------------------------------------------------------------ refresh machinery
    def _on_project_changed(self, project: Project | None) -> None:
        self._dirty = True
        self.on_project_changed(project)
        if self.isVisible():
            self._timer.start()

    def _on_data_changed(self, topic: str, payload: Any) -> None:
        if topic in self.topics:
            self._dirty = True
            if self.isVisible():
                self._timer.start()

    def _do_refresh(self) -> None:
        self._dirty = False
        self.refresh()

    def showEvent(self, event: Any) -> None:
        super().showEvent(event)
        if self._dirty:
            self._timer.start(0)

    # ------------------------------------------------------------------ overridables
    def on_project_changed(self, project: Project | None) -> None:
        pass

    def refresh(self) -> None:
        pass

    def navigate_to(self, argument: Any) -> None:
        """Called when another page navigates here with an argument."""

    def shutdown(self) -> None:
        """Stop background work before the application exits."""
