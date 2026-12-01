"""Main window: sidebar navigation, lazily-constructed pages, status bar with live GPU readout."""
from __future__ import annotations

import importlib
import logging
from typing import Any

from PySide6.QtCore import QByteArray, QSize, Qt, QTimer
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from visionlab import __version__
from visionlab.hardware.gpu import GPUMonitor
from visionlab.ui import theme
from visionlab.ui.state import app_state

log = logging.getLogger(__name__)

NAV: list[tuple[str, str, str, str]] = [  # key, label, module, class
    ("dashboard", "Dashboard", "dashboard", "DashboardPage"),
    ("projects", "Projects", "projects", "ProjectsPage"),
    ("datasets", "Dataset Manager", "datasets", "DatasetsPage"),
    ("annotation", "Annotation Studio", "annotation", "AnnotationPage"),
    ("models", "AI Model Library", "models", "ModelsPage"),
    ("training", "Training Centre", "training", "TrainingPage"),
    ("detection", "Detection Studio", "detection", "DetectionPage"),
    ("tracking", "Tracking Studio", "tracking", "TrackingPage"),
    ("prediction", "Prediction Laboratory", "prediction", "PredictionPage"),
    ("benchmark", "Benchmark Centre", "benchmark", "BenchmarkPage"),
    ("settings", "Settings", "settings", "SettingsPage"),
    ("hardware", "Hardware", "hardware", "HardwarePage"),
    ("integrations", "Integrations", "integrations", "IntegrationsPage"),
]


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.state = app_state()
        self.setWindowTitle(f"VisionLab {__version__}")
        # the application icon (assets/visionlab.ico) is set in app.py; windows inherit it
        self.resize(1500, 920)
        self.setMinimumSize(1100, 700)
        self.pages: dict[str, Any] = {}
        self._tracking_geometry: QByteArray | None = None

        central = QWidget()
        root = QHBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        sidebar = QFrame()
        self.sidebar = sidebar
        sidebar.setObjectName("sidebar")
        sidebar.setFixedWidth(232)
        sl = QVBoxLayout(sidebar)
        sl.setContentsMargins(10, 16, 10, 12)
        brand = QLabel(f"<span style='font-size:15pt;font-weight:700'>Vision<span style='color:{theme.ACCENT_2}'>Lab</span></span>"
                       f"<br><span style='color:{theme.MUTED};font-size:8.5pt'>perception research workstation</span>")
        brand.setContentsMargins(10, 0, 0, 12)
        sl.addWidget(brand)
        self.nav = QListWidget()
        self.nav.setObjectName("nav")
        self.nav.setIconSize(QSize(18, 18))
        for i, (key, label, _m, _c) in enumerate(NAV):
            if key == "settings":
                sep = QListWidgetItem("")
                sep.setFlags(Qt.ItemFlag.NoItemFlags)
                sep.setSizeHint(QSize(10, 12))
                self.nav.addItem(sep)
            item = QListWidgetItem(theme.icon(key, theme.MUTED, 18), label)
            item.setData(Qt.ItemDataRole.UserRole, key)
            self.nav.addItem(item)
        self.nav.currentItemChanged.connect(self._nav_changed)
        sl.addWidget(self.nav, 1)
        self.project_label = QLabel("No project open")
        self.project_label.setObjectName("muted")
        self.project_label.setWordWrap(True)
        self.project_label.setContentsMargins(10, 6, 6, 0)
        sl.addWidget(self.project_label)
        root.addWidget(sidebar)

        self.stack = QStackedWidget()
        root.addWidget(self.stack, 1)
        self._placeholders: dict[str, QWidget] = {}
        for key, *_ in NAV:
            ph = QWidget()
            self._placeholders[key] = ph
            self.stack.addWidget(ph)
        self.setCentralWidget(central)

        sb = self.statusBar()
        self.msg_label = QLabel("")
        self.gpu_label = QLabel("GPU: -")
        sb.addWidget(self.msg_label, 1)
        sb.addPermanentWidget(self.gpu_label)

        self.state.projectChanged.connect(self._project_changed)
        self.state.navigate.connect(self.go)
        self.state.message.connect(self._show_message)

        self.monitor = GPUMonitor()
        self._gpu_timer = QTimer(self)
        self._gpu_timer.timeout.connect(self._sample_gpu)
        self._gpu_timer.start(1000)
        self._restore_geometry()
        self.go("dashboard")

    # ------------------------------------------------------------------ navigation
    def page(self, key: str) -> Any:
        if key not in self.pages:
            entry = next(e for e in NAV if e[0] == key)
            module = importlib.import_module(f"visionlab.ui.pages.{entry[2]}")
            page = getattr(module, entry[3])(self.state)
            idx = self.stack.indexOf(self._placeholders[key])
            self.stack.removeWidget(self._placeholders[key])
            self.stack.insertWidget(idx, page)
            self.pages[key] = page
            if key == "tracking":
                page.compact_requested.connect(self.set_tracking_compact)
        return self.pages[key]

    def go(self, key: str, argument: Any = None) -> None:
        if key != "tracking" and self._tracking_geometry is not None:
            self.set_tracking_compact(False)
        for i in range(self.nav.count()):
            if self.nav.item(i).data(Qt.ItemDataRole.UserRole) == key:
                self.nav.blockSignals(True)
                self.nav.setCurrentRow(i)
                self.nav.blockSignals(False)
                break
        page = self.page(key)
        self.stack.setCurrentWidget(page)
        self._style_nav_icons(key)
        if argument is not None:
            page.navigate_to(argument)

    def set_tracking_compact(self, enabled: bool) -> None:
        if enabled == (self._tracking_geometry is not None):
            return
        if enabled:
            self._tracking_geometry = self.saveGeometry()
        self.pages["tracking"].set_compact(enabled)
        self.sidebar.setVisible(not enabled)
        if enabled:
            self.setMinimumSize(410, 470)
            if self.isMaximized() or self.isFullScreen():
                self.showNormal()
            self.resize(450, 600)
        else:
            self.setMinimumSize(1100, 700)
            self.restoreGeometry(self._tracking_geometry)
            self._tracking_geometry = None

    def _nav_changed(self, current: QListWidgetItem | None, _prev: Any) -> None:
        if current is not None and current.data(Qt.ItemDataRole.UserRole):
            self.go(current.data(Qt.ItemDataRole.UserRole))

    def _style_nav_icons(self, active: str) -> None:
        for i in range(self.nav.count()):
            it = self.nav.item(i)
            key = it.data(Qt.ItemDataRole.UserRole)
            if key:
                it.setIcon(theme.icon(key, theme.ACCENT if key == active else theme.MUTED, 18))

    # ------------------------------------------------------------------ status
    def _project_changed(self, project: Any) -> None:
        if project is None:
            self.project_label.setText("No project open")
            self.setWindowTitle(f"VisionLab {__version__}")
        else:
            self.project_label.setText(f"<b style='color:{theme.TEXT}'>{project.name}</b><br>{project.root.name}")
            self.project_label.setToolTip(str(project.root))
            self.setWindowTitle(f"VisionLab {__version__} - {project.name}")

    def _show_message(self, level: str, text: str) -> None:
        color = {"error": theme.DANGER, "warning": theme.WARNING, "success": theme.SUCCESS}.get(level, theme.MUTED)
        self.msg_label.setText(f"<span style='color:{color}'>{text}</span>")
        QTimer.singleShot(12000, lambda: self.msg_label.setText("") if self.msg_label.text().endswith(f"{text}</span>") else None)

    def _sample_gpu(self) -> None:
        s = self.monitor.sample()
        if s is None:
            self.gpu_label.setText("GPU: not available (CPU mode)")
        else:
            self.gpu_label.setText(f"GPU {s.utilization:.0f}%  |  VRAM {s.memory_used_mb / 1024:.1f} / "
                                   f"{s.memory_total_mb / 1024:.1f} GB  |  {s.temperature_c or 0:.0f} C")
        self.state.gpuSample.emit(s)

    # ------------------------------------------------------------------ lifecycle
    def _restore_geometry(self) -> None:
        geo = self.state.settings.window_geometry
        if geo:
            try:
                self.restoreGeometry(QByteArray.fromBase64(geo.encode()))
            except Exception:
                pass

    def closeEvent(self, event: Any) -> None:
        for page in self.pages.values():
            try:
                page.shutdown()
            except Exception:
                log.exception("page shutdown failed")
        geometry = self._tracking_geometry if self._tracking_geometry is not None else self.saveGeometry()
        self.state.settings.window_geometry = bytes(geometry.toBase64()).decode()
        self.state.settings.save()
        if self.state.api_server is not None:
            self.state.api_server.stop()
        if self.state.gt_receiver is not None:
            self.state.gt_receiver.stop()
        from visionlab.models.manager import get_model_manager

        get_model_manager().release_all()
        if self.state.project is not None:
            self.state.project.close()
        super().closeEvent(event)
