"""Dashboard: project overview, live GPU, recent runs and quick actions."""
from __future__ import annotations

from typing import Any

from PySide6.QtWidgets import QGridLayout, QHBoxLayout, QPushButton, QVBoxLayout

from visionlab.ui import theme
from visionlab.ui.pages.base import BasePage
from visionlab.ui.widgets import Card, SeriesPlot, StatTile, fill_table, make_table, muted, note, page_header


class DashboardPage(BasePage):
    key = "dashboard"
    topics = ("images", "annotations", "classes", "runs", "models")

    def __init__(self, state: Any) -> None:
        super().__init__(state)
        lay = self.scroll_container()
        lay.addWidget(page_header("Dashboard", "Overview of the current project, hardware and recent experiments."))

        self.empty_card = Card("Get started")
        self.empty_card.add(muted("No project is open. Create a project for your own data, or generate the example project "
                                  "(synthetic arena scenes with exact labels plus a demo video) to try every feature in minutes."))
        b_new = QPushButton("New project")
        b_new.setObjectName("primary")
        b_ex = QPushButton("Create example project")
        b_open = QPushButton("Open project...")
        b_new.clicked.connect(lambda: self.state.navigate.emit("projects", "new"))
        b_ex.clicked.connect(lambda: self.state.navigate.emit("projects", "example"))
        b_open.clicked.connect(lambda: self.state.navigate.emit("projects", None))
        row = QHBoxLayout()
        for b in (b_new, b_ex, b_open):
            row.addWidget(b)
        row.addStretch(1)
        self.empty_card.add_layout(row)
        lay.addWidget(self.empty_card)

        grid = QGridLayout()
        grid.setSpacing(12)
        self.tiles = {
            "images": StatTile("Images", accent=theme.ACCENT),
            "labeled": StatTile("Labeled / negative", accent=theme.SUCCESS),
            "review": StatTile("AI suggestions to review", accent=theme.STATUS_COLORS["review"]),
            "unlabeled": StatTile("Unlabeled", accent=theme.WARNING),
            "annotations": StatTile("Boxes", accent=theme.ACCENT_2),
            "models": StatTile("Trained models", accent="#4dd0e1"),
        }
        for i, t in enumerate(self.tiles.values()):
            grid.addWidget(t, 0, i)
        lay.addLayout(grid)

        row2 = QHBoxLayout()
        row2.setSpacing(12)
        gpu_card = Card("GPU")
        self.gpu_name = muted("detecting...")
        gpu_card.add(self.gpu_name)
        self.gpu_plot = SeriesPlot(left="%", maxlen=120)
        self.gpu_plot.plot.setYRange(0, 100)
        self.gpu_plot.setMinimumHeight(190)
        gpu_card.add(self.gpu_plot)
        row2.addWidget(gpu_card, 3)

        actions = Card("Quick actions")
        for label, key, arg in [("Import images / video", "datasets", None), ("Annotate", "annotation", None),
                                ("AI-assisted labelling", "annotation", "assist"), ("Train a model", "training", None),
                                ("Test a model", "detection", None), ("Compare models", "benchmark", None)]:
            b = QPushButton(label)
            b.clicked.connect(lambda _=False, k=key, a=arg: self.state.navigate.emit(k, a))
            actions.add(b)
        actions.layout_.addStretch(1)
        row2.addWidget(actions, 1)
        lay.addLayout(row2)

        runs_card = Card("Recent training runs")
        self.runs_table = make_table()
        self.runs_table.setMinimumHeight(180)
        runs_card.add(self.runs_table)
        lay.addWidget(runs_card)
        self.warn_box = QVBoxLayout()
        lay.addLayout(self.warn_box)
        lay.addStretch(1)

        self._t = 0
        state.gpuSample.connect(self._on_gpu)
        self._hw_checked = False

    def _on_gpu(self, s: Any) -> None:
        if s is None or not self.isVisible():
            return
        self._t += 1
        self.gpu_plot.append("Utilisation %", self._t, s.utilization, theme.ACCENT)
        self.gpu_plot.append("VRAM %", self._t, s.memory_percent, theme.ACCENT_2)

    def refresh(self) -> None:
        if not self._hw_checked:
            self._hw_checked = True
            from visionlab.hardware.gpu import detect_hardware
            from visionlab.ui.workers import run_task

            def show(rep: Any) -> None:
                if rep.gpus:
                    g = rep.gpus[0]
                    self.gpu_name.setText(f"{g.name}  |  {g.total_mb / 1024:.1f} GB  |  driver {g.driver_version}  |  "
                                          f"PyTorch {rep.torch_version} (CUDA {rep.torch_cuda_version})")
                else:
                    self.gpu_name.setText("No CUDA GPU detected - running on CPU")
                for w in rep.warnings:
                    self.warn_box.addWidget(note(w, "error"))

            run_task(self, detect_hardware, on_done=show, on_error=lambda m, t: self.gpu_name.setText(m))
        p = self.project
        self.empty_card.setVisible(p is None)
        if p is None:
            for t in self.tiles.values():
                t.set("-")
            self.runs_table.setRowCount(0)
            return
        s = p.summary()
        st = s["status"]
        self.tiles["images"].set(s["images"])
        self.tiles["labeled"].set(f"{st['labeled']} / {st['negative']}")
        self.tiles["review"].set(st["review"])
        self.tiles["unlabeled"].set(st["unlabeled"])
        self.tiles["annotations"].set(s["annotations"])
        self.tiles["models"].set(s["models"])
        runs = p.list_runs()[:8]
        fill_table(self.runs_table, ["Run", "Architecture", "Status", "Best mAP50-95", "mAP50", "Created"],
                   [[r.name, f"{r.architecture}/{r.variant}", r.status, r.metrics.get("map50_95"), r.metrics.get("map50"),
                     r.created_at] for r in runs])
