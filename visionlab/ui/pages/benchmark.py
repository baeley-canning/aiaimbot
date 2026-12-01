"""Benchmark Centre: compare architectures on identical material under identical conditions."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QHBoxLayout,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from visionlab.benchmarking.runner import BenchmarkConfig, build_test_material, new_benchmark_dir, write_job
from visionlab.models.base import Capability
from visionlab.models.manager import ModelSpec, pretrained_specs, project_specs
from visionlab.models.registry import get_adapter_class
from visionlab.ui import theme
from visionlab.ui.pages.base import BasePage
from visionlab.ui.widgets import BarChart, Card, fill_table, make_table, muted, note, page_header, styled_plot
from visionlab.ui.workers import ProcessBridge

RESOLUTIONS = [320, 416, 480, 512, 640, 800, 960]


class BenchmarkPage(BasePage):
    key = "benchmark"
    topics = ("models", "benchmarks")

    def __init__(self, state: Any) -> None:
        super().__init__(state)
        self.specs: list[ModelSpec] = []
        self.queue: list[tuple[int, Path]] = []
        self.results: list[dict[str, Any]] = []
        self.bridge: ProcessBridge | None = None
        self.cfg: BenchmarkConfig | None = None
        lay = self.page_layout()
        lay.addWidget(page_header("Benchmark Centre", "All models are evaluated with the same images, resolutions, thresholds, "
                                                      "warm-up and metric implementation. Each model runs in a fresh process so "
                                                      "memory numbers are clean. Let your own results decide."))
        split = QSplitter(Qt.Orientation.Horizontal)
        split.addWidget(self._build_config())
        split.addWidget(self._build_results())
        split.setSizes([460, 1040])
        lay.addWidget(split, 1)

    def _build_config(self) -> QWidget:
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setMinimumWidth(440)
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        inner = QWidget()
        lay = QVBoxLayout(inner)
        lay.setContentsMargins(0, 0, 6, 0)
        mc = Card("Models")
        self.model_list = QListWidget()
        self.model_list.setMinimumHeight(220)
        mc.add(self.model_list, 1)
        lay.addWidget(mc)
        cc = Card("Test conditions")
        f = QFormLayout()
        self.material = QComboBox()
        self.material.addItems(["Test split (falls back to val)", "Validation split", "All labeled images", "Video file (speed only)"])
        self.material.currentIndexChanged.connect(self._material_changed)
        self.video_btn = QPushButton("Choose video...")
        self.video_btn.clicked.connect(self._choose_video)
        self.video_path: str | None = None
        self.video_btn.setVisible(False)
        self.res_checks: dict[int | None, QCheckBox] = {None: QCheckBox("native resolution of each model")}
        self.res_checks[None].setChecked(True)
        res_box = QVBoxLayout()
        res_box.addWidget(self.res_checks[None])
        grid = QGridLayout()
        for i, r in enumerate(RESOLUTIONS):
            cb = QCheckBox(str(r))
            self.res_checks[r] = cb
            grid.addWidget(cb, i // 4, i % 4)
        res_box.addLayout(grid)
        self.conf = QDoubleSpinBox()
        self.conf.setRange(0.01, 0.95)
        self.conf.setValue(0.25)
        self.warmup = QSpinBox()
        self.warmup.setRange(0, 200)
        self.warmup.setValue(10)
        self.max_images = QSpinBox()
        self.max_images.setRange(5, 100000)
        self.max_images.setValue(300)
        self.device = QComboBox()
        self.device.addItems(["auto", "cuda:0", "cpu"])
        self.precision = QComboBox()
        self.precision.addItems(["auto", "fp16", "fp32"])
        f.addRow("Material", self.material)
        f.addRow("", self.video_btn)
        f.addRow("Resolutions", res_box)
        f.addRow("Operating confidence", self.conf)
        f.addRow("Warm-up iterations", self.warmup)
        f.addRow("Max images / frames", self.max_images)
        f.addRow("Device", self.device)
        f.addRow("Precision", self.precision)
        cc.add_layout(f)
        cc.add(muted("mAP is computed at a low confidence floor (COCO convention); precision/recall/F1 at the operating "
                     "confidence. Latency includes pre- and post-processing (what an application experiences)."))
        self.run_btn = QPushButton("Run benchmark")
        self.run_btn.setObjectName("primary")
        self.run_btn.clicked.connect(self.run)
        cc.add(self.run_btn)
        lay.addWidget(cc)
        pc = Card("Previous benchmarks")
        self.prev = QComboBox()
        self.prev.activated.connect(self._load_previous)
        pc.add(self.prev)
        exp = QPushButton("Export results CSV...")
        exp.clicked.connect(self.export_csv)
        pc.add(exp)
        lay.addWidget(pc)
        lay.addStretch(1)
        area.setWidget(inner)
        return area

    def _build_results(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(6, 0, 0, 0)
        self.progress = QProgressBar()
        self.progress.setVisible(False)
        self.status = muted("")
        lay.addWidget(self.progress)
        lay.addWidget(self.status)
        self.verdict = note("Run a benchmark to compare models.")
        lay.addWidget(self.verdict)
        charts = QHBoxLayout()
        self.acc_chart = BarChart("Accuracy (mAP50-95)", "mAP")
        self.fps_chart = BarChart("Throughput (FPS)", "frames / s")
        self.scatter = styled_plot("Accuracy vs latency", "mAP50-95", "latency ms (mean)")
        self.scatter.addLegend(offset=(-10, 10), labelTextColor=theme.MUTED)
        for c in (self.acc_chart, self.fps_chart, self.scatter):
            charts.addWidget(c)
        lay.addLayout(charts, 1)
        charts2 = QHBoxLayout()
        self.mem_chart = BarChart("Peak VRAM (MB) and file size (MB)", "MB")
        self.res_plot = styled_plot("mAP50-95 vs resolution", "mAP50-95", "input size")
        self.res_plot.addLegend(offset=(-10, 10), labelTextColor=theme.MUTED)
        charts2.addWidget(self.mem_chart)
        charts2.addWidget(self.res_plot)
        lay.addLayout(charts2, 1)
        self.table = make_table()
        lay.addWidget(self.table, 1)
        return w

    # ------------------------------------------------------------------ data
    def refresh(self) -> None:
        checked = {self.model_list.item(i).data(Qt.ItemDataRole.UserRole) for i in range(self.model_list.count())
                   if self.model_list.item(i).checkState() == Qt.CheckState.Checked}
        self.specs = [s for s in pretrained_specs() if not get_adapter_class(s.architecture).info.has(Capability.OPEN_VOCAB)]
        if self.project:
            self.specs = project_specs(self.project) + self.specs
        self.model_list.clear()
        for i, s in enumerate(self.specs):
            it = QListWidgetItem(("[project] " if s.source == "project" else "") + s.display_name)
            it.setData(Qt.ItemDataRole.UserRole, s.key)
            it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            it.setCheckState(Qt.CheckState.Checked if s.key in checked or (not checked and s.source == "project" and i < 4)
                             else Qt.CheckState.Unchecked)
            self.model_list.addItem(it)
        self.prev.clear()
        if self.project:
            for b in self.project.list_benchmarks():
                self.prev.addItem(f"{b['created_at']}  {b['name']}", b["id"])

    def _material_changed(self, i: int) -> None:
        self.video_btn.setVisible(i == 3)

    def _choose_video(self) -> None:
        start = ""
        if self.project and self.project.get_meta("demo_video"):
            start = str(self.project.resolve(self.project.get_meta("demo_video")))
        f, _ = QFileDialog.getOpenFileName(self, "Benchmark video", start, "Video (*.mp4 *.avi *.mov *.mkv *.webm)")
        if f:
            self.video_path = f
            self.video_btn.setText(Path(f).name)

    # ------------------------------------------------------------------ run
    def run(self) -> None:
        p = self.require_project()
        if not p or self.bridge is not None:
            return
        chosen = [s for s in self.specs if any(self.model_list.item(i).checkState() == Qt.CheckState.Checked and
                                               self.model_list.item(i).data(Qt.ItemDataRole.UserRole) == s.key
                                               for i in range(self.model_list.count()))]
        if not chosen:
            QMessageBox.information(self, "Benchmark", "Select at least one model.")
            return
        source = ["test", "val", "labeled", "video"][self.material.currentIndex()]
        if source == "video" and not self.video_path:
            self._choose_video()
            if not self.video_path:
                return
        resolutions = [r for r, cb in self.res_checks.items() if cb.isChecked()]
        if not resolutions:
            resolutions = [None]
        self.cfg = BenchmarkConfig(
            name=f"{len(chosen)} models on {source}", models=[s.to_dict() for s in chosen], source=source,
            video_path=self.video_path, max_images=self.max_images.value(), max_frames=self.max_images.value(),
            resolutions=resolutions, conf=self.conf.value(), warmup=self.warmup.value(),
            device=self.device.currentText(), precision=self.precision.currentText())
        material = [] if source == "video" else build_test_material(p, source, self.max_images.value())
        if source != "video" and not material:
            QMessageBox.warning(self, "Benchmark", "No labeled test material. Label images (and assign splits) first.")
            return
        out_dir = new_benchmark_dir(p, self.cfg.name)
        self.queue = [(i, write_job(p, self.cfg, s.to_dict(), material, out_dir, i)) for i, s in enumerate(chosen)]
        self.results = []
        self._n_jobs = len(self.queue)
        self.progress.setVisible(True)
        self.progress.setMaximum(self._n_jobs * 100)
        self.progress.setValue(0)
        self.run_btn.setEnabled(False)
        self.verdict.setText(f"Benchmarking {len(chosen)} model(s) on {len(material) or 'video'} "
                             f"{'images' if material else 'frames'}...")
        self._next()

    def _next(self) -> None:
        if not self.queue:
            self._finish()
            return
        idx, job = self.queue.pop(0)
        self._current = (idx, job)
        name = self.cfg.models[idx].get("name") or self.cfg.models[idx]["architecture"]  # type: ignore[union-attr]
        self.status.setText(f"[{idx + 1}/{self._n_jobs}] {name}: starting fresh process...")
        self.bridge = ProcessBridge("visionlab.benchmarking.worker", [str(job)], self)
        self.bridge.event.connect(self._on_event)
        self.bridge.exited.connect(self._on_exit)
        self.bridge.start()

    def _on_event(self, e: dict[str, Any]) -> None:
        idx = self._current[0]
        if e["type"] == "status":
            self.status.setText(f"[{idx + 1}/{self._n_jobs}] {e.get('message')}")
        elif e["type"] == "progress":
            frac = e["done"] / max(1, e["total"])
            self.progress.setValue(int(idx * 100 + frac * 100))

    def _on_exit(self, code: int) -> None:
        idx, job = self._current
        self.bridge = None
        rf = Path(json.loads(job.read_text(encoding="utf-8"))["result_file"])
        if rf.exists():
            self.results.append(json.loads(rf.read_text(encoding="utf-8")))
        else:
            self.results.append({"spec": self.cfg.models[idx], "error": f"worker exited with code {code}"})  # type: ignore[union-attr]
        self.progress.setValue((idx + 1) * 100)
        self._next()

    def _finish(self) -> None:
        self.run_btn.setEnabled(True)
        self.progress.setVisible(False)
        p = self.project
        if p and self.cfg:
            p.save_benchmark(self.cfg.name, self.cfg.to_dict(), self.results)
        self.status.setText("Benchmark complete.")
        self.show_results(self.results)
        self.refresh()

    # ------------------------------------------------------------------ display
    def _load_previous(self, _i: int) -> None:
        p = self.project
        bid = self.prev.currentData()
        if p and bid is not None:
            b = next((x for x in p.list_benchmarks() if x["id"] == bid), None)
            if b:
                self.results = b["results"]
                self.show_results(b["results"])

    def _rows(self, results: list[dict[str, Any]]) -> list[dict[str, Any]]:
        rows = []
        for r in results:
            name = r.get("name") or ModelSpec.from_dict(r["spec"]).display_name
            if r.get("error"):
                rows.append({"model": name, "error": r.get("explanation") or r["error"]})
                continue
            for run in r["runs"]:
                rows.append({"model": name, "imgsz": run["imgsz"], "backend": r.get("backend"), "map50_95": run.get("map50_95"),
                             "map50": run.get("map50"), "precision": run.get("precision"), "recall": run.get("recall"),
                             "f1": run.get("f1"), "fps": run["fps"], "latency_mean": run["latency_ms_mean"],
                             "latency_p95": run["latency_ms_p95"], "vram_mb": r.get("vram_peak_mb"),
                             "size_mb": r.get("file_size_mb"), "load_s": r.get("load_time_s"), "error": None})
        return rows

    def show_results(self, results: list[dict[str, Any]]) -> None:
        rows = self._rows(results)
        cols = ["model", "imgsz", "backend", "map50_95", "map50", "precision", "recall", "f1", "fps", "latency_mean",
                "latency_p95", "vram_mb", "size_mb", "load_s", "error"]
        fill_table(self.table, ["Model", "Img", "Backend", "mAP50-95", "mAP50", "P", "R", "F1", "FPS", "Lat ms", "Lat p95",
                                "VRAM MB", "Size MB", "Load s", "Error"], [[r.get(c) for c in cols] for r in rows])
        ok = [r for r in rows if not r.get("error")]
        if not ok:
            self.verdict.setText("No successful runs. See the Error column.")
            return
        models = list(dict.fromkeys(r["model"] for r in ok))
        sizes = sorted({r["imgsz"] for r in ok})
        has_acc = any(r.get("map50_95") is not None for r in ok)
        if has_acc:
            self.acc_chart.set_data(models, {f"{s}px": [next((r["map50_95"] for r in ok if r["model"] == m and r["imgsz"] == s), 0)
                                                        for m in models] for s in sizes})
        self.fps_chart.set_data(models, {f"{s}px": [next((r["fps"] for r in ok if r["model"] == m and r["imgsz"] == s), 0)
                                                    for m in models] for s in sizes})
        first = {m: next(r for r in ok if r["model"] == m) for m in models}
        self.mem_chart.set_data(models, {"peak VRAM": [first[m].get("vram_mb") or 0 for m in models],
                                         "file size": [first[m].get("size_mb") or 0 for m in models]})
        self.scatter.clear()
        self.res_plot.clear()
        for i, m in enumerate(models):
            col = theme.SERIES[i % len(theme.SERIES)]
            pts = [r for r in ok if r["model"] == m]
            if has_acc:
                self.scatter.plot([r["latency_mean"] for r in pts], [r.get("map50_95") or 0 for r in pts], pen=None, symbol="o",
                                  symbolSize=12, symbolBrush=QColor(col), name=m[:30])
                if len(pts) > 1:
                    self.res_plot.plot([r["imgsz"] for r in pts], [r.get("map50_95") or 0 for r in pts], pen=pg.mkPen(col, width=2),
                                       symbol="o", symbolBrush=col, name=m[:30])
        if has_acc:
            best_acc = max(ok, key=lambda r: r.get("map50_95") or 0)
            fastest = max(ok, key=lambda r: r["fps"])
            self.verdict.setText(f"Most accurate on this data: <b>{best_acc['model']}</b> @ {best_acc['imgsz']}px "
                                 f"(mAP50-95 {best_acc['map50_95']:.3f}, {best_acc['fps']:.0f} FPS).  Fastest: <b>{fastest['model']}</b> "
                                 f"@ {fastest['imgsz']}px ({fastest['fps']:.0f} FPS, mAP50-95 {fastest.get('map50_95') or 0:.3f}).  "
                                 "Measured on your hardware and test material only.")
        else:
            fastest = max(ok, key=lambda r: r["fps"])
            self.verdict.setText(f"Speed-only benchmark (no ground truth). Fastest: <b>{fastest['model']}</b> "
                                 f"({fastest['fps']:.0f} FPS, {fastest['latency_mean']:.1f} ms).")

    def export_csv(self) -> None:
        rows = self._rows(self.results)
        if not rows:
            return
        f, _ = QFileDialog.getSaveFileName(self, "Export benchmark", "benchmark.csv", "CSV (*.csv)")
        if f:
            with open(f, "w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                w.writeheader()
                for r in rows:
                    w.writerow({k: r.get(k) for k in rows[0]})
            self.state.notify(f"Exported {f}", "success")

    def shutdown(self) -> None:
        if self.bridge:
            self.bridge.kill()
