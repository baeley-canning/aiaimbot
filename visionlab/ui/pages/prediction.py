"""Prediction Laboratory: compare movement predictors on recorded trajectories and inspect forecasts."""
from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QSlider,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from visionlab.prediction import synthetic
from visionlab.prediction.evaluation import as_array, evaluate_predictors, rollout, split_trajectories
from visionlab.prediction.predictors import PREDICTORS, create_predictor
from visionlab.ui import theme
from visionlab.ui.pages.base import BasePage
from visionlab.ui.widgets import Card, SeriesPlot, fill_table, make_table, muted, note, page_header, styled_plot
from visionlab.ui.workers import run_task


class SyntheticDialog(QDialog):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Generate synthetic trajectories")
        form = QFormLayout(self)
        self.checks = {}
        for p in synthetic.PATTERNS:
            cb = QCheckBox(p.replace("_", " "))
            cb.setChecked(True)
            self.checks[p] = cb
            form.addRow(cb)
        self.count = QSpinBox()
        self.count.setRange(1, 200)
        self.count.setValue(6)
        self.noise = QDoubleSpinBox()
        self.noise.setRange(0, 50)
        self.noise.setValue(1.5)
        self.seconds = QDoubleSpinBox()
        self.seconds.setRange(1, 120)
        self.seconds.setValue(6)
        self.fps = QSpinBox()
        self.fps.setRange(5, 240)
        self.fps.setValue(30)
        form.addRow("Trajectories per pattern", self.count)
        form.addRow("Measurement noise (px)", self.noise)
        form.addRow("Duration (s)", self.seconds)
        form.addRow("Sample rate (Hz)", self.fps)
        ok = QPushButton("Generate")
        ok.setObjectName("primary")
        ok.clicked.connect(self.accept)
        form.addRow(ok)


class PredictionPage(BasePage):
    key = "prediction"
    topics = ("trajectories",)

    def __init__(self, state: Any) -> None:
        super().__init__(state)
        self.params: dict[str, dict[str, Any]] = {k: dict(cls.default_params) for k, cls in PREDICTORS.items()}
        self.trajs: list[dict[str, Any]] = []
        lay = self.page_layout()
        lay.addWidget(page_header("Prediction Laboratory", "Forecast where tracked objects will be. Every predictor reports "
                                                           "uncertainty; 'skill' compares it with simply assuming the object "
                                                           "stops - movement is never assumed to be predictable."))
        split = QSplitter(Qt.Orientation.Horizontal)
        split.addWidget(self._build_left())
        tabs = QTabWidget()
        tabs.addTab(self._build_results(), "Comparison")
        tabs.addTab(self._build_explorer(), "Trajectory explorer")
        split.addWidget(tabs)
        split.setSizes([380, 1100])
        lay.addWidget(split, 1)

    # ------------------------------------------------------------------ left
    def _build_left(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 6, 0)
        data = Card("Trajectories")
        self.traj_list = QListWidget()
        data.add(self.traj_list, 1)
        r = QHBoxLayout()
        for label, fn in [("Synthetic...", self.generate), ("Import CSV...", self.import_csv), ("All", self.check_all),
                          ("Delete", self.delete_selected)]:
            b = QPushButton(label)
            b.clicked.connect(fn)
            r.addWidget(b)
        data.add_layout(r)
        data.add(muted("Sources: Tracking Studio ('Save trajectories'), your game's ground-truth feed (Integrations), "
                       "synthetic patterns or CSV files with t,x,y columns."))
        lay.addWidget(data, 2)
        pc = Card("Predictors")
        self.pred_list = QListWidget()
        for k, cls in PREDICTORS.items():
            it = QListWidgetItem(cls.label)
            it.setData(Qt.ItemDataRole.UserRole, k)
            it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            it.setCheckState(Qt.CheckState.Checked if k in ("last", "cv_ls", "ca_ls", "kalman_cv", "imm", "holt") else Qt.CheckState.Unchecked)
            it.setToolTip(cls.description)
            self.pred_list.addItem(it)
        self.pred_list.currentItemChanged.connect(self._show_params)
        pc.add(self.pred_list, 1)
        self.param_table = QTableWidget(0, 2)
        self.param_table.setHorizontalHeaderLabels(["Parameter", "Value"])
        self.param_table.horizontalHeader().setStretchLastSection(True)
        self.param_table.verticalHeader().setVisible(False)
        self.param_table.setMaximumHeight(140)
        self.param_table.itemChanged.connect(self._param_edited)
        pc.add(self.param_table)
        f = QFormLayout()
        self.horizons = QLineEdit("0.1, 0.25, 0.5, 1.0")
        self.warmup = QSpinBox()
        self.warmup.setRange(1, 100)
        self.warmup.setValue(5)
        self.test_frac = QDoubleSpinBox()
        self.test_frac.setRange(0.1, 0.9)
        self.test_frac.setValue(0.3)
        f.addRow("Horizons (s)", self.horizons)
        f.addRow("Warm-up observations", self.warmup)
        f.addRow("Held-out fraction (learned models)", self.test_frac)
        pc.add_layout(f)
        run = QPushButton("Evaluate predictors")
        run.setObjectName("primary")
        run.clicked.connect(self.evaluate)
        pc.add(run)
        lay.addWidget(pc, 3)
        return w

    # ------------------------------------------------------------------ results
    def _build_results(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 8, 0, 0)
        self.summary = note("Select trajectories and predictors, then press 'Evaluate predictors'.")
        lay.addWidget(self.summary)
        charts = QHBoxLayout()
        self.err_plot = SeriesPlot("Mean error vs horizon", "pixels", "horizon (s)")
        self.skill_plot = SeriesPlot("Skill vs last-position baseline", "skill (1 = perfect, 0 = no better)", "horizon (s)")
        self.cov_plot = SeriesPlot("Calibration: share inside 95% region", "coverage (ideal 0.95)", "horizon (s)")
        for c in (self.err_plot, self.skill_plot, self.cov_plot):
            charts.addWidget(c)
        lay.addLayout(charts, 1)
        self.results = make_table()
        lay.addWidget(self.results, 1)
        return w

    def _build_explorer(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 8, 0, 0)
        row = QHBoxLayout()
        self.ex_traj = QComboBox()
        self.ex_pred = QComboBox()
        for k, cls in PREDICTORS.items():
            self.ex_pred.addItem(cls.label, k)
        self.ex_pred.setCurrentIndex(self.ex_pred.findData("imm"))
        self.ex_h = QDoubleSpinBox()
        self.ex_h.setRange(0.02, 10)
        self.ex_h.setValue(0.5)
        self.ex_h.setSuffix(" s")
        go = QPushButton("Show")
        go.clicked.connect(self.explore)
        for lbl, wd in [("Trajectory", self.ex_traj), ("Predictor", self.ex_pred), ("Horizon", self.ex_h)]:
            row.addWidget(QLabel(lbl))
            row.addWidget(wd)
        row.addWidget(go)
        row.addStretch(1)
        lay.addLayout(row)
        plots = QHBoxLayout()
        self.path_plot = styled_plot("Path (image coordinates)", "y", "x")
        self.path_plot.getPlotItem().invertY(True)
        self.path_plot.setAspectLocked(True)
        self.path_plot.addLegend(offset=(-10, 10), labelTextColor=theme.MUTED)
        self.ex_err = SeriesPlot("Prediction error over time", "pixels", "seconds")
        plots.addWidget(self.path_plot, 3)
        plots.addWidget(self.ex_err, 2)
        lay.addLayout(plots, 1)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.valueChanged.connect(self._slider_moved)
        lay.addWidget(self.slider)
        self.readout = muted("")
        lay.addWidget(self.readout)
        self._ex_data: dict[str, Any] | None = None
        return w

    # ------------------------------------------------------------------ data
    def refresh(self) -> None:
        p = self.project
        self.trajs = p.list_trajectories() if p else []
        checked = {self.traj_list.item(i).data(Qt.ItemDataRole.UserRole) for i in range(self.traj_list.count())
                   if self.traj_list.item(i).checkState() == Qt.CheckState.Checked}
        self.traj_list.clear()
        self.ex_traj.clear()
        for t in self.trajs:
            pts = t["points"]
            dur = pts[-1][0] - pts[0][0] if len(pts) > 1 else 0
            it = QListWidgetItem(f"{t['name']}  ·  {len(pts)} pts  ·  {dur:.1f}s  ·  {t['source']}")
            it.setData(Qt.ItemDataRole.UserRole, t["id"])
            it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            it.setCheckState(Qt.CheckState.Checked if (not checked or t["id"] in checked) else Qt.CheckState.Unchecked)
            self.traj_list.addItem(it)
            self.ex_traj.addItem(t["name"], t["id"])

    def _checked_trajs(self) -> list[dict[str, Any]]:
        ids = {self.traj_list.item(i).data(Qt.ItemDataRole.UserRole) for i in range(self.traj_list.count())
               if self.traj_list.item(i).checkState() == Qt.CheckState.Checked}
        return [t for t in self.trajs if t["id"] in ids]

    def check_all(self) -> None:
        any_unchecked = any(self.traj_list.item(i).checkState() != Qt.CheckState.Checked for i in range(self.traj_list.count()))
        for i in range(self.traj_list.count()):
            self.traj_list.item(i).setCheckState(Qt.CheckState.Checked if any_unchecked else Qt.CheckState.Unchecked)

    def generate(self) -> None:
        p = self.require_project()
        if not p:
            return
        dlg = SyntheticDialog(self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        patterns = [k for k, cb in dlg.checks.items() if cb.isChecked()]
        base = len(self.trajs)
        for pi, pat in enumerate(patterns):
            for i in range(dlg.count.value()):
                arr = synthetic.generate(pat, seconds=dlg.seconds.value(), fps=dlg.fps.value(), noise=dlg.noise.value(),
                                         seed=base * 1000 + pi * 100 + i)
                p.save_trajectory(f"synthetic {pat} #{i + 1}", arr.tolist(), source="synthetic", meta={"pattern": pat})
        self.state.notify(f"Generated {len(patterns) * dlg.count.value()} synthetic trajectories", "success")

    def import_csv(self) -> None:
        p = self.require_project()
        if not p:
            return
        files, _ = QFileDialog.getOpenFileNames(self, "Trajectory CSV files (columns t,x,y)", "", "CSV (*.csv)")
        n = 0
        for f in files:
            rows = []
            with open(f, newline="", encoding="utf-8") as fh:
                reader = csv.reader(fh)
                for r in reader:
                    try:
                        rows.append([float(r[0]), float(r[1]), float(r[2])])
                    except (ValueError, IndexError):
                        continue  # header or malformed line
            if len(rows) >= 5:
                p.save_trajectory(Path(f).stem, rows, source="csv")
                n += 1
        self.state.notify(f"Imported {n} trajectories", "success")

    def delete_selected(self) -> None:
        p = self.project
        it = self.traj_list.currentItem()
        if p and it:
            p.delete_trajectories([it.data(Qt.ItemDataRole.UserRole)])

    # ------------------------------------------------------------------ parameters
    def _show_params(self, item: QListWidgetItem | None, _prev: Any = None) -> None:
        self.param_table.blockSignals(True)
        self.param_table.setRowCount(0)
        if item is None:
            self.param_table.blockSignals(False)
            return
        key = item.data(Qt.ItemDataRole.UserRole)
        for r, (k, v) in enumerate(self.params[key].items()):
            self.param_table.insertRow(r)
            name = QTableWidgetItem(k)
            name.setFlags(name.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.param_table.setItem(r, 0, name)
            self.param_table.setItem(r, 1, QTableWidgetItem(str(v)))
        self.param_table.blockSignals(False)

    def _param_edited(self, item: QTableWidgetItem) -> None:
        cur = self.pred_list.currentItem()
        if cur is None or item.column() != 1:
            return
        key = cur.data(Qt.ItemDataRole.UserRole)
        name = self.param_table.item(item.row(), 0).text()
        try:
            self.params[key][name] = type(PREDICTORS[key].default_params[name])(float(item.text()))
        except ValueError:
            item.setText(str(self.params[key][name]))

    def _horizons(self) -> list[float]:
        try:
            hs = [float(x) for x in self.horizons.text().replace(";", ",").split(",") if x.strip()]
            return sorted(h for h in hs if h > 0) or [0.5]
        except ValueError:
            return [0.1, 0.25, 0.5, 1.0]

    # ------------------------------------------------------------------ evaluation
    def evaluate(self) -> None:
        trajs = self._checked_trajs()
        keys = [self.pred_list.item(i).data(Qt.ItemDataRole.UserRole) for i in range(self.pred_list.count())
                if self.pred_list.item(i).checkState() == Qt.CheckState.Checked]
        if not trajs or not keys:
            QMessageBox.information(self, "Prediction", "Select at least one trajectory and one predictor.")
            return
        arrays = [as_array(t["points"]) for t in trajs]
        horizons = self._horizons()
        needs_fit = any(PREDICTORS[k].requires_fit for k in keys)
        if needs_fit and len(arrays) >= 2:
            fit, test = split_trajectories(arrays, self.test_frac.value(), seed=0)
        else:
            fit, test = None, arrays
        params, warmup = {k: dict(v) for k, v in self.params.items()}, self.warmup.value()

        def work() -> Any:
            return evaluate_predictors(test, keys, horizons, params=params, warmup=warmup, fit_trajectories=fit), len(test), \
                len(fit or [])

        run_task(self, work, title="Evaluating predictors...", on_done=self._show_results)

    def _show_results(self, out: Any) -> None:
        reports, n_test, n_fit = out
        rows = []
        self.err_plot.clear()
        self.skill_plot.clear()
        self.cov_plot.clear()
        for i, rep in enumerate(reports):
            col = theme.SERIES[i % len(theme.SERIES)]
            hs = [h.horizon for h in rep.horizons]
            self.err_plot.set_series(rep.label, hs, [h.ade for h in rep.horizons], col)
            self.skill_plot.set_series(rep.label, hs, [h.skill for h in rep.horizons], col)
            self.cov_plot.set_series(rep.label, hs, [h.coverage95 for h in rep.horizons], col)
            for h in rep.horizons:
                rows.append([rep.label, h.horizon, h.n, h.ade, h.median, h.rmse, h.p90, h.skill, h.coverage68, h.coverage95, h.nll])
        fill_table(self.results, ["Predictor", "Horizon s", "Samples", "Mean err", "Median", "RMSE", "P90", "Skill",
                                  "Cov 68%", "Cov 95%", "NLL"], rows)
        best = {}
        for rep in reports:
            for h in rep.horizons:
                if not math.isnan(h.ade) and (h.horizon not in best or h.ade < best[h.horizon][1]):
                    best[h.horizon] = (rep.label, h.ade, h.skill)
        txt = "  ".join(f"<b>{hz}s</b>: {lbl} ({err:.1f}px, skill {sk:.2f})" for hz, (lbl, err, sk) in sorted(best.items()))
        unpredictable = [hz for hz, (_l, _e, sk) in best.items() if sk <= 0.05]
        extra = (f"<br><span style='color:{theme.WARNING}'>At {', '.join(f'{h}s' for h in sorted(unpredictable))} no model beats "
                 "the last-position baseline: the movement is effectively unpredictable at that horizon.</span>") if unpredictable else ""
        split = f" Learned predictors were fitted on {n_fit} other trajectories." if n_fit else ""
        self.summary.setText(f"Evaluated on {n_test} trajectories.{split}<br>Best per horizon - {txt}{extra}")

    # ------------------------------------------------------------------ explorer
    def explore(self) -> None:
        tid = self.ex_traj.currentData()
        traj = next((t for t in self.trajs if t["id"] == tid), None)
        if traj is None:
            return
        arr = as_array(traj["points"])
        key = self.ex_pred.currentData()
        fit = [as_array(t["points"]) for t in self.trajs if t["id"] != tid] if PREDICTORS[key].requires_fit else None
        h = self.ex_h.value()
        ro = rollout(arr, key, h, self.params.get(key), warmup=self.warmup.value(), fit_trajectories=fit)
        self._ex_data = {"arr": arr, "key": key, "h": h, "ro": ro, "fit": fit}
        pl = self.path_plot
        pl.clear()
        pl.plot(arr[:, 1], arr[:, 2], pen=pg.mkPen(theme.MUTED, width=2), name="observed path")
        if len(ro["x"]):
            pl.plot(ro["x"], ro["y"], pen=None, symbol="o", symbolSize=4, symbolBrush=pg.mkBrush(108, 140, 255, 140),
                    symbolPen=None, name=f"forecast +{h}s")
        self._marker = pl.plot([], [], pen=None, symbol="o", symbolSize=12, symbolBrush=theme.SUCCESS, name="now")
        self._pred_marker = pl.plot([], [], pen=None, symbol="x", symbolSize=14, symbolPen=pg.mkPen(theme.ACCENT_2, width=3),
                                    name="predicted")
        self._truth_marker = pl.plot([], [], pen=None, symbol="+", symbolSize=14, symbolPen=pg.mkPen(theme.WARNING, width=2),
                                     name="actual later")
        self._ellipse = pl.plot([], [], pen=pg.mkPen(theme.ACCENT_2, width=1, style=Qt.PenStyle.DashLine))
        self.ex_err.clear()
        if len(ro["t"]):
            t0 = arr[0, 0]
            self.ex_err.set_series("error", ro["t"] - t0, ro["error"], theme.DANGER)
            self.ex_err.set_series("predicted 1-sigma", ro["t"] - t0, ro["sigma"], theme.ACCENT, dashed=True)
        self.slider.setRange(self.warmup.value(), max(self.warmup.value(), len(arr) - 1))
        self.slider.setValue(min(len(arr) - 1, self.warmup.value() + len(arr) // 3))
        self._slider_moved(self.slider.value())

    def _slider_moved(self, i: int) -> None:
        d = self._ex_data
        if not d:
            return
        arr, key, h = d["arr"], d["key"], d["h"]
        i = min(i, len(arr) - 1)
        pred = create_predictor(key, **self.params.get(key, {}))
        if pred.requires_fit and d["fit"]:
            pred.fit(d["fit"])
        for row in arr[: i + 1]:
            pred.observe(*row)
        p = pred.predict(h)
        self._marker.setData([arr[i, 1]], [arr[i, 2]])
        if p is None:
            self.readout.setText("not enough observations yet")
            return
        self._pred_marker.setData([p.x], [p.y])
        a, b, ang = p.ellipse(0.95)
        th = np.linspace(0, 2 * np.pi, 60)
        ca, sa = math.cos(math.radians(ang)), math.sin(math.radians(ang))
        ex = p.x + a * np.cos(th) * ca - b * np.sin(th) * sa
        ey = p.y + a * np.cos(th) * sa + b * np.sin(th) * ca
        self._ellipse.setData(ex, ey)
        t_target = arr[i, 0] + h
        truth = ""
        if t_target <= arr[-1, 0]:
            tx, ty = np.interp(t_target, arr[:, 0], arr[:, 1]), np.interp(t_target, arr[:, 0], arr[:, 2])
            self._truth_marker.setData([tx], [ty])
            truth = f"  ·  actual ({tx:.1f}, {ty:.1f})  ·  error {math.hypot(tx - p.x, ty - p.y):.1f}px"
        else:
            self._truth_marker.setData([], [])
        extra = "  ·  " + ", ".join(f"{k}={v}" for k, v in p.extra.items()) if p.extra else ""
        self.readout.setText(
            f"t={arr[i, 0] - arr[0, 0]:.2f}s  ·  position ({arr[i, 1]:.1f}, {arr[i, 2]:.1f})  ·  velocity ({p.vx:.1f}, {p.vy:.1f}) px/s"
            f"  ·  acceleration ({p.ax:.1f}, {p.ay:.1f}) px/s²  ·  predicted +{h}s ({p.x:.1f}, {p.y:.1f}) ± {p.sigma:.1f}px{truth}{extra}")
