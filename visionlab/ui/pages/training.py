"""Training Centre: configure, recommend, launch, monitor (live metrics + GPU), pause/stop/resume, compare runs."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from visionlab.hardware.profiles import load_profiles
from visionlab.models.base import Capability
from visionlab.models.registry import get_adapter_class, list_adapters
from visionlab.training import service
from visionlab.training.recommend import estimate_train_vram, recommend
from visionlab.ui import theme
from visionlab.ui.pages.base import BasePage
from visionlab.ui.widgets import Card, SeriesPlot, StatTile, fill_table, make_table, muted, note, page_header, selected_data
from visionlab.ui.workers import ProcessBridge


class TrainingPage(BasePage):
    key = "training"
    topics = ("runs",)

    def __init__(self, state: Any) -> None:
        super().__init__(state)
        self.bridge: ProcessBridge | None = None
        self.run_id: int | None = None
        self._paused = False
        self._t_start = 0.0
        self._speed_hist: list[tuple[float, int]] = []
        self._epoch_times: list[float] = []
        self._nb = 1
        self._epochs = 1
        self._best = 0.0
        self._gpu_t = 0

        root = QVBoxLayout(self)
        root.setContentsMargins(22, 22, 22, 22)
        root.addWidget(page_header("Training Centre", "Train RF-DETR or YOLO26 on your verified data. Each run is isolated in its "
                                                      "own folder and subprocess - nothing is overwritten and the UI never blocks."))
        split = QSplitter(Qt.Orientation.Horizontal)
        root.addWidget(split, 1)
        split.addWidget(self._build_config())
        split.addWidget(self._build_monitor())
        split.setSizes([470, 1030])
        state.gpuSample.connect(self._on_gpu)

    # ------------------------------------------------------------------ config panel
    def _build_config(self) -> QWidget:
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setMinimumWidth(450)
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        inner = QWidget()
        lay = QVBoxLayout(inner)
        lay.setContentsMargins(0, 0, 8, 0)
        card = Card("Configuration")
        f = QFormLayout()
        f.setLabelAlignment(Qt.AlignmentFlag.AlignRight)
        self.name = QLineEdit()
        self.arch = QComboBox()
        for cls in list_adapters():
            if cls.info.has(Capability.TRAIN):
                self.arch.addItem(cls.info.name, cls.info.key)
        self.variant = QComboBox()
        self.arch.currentIndexChanged.connect(self._arch_changed)
        self.pretrained = QCheckBox("Start from pretrained weights")
        self.pretrained.setToolTip("Fine-tune from COCO-pretrained weights (strongly recommended for small datasets)")
        self.pretrained.setChecked(True)
        self.profile = QComboBox()
        for key, prof in load_profiles().items():
            self.profile.addItem(prof.label, key)
        self.epochs = self._spin(1, 2000, 100)
        self.imgsz = self._spin(64, 2048, 640, step=32)
        self.batch = self._spin(1, 256, 8)
        self.accum = self._spin(1, 64, 1)
        self.lr_auto = QCheckBox("auto")
        self.lr_auto.setChecked(True)
        self.lr = QDoubleSpinBox()
        self.lr.setDecimals(6)
        self.lr.setRange(1e-6, 1.0)
        self.lr.setSingleStep(1e-4)
        self.lr.setValue(0.001)
        self.lr_auto.toggled.connect(lambda c: self.lr.setEnabled(not c))
        self.lr.setEnabled(False)
        self.optimizer = QComboBox()
        self.optimizer.addItems(service.OPTIMIZERS)
        self.wd_auto = QCheckBox("auto")
        self.wd_auto.setChecked(True)
        self.wd = QDoubleSpinBox()
        self.wd.setDecimals(6)
        self.wd.setRange(0, 1)
        self.wd.setValue(0.0005)
        self.wd.setEnabled(False)
        self.wd_auto.toggled.connect(lambda c: self.wd.setEnabled(not c))
        self.aug = QComboBox()
        self.aug.addItems(list(service.AUGMENTATION_PRESETS))
        self.aug.setCurrentText("default")
        self.patience = self._spin(0, 1000, 20)
        self.patience.setSpecialValueText("off")
        self.ckpt = self._spin(1, 1000, 10)
        self.device = QComboBox()
        self.device.addItems(["auto", "cuda:0", "cpu"])
        self.amp = QCheckBox("Mixed precision (AMP)")
        self.amp.setChecked(True)
        self.workers = self._spin(0, 16, 4)
        self.cache = QCheckBox("Cache images in RAM")
        self.unverified = QCheckBox("Include unverified AI suggestions (not recommended)")
        self.unverified.setStyleSheet(f"color: {theme.WARNING};")
        self.split_tr, self.split_va, self.split_te = (self._dspin(v) for v in (80, 15, 5))
        self.seed = self._spin(0, 10**6, 42)
        lr_row = QHBoxLayout()
        lr_row.addWidget(self.lr_auto)
        lr_row.addWidget(self.lr, 1)
        wd_row = QHBoxLayout()
        wd_row.addWidget(self.wd_auto)
        wd_row.addWidget(self.wd, 1)
        split_row = QHBoxLayout()
        for w in (self.split_tr, self.split_va, self.split_te):
            split_row.addWidget(w)
        for label, w in [("Run name", self.name), ("Architecture", self.arch), ("Model size", self.variant), ("", self.pretrained),
                         ("Performance profile", self.profile)]:
            f.addRow(label, w)
        card.add_layout(f)
        rec_btn = QPushButton("Recommend settings for this GPU")
        rec_btn.setObjectName("primary")
        rec_btn.clicked.connect(self.apply_recommendation)
        card.add(rec_btn)
        self.vram_bar = QProgressBar()
        self.vram_bar.setFormat("estimated VRAM %v MB")
        card.add(self.vram_bar)
        self.rec_notes = muted("")
        card.add(self.rec_notes)
        f2 = QFormLayout()
        f2.setLabelAlignment(Qt.AlignmentFlag.AlignRight)
        for label, w in [("Epochs", self.epochs), ("Image size", self.imgsz), ("Batch size", self.batch),
                         ("Gradient accumulation", self.accum), ("Learning rate", lr_row), ("Optimiser", self.optimizer),
                         ("Weight decay", wd_row), ("Augmentation", self.aug), ("Early-stop patience", self.patience),
                         ("Checkpoint every N epochs", self.ckpt), ("Device", self.device), ("", self.amp),
                         ("Data workers", self.workers), ("", self.cache), ("Split % train/val/test", split_row),
                         ("Seed", self.seed), ("", self.unverified)]:
            f2.addRow(label, w)
        card.add_layout(f2)
        for w in (self.imgsz, self.batch):
            w.valueChanged.connect(self._update_vram_estimate)
        self.variant.currentIndexChanged.connect(self._update_vram_estimate)
        btns = QHBoxLayout()
        save = QPushButton("Save config")
        save.clicked.connect(self.save_config)
        load = QPushButton("Load config")
        load.clicked.connect(self.load_config)
        btns.addWidget(save)
        btns.addWidget(load)
        card.add_layout(btns)
        self.start_btn = QPushButton("Start training")
        self.start_btn.setObjectName("primary")
        self.start_btn.setMinimumHeight(38)
        self.start_btn.clicked.connect(self.start)
        card.add(self.start_btn)
        lay.addWidget(card)
        lay.addStretch(1)
        area.setWidget(inner)
        self._arch_changed()
        prof_key = self.state.settings.performance_profile
        self.profile.setCurrentIndex(max(0, self.profile.findData(prof_key)))
        return area

    @staticmethod
    def _spin(lo: int, hi: int, val: int, step: int = 1) -> QSpinBox:
        s = QSpinBox()
        s.setRange(lo, hi)
        s.setSingleStep(step)
        s.setValue(val)
        return s

    @staticmethod
    def _dspin(val: float) -> QDoubleSpinBox:
        s = QDoubleSpinBox()
        s.setRange(0, 100)
        s.setDecimals(0)
        s.setValue(val)
        return s

    # ------------------------------------------------------------------ monitor panel
    def _build_monitor(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(8, 0, 0, 0)
        status = Card()
        top = QHBoxLayout()
        self.status_label = QLabel("<b>Idle</b>")
        self.status_label.setObjectName("h2")
        top.addWidget(self.status_label, 1)
        self.pause_btn = QPushButton("Pause")
        self.pause_btn.clicked.connect(self.toggle_pause)
        self.stop_btn = QPushButton("Stop safely")
        self.stop_btn.setToolTip("Finish the current batch, validate, save a checkpoint and end the run")
        self.stop_btn.clicked.connect(self.stop)
        self.kill_btn = QPushButton("Force kill")
        self.kill_btn.setObjectName("danger")
        self.kill_btn.clicked.connect(self.kill)
        for b in (self.pause_btn, self.stop_btn, self.kill_btn):
            b.setEnabled(False)
            top.addWidget(b)
        status.add_layout(top)
        self.epoch_bar = QProgressBar()
        self.epoch_bar.setFormat("epoch %v / %m")
        self.batch_bar = QProgressBar()
        self.batch_bar.setFormat("batch %v / %m")
        status.add(self.epoch_bar)
        status.add(self.batch_bar)
        tiles = QGridLayout()
        self.tiles = {k: StatTile(lbl) for k, lbl in [("eta", "Remaining (est.)"), ("speed", "Speed"), ("elapsed", "Elapsed"),
                                                      ("best", "Best mAP50-95"), ("gpu", "GPU utilisation"), ("vram", "VRAM used")]}
        for i, t in enumerate(self.tiles.values()):
            tiles.addWidget(t, 0, i)
        status.add_layout(tiles)
        self.error_box = note("", "error")
        self.error_box.hide()
        status.add(self.error_box)
        lay.addWidget(status)
        charts = QHBoxLayout()
        self.loss_plot = SeriesPlot("Loss", bottom="epoch")
        self.metric_plot = SeriesPlot("Validation metrics", bottom="epoch")
        self.gpu_plot = SeriesPlot("GPU", left="%", maxlen=600)
        self.gpu_plot.plot.setYRange(0, 100)
        for c in (self.loss_plot, self.metric_plot, self.gpu_plot):
            c.setMinimumHeight(230)
            charts.addWidget(c)
        lay.addLayout(charts, 2)
        tabs = QTabWidget()
        runs_w = QWidget()
        rl = QVBoxLayout(runs_w)
        rl.setContentsMargins(0, 6, 0, 0)
        bar = QHBoxLayout()
        for label, fn in [("Show curves", self.view_run), ("Compare selected", self.compare_runs), ("Resume", self.resume_run),
                          ("Open folder", self.open_run_folder), ("Delete", self.delete_run)]:
            b = QPushButton(label)
            if label == "Delete":
                b.setObjectName("danger")
            b.clicked.connect(fn)
            bar.addWidget(b)
        bar.addStretch(1)
        rl.addLayout(bar)
        self.runs_table = make_table(multi=True)
        self.runs_table.doubleClicked.connect(lambda _i: self.view_run())
        rl.addWidget(self.runs_table, 1)
        tabs.addTab(runs_w, "Training runs")
        self.console = QPlainTextEdit()
        self.console.setReadOnly(True)
        self.console.setMaximumBlockCount(4000)
        self.console.setStyleSheet("font-family: Consolas, 'Cascadia Mono', monospace; font-size: 9pt;")
        tabs.addTab(self.console, "Log")
        lay.addWidget(tabs, 2)
        return w

    # ------------------------------------------------------------------ config helpers
    def _arch_changed(self) -> None:
        key = self.arch.currentData()
        if not key:
            return
        cls = get_adapter_class(key)
        self.variant.blockSignals(True)
        self.variant.clear()
        for v in cls.info.variants:
            self.variant.addItem(v.label, v.key)
        self.variant.setCurrentIndex(max(0, self.variant.findData(cls.info.default_variant)))
        self.variant.blockSignals(False)
        self.imgsz.setValue(cls.info.variant(self.variant.currentData()).native_imgsz)
        self.optimizer.setEnabled(key == "yolo26")
        self.accum.setEnabled(key == "rfdetr")
        if not self.name.text() or self.name.text().startswith(("yolo26", "rfdetr")):
            self.name.setText(f"{key}-{self.variant.currentData()}")
        self._update_vram_estimate()

    def _update_vram_estimate(self) -> None:
        key = self.arch.currentData()
        if not key:
            return
        v = get_adapter_class(key).info.variant(self.variant.currentData())
        est = estimate_train_vram(v, self.imgsz.value(), self.batch.value(), self.amp.isChecked())
        from visionlab.hardware.gpu import total_vram_mb

        total = total_vram_mb() or 8192
        self.vram_bar.setMaximum(int(total))
        self.vram_bar.setValue(int(min(est, total)))
        self.vram_bar.setFormat(f"estimated training VRAM {est / 1024:.1f} / {total / 1024:.1f} GB")
        over = est > total * 0.92
        self.vram_bar.setStyleSheet(f"QProgressBar::chunk {{ background: {theme.DANGER if over else theme.ACCENT}; }}")

    def apply_recommendation(self) -> None:
        key = self.arch.currentData()
        n = None
        if self.project:
            st = self.project.image_status_counts()
            n = st["labeled"] + st["negative"]
        rec = recommend(key, self.variant.currentData(), self.profile.currentData(), n_images=n,
                        device="cpu" if self.device.currentText() == "cpu" else "cuda:0")
        self.variant.setCurrentIndex(max(0, self.variant.findData(rec.variant)))
        self.imgsz.setValue(rec.imgsz)
        self.batch.setValue(rec.batch)
        self.accum.setValue(rec.grad_accum_steps)
        self.amp.setChecked(rec.amp)
        self.workers.setValue(rec.workers)
        self.epochs.setValue(rec.epochs)
        self.patience.setValue(rec.patience)
        self.cache.setChecked(rec.cache_images)
        free = f"{rec.free_vram_mb:.0f} MB free" if rec.free_vram_mb else "no GPU"
        self.rec_notes.setText(f"Recommended for {free}: batch {rec.batch} @ {rec.imgsz}px (~{rec.est_vram_mb / 1024:.1f} GB). "
                               + " ".join(rec.notes))
        self._update_vram_estimate()

    def current_config(self) -> service.TrainingConfig:
        return service.TrainingConfig(
            name=self.name.text().strip() or "run", architecture=self.arch.currentData(), variant=self.variant.currentData(),
            epochs=self.epochs.value(), imgsz=self.imgsz.value(), batch=self.batch.value(), grad_accum_steps=self.accum.value(),
            lr=None if self.lr_auto.isChecked() else self.lr.value(), optimizer=self.optimizer.currentText(),
            weight_decay=None if self.wd_auto.isChecked() else self.wd.value(), augmentation_preset=self.aug.currentText(),
            patience=self.patience.value(), checkpoint_period=self.ckpt.value(), device=self.device.currentText(),
            amp=self.amp.isChecked(), workers=self.workers.value(), seed=self.seed.value(), pretrained=self.pretrained.isChecked(),
            cache_images=self.cache.isChecked(), include_unverified=self.unverified.isChecked(),
            split=(self.split_tr.value(), self.split_va.value(), self.split_te.value()),
        )

    def set_config(self, cfg: service.TrainingConfig) -> None:
        self.arch.setCurrentIndex(max(0, self.arch.findData(cfg.architecture)))
        self.variant.setCurrentIndex(max(0, self.variant.findData(cfg.variant)))
        self.name.setText(cfg.name)
        for w, v in [(self.epochs, cfg.epochs), (self.imgsz, cfg.imgsz), (self.batch, cfg.batch), (self.accum, cfg.grad_accum_steps),
                     (self.patience, cfg.patience), (self.ckpt, cfg.checkpoint_period), (self.workers, cfg.workers), (self.seed, cfg.seed)]:
            w.setValue(int(v))
        self.lr_auto.setChecked(cfg.lr is None)
        if cfg.lr:
            self.lr.setValue(cfg.lr)
        self.wd_auto.setChecked(cfg.weight_decay is None)
        if cfg.weight_decay is not None:
            self.wd.setValue(cfg.weight_decay)
        self.optimizer.setCurrentText(cfg.optimizer)
        self.aug.setCurrentText(cfg.augmentation_preset)
        self.device.setCurrentText(cfg.device)
        self.amp.setChecked(cfg.amp)
        self.pretrained.setChecked(cfg.pretrained)
        self.cache.setChecked(cfg.cache_images)
        self.unverified.setChecked(cfg.include_unverified)
        self.split_tr.setValue(cfg.split[0])
        self.split_va.setValue(cfg.split[1])
        self.split_te.setValue(cfg.split[2])

    def save_config(self) -> None:
        f, _ = QFileDialog.getSaveFileName(self, "Save training configuration", f"{self.name.text()}.json", "JSON (*.json)")
        if f:
            Path(f).write_text(json.dumps(self.current_config().to_dict(), indent=2), encoding="utf-8")

    def load_config(self) -> None:
        f, _ = QFileDialog.getOpenFileName(self, "Load training configuration", "", "JSON (*.json)")
        if f:
            data = json.loads(Path(f).read_text(encoding="utf-8"))
            self.set_config(service.TrainingConfig.from_dict(data.get("config", data)))

    # ------------------------------------------------------------------ run lifecycle
    def start(self) -> None:
        p = self.require_project()
        if not p or self.bridge is not None:
            return
        cfg = self.current_config()
        if cfg.include_unverified and QMessageBox.question(
                self, "Unverified data", "You are about to train on AI suggestions nobody has checked. Errors in them will be "
                "learned as ground truth. Continue?") != QMessageBox.StandardButton.Yes:
            return
        try:
            prepared = service.prepare_run(p, cfg)
        except Exception as exc:
            QMessageBox.critical(self, "Cannot start training", str(exc))
            return
        if prepared.dataset and prepared.dataset.warnings:
            self.console.appendPlainText("[dataset] " + " | ".join(prepared.dataset.warnings))
        self._launch(prepared.run_id, prepared.job_file, cfg.epochs, f"{cfg.name}")

    def _launch(self, run_id: int, job_file: Path, epochs: int, title: str, keep_charts: bool = False) -> None:
        p = self.project
        assert p is not None
        self.run_id = run_id
        self._epochs = epochs
        self._paused = False
        self._t_start = time.time()
        self._speed_hist.clear()
        self._epoch_times.clear()
        self._best = 0.0
        self._title = title
        if not keep_charts:
            self.loss_plot.clear()
            self.metric_plot.clear()
        self.gpu_plot.clear()
        self._gpu_t = 0
        self.error_box.hide()
        self.epoch_bar.setMaximum(epochs)
        self.epoch_bar.setValue(0)
        self.batch_bar.setValue(0)
        service.mark_started(p, run_id)
        self.bridge = ProcessBridge("visionlab.training.worker", [str(job_file)], self)
        self.bridge.event.connect(self._on_event)
        self.bridge.log.connect(self._on_log)
        self.bridge.exited.connect(self._on_exit)
        self.bridge.start()
        self._set_running(True)
        self.status_label.setText(f"<b>{title}</b> - starting worker...")
        self.state.notify(f"Training '{title}' started", "info")

    def _set_running(self, running: bool) -> None:
        self.start_btn.setEnabled(not running)
        for b in (self.pause_btn, self.stop_btn, self.kill_btn):
            b.setEnabled(running)
        self.pause_btn.setText("Pause")

    def toggle_pause(self) -> None:
        if self.run_id is None or self.project is None:
            return
        ctl = service.control_for(self.project, self.run_id)
        if self._paused:
            ctl.request_resume()
            self._paused = False
            self.pause_btn.setText("Pause")
        else:
            ctl.request_pause()
            self._paused = True
            self.pause_btn.setText("Resume")
            self.status_label.setText(f"<b>{self._title}</b> - pausing after the current batch (GPU memory stays allocated)")

    def stop(self) -> None:
        if self.run_id is not None and self.project is not None:
            ctl = service.control_for(self.project, self.run_id)
            ctl.request_resume()
            ctl.request_stop()
            self.status_label.setText(f"<b>{self._title}</b> - stopping safely (finishing batch, validating, saving)...")
            self.stop_btn.setEnabled(False)

    def kill(self) -> None:
        if self.bridge and QMessageBox.question(self, "Force kill", "Kill the training process immediately? Progress since "
                                                "the last checkpoint is lost (the run can be resumed from that checkpoint).") == \
                QMessageBox.StandardButton.Yes:
            self.bridge.kill()

    # ------------------------------------------------------------------ worker events
    def _on_log(self, line: str) -> None:
        self.console.appendPlainText(line)

    def _on_event(self, e: dict[str, Any]) -> None:
        t = e.get("type")
        if t == "status":
            msg = e.get("message", "")
            self.status_label.setText(f"<b>{self._title}</b> - {msg}")
            self.console.appendPlainText(f"[status] {msg}")
        elif t == "batch":
            self._nb = max(1, int(e["batches"]))
            self.batch_bar.setMaximum(self._nb)
            self.batch_bar.setValue(int(e["batch"]))
            self.epoch_bar.setMaximum(int(e["epochs"]))
            self._epochs = int(e["epochs"])
            g = (int(e["epoch"]) - 1) * self._nb + int(e["batch"])
            now = time.time()
            self._speed_hist.append((now, g))
            self._speed_hist = [x for x in self._speed_hist if now - x[0] < 20]
            if len(self._speed_hist) >= 2 and self._speed_hist[-1][0] > self._speed_hist[0][0]:
                it_s = (self._speed_hist[-1][1] - self._speed_hist[0][1]) / (self._speed_hist[-1][0] - self._speed_hist[0][0])
                if it_s > 0:
                    self.tiles["speed"].set(f"{it_s:.1f} it/s", f"Speed ({it_s * self.batch.value():.0f} img/s)")
                    remaining_batches = self._epochs * self._nb - g
                    if self._epoch_times:
                        per_epoch = sum(self._epoch_times[-3:]) / len(self._epoch_times[-3:])
                        eta = per_epoch * (self._epochs - int(e["epoch"])) + (self._nb - int(e["batch"])) / it_s
                    else:
                        eta = remaining_batches / it_s
                    self.tiles["eta"].set(_fmt_s(eta))
            self.tiles["elapsed"].set(_fmt_s(now - self._t_start))
            if e.get("loss") is not None:
                self.status_label.setText(f"<b>{self._title}</b> - epoch {e['epoch']}/{e['epochs']}  loss {e['loss']:.4f}")
        elif t == "epoch":
            m = e["metrics"]
            ep = int(e["epoch"])
            self.epoch_bar.setValue(ep)
            if m.get("epoch_time_s"):
                self._epoch_times.append(float(m["epoch_time_s"]))
            self._plot_epoch(ep, m)
            if (m.get("map50_95") or 0) > self._best:
                self._best = m["map50_95"]
                self.tiles["best"].set(f"{self._best:.3f}", f"Best mAP50-95 (epoch {ep})")
            self.console.appendPlainText(f"[epoch {ep}] " + "  ".join(f"{k}={v:.4g}" for k, v in m.items()))
        elif t == "checkpoint":
            self.console.appendPlainText(f"[checkpoint] {e.get('path')}")
        elif t == "error":
            self.error_box.setText(f"<b>Training failed.</b> {e.get('explanation')}<br><br><span style='color:{theme.MUTED}'>"
                                   f"{e.get('error')}</span>")
            self.error_box.show()
            self.console.appendPlainText(e.get("traceback", ""))
        elif t == "result":
            self.console.appendPlainText(f"[result] {e.get('status')}: {e.get('message')}  best={e.get('best_weights')}")

    def _plot_epoch(self, ep: int, m: dict[str, Any], prefix: str = "") -> None:
        self.loss_plot.append(f"{prefix}train loss", ep, m.get("train_loss"), theme.ACCENT)
        self.loss_plot.append(f"{prefix}val loss", ep, m.get("val_loss"), theme.WARNING)
        for name, key, col in [("precision", "precision", theme.SERIES[4]), ("recall", "recall", theme.SERIES[5]),
                               ("mAP50", "map50", theme.SUCCESS), ("mAP50-95", "map50_95", theme.ACCENT_2)]:
            self.metric_plot.append(f"{prefix}{name}", ep, m.get(key), col)

    def _on_exit(self, code: int) -> None:
        p = self.project
        run_id = self.run_id
        self.bridge = None
        self._set_running(False)
        if p is None or run_id is None:
            return
        model_id = service.finalize_run(p, run_id)
        run = p.get_run(run_id)
        status = run.status if run else "unknown"
        self.status_label.setText(f"<b>{self._title}</b> - {status}")
        if status in ("completed", "stopped"):
            msg = f"Training '{self._title}' {status}."
            if model_id:
                msg += " The best weights were registered in the AI Model Library."
            self.state.notify(msg, "success")
        else:
            if run and run.error and not self.error_box.isVisible():
                self.error_box.setText(f"<b>Training failed.</b> {run.error}")
                self.error_box.show()
            self.state.notify(f"Training '{self._title}' failed", "error")
        self.run_id = None
        self.refresh()

    def _on_gpu(self, s: Any) -> None:
        if s is None or self.bridge is None:
            return
        self._gpu_t += 1
        self.gpu_plot.append("utilisation %", self._gpu_t, s.utilization, theme.ACCENT)
        self.gpu_plot.append("VRAM %", self._gpu_t, s.memory_percent, theme.ACCENT_2)
        self.tiles["gpu"].set(f"{s.utilization:.0f}%")
        self.tiles["vram"].set(f"{s.memory_used_mb / 1024:.1f} GB", f"VRAM used (of {s.memory_total_mb / 1024:.1f} GB)")

    # ------------------------------------------------------------------ runs table
    def refresh(self) -> None:
        p = self.project
        if p is None:
            self.runs_table.setRowCount(0)
            return
        runs = p.list_runs()
        rows = []
        for r in runs:
            dur = ""
            if r.started_at and r.finished_at:
                from datetime import datetime

                dur = _fmt_s((datetime.fromisoformat(r.finished_at) - datetime.fromisoformat(r.started_at)).total_seconds())
            rows.append([r.name, f"{r.architecture}/{r.variant}", r.status, r.metrics.get("map50_95"), r.metrics.get("map50"),
                         r.metrics.get("best_epoch"), len(r.history), r.config.get("imgsz"), r.config.get("batch"), dur,
                         r.created_at, (r.error or "")[:120]])
        fill_table(self.runs_table, ["Run", "Model", "Status", "Best mAP50-95", "mAP50", "Best epoch", "Epochs", "Img", "Batch",
                                     "Duration", "Created", "Error"], rows, [r.id for r in runs])

    def _selected_runs(self) -> list[Any]:
        p = self.project
        return [p.get_run(i) for i in selected_data(self.runs_table)] if p else []

    def view_run(self) -> None:
        runs = self._selected_runs()
        if not runs:
            return
        r = runs[0]
        self.loss_plot.clear()
        self.metric_plot.clear()
        for e in r.history:
            self._plot_epoch(int(e["epoch"]), e["metrics"])
        self.status_label.setText(f"<b>{r.name}</b> - {r.status} (history)")
        if r.error:
            self.error_box.setText(f"<b>This run failed.</b> {r.error}")
            self.error_box.show()
        else:
            self.error_box.hide()

    def compare_runs(self) -> None:
        runs = self._selected_runs()
        if not runs:
            return
        self.metric_plot.clear()
        self.loss_plot.clear()
        for i, r in enumerate(runs):
            col = theme.SERIES[i % len(theme.SERIES)]
            xs = [int(e["epoch"]) for e in r.history if e["metrics"].get("map50_95") is not None]
            ys = [e["metrics"]["map50_95"] for e in r.history if e["metrics"].get("map50_95") is not None]
            self.metric_plot.set_series(f"{r.name} mAP50-95", xs, ys, col)
            xs = [int(e["epoch"]) for e in r.history if e["metrics"].get("train_loss") is not None]
            ys = [e["metrics"]["train_loss"] for e in r.history if e["metrics"].get("train_loss") is not None]
            self.loss_plot.set_series(f"{r.name}", xs, ys, col)
        self.status_label.setText(f"<b>Comparing {len(runs)} runs</b> (note: each architecture reports its own loss scale)")

    def resume_run(self) -> None:
        p = self.project
        runs = self._selected_runs()
        if not p or not runs or self.bridge is not None:
            return
        r = runs[0]
        if r.status == "running":
            QMessageBox.information(self, "Resume", "That run is already running.")
            return
        try:
            prepared = service.prepare_resume(p, r.id)
        except Exception as exc:
            QMessageBox.warning(self, "Resume", str(exc))
            return
        self.view_run()
        self._launch(r.id, prepared.job_file, int(r.config.get("epochs", 1)), f"{r.name} (resumed)", keep_charts=True)

    def open_run_folder(self) -> None:
        p = self.project
        runs = self._selected_runs()
        if p and runs and runs[0].run_dir:
            path = p.resolve(runs[0].run_dir)
            if path and path.exists():
                os.startfile(str(path))  # type: ignore[attr-defined]

    def delete_run(self) -> None:
        p = self.project
        runs = self._selected_runs()
        if not p or not runs:
            return
        if any(r.status == "running" for r in runs):
            QMessageBox.warning(self, "Delete", "Stop the running training first.")
            return
        ans = QMessageBox.question(self, "Delete runs", f"Delete {len(runs)} run record(s)?\n\nYes = delete records AND their "
                                   "folders (checkpoints).\nNo = delete records only.",
                                   QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No | QMessageBox.StandardButton.Cancel)
        if ans == QMessageBox.StandardButton.Cancel:
            return
        for r in runs:
            p.delete_run(r.id, delete_files=ans == QMessageBox.StandardButton.Yes)

    def shutdown(self) -> None:
        if self.bridge is not None and self.bridge.running:
            self.bridge.kill()
            if self.project and self.run_id is not None:
                self.bridge.proc.wait(5)
                service.finalize_run(self.project, self.run_id)


def _fmt_s(s: float) -> str:
    s = max(0, int(s))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h}h {m:02d}m" if h else f"{m}m {sec:02d}s"
