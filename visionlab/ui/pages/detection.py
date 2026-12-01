"""Detection Studio: run any model on images, folders, video, webcam or (permitted) screen capture."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, QThread
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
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
    QVBoxLayout,
    QWidget,
)

from visionlab.core.project import IMPORTABLE_IMAGE_EXTS, write_image
from visionlab.models.base import Capability
from visionlab.models.manager import ModelSpec, pretrained_specs, project_specs
from visionlab.models.registry import get_adapter_class
from visionlab.ui import theme
from visionlab.ui.media_worker import MediaWorker, RunConfig, SourceSpec
from visionlab.ui.pages.base import BasePage
from visionlab.ui.widgets import Card, ImageView, StatTile, fill_table, make_table, muted, page_header

SOURCES = ["Image", "Image folder / sequence", "Video file", "Webcam", "Screen capture"]


class ScreenDialog(QDialog):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        from visionlab.inference.sources import ScreenSource

        self.setWindowTitle("Screen capture")
        form = QFormLayout(self)
        self.monitor = QComboBox()
        for i, m in enumerate(ScreenSource.monitors(), start=1):
            self.monitor.addItem(f"Monitor {i}: {m['width']}x{m['height']} at ({m['left']},{m['top']})", i)
        self.fps = QSpinBox()
        self.fps.setRange(1, 240)
        self.fps.setValue(60)
        self.consent = QCheckBox("I own this content or have permission to analyse it (e.g. my own game, offline test "
                                 "environment).")
        form.addRow("Monitor", self.monitor)
        form.addRow("Max capture FPS", self.fps)
        form.addRow(muted("Tracking Studio can send relative mouse movement to the selected foreground game "
                          "while you hold the aim key. Use your own offline game or test build."))
        form.addRow(self.consent)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self._ok)
        bb.rejected.connect(self.reject)
        form.addRow(bb)

    def _ok(self) -> None:
        if not self.consent.isChecked():
            QMessageBox.information(self, "Screen capture", "Please confirm you are permitted to analyse this content.")
            return
        self.accept()


class DetectionPage(BasePage):
    key = "detection"
    topics = ("models",)
    tracking_mode = False

    def __init__(self, state: Any) -> None:
        super().__init__(state)
        self.worker: MediaWorker | None = None
        self.thread: QThread | None = None
        self.source: SourceSpec | None = None
        self.specs: list[ModelSpec] = []
        self.last_frame: dict[str, Any] | None = None
        self._pending_model_id: int | None = None
        self._build()

    # ------------------------------------------------------------------ layout
    def _build(self) -> None:
        lay = self.page_layout()
        lay.addWidget(page_header(*self._header()))
        self._build_controls()
        r1 = QHBoxLayout()
        r1.addWidget(QLabel("Source"))
        r1.addWidget(self.src_kind)
        r1.addWidget(self.choose_btn)
        r1.addWidget(self.src_label, 1)
        r1.addWidget(QLabel("Model"))
        r1.addWidget(self.model)
        r1.addWidget(QLabel("Compare with"))
        r1.addWidget(self.compare)
        lay.addLayout(r1)

        r2 = QHBoxLayout()
        for button in (self.run_btn, self.pause_btn, self.step_btn, self.stop_btn):
            r2.addWidget(button)
        r2.addSpacing(16)
        self.conf.setFixedWidth(160)
        r2.addWidget(self.conf_label)
        r2.addWidget(self.conf)
        r2.addWidget(QLabel("Image size"))
        r2.addWidget(self.imgsz)
        r2.addWidget(self.prompt, 1)
        r2.addWidget(QLabel("Record video"))
        r2.addWidget(self.record)
        r2.addWidget(self.realtime)
        r2.addWidget(self.save_frame_btn)
        lay.addLayout(r2)

        split = QSplitter(Qt.Orientation.Horizontal)
        split.addWidget(self._build_previews())
        split.addWidget(self._build_side())
        split.setSizes([1100, 380])
        lay.addWidget(split, 1)
        self.status = muted("")
        lay.addWidget(self.status)
        self._set_running(False)

    def _build_controls(self) -> None:
        self.src_kind = QComboBox()
        self.src_kind.addItems(SOURCES)
        self.choose_btn = QPushButton("Choose source...")
        self.choose_btn.clicked.connect(self.choose_source)
        self.src_label = muted("no source selected", wrap=False)
        self.model = QComboBox()
        self.model.setMinimumWidth(280)
        self.model.currentIndexChanged.connect(self._model_changed)
        self.compare = QComboBox()
        self.compare.setMinimumWidth(200)
        if self.tracking_mode:
            self.compare.hide()
        self.run_btn = QPushButton("Run")
        self.run_btn.setObjectName("primary")
        self.run_btn.setIcon(theme.icon("play", "white", 14))
        self.run_btn.clicked.connect(self.run)
        self.pause_btn = QPushButton("Pause")
        self.pause_btn.setCheckable(True)
        self.pause_btn.toggled.connect(lambda c: self.worker.pause(c) if self.worker else None)
        self.step_btn = QPushButton("Step")
        self.step_btn.clicked.connect(lambda: self.worker.step() if self.worker else None)
        self.stop_btn = QPushButton("Stop")
        self.stop_btn.clicked.connect(self.stop)
        self.conf = QSlider(Qt.Orientation.Horizontal)
        self.conf.setRange(1, 95)
        self.conf.setValue(25)
        self.conf_label = QLabel("conf 0.25")
        self.conf.valueChanged.connect(self._params_changed)
        self.imgsz = QSpinBox()
        self.imgsz.setRange(0, 2048)
        self.imgsz.setSingleStep(32)
        self.imgsz.setSpecialValueText("model default")
        self.imgsz.valueChanged.connect(self._params_changed)
        self.prompt = QLineEdit()
        self.prompt.setPlaceholderText("text prompt for open-vocabulary models, e.g. 'enemy soldier. vehicle'")
        self.prompt.editingFinished.connect(self._params_changed)
        self.record = QComboBox()
        self.record.setAccessibleName("Record video")
        self.record.addItem("Off")
        self.record.addItem("Annotated", "annotated")
        self.record.addItem("Clean footage", "clean")
        self.record.setToolTip("Clean footage saves source pixels from each processed frame. "
                               "VisionLab pauses its game-screen overlay while clean recording is on.")
        self.realtime = QCheckBox("Real-time")
        self.realtime.setToolTip("Throttle video files to their native frame rate (otherwise process as fast as possible)")
        self.save_frame_btn = QPushButton("Save frame")
        self.save_frame_btn.clicked.connect(self.save_frame)

    def _build_previews(self) -> QWidget:
        views = QWidget()
        vl = QHBoxLayout(views)
        vl.setContentsMargins(0, 0, 0, 0)
        self.view = ImageView()
        self.view.set_placeholder("Choose a source and a model, then press Run")
        self.view2 = ImageView()
        self.view2.hide()
        vl.addWidget(self.view)
        vl.addWidget(self.view2)
        return views

    def _header(self) -> tuple[str, str]:
        return ("Detection Studio", "Test trained or pretrained models on images, sequences, video, webcam or permitted screen "
                                    "capture. Compare two models side by side on the same input.")

    def _build_side(self) -> QWidget:
        side = QWidget()
        sl = QVBoxLayout(side)
        sl.setContentsMargins(6, 0, 0, 0)
        tiles = QHBoxLayout()
        self.t_fps = StatTile("Processing FPS")
        self.t_lat = StatTile("Inference ms", accent=theme.ACCENT_2)
        self.t_count = StatTile("Detections", accent=theme.SUCCESS)
        for t in (self.t_fps, self.t_lat, self.t_count):
            tiles.addWidget(t)
        sl.addLayout(tiles)
        self.backend_label = muted("backend: -")
        sl.addWidget(self.backend_label)
        cls_card = Card("Show classes")
        self.class_filter = QListWidget()
        self.class_filter.setMaximumHeight(150)
        self.class_filter.itemChanged.connect(self._params_changed)
        cls_card.add(self.class_filter)
        sl.addWidget(cls_card)
        det_card = Card("Current frame")
        self.det_table = make_table()
        det_card.add(self.det_table, 1)
        sl.addWidget(det_card, 1)
        hist_card = Card("History")
        self.history = QListWidget()
        self.history.setMaximumHeight(170)
        hist_card.add(self.history)
        sl.addWidget(hist_card)
        return side

    # ------------------------------------------------------------------ models
    def refresh(self) -> None:
        cur = self.model.currentData()
        self.specs = list(pretrained_specs()) + (project_specs(self.project) if self.project else [])
        for combo, allow_none in ((self.model, False), (self.compare, True)):
            combo.blockSignals(True)
            prev = combo.currentText()
            combo.clear()
            if allow_none:
                combo.addItem("(none)", None)
            for i, s in enumerate(self.specs):
                tag = "project" if s.source == "project" else "pretrained"
                combo.addItem(f"{s.display_name}", i)
                combo.setItemData(combo.count() - 1, f"{tag}: {s.architecture} {s.weights or ''}", Qt.ItemDataRole.ToolTipRole)
            idx = combo.findText(prev)
            combo.setCurrentIndex(idx if idx >= 0 else (0 if allow_none else self._default_model_index()))
            combo.blockSignals(False)
        if self._pending_model_id is not None:
            self._select_model_id(self._pending_model_id)
            self._pending_model_id = None
        del cur
        self._model_changed()

    def _default_model_index(self) -> int:
        proj = [i for i, s in enumerate(self.specs) if s.source == "project"]
        return proj[0] if proj else 0

    def _select_model_id(self, model_id: int) -> None:
        for i, s in enumerate(self.specs):
            if s.model_id == model_id:
                self.model.setCurrentIndex(i)

    def navigate_to(self, argument: Any) -> None:
        if isinstance(argument, dict) and "model_id" in argument:
            self._pending_model_id = argument["model_id"]
            if self.specs:
                self._select_model_id(argument["model_id"])
                self._pending_model_id = None
        if isinstance(argument, dict) and argument.get("video"):
            self.src_kind.setCurrentText("Video file")
            self.source = SourceSpec("video", argument["video"])
            self.src_label.setText(Path(argument["video"]).name)

    def _current_spec(self) -> ModelSpec | None:
        i = self.model.currentData()
        return self.specs[i] if i is not None and 0 <= i < len(self.specs) else None

    def _model_changed(self, *_a: Any) -> None:
        spec = self._current_spec()
        if spec is None:
            return
        if self.worker is None:
            self._set_classes(spec.class_names)
        ov = get_adapter_class(spec.architecture).info.has(Capability.OPEN_VOCAB)
        self.prompt.setEnabled(ov)
        if ov and not self.prompt.text() and self.project:
            self.prompt.setText(". ".join(c.lower() for c in self.project.class_names()))

    # ------------------------------------------------------------------ source
    def choose_source(self) -> None:
        kind = self.src_kind.currentText()
        if kind == "Image":
            exts = " ".join(f"*{e}" for e in sorted(IMPORTABLE_IMAGE_EXTS))
            f, _ = QFileDialog.getOpenFileName(self, "Image", "", f"Images ({exts})")
            if f:
                self.source = SourceSpec("image", f)
                self.src_label.setText(Path(f).name)
        elif kind.startswith("Image folder"):
            d = QFileDialog.getExistingDirectory(self, "Image folder / sequence")
            if d:
                self.source = SourceSpec("folder", d)
                self.src_label.setText(d)
        elif kind == "Video file":
            start = ""
            if self.project and self.project.get_meta("demo_video"):
                start = str(self.project.resolve(self.project.get_meta("demo_video")))
            f, _ = QFileDialog.getOpenFileName(self, "Video", start, "Video (*.mp4 *.avi *.mov *.mkv *.webm *.wmv *.m4v)")
            if f:
                self.source = SourceSpec("video", f)
                self.src_label.setText(Path(f).name)
        elif kind == "Webcam":
            self.source = SourceSpec("webcam", 0)
            self.src_label.setText("webcam 0")
        else:
            dlg = ScreenDialog(self)
            if dlg.exec() == QDialog.DialogCode.Accepted:
                self.source = SourceSpec("screen", dlg.monitor.currentData(), {"max_fps": float(dlg.fps.value())})
                self.src_label.setText(dlg.monitor.currentText())

    # ------------------------------------------------------------------ run control
    def _classes_filter(self) -> set[str] | None:
        if self.class_filter.count() == 0:
            return None
        sel = {self.class_filter.item(i).text() for i in range(self.class_filter.count())
               if self.class_filter.item(i).checkState() == Qt.CheckState.Checked}
        return None if len(sel) == self.class_filter.count() else sel

    def _run_config(self, spec: ModelSpec) -> RunConfig:
        palette = {c.name: c.color for c in self.project.list_classes()} if self.project else {}
        spec2 = None
        if not self.tracking_mode and self.compare.currentData() is not None:
            spec2 = self.specs[self.compare.currentData()]
        return RunConfig(spec=spec, spec2=spec2, conf=self.conf.value() / 100, imgsz=self.imgsz.value() or None,
                         prompt=self.prompt.text().strip() or None, classes=self._classes_filter(), palette=palette,
                         realtime=self.realtime.isChecked())

    def run(self) -> None:
        if self.worker is not None:
            return
        spec = self._current_spec()
        if spec is None:
            QMessageBox.information(self, "VisionLab", "Choose a model first.")
            return
        if self.source is None:
            self.choose_source()
            if self.source is None:
                return
        if get_adapter_class(spec.architecture).info.has(Capability.OPEN_VOCAB) and not self.prompt.text().strip():
            QMessageBox.information(self, "VisionLab", "Open-vocabulary models need a text prompt.")
            return
        cfg = self._run_config(spec)
        record_mode = self.record.currentData()
        if record_mode and not self.source.is_still:
            out_dir = (self.project.media_dir / "detections") if self.project else Path.home()
            out_dir.mkdir(parents=True, exist_ok=True)
            from datetime import datetime

            cfg.record_path = str(out_dir / f"{record_mode}_{datetime.now():%Y%m%d_%H%M%S_%f}.mp4")
            cfg.record_clean = record_mode == "clean"
        self._configure_run(cfg)
        self.last_frame = None
        self.history.clear()
        self.view2.setVisible(cfg.spec2 is not None)
        self.worker = MediaWorker(self.source, cfg)
        self.thread = QThread(self)
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.frame.connect(self._on_frame)
        self.worker.live_frame_ready.connect(self._on_live_frame)
        self.worker.loaded.connect(self._on_loaded)
        self.worker.status.connect(self.status.setText)  # bound QObject slot -> queued to the UI thread
        self.worker.tracking.connect(self._on_tracking)
        self.worker.finished.connect(self._on_finished)
        self.worker.failed.connect(self._on_failed)
        self.thread.start()
        self._set_running(True)

    def _configure_run(self, cfg: RunConfig) -> None:
        """Hook for the Tracking Studio."""

    def stop(self) -> None:
        if self.worker:
            self.worker.stop()

    def _set_running(self, running: bool) -> None:
        self.run_btn.setEnabled(not running)
        self.stop_btn.setEnabled(running)
        self.pause_btn.setEnabled(running)
        self.step_btn.setEnabled(running)
        self.model.setEnabled(not running)
        self.compare.setEnabled(not running)
        self.record.setEnabled(not running)
        if not running:
            self.pause_btn.setChecked(False)

    def _cleanup(self) -> None:
        if self.thread:
            self.thread.quit()
            self.thread.wait(5000)
        self.worker = None
        self.thread = None
        self._set_running(False)

    def _params_changed(self, *_a: Any) -> None:
        self.conf_label.setText(f"conf {self.conf.value() / 100:.2f}")
        if self.worker:
            self.worker.update(conf=self.conf.value() / 100, imgsz=self.imgsz.value() or None,
                               prompt=self.prompt.text().strip() or None, classes=self._classes_filter())

    # ------------------------------------------------------------------ worker signals
    def _on_loaded(self, info: dict[str, Any]) -> None:
        self.backend_label.setText(f"backend: {info['backend']}" + (f"  |  compare: {info['backend2']}" if info.get("backend2") else ""))
        names = info["classes"] or []
        if self.project and get_adapter_class(self._current_spec().architecture).info.has(Capability.OPEN_VOCAB):  # type: ignore[union-attr]
            from visionlab.models.adapters.grounding_dino import parse_prompt

            names = parse_prompt(self.prompt.text())
        self._set_classes(names)
        self._params_changed()

    def _set_classes(self, names) -> None:
        if list(names) == [self.class_filter.item(i).text() for i in range(self.class_filter.count())]:
            return
        self.class_filter.blockSignals(True)
        self.class_filter.clear()
        for n in names:
            it = QListWidgetItem(n)
            it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            it.setCheckState(Qt.CheckState.Checked)
            self.class_filter.addItem(it)
        self.class_filter.blockSignals(False)

    def _on_live_frame(self) -> None:
        if self.worker is self.sender() and self.worker is not None:
            frame = self.worker.take_live_frame()
            if frame is not None:
                self._on_frame(frame)

    def _on_frame(self, data: dict[str, Any]) -> None:
        if data.get("annotated") is not None:
            self.last_frame = data
        if data["main"] is not None:
            self.view.set_image(data["main"])
        if data.get("compare") is not None:
            self.view2.set_image(data["compare"])
        s = data["stats"]
        if s.get("backend"):
            label = "backend: " + s["backend"]
            if s.get("backend2"):
                label += "  |  compare: " + s["backend2"]
            if self.backend_label.text() != label:
                self.backend_label.setText(label)
        self.t_fps.set(f"{s['fps']:.1f}")
        self.t_lat.set(f"{s['inference_ms']:.1f}" + (f" / {s['inference_ms2']:.1f}" if s.get("inference_ms2") is not None else ""))
        self.t_count.set(s["tracks"] if self.tracking_mode else s["detections"])
        res = data["result"]
        fill_table(self.det_table, ["Label", "Conf", "Box"],
                   [[d["label"], d["confidence"], ", ".join(f"{v:.0f}" for v in d["box"])] for d in res.detections.to_list()])
        summary = ", ".join(f"{k}:{v}" for k, v in s["counts"].items()) or "nothing"
        self.history.insertItem(0, f"#{s['index']}  {s['source']}  {summary}  ({s['inference_ms']:.0f} ms)")
        while self.history.count() > self.state.settings.detection_history_limit:
            self.history.takeItem(self.history.count() - 1)
        total = s.get("total_frames")
        self.status.setText(f"frame {s['index'] + 1}" + (f" / {total}" if total else "") + f"  ·  {s['total_ms']:.1f} ms per frame")

    def _on_tracking(self, stats: dict[str, Any]) -> None:
        pass

    def _on_finished(self, summary: dict[str, Any]) -> None:
        cfg = self.worker.cfg if self.worker else None
        self._cleanup()
        msg = f"Finished ({summary.get('frames', 0)} frames)."
        if cfg and cfg.record_path and summary.get("frames", 0):
            label = "Clean" if cfg.record_clean else "Annotated"
            msg += f" {label} video saved to {cfg.record_path}"
            if summary.get("recording_skipped"):
                msg += f" ({summary['recording_skipped']} frames skipped by the encoder)"
            if summary.get("recording_fps") is not None:
                msg += f" Recorded at {summary['recording_fps']:.1f} FPS."
            if self.project:
                self.project.record_export("clean_video" if cfg.record_clean else "annotated_video", cfg.record_path)
        self.status.setText(msg)
        self.state.notify(msg, "success")

    def _on_failed(self, msg: str, tb: str) -> None:
        self._cleanup()
        from visionlab.ui.workers import show_error

        show_error(self, msg, tb)

    def save_frame(self) -> None:
        if not self.last_frame or self.last_frame["annotated"] is None:
            return
        default = str((self.project.media_dir if self.project else Path.home()) / f"frame_{self.last_frame['stats']['index']}.png")
        f, _ = QFileDialog.getSaveFileName(self, "Save annotated frame", default, "PNG (*.png);;JPEG (*.jpg)")
        if f:
            img = self.last_frame["annotated"]
            comparison = self.last_frame.get("annotated_compare")
            if comparison is not None and self.view2.isVisible():
                path = Path(f)
                write_image(path.with_stem(path.stem + "_compare"), comparison)
            write_image(f, img)
            if self.project:
                self.project.record_export("annotated_image", f)
            self.state.notify(f"Saved {f}", "success")

    def shutdown(self) -> None:
        if self.worker:
            self.worker.stop()
        if self.thread:
            self.thread.quit()
            self.thread.wait(3000)
