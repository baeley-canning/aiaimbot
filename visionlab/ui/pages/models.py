"""AI Model Library: architectures, licences, availability, project models, import/export and memory."""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QFileDialog,
    QHBoxLayout,
    QInputDialog,
    QMessageBox,
    QPushButton,
    QSplitter,
    QTextBrowser,
)

from visionlab.core.paths import unique_path
from visionlab.models.base import Capability
from visionlab.models.manager import ModelSpec, get_model_manager
from visionlab.models.registry import get_adapter_class, guess_architecture, list_adapters, plugin_errors
from visionlab.ui import theme
from visionlab.ui.pages.base import BasePage
from visionlab.ui.widgets import Card, fill_table, make_table, muted, page_header, selected_data
from visionlab.ui.workers import run_task

CAP_LABELS = {Capability.TRAIN: "train", Capability.OPEN_VOCAB: "text prompts", Capability.EXPORT_ONNX: "ONNX",
              Capability.EXPORT_TENSORRT: "TensorRT", Capability.PAUSE: "pause", Capability.RESUME: "resume",
              Capability.FP16: "FP16", Capability.BATCH: "batch"}


class ModelsPage(BasePage):
    key = "models"
    topics = ("models",)

    def __init__(self, state: Any) -> None:
        super().__init__(state)
        lay = self.page_layout()
        lay.addWidget(page_header("AI Model Library", "Architectures are plug-ins behind one adapter interface. Licences and "
                                                      "capabilities are listed as verified for the installed package versions."))
        split = QSplitter(Qt.Orientation.Vertical)

        top = QSplitter(Qt.Orientation.Horizontal)
        arch_card = Card("Architectures")
        self.arch_table = make_table()
        self.arch_table.itemSelectionChanged.connect(self._show_arch)
        arch_card.add(self.arch_table, 1)
        top.addWidget(arch_card)
        det_card = Card("Details")
        self.details = QTextBrowser()
        self.details.setOpenExternalLinks(True)
        self.details.setStyleSheet(f"background: {theme.PANEL}; border: none;")
        det_card.add(self.details, 1)
        row = QHBoxLayout()
        self.dl_btn = QPushButton("Download pretrained weights...")
        self.dl_btn.clicked.connect(self.download_pretrained)
        row.addWidget(self.dl_btn)
        row.addStretch(1)
        det_card.add_layout(row)
        top.addWidget(det_card)
        top.setSizes([800, 500])
        split.addWidget(top)

        bottom = Card("Models in this project")
        bar = QHBoxLayout()
        for label, fn, obj in [("Import weights...", self.import_weights, "primary"), ("Export ONNX...", lambda: self.export("onnx"), None),
                               ("Export TensorRT...", lambda: self.export("engine"), None), ("Rename", self.rename, None),
                               ("Test in Detection Studio", self.test_model, None), ("Open folder", self.open_folder, None),
                               ("Delete", self.delete, "danger")]:
            b = QPushButton(label)
            if obj:
                b.setObjectName(obj)
            b.clicked.connect(fn)
            bar.addWidget(b)
        bar.addStretch(1)
        bottom.add_layout(bar)
        self.model_table = make_table()
        self.model_table.doubleClicked.connect(lambda _i: self.test_model())
        bottom.add(self.model_table, 1)
        mem = QHBoxLayout()
        self.mem_label = muted("")
        unload = QPushButton("Unload all models from memory")
        unload.clicked.connect(self.unload_all)
        mem.addWidget(self.mem_label, 1)
        mem.addWidget(unload)
        bottom.add_layout(mem)
        split.addWidget(bottom)
        split.setSizes([420, 420])
        lay.addWidget(split, 1)

    # ------------------------------------------------------------------ refresh
    def refresh(self) -> None:
        self.adapters = list_adapters()
        rows = []
        for cls in self.adapters:
            ok, msg = cls.check_available()
            caps = ", ".join(v for k, v in CAP_LABELS.items() if cls.info.has(k))
            rows.append([cls.info.name, cls.info.family, ", ".join(v.key for v in cls.info.variants), caps,
                         cls.info.license.split(".")[0], "ready" if ok else msg])
        fill_table(self.arch_table, ["Architecture", "Family", "Variants", "Capabilities", "Licence", "Status"], rows,
                   [c.info.key for c in self.adapters])
        if self.arch_table.rowCount() and not self.arch_table.selectedItems():
            self.arch_table.selectRow(0)
        p = self.project
        if p is None:
            self.model_table.setRowCount(0)
        else:
            models = p.list_models()
            fill_table(self.model_table, ["Name", "Architecture", "Variant", "mAP50-95", "mAP50", "Image size", "Format", "Size MB", "Created"],
                       [[m.name, m.architecture, m.variant, m.metrics.get("map50_95"), m.metrics.get("map50"), m.imgsz, m.format,
                         round(Path(m.weights_path).stat().st_size / 1024**2, 1) if Path(m.weights_path).exists() else "missing",
                         m.created_at] for m in models], [m.id for m in models])
        loaded = get_model_manager().loaded()
        self.mem_label.setText("In memory: " + (", ".join(f"{d['name']} ({d['backend']})" for d in loaded) if loaded else "nothing loaded"))

    def _show_arch(self) -> None:
        sel = selected_data(self.arch_table)
        if not sel:
            return
        cls = get_adapter_class(sel[0])
        info = cls.info
        from visionlab.core.settings import get_settings

        cache = get_settings().model_cache_dir
        variants = "".join(
            f"<li><b>{v.label}</b> - native {v.native_imgsz}px"
            + (f", {v.params_m}M params" if v.params_m else "") + (f" - {v.notes}" if v.notes else "")
            + (f" <span style='color:{theme.SUCCESS}'>[cached]</span>" if v.pretrained_weights and (cache / v.pretrained_weights).exists() else "")
            + "</li>" for v in info.variants)
        train = ("<p><b>Training:</b> supported in VisionLab.</p>" if info.has(Capability.TRAIN)
                 else f"<p style='color:{theme.WARNING}'><b>Training:</b> {info.training_note}</p>")
        err = "".join(f"<p style='color:{theme.DANGER}'>{k}: {v}</p>" for k, v in plugin_errors.items())
        self.details.setHtml(
            f"<h3>{info.name}</h3><p>{info.description}</p><p><b>Family:</b> {info.family}</p>"
            f"<p><b>Licence:</b> {info.license}</p>{train}<p><b>Variants</b></p><ul>{variants}</ul>"
            f"<p><a style='color:{theme.ACCENT}' href='{info.homepage}'>{info.homepage}</a></p>{err}")
        self.dl_btn.setEnabled(any(v.pretrained_weights for v in info.variants))

    # ------------------------------------------------------------------ actions
    def _selected_model(self) -> Any:
        p = self.project
        sel = selected_data(self.model_table)
        return p.get_model(sel[0]) if p and sel else None

    def download_pretrained(self) -> None:
        sel = selected_data(self.arch_table)
        if not sel:
            return
        cls = get_adapter_class(sel[0])
        variants = [v for v in cls.info.variants if v.pretrained_weights]
        label, ok = QInputDialog.getItem(self, "Download", "Variant:", [v.label for v in variants], 0, False)
        if not ok:
            return
        v = next(x for x in variants if x.label == label)

        def work() -> str:
            mm = get_model_manager()
            a = mm.acquire(ModelSpec(cls.info.key, None, v.key))
            backend = a.backend()
            mm.release(a)
            return backend

        run_task(self, work, title=f"Downloading / loading {v.label}...", cancellable=False,
                 on_done=lambda b: (self.state.notify(f"{v.label} ready ({b})", "success"), self.refresh()))

    def import_weights(self) -> None:
        p = self.require_project()
        if not p:
            return
        f, _ = QFileDialog.getOpenFileName(self, "Import model weights", "", "Model weights (*.pt *.pth *.ckpt *.onnx *.engine)")
        if not f:
            return
        keys = [c.info.key for c in list_adapters() if c.info.has(Capability.DETECT) and not c.info.has(Capability.OPEN_VOCAB)]
        guess = guess_architecture(f) or keys[0]
        arch, ok = QInputDialog.getItem(self, "Architecture", "Which adapter loads this file?", keys,
                                        keys.index(guess) if guess in keys else 0, False)
        if not ok:
            return
        dest = unique_path(p.models_dir / Path(f).name)
        shutil.copy2(f, dest)
        cls = get_adapter_class(arch)

        def read_names() -> list[str] | None:
            return cls.read_class_names(str(dest))

        def done(names: list[str] | None) -> None:
            if not names:
                text, ok2 = QInputDialog.getText(self, "Class names", "Class names (comma separated, in model index order):",
                                                 text=", ".join(p.class_names()))
                names = [n.strip() for n in text.split(",") if n.strip()] if ok2 else p.class_names()
            if arch == "onnx":
                dest.with_suffix(".classes.json").write_text(json.dumps(names), encoding="utf-8")
            p.register_model(Path(f).stem, arch, None, dest, names, fmt=dest.suffix.lstrip("."), notes=f"imported from {f}")
            self.state.notify(f"Imported {dest.name} ({len(names)} classes)", "success")

        run_task(self, read_names, title="Reading model metadata...", on_done=done)

    def export(self, fmt: str) -> None:
        p = self.project
        m = self._selected_model()
        if not p or not m:
            QMessageBox.information(self, "Export", "Select a model in the project table first.")
            return
        cls = get_adapter_class(m.architecture)
        cap = Capability.EXPORT_ONNX if fmt == "onnx" else Capability.EXPORT_TENSORRT
        if not cls.info.has(cap):
            QMessageBox.warning(self, "Export", f"{cls.info.name} does not support {fmt.upper()} export in VisionLab.")
            return
        imgsz, ok = QInputDialog.getInt(self, "Export", "Input image size:", m.imgsz or 640, 64, 2048, 32)
        if not ok:
            return
        half = QMessageBox.question(self, "Export", "Export with FP16 weights (faster on GPU, slightly less precise)?") == \
            QMessageBox.StandardButton.Yes
        out_dir = p.exports_dir / "models"

        def work() -> str:
            return str(cls().export(m.weights_path, fmt, out_dir, imgsz=imgsz, half=half))

        def done(path: str) -> None:
            arch = "onnx" if fmt == "onnx" else m.architecture
            if fmt == "onnx":
                Path(path).with_suffix(".classes.json").write_text(json.dumps(m.class_names), encoding="utf-8")
            p.register_model(f"{m.name} [{fmt}{' fp16' if half else ''}]", arch, m.variant, path, m.class_names, imgsz,
                             m.metrics, m.source_run_id, fmt=fmt)
            p.record_export(f"model_{fmt}", path, {"source_model": m.id, "half": half, "imgsz": imgsz})
            QMessageBox.information(self, "Export", f"Exported to {path}\n\nIt is registered as a new model so you can "
                                    "benchmark it against the original.")

        run_task(self, work, title=f"Exporting {m.name} to {fmt.upper()}...", on_done=done, cancellable=False)

    def rename(self) -> None:
        p, m = self.project, self._selected_model()
        if p and m:
            name, ok = QInputDialog.getText(self, "Rename model", "Name:", text=m.name)
            if ok and name.strip():
                p.update_model(m.id, name=name.strip())

    def delete(self) -> None:
        p, m = self.project, self._selected_model()
        if not p or not m:
            return
        box = QMessageBox(self)
        box.setWindowTitle("Delete model")
        box.setText(f"Remove '{m.name}' from the project?")
        chk = QCheckBox("Also delete the weights file (only if inside the project's models/exports folder)")
        box.setCheckBox(chk)
        box.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        if box.exec() != QMessageBox.StandardButton.Yes:
            return
        p.delete_model(m.id)
        w = Path(m.weights_path)
        if chk.isChecked() and w.exists() and (p.models_dir in w.resolve().parents or p.exports_dir in w.resolve().parents):
            w.unlink()

    def test_model(self) -> None:
        m = self._selected_model()
        if m:
            self.state.navigate.emit("detection", {"model_id": m.id})

    def open_folder(self) -> None:
        m = self._selected_model()
        if m and Path(m.weights_path).exists():
            os.startfile(str(Path(m.weights_path).parent))  # type: ignore[attr-defined]

    def unload_all(self) -> None:
        get_model_manager().release_all()
        self.state.notify("All models unloaded; GPU memory released", "success")
        self.refresh()
