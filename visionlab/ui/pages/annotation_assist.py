"""AI-assisted annotation dialog (Grounding DINO / Florence-2 / any trained detector)."""
from __future__ import annotations

from typing import Any

from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QVBoxLayout,
    QWidget,
)

from visionlab.annotation.assist import AssistConfig, PromptMapping, run_assist
from visionlab.core.project import Project
from visionlab.models.base import Capability
from visionlab.models.manager import ModelSpec, get_model_manager, pretrained_specs, project_specs
from visionlab.models.registry import get_adapter_class
from visionlab.ui.widgets import Card, muted, note
from visionlab.ui.workers import run_task

DOWNLOAD_HINTS = {
    "IDEA-Research/grounding-dino-tiny": "~0.7 GB", "IDEA-Research/grounding-dino-base": "~0.9 GB",
    "florence-community/Florence-2-base": "~0.5 GB", "florence-community/Florence-2-large": "~1.5 GB",
}


def hf_cached(repo_id: str) -> bool:
    try:
        from huggingface_hub import try_to_load_from_cache

        res = try_to_load_from_cache(repo_id, "config.json")
        return isinstance(res, str)
    except Exception:
        return False


class AssistDialog(QDialog):
    def __init__(self, state: Any, project: Project, current_image: int | None, filter_ids: list[int],
                 parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.state, self.project = state, project
        self.current_image, self.filter_ids = current_image, filter_ids
        self.setWindowTitle("AI-assisted annotation")
        self.setMinimumSize(760, 640)
        lay = QVBoxLayout(self)
        lay.addWidget(note("Suggestions are saved as <b>unverified</b> boxes (dashed, marked '?'). Images with suggestions "
                           "move to <b>review</b> and are excluded from training until you approve (V), adjust or reject (X) "
                           "every suggestion in the Annotation Studio."))

        top = Card("Model")
        form = QFormLayout()
        self.model = QComboBox()
        self.specs: list[ModelSpec] = []
        for spec in pretrained_specs():
            cls = get_adapter_class(spec.architecture)
            if cls.info.has(Capability.OPEN_VOCAB):
                self.specs.append(spec)
        self.specs += project_specs(project)
        self.specs += [s for s in pretrained_specs(include_open_vocab=False)]
        for s in self.specs:
            cls = get_adapter_class(s.architecture)
            tag = "text prompts" if cls.info.has(Capability.OPEN_VOCAB) else "fixed classes"
            self.model.addItem(f"{s.display_name}   [{tag}]")
        self.model.currentIndexChanged.connect(self._model_changed)
        form.addRow("Model", self.model)
        self.model_note = muted("")
        form.addRow(self.model_note)
        top.add_layout(form)
        lay.addWidget(top)

        self.prompt_card = Card("Text prompts -> project classes")
        self.prompts = QTableWidget(0, 2)
        self.prompts.setHorizontalHeaderLabels(["Describe what to find (free text)", "Assign to class"])
        self.prompts.horizontalHeader().setStretchLastSection(True)
        self.prompts.setColumnWidth(0, 380)
        self.prompt_card.add(self.prompts)
        row = QHBoxLayout()
        add = QPushButton("Add prompt")
        add.clicked.connect(lambda: self._add_prompt("", None))
        rem = QPushButton("Remove selected")
        rem.clicked.connect(lambda: self.prompts.removeRow(self.prompts.currentRow()))
        row.addWidget(add)
        row.addWidget(rem)
        row.addStretch(1)
        self.prompt_card.add_layout(row)
        lay.addWidget(self.prompt_card)

        self.map_card = Card("Model labels -> project classes")
        self.map_card.add(muted("Labels with the same name as a project class are mapped automatically. Add extra "
                                "mappings as label=Class, separated by commas (e.g. person=Enemy, car=Vehicle)."))
        self.extra_map = QLineEdit()
        self.map_card.add(self.extra_map)
        lay.addWidget(self.map_card)

        q = Card("Thresholds, quality checks and scope")
        f2 = QFormLayout()
        self.conf = QDoubleSpinBox()
        self.conf.setRange(0.01, 0.99)
        self.conf.setSingleStep(0.05)
        self.conf.setValue(0.30)
        self.dup = QDoubleSpinBox()
        self.dup.setRange(0.1, 1.0)
        self.dup.setValue(0.6)
        self.min_area = QDoubleSpinBox()
        self.min_area.setDecimals(3)
        self.min_area.setRange(0.0, 50.0)
        self.min_area.setValue(0.01)
        self.min_area.setSuffix(" % of image")
        self.max_area = QDoubleSpinBox()
        self.max_area.setRange(1.0, 100.0)
        self.max_area.setValue(90.0)
        self.max_area.setSuffix(" % of image")
        self.max_per = QSpinBox()
        self.max_per.setRange(1, 500)
        self.max_per.setValue(50)
        self.scope = QComboBox()
        self.scope.addItems(["All unlabeled images", "Current image", "Images in the current list filter", "All images"])
        f2.addRow("Confidence threshold", self.conf)
        f2.addRow("Skip if overlapping an existing box (IoU >=)", self.dup)
        f2.addRow("Minimum box size", self.min_area)
        f2.addRow("Maximum box size", self.max_area)
        f2.addRow("Max suggestions per image", self.max_per)
        f2.addRow("Apply to", self.scope)
        q.add_layout(f2)
        lay.addWidget(q)

        bb = QHBoxLayout()
        bb.addStretch(1)
        cancel = QPushButton("Close")
        cancel.clicked.connect(self.reject)
        self.run_btn = QPushButton("Generate suggestions")
        self.run_btn.setObjectName("primary")
        self.run_btn.clicked.connect(self.run)
        bb.addWidget(cancel)
        bb.addWidget(self.run_btn)
        lay.addLayout(bb)

        for c in project.list_classes():
            self._add_prompt(c.name.lower(), c.id)
        self._model_changed(0)

    def _add_prompt(self, text: str, class_id: int | None) -> None:
        r = self.prompts.rowCount()
        self.prompts.insertRow(r)
        self.prompts.setCellWidget(r, 0, QLineEdit(text))
        combo = QComboBox()
        for c in self.project.list_classes():
            combo.addItem(c.name, c.id)
        if class_id is not None:
            combo.setCurrentIndex(max(0, combo.findData(class_id)))
        self.prompts.setCellWidget(r, 1, combo)

    def _spec(self) -> ModelSpec:
        return self.specs[self.model.currentIndex()]

    def _model_changed(self, _i: int) -> None:
        if not self.specs:
            return
        spec = self._spec()
        cls = get_adapter_class(spec.architecture)
        ov = cls.info.has(Capability.OPEN_VOCAB)
        self.prompt_card.setVisible(ov)
        self.map_card.setVisible(not ov)
        scores = getattr(cls, "provides_scores", True)
        self.conf.setEnabled(scores)
        msg = cls.info.description
        if not scores:
            msg += "  This model gives no confidence scores, so the threshold does not apply."
        repo = cls.info.variant(spec.variant).pretrained_weights if not spec.weights else None
        if repo and "/" in repo and not hf_cached(repo):
            msg += f"  First use downloads {DOWNLOAD_HINTS.get(repo, 'the model')} from Hugging Face."
        self.model_note.setText(msg)

    def _config(self) -> AssistConfig:
        cfg = AssistConfig(conf=self.conf.value(), dup_iou_existing=self.dup.value(),
                           min_area_frac=self.min_area.value() / 100, max_area_frac=self.max_area.value() / 100,
                           max_per_image=self.max_per.value())
        for r in range(self.prompts.rowCount()):
            text = self.prompts.cellWidget(r, 0).text().strip()  # type: ignore[union-attr]
            cid = self.prompts.cellWidget(r, 1).currentData()  # type: ignore[union-attr]
            if text and cid is not None:
                cfg.mappings.append(PromptMapping(text.replace(".", " "), cid))
        classes = {c.name.lower(): c.id for c in self.project.list_classes()}
        cfg.label_map = dict(classes)
        for part in self.extra_map.text().split(","):
            if "=" in part:
                k, v = (s.strip() for s in part.split("=", 1))
                if v.lower() in classes:
                    cfg.label_map[k.lower()] = classes[v.lower()]
        return cfg

    def _image_ids(self) -> list[int]:
        s = self.scope.currentIndex()
        if s == 0:
            return [im.id for im in self.project.list_images(status="unlabeled")]
        if s == 1:
            return [self.current_image] if self.current_image else []
        if s == 2:
            return list(self.filter_ids)
        return self.project.image_ids()

    def run(self) -> None:
        spec = self._spec()
        cls = get_adapter_class(spec.architecture)
        cfg = self._config()
        ids = self._image_ids()
        if not ids:
            QMessageBox.information(self, "AI assist", "No images in the selected scope.")
            return
        if cls.info.has(Capability.OPEN_VOCAB) and not cfg.mappings:
            QMessageBox.warning(self, "AI assist", "Add at least one text prompt mapped to a class.")
            return
        repo = cls.info.variant(spec.variant).pretrained_weights if not spec.weights else None
        if repo and "/" in repo and not hf_cached(repo):
            if QMessageBox.question(self, "Download model", f"{cls.info.variant(spec.variant).label} is not downloaded yet "
                                    f"({DOWNLOAD_HINTS.get(repo, 'size unknown')}). Download it now?") != QMessageBox.StandardButton.Yes:
                return
        project = self.project

        def work(progress: Any = None, cancelled: Any = None) -> Any:
            if progress:
                progress(0, len(ids), "loading model (first use may download weights)...")
            adapter = get_model_manager().acquire(spec)
            return run_assist(project, adapter, ids, cfg, progress=progress, cancelled=cancelled)

        def done(report: Any) -> None:
            msg = report.summary()
            if report.errors:
                msg += "\n\nErrors:\n" + "\n".join(report.errors[:10])
            QMessageBox.information(self, "AI assist finished", msg + "\n\nReview the suggestions with 'Next review (R)'.")
            self.state.notify(msg, "success")
            self.accept()

        run_task(self, work, title=f"AI-assisted annotation on {len(ids)} image(s)...", on_done=done)
