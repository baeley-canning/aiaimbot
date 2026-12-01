"""Settings: data location, performance profile, device/precision, integration ports, logging."""
from __future__ import annotations

import os
from typing import Any

from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLineEdit,
    QPushButton,
    QRadioButton,
    QSpinBox,
)

from visionlab.core.logging_setup import configure_logging
from visionlab.core.paths import logs_dir
from visionlab.hardware.profiles import load_profiles
from visionlab.ui.pages.base import BasePage
from visionlab.ui.widgets import Card, muted, page_header


class SettingsPage(BasePage):
    key = "settings"

    def __init__(self, state: Any) -> None:
        super().__init__(state)
        s = state.settings
        lay = self.scroll_container()
        lay.addWidget(page_header("Settings", "Stored in %APPDATA%\\VisionLab\\settings.json."))

        data = Card("Data location")
        row = QHBoxLayout()
        self.data_root = QLineEdit(s.data_root)
        browse = QPushButton("Browse...")
        browse.clicked.connect(self._browse)
        row.addWidget(self.data_root, 1)
        row.addWidget(browse)
        data.add_layout(row)
        data.add(muted("Projects, the model cache and backups live here. Keep it outside OneDrive-synced folders: datasets and "
                       "checkpoints are large and change constantly during training."))
        self.hf_cache = QLineEdit(s.hf_cache_dir or "")
        self.hf_cache.setPlaceholderText("default (~/.cache/huggingface)")
        f0 = QFormLayout()
        f0.addRow("Hugging Face cache (Grounding DINO / Florence-2)", self.hf_cache)
        data.add_layout(f0)
        lay.addWidget(data)

        prof = Card("Performance profile")
        self.profile_group = QButtonGroup(self)
        for key, p in load_profiles().items():
            rb = QRadioButton(f"{p.label}  -  {p.description}")
            rb.setProperty("key", key)
            rb.setChecked(key == s.performance_profile)
            self.profile_group.addButton(rb)
            prof.add(rb)
        prof.add(muted("Profiles drive recommended training settings (resolution, VRAM budget, workers, epochs) and the "
                       "default inference precision. Edit configs/performance_profiles.yaml to customise them."))
        lay.addWidget(prof)

        comp = Card("Compute")
        f = QFormLayout()
        self.device = QComboBox()
        self.device.addItems(["auto", "cuda:0", "cpu"])
        self.device.setCurrentText(s.device)
        self.precision = QComboBox()
        self.precision.addItems(["auto", "fp16", "fp32"])
        self.precision.setCurrentText(s.inference_precision)
        self.keep_multiple = QCheckBox("Allow several models in GPU memory at once (needed for side-by-side comparison; "
                                       "uses more VRAM)")
        self.keep_multiple.setChecked(s.keep_multiple_models)
        f.addRow("Inference device", self.device)
        f.addRow("Inference precision", self.precision)
        f.addRow("", self.keep_multiple)
        comp.add_layout(f)
        lay.addWidget(comp)

        integ = Card("Integrations and logging")
        f2 = QFormLayout()
        self.api_port = QSpinBox()
        self.api_port.setRange(1024, 65535)
        self.api_port.setValue(s.api_port)
        self.gt_port = QSpinBox()
        self.gt_port.setRange(1024, 65535)
        self.gt_port.setValue(s.groundtruth_port)
        self.log_level = QComboBox()
        self.log_level.addItems(["DEBUG", "INFO", "WARNING", "ERROR"])
        self.log_level.setCurrentText(s.log_level)
        self.hist = QSpinBox()
        self.hist.setRange(10, 10000)
        self.hist.setValue(s.detection_history_limit)
        f2.addRow("Local API port (127.0.0.1 only)", self.api_port)
        f2.addRow("Ground-truth UDP port", self.gt_port)
        f2.addRow("Log level", self.log_level)
        f2.addRow("Detection history length", self.hist)
        integ.add_layout(f2)
        lay.addWidget(integ)

        row2 = QHBoxLayout()
        save = QPushButton("Save settings")
        save.setObjectName("primary")
        save.clicked.connect(self.save)
        logs = QPushButton("Open logs folder")
        logs.clicked.connect(lambda: os.startfile(str(logs_dir())))  # type: ignore[attr-defined]
        data_btn = QPushButton("Open data folder")
        data_btn.clicked.connect(lambda: os.startfile(str(self.state.settings.data_root_path)))  # type: ignore[attr-defined]
        for b in (save, logs, data_btn):
            row2.addWidget(b)
        row2.addStretch(1)
        lay.addLayout(row2)
        lay.addStretch(1)

    def _browse(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "VisionLab data folder", self.data_root.text())
        if d:
            self.data_root.setText(d)

    def save(self) -> None:
        s = self.state.settings
        s.data_root = self.data_root.text().strip() or s.data_root
        s.hf_cache_dir = self.hf_cache.text().strip() or None
        checked = self.profile_group.checkedButton()
        if checked:
            s.performance_profile = checked.property("key")
        s.device = self.device.currentText()
        s.inference_precision = self.precision.currentText()
        s.keep_multiple_models = self.keep_multiple.isChecked()
        s.api_port = self.api_port.value()
        s.groundtruth_port = self.gt_port.value()
        s.log_level = self.log_level.currentText()
        s.detection_history_limit = self.hist.value()
        s.save()
        configure_logging(s.log_level)
        if s.hf_cache_dir:
            os.environ["HF_HOME"] = s.hf_cache_dir
        self.state.notify("Settings saved", "success")
        self.state.projectChanged.emit(self.state.project)
