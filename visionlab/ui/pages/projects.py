"""Projects: create, open, import/export, back up, delete; project details and history."""
from __future__ import annotations

import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QInputDialog,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from visionlab.core.project import PROJECT_FILE, Project
from visionlab.core.project_io import backup_project, export_project, import_project
from visionlab.ui.pages.base import BasePage
from visionlab.ui.widgets import Card, fill_table, make_table, muted, page_header, selected_data
from visionlab.ui.workers import run_task

DEFAULT_CLASSES = "Target\nFriendly\nEnemy\nVehicle\nCharacter\nObject\nEnvironment"


class NewProjectDialog(QDialog):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("New project")
        self.setMinimumWidth(460)
        form = QFormLayout(self)
        self.name = QLineEdit()
        self.name.setPlaceholderText("e.g. Arena enemies v1")
        self.desc = QLineEdit()
        self.classes = QPlainTextEdit(DEFAULT_CLASSES)
        self.classes.setMinimumHeight(150)
        form.addRow("Name", self.name)
        form.addRow("Description", self.desc)
        form.addRow("Classes (one per line)", self.classes)
        form.addRow(muted("Classes can be added, renamed, recoloured or removed later in the Dataset Manager."))
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self._accept)
        bb.rejected.connect(self.reject)
        form.addRow(bb)

    def _accept(self) -> None:
        if not self.name.text().strip():
            QMessageBox.warning(self, "VisionLab", "Please enter a project name.")
            return
        self.accept()

    def values(self) -> tuple[str, str, list[str]]:
        classes = [c.strip() for c in self.classes.toPlainText().splitlines() if c.strip()]
        return self.name.text().strip(), self.desc.text().strip(), list(dict.fromkeys(classes))


class ProjectsPage(BasePage):
    key = "projects"
    topics = ("meta", "classes", "images")

    def __init__(self, state: Any) -> None:
        super().__init__(state)
        lay = self.page_layout()
        lay.addWidget(page_header("Projects", "Each project is a self-contained folder (SQLite metadata, images, runs, "
                                              "models). Export a project as a single .vlproj archive to back it up or move it."))
        bar = QHBoxLayout()
        actions = [("New project", self.new_project, "primary"), ("Open selected", self.open_selected, None),
                   ("Open folder...", self.open_folder, None), ("Import .vlproj...", self.import_archive, None),
                   ("Export...", self.export_current, None), ("Backup now", self.backup_current, None),
                   ("Create example project", self.create_example, None), ("Delete...", self.delete_selected, "danger")]
        for label, fn, obj in actions:
            b = QPushButton(label)
            if obj:
                b.setObjectName(obj)
            b.clicked.connect(fn)
            bar.addWidget(b)
        bar.addStretch(1)
        lay.addLayout(bar)

        split = QSplitter(Qt.Orientation.Horizontal)
        left = Card("Projects in data folder")
        self.root_label = muted("")
        left.add(self.root_label)
        self.table = make_table()
        self.table.doubleClicked.connect(lambda _i: self.open_selected())
        left.add(self.table, 1)
        split.addWidget(left)

        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        details = Card("Current project")
        form = QFormLayout()
        self.p_name = QLineEdit()
        self.p_desc = QPlainTextEdit()
        self.p_desc.setMaximumHeight(90)
        self.p_path = muted("")
        form.addRow("Name", self.p_name)
        form.addRow("Description", self.p_desc)
        form.addRow("Location", self.p_path)
        details.add_layout(form)
        save = QPushButton("Save details")
        save.clicked.connect(self.save_details)
        open_dir = QPushButton("Open project folder")
        open_dir.clicked.connect(self.open_project_dir)
        details.add_layout(self._row(save, open_dir))
        rl.addWidget(details)
        hist = Card("Project history")
        self.history = make_table()
        hist.add(self.history, 1)
        rl.addWidget(hist, 1)
        split.addWidget(right)
        split.setSizes([700, 600])
        lay.addWidget(split, 1)

    @staticmethod
    def _row(*widgets: QWidget) -> QHBoxLayout:
        r = QHBoxLayout()
        for w in widgets:
            r.addWidget(w)
        r.addStretch(1)
        return r

    # ------------------------------------------------------------------ data
    def refresh(self) -> None:
        root = self.state.settings.projects_dir
        self.root_label.setText(f"Data folder: {root}  (change in Settings)")
        rows, data = [], []
        current = Path(self.project.root).resolve() if self.project else None
        for d in sorted(root.iterdir() if root.exists() else [], key=lambda p: p.stat().st_mtime, reverse=True):
            if not (d / PROJECT_FILE).exists():
                continue
            try:
                if current and d.resolve() == current:
                    s = self.project.summary()  # type: ignore[union-attr]
                else:
                    p = Project.open(d)
                    s = p.summary()
                    p.close()
            except Exception as exc:  # corrupt / locked project
                rows.append([d.name, "?", "?", "?", "?", f"error: {exc}"])
                data.append(str(d))
                continue
            mark = " (open)" if current and d.resolve() == current else ""
            rows.append([s["name"] + mark, s["images"], s["annotations"], s["classes"], s["models"],
                         datetime.fromtimestamp((d / PROJECT_FILE).stat().st_mtime).strftime("%Y-%m-%d %H:%M")])
            data.append(str(d))
        fill_table(self.table, ["Name", "Images", "Boxes", "Classes", "Models", "Modified"], rows, data)
        p = self.project
        self.p_name.setEnabled(p is not None)
        self.p_desc.setEnabled(p is not None)
        if p:
            self.p_name.setText(p.name)
            self.p_desc.setPlainText(p.description)
            self.p_path.setText(str(p.root))
            fill_table(self.history, ["Time", "Action", "Details"], [[h["ts"], h["action"], h["details"]] for h in p.history()])
        else:
            self.p_name.clear()
            self.p_desc.clear()
            self.p_path.setText("-")
            self.history.setRowCount(0)

    def navigate_to(self, argument: Any) -> None:
        if argument == "new":
            self.new_project()
        elif argument == "example":
            self.create_example()

    # ------------------------------------------------------------------ actions
    def new_project(self) -> None:
        dlg = NewProjectDialog(self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        name, desc, classes = dlg.values()
        project = Project.create(self.state.settings.projects_dir, name, desc, classes)
        self.state.set_project(project)
        self.state.notify(f"Created project '{name}'", "success")
        self.refresh()

    def open_selected(self) -> None:
        sel = selected_data(self.table)
        if sel:
            self._open(sel[0])

    def _open(self, path: str) -> None:
        try:
            self.state.open_project(path)
            self.state.notify(f"Opened {Path(path).name}", "success")
            self.refresh()
        except Exception as exc:
            QMessageBox.critical(self, "VisionLab", f"Could not open project:\n{exc}")

    def open_folder(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Open VisionLab project folder", str(self.state.settings.projects_dir))
        if d:
            if not Project.is_project_dir(d):
                QMessageBox.warning(self, "VisionLab", "That folder does not contain a project.sqlite file.")
                return
            self._open(d)

    def import_archive(self) -> None:
        f, _ = QFileDialog.getOpenFileName(self, "Import project archive", "", "VisionLab project (*.vlproj *.zip)")
        if not f:
            return

        def done(project: Project) -> None:
            root = project.root
            project.close()
            self._open(str(root))

        run_task(self, import_project, Path(f), self.state.settings.projects_dir, title="Importing project...", on_done=done)

    def export_current(self) -> None:
        p = self.require_project()
        if not p:
            return
        f, _ = QFileDialog.getSaveFileName(self, "Export project", str(Path.home() / f"{p.root.name}.vlproj"),
                                           "VisionLab project (*.vlproj)")
        if not f:
            return
        incl = QMessageBox.question(self, "Export", "Include training runs (checkpoints can be large)?") == \
            QMessageBox.StandardButton.Yes
        run_task(self, export_project, p, Path(f), include_runs=incl, title="Exporting project...",
                 on_done=lambda path: self.state.notify(f"Exported to {path}", "success"))

    def backup_current(self) -> None:
        p = self.require_project()
        if p:
            run_task(self, backup_project, p, self.state.settings.backups_dir, title="Backing up project...",
                     on_done=lambda path: self.state.notify(f"Backup written to {path}", "success"))

    def create_example(self) -> None:
        from visionlab.examples.synthetic import create_example_project

        def done(project: Project) -> None:
            root = project.root
            project.close()
            self._open(str(root))
            QMessageBox.information(self, "Example project", "Example project created: 240 labelled images (4 classes, "
                                    "some negatives) and a demo video with ground-truth trajectories.\n\nNext: Training "
                                    "Centre -> Recommend settings -> Start training.")

        run_task(self, create_example_project, self.state.settings.projects_dir, title="Generating example project...",
                 on_done=done, cancellable=False)

    def delete_selected(self) -> None:
        sel = selected_data(self.table)
        if not sel:
            return
        path = Path(sel[0])
        name, ok = QInputDialog.getText(self, "Delete project", f"This permanently deletes\n{path}\n\n"
                                        f"Type the folder name '{path.name}' to confirm:")
        if not ok or name.strip() != path.name:
            return
        if self.project and Path(self.project.root).resolve() == path.resolve():
            self.state.set_project(None)
        shutil.rmtree(path, ignore_errors=True)
        self.state.settings.recent_projects = [r for r in self.state.settings.recent_projects if Path(r) != path]
        self.state.settings.save()
        self.state.notify(f"Deleted {path.name}", "warning")
        self.refresh()

    def save_details(self) -> None:
        p = self.require_project()
        if p:
            p.set_meta(name=self.p_name.text().strip() or p.name, description=self.p_desc.toPlainText().strip())
            self.state.projectChanged.emit(p)
            self.state.notify("Project details saved", "success")

    def open_project_dir(self) -> None:
        import os

        if self.project:
            os.startfile(str(self.project.root))  # type: ignore[attr-defined]
