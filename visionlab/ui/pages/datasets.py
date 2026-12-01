"""Dataset Manager: imports, thumbnails, classes, statistics, validation, duplicates and splits."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PySide6.QtCore import QObject, QSize, Qt, QThread, Signal
from PySide6.QtGui import QAction, QColor, QIcon, QImage, QPainter, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QColorDialog,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QCheckBox,
    QTabWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
    QGridLayout,
)

from visionlab.core.project import IMPORTABLE_IMAGE_EXTS, read_image
from visionlab.datasets import analysis, formats, importer
from visionlab.ui import theme
from visionlab.ui.pages.base import BasePage
from visionlab.ui.widgets import BarChart, StatTile, fill_table, make_table, muted, page_header, selected_data
from visionlab.ui.workers import run_task

PAGE_SIZE = 400
THUMB = 112


class ThumbnailLoader(QObject):
    ready = Signal(int, QImage)

    def __init__(self) -> None:
        super().__init__()
        self._jobs: list[tuple[int, str, str, int]] = []
        self._stop = False

    def set_jobs(self, jobs: list[tuple[int, str, str, int]]) -> None:
        self._jobs = list(jobs)

    def stop(self) -> None:
        self._stop = True

    def run(self) -> None:
        for image_id, path, status, n_boxes in self._jobs:
            if self._stop:
                return
            img = read_image(path)
            if img is None:
                continue
            h, w = img.shape[:2]
            s = THUMB / max(h, w)
            small = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
            canvas = np.full((THUMB, THUMB, 3), 24, np.uint8)
            y0, x0 = (THUMB - small.shape[0]) // 2, (THUMB - small.shape[1]) // 2
            canvas[y0:y0 + small.shape[0], x0:x0 + small.shape[1]] = small
            rgb = np.ascontiguousarray(canvas[:, :, ::-1])
            qimg = QImage(rgb.data, THUMB, THUMB, 3 * THUMB, QImage.Format.Format_RGB888).copy()
            p = QPainter(qimg)
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            p.setBrush(QColor(theme.STATUS_COLORS.get(status, "#888")))
            p.setPen(QColor("#111"))
            p.drawEllipse(THUMB - 18, 5, 13, 13)
            if n_boxes:
                p.setPen(QColor("white"))
                p.fillRect(4, THUMB - 20, 30, 16, QColor(0, 0, 0, 160))
                p.drawText(4, THUMB - 20, 30, 16, Qt.AlignmentFlag.AlignCenter, str(n_boxes))
            p.end()
            self.ready.emit(image_id, qimg)


class VideoImportDialog(QDialog):
    def __init__(self, path: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Extract frames from video")
        info = importer.probe_video(path)
        form = QFormLayout(self)
        form.addRow(muted(f"{Path(path).name}: {info.frames} frames, {info.fps:.1f} fps, {info.width}x{info.height}, "
                          f"{info.duration_s:.1f} s"))
        self.mode = QComboBox()
        self.mode.addItems(["Frames per second of video", "Every N-th frame"])
        self.value = QDoubleSpinBox()
        self.value.setRange(0.1, 1000)
        self.value.setValue(2.0)
        self.start = QDoubleSpinBox()
        self.start.setRange(0, max(0.0, info.duration_s))
        self.end = QDoubleSpinBox()
        self.end.setRange(0, max(0.0, info.duration_s))
        self.end.setValue(info.duration_s)
        self.max_frames = QSpinBox()
        self.max_frames.setRange(0, 100000)
        self.max_frames.setValue(500)
        self.max_frames.setSpecialValueText("no limit")
        self.resize = QComboBox()
        self.resize.addItems(["Keep original", "1920", "1280", "1024", "640"])
        self.skip = QCheckBox("Skip near-identical consecutive frames (menus, pauses)")
        self.skip.setChecked(True)
        form.addRow("Sampling", self.mode)
        form.addRow("Value", self.value)
        form.addRow("Start (s)", self.start)
        form.addRow("End (s)", self.end)
        form.addRow("Max frames", self.max_frames)
        form.addRow("Downscale longest side", self.resize)
        form.addRow(self.skip)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        form.addRow(bb)

    def kwargs(self) -> dict[str, Any]:
        fps_mode = self.mode.currentIndex() == 0
        r = self.resize.currentText()
        return {
            "target_fps": self.value.value() if fps_mode else None,
            "every_n_frames": None if fps_mode else int(self.value.value()),
            "start_s": self.start.value(), "end_s": self.end.value() or None,
            "max_frames": self.max_frames.value() or None, "resize_max": None if r == "Keep original" else int(r),
            "skip_similar": 4 if self.skip.isChecked() else None,
        }


class SplitDialog(QDialog):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Split dataset")
        form = QFormLayout(self)
        self.train, self.val, self.test = (QDoubleSpinBox() for _ in range(3))
        for sb, v in ((self.train, 80), (self.val, 15), (self.test, 5)):
            sb.setRange(0, 100)
            sb.setSuffix(" %")
            sb.setValue(v)
        self.only_unassigned = QCheckBox("Only images that are not assigned yet")
        self.only_unassigned.setChecked(True)
        self.seed = QSpinBox()
        self.seed.setRange(0, 10**6)
        self.seed.setValue(42)
        form.addRow("Train", self.train)
        form.addRow("Validation", self.val)
        form.addRow("Test", self.test)
        form.addRow("Random seed", self.seed)
        form.addRow(self.only_unassigned)
        form.addRow(muted("Stratified by each image's rarest class so minority classes appear in validation/test."))
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        form.addRow(bb)


class DatasetsPage(BasePage):
    key = "datasets"
    topics = ("images", "annotations", "classes")

    def __init__(self, state: Any) -> None:
        super().__init__(state)
        lay = self.page_layout()
        lay.addWidget(page_header("Dataset Manager", "Import images, sequences and video; manage classes, splits and "
                                                     "data quality. The internal format is model-independent; YOLO and "
                                                     "COCO are produced on export."))
        bar = QHBoxLayout()
        imp = self._menu_button("Import", "import", [
            ("Training material folder", self.import_training_material),
            ("Images...", self.import_images), ("Folder (recursive)...", self.import_folder),
            ("Image sequence (ordered)...", self.import_sequence), ("Video (extract frames)...", self.import_video),
            (None, None), ("YOLO dataset (with labels)...", self.import_yolo), ("COCO JSON (with labels)...", self.import_coco),
        ], primary=True)
        exp = self._menu_button("Export", "export", [("YOLO format...", self.export_yolo), ("COCO JSON...", self.export_coco)])
        tools = self._menu_button("Tools", "settings", [
            ("Auto split train/val/test...", self.auto_split), ("Find near-duplicate images...", self.find_duplicates),
            ("Downscale large images...", self.resize_all), ("Clamp boxes to image bounds", self.clamp_boxes),
        ])
        bar.addWidget(imp)
        bar.addWidget(exp)
        bar.addWidget(tools)
        bar.addWidget(QLabel("Downscale on import:"))
        self.import_resize = QComboBox()
        self.import_resize.addItems(["Keep original", "1920", "1280", "1024", "640"])
        bar.addWidget(self.import_resize)
        bar.addStretch(1)
        lay.addLayout(bar)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_images_tab(), "Images")
        self.tabs.addTab(self._build_classes_tab(), "Classes")
        self.tabs.addTab(self._build_stats_tab(), "Statistics")
        self.tabs.addTab(self._build_validation_tab(), "Validation")
        self.tabs.currentChanged.connect(lambda _i: self.refresh())
        lay.addWidget(self.tabs, 1)

        self._thumbs: dict[int, QIcon] = {}
        self._items: dict[int, QListWidgetItem] = {}
        self._loader_thread: QThread | None = None
        self._loader: ThumbnailLoader | None = None
        self._page = 0
        self._filtered: list[Any] = []

    # ------------------------------------------------------------------ builders
    def _menu_button(self, text: str, icon_name: str, entries: list[tuple[Any, Any]], primary: bool = False) -> QToolButton:
        btn = QToolButton()
        btn.setText(f"  {text}  ")
        btn.setIcon(theme.icon(icon_name, "white" if primary else theme.TEXT, 16))
        btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        btn.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        if primary:
            btn.setStyleSheet(f"QToolButton {{ background: {theme.ACCENT}; color: white; border-radius: 8px; padding: 6px 10px; "
                              f"font-weight: 600; }} QToolButton::menu-indicator {{ image: none; }}")
        else:
            btn.setStyleSheet(f"QToolButton {{ background: {theme.CARD_HOVER}; border: 1px solid {theme.BORDER}; "
                              f"border-radius: 8px; padding: 6px 10px; }} QToolButton::menu-indicator {{ image: none; }}")
        menu = QMenu(btn)
        for label, fn in entries:
            if label is None:
                menu.addSeparator()
                continue
            act = QAction(label, menu)
            act.triggered.connect(fn)
            menu.addAction(act)
        btn.setMenu(menu)
        return btn

    def _build_images_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 8, 0, 0)
        filt = QHBoxLayout()
        self.f_status = QComboBox()
        self.f_status.addItems(["All statuses", "unlabeled", "review", "labeled", "negative"])
        self.f_split = QComboBox()
        self.f_split.addItems(["All splits", "unassigned", "train", "val", "test"])
        self.f_class = QComboBox()
        self.f_search = QLineEdit()
        self.f_search.setPlaceholderText("Search file name / source")
        for wdg in (self.f_status, self.f_split, self.f_class):
            wdg.currentIndexChanged.connect(lambda _i: self.load_images())
        self.f_search.returnPressed.connect(self.load_images)
        filt.addWidget(self.f_status)
        filt.addWidget(self.f_split)
        filt.addWidget(self.f_class)
        filt.addWidget(self.f_search, 1)
        self.count_label = muted("")
        filt.addWidget(self.count_label)
        lay.addLayout(filt)
        legend = QHBoxLayout()
        for status, col in theme.STATUS_COLORS.items():
            lbl = QLabel(f"<span style='color:{col}'>&#9679;</span> {status}")
            legend.addWidget(lbl)
        legend.addStretch(1)
        lay.addLayout(legend)

        self.grid = QListWidget()
        self.grid.setViewMode(QListWidget.ViewMode.IconMode)
        self.grid.setIconSize(QSize(THUMB, THUMB))
        self.grid.setGridSize(QSize(THUMB + 18, THUMB + 34))
        self.grid.setResizeMode(QListWidget.ResizeMode.Adjust)
        self.grid.setMovement(QListWidget.Movement.Static)
        self.grid.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.grid.setUniformItemSizes(True)
        self.grid.itemDoubleClicked.connect(lambda it: self.state.navigate.emit("annotation", it.data(Qt.ItemDataRole.UserRole)))
        self.grid.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.grid.customContextMenuRequested.connect(self._grid_menu)
        lay.addWidget(self.grid, 1)

        nav = QHBoxLayout()
        self.prev_btn = QPushButton("< Previous page")
        self.next_btn = QPushButton("Next page >")
        self.prev_btn.clicked.connect(lambda: self._goto_page(self._page - 1))
        self.next_btn.clicked.connect(lambda: self._goto_page(self._page + 1))
        self.page_label = muted("")
        sel_split = QComboBox()
        sel_split.addItems(["Set split of selected...", "train", "val", "test", "unassigned"])
        sel_split.activated.connect(lambda i: (self._set_split_selected(sel_split.itemText(i)), sel_split.setCurrentIndex(0)) if i else None)
        b_neg = QPushButton("Mark selected negative")
        b_neg.clicked.connect(self._mark_negative_selected)
        b_del = QPushButton("Delete selected")
        b_del.setObjectName("danger")
        b_del.clicked.connect(self._delete_selected)
        for wdg in (self.prev_btn, self.page_label, self.next_btn):
            nav.addWidget(wdg)
        nav.addStretch(1)
        nav.addWidget(sel_split)
        nav.addWidget(b_neg)
        nav.addWidget(b_del)
        lay.addLayout(nav)
        return w

    def _build_classes_tab(self) -> QWidget:
        w = QWidget()
        lay = QHBoxLayout(w)
        lay.setContentsMargins(0, 8, 0, 0)
        self.class_table = make_table()
        lay.addWidget(self.class_table, 1)
        side = QVBoxLayout()
        for label, fn in [("Add class", self.add_class), ("Rename", self.rename_class), ("Change colour", self.recolor_class),
                          ("Move up", lambda: self.move_class(-1)), ("Move down", lambda: self.move_class(1)),
                          ("Delete class", self.delete_class)]:
            b = QPushButton(label)
            if label == "Add class":
                b.setObjectName("primary")
            if label == "Delete class":
                b.setObjectName("danger")
            b.clicked.connect(fn)
            side.addWidget(b)
        side.addWidget(muted("Class order defines the training class index (0, 1, 2...). Renaming keeps all boxes; "
                             "deleting a class deletes its boxes."))
        side.addStretch(1)
        lay.addLayout(side)
        return w

    def _build_stats_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 8, 0, 0)
        tiles = QGridLayout()
        self.stat_tiles = {k: StatTile(lbl) for k, lbl in [("images", "Images"), ("annotations", "Boxes"),
                                                           ("per_image", "Boxes / image"), ("small", "Tiny boxes (<0.1% area)"),
                                                           ("unverified", "Unverified AI boxes")]}
        for i, t in enumerate(self.stat_tiles.values()):
            tiles.addWidget(t, 0, i)
        lay.addLayout(tiles)
        row = QHBoxLayout()
        self.class_chart = BarChart("Class distribution", "count")
        self.split_chart = BarChart("Boxes per split", "boxes")
        row.addWidget(self.class_chart, 3)
        row.addWidget(self.split_chart, 2)
        lay.addLayout(row, 1)
        row2 = QHBoxLayout()
        self.size_chart = BarChart("Box size (relative area)", "boxes")
        self.status_chart = BarChart("Image status", "images")
        row2.addWidget(self.size_chart, 3)
        row2.addWidget(self.status_chart, 2)
        lay.addLayout(row2, 1)
        return w

    def _build_validation_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 8, 0, 0)
        row = QHBoxLayout()
        run_btn = QPushButton("Run validation")
        run_btn.setObjectName("primary")
        run_btn.clicked.connect(self.run_validation)
        clamp = QPushButton("Clamp boxes to image bounds")
        clamp.clicked.connect(self.clamp_boxes)
        row.addWidget(run_btn)
        row.addWidget(clamp)
        self.val_summary = muted("Checks out-of-bounds boxes, tiny boxes, duplicate boxes and unreviewed AI suggestions.")
        row.addWidget(self.val_summary, 1)
        lay.addLayout(row)
        self.val_table = make_table()
        self.val_table.doubleClicked.connect(lambda _i: self._open_issue())
        lay.addWidget(self.val_table, 1)
        return w

    # ------------------------------------------------------------------ refresh
    def refresh(self) -> None:
        p = self.project
        if p is None:
            self.grid.clear()
            self.count_label.setText("No project open")
            return
        idx = self.tabs.currentIndex()
        if idx == 0:
            self._refresh_class_filter()
            self.load_images()
        elif idx == 1:
            self.load_classes()
        elif idx == 2:
            self.load_stats()

    def _refresh_class_filter(self) -> None:
        p = self.project
        cur = self.f_class.currentData()
        self.f_class.blockSignals(True)
        self.f_class.clear()
        self.f_class.addItem("All classes", None)
        for c in p.list_classes() if p else []:
            self.f_class.addItem(theme.color_dot(c.color), c.name, c.id)
        i = self.f_class.findData(cur)
        self.f_class.setCurrentIndex(max(0, i))
        self.f_class.blockSignals(False)

    def load_images(self) -> None:
        p = self.project
        if p is None:
            return
        status = self.f_status.currentText() if self.f_status.currentIndex() else None
        split = self.f_split.currentText() if self.f_split.currentIndex() else None
        self._filtered = p.list_images(status=status, split=split, search=self.f_search.text().strip() or None,
                                       class_id=self.f_class.currentData())
        self._page = min(self._page, max(0, (len(self._filtered) - 1) // PAGE_SIZE))
        self._goto_page(self._page)

    def _goto_page(self, page: int) -> None:
        p = self.project
        if p is None:
            return
        n_pages = max(1, (len(self._filtered) + PAGE_SIZE - 1) // PAGE_SIZE)
        self._page = max(0, min(page, n_pages - 1))
        chunk = self._filtered[self._page * PAGE_SIZE:(self._page + 1) * PAGE_SIZE]
        counts = {r[0]: r[1] for r in p.db.query("SELECT image_id, COUNT(*) FROM annotations GROUP BY image_id")}
        self.grid.clear()
        self._items.clear()
        jobs = []
        placeholder = QIcon(QPixmap(THUMB, THUMB))
        for im in chunk:
            item = QListWidgetItem(self._thumbs.get(im.id, placeholder), f"{im.split[:5]} | {im.id}")
            item.setData(Qt.ItemDataRole.UserRole, im.id)
            item.setToolTip(f"{im.original_name or im.file_name}\n{im.width}x{im.height}  status: {im.status}  split: {im.split}\n"
                            f"boxes: {counts.get(im.id, 0)}  source: {im.source}")
            self.grid.addItem(item)
            self._items[im.id] = item
            jobs.append((im.id, str(p.image_path(im)), im.status, counts.get(im.id, 0)))
        self.count_label.setText(f"{len(self._filtered)} images")
        self.page_label.setText(f"page {self._page + 1} / {n_pages}")
        self.prev_btn.setEnabled(self._page > 0)
        self.next_btn.setEnabled(self._page < n_pages - 1)
        self._start_thumbnails(jobs)

    def _start_thumbnails(self, jobs: list[tuple[int, str, str, int]]) -> None:
        if self._loader:
            self._loader.stop()
        if self._loader_thread:
            self._loader_thread.quit()
            self._loader_thread.wait(2000)
        self._loader_thread = QThread(self)
        self._loader = ThumbnailLoader()
        self._loader.set_jobs(jobs)
        self._loader.moveToThread(self._loader_thread)
        self._loader.ready.connect(self._thumb_ready)
        self._loader_thread.started.connect(self._loader.run)
        self._loader_thread.start()

    def _thumb_ready(self, image_id: int, qimg: QImage) -> None:
        ic = QIcon(QPixmap.fromImage(qimg))
        self._thumbs[image_id] = ic
        if image_id in self._items:
            self._items[image_id].setIcon(ic)

    def _on_data_changed(self, topic: str, payload: Any) -> None:
        if topic in ("annotations", "images"):
            ids = payload if isinstance(payload, list) else [payload] if isinstance(payload, int) else []
            for i in ids:
                self._thumbs.pop(i, None)
        super()._on_data_changed(topic, payload)

    def shutdown(self) -> None:
        if self._loader:
            self._loader.stop()
        if self._loader_thread:
            self._loader_thread.quit()
            self._loader_thread.wait(2000)

    # ------------------------------------------------------------------ selection actions
    def _selected_ids(self) -> list[int]:
        return [it.data(Qt.ItemDataRole.UserRole) for it in self.grid.selectedItems()]

    def _grid_menu(self, pos: Any) -> None:
        ids = self._selected_ids()
        if not ids:
            return
        menu = QMenu(self)
        menu.addAction("Open in Annotation Studio", lambda: self.state.navigate.emit("annotation", ids[0]))
        sub = menu.addMenu("Set split")
        for s in ("train", "val", "test", "unassigned"):
            sub.addAction(s, lambda s=s: self._set_split_selected(s))
        menu.addAction("Mark as negative (no objects)", self._mark_negative_selected)
        menu.addAction("Downscale selected...", lambda: self._resize_ids(ids))
        menu.addSeparator()
        menu.addAction("Delete selected", self._delete_selected)
        menu.exec(self.grid.mapToGlobal(pos))

    def _set_split_selected(self, split: str) -> None:
        if self.project and self._selected_ids():
            self.project.set_split(self._selected_ids(), split)

    def _mark_negative_selected(self) -> None:
        p = self.project
        ids = self._selected_ids()
        if not p or not ids:
            return
        with_boxes = [i for i in ids if p.get_annotations(i)]
        if with_boxes and QMessageBox.question(self, "Mark negative", f"{len(with_boxes)} selected image(s) have boxes. "
                                               "Delete their boxes and mark them negative?") != QMessageBox.StandardButton.Yes:
            ids = [i for i in ids if i not in with_boxes]
            with_boxes = []
        for i in ids:
            p.mark_negative(i, clear_existing=i in with_boxes)

    def _delete_selected(self) -> None:
        p = self.project
        ids = self._selected_ids()
        if p and ids and QMessageBox.question(self, "Delete images", f"Delete {len(ids)} image(s) and their annotations?") == \
                QMessageBox.StandardButton.Yes:
            p.delete_images(ids)

    # ------------------------------------------------------------------ imports
    def _resize_value(self) -> int | None:
        t = self.import_resize.currentText()
        return None if t == "Keep original" else int(t)

    def _after_import(self, res: Any) -> None:
        self.state.notify(f"Import finished: {res.summary()}", "success")
        if res.failed:
            QMessageBox.warning(self, "Import", "Some files failed:\n" + "\n".join(f"{p}: {r}" for p, r in res.failed[:15]))
        self.load_images()

    def import_images(self) -> None:
        p = self.require_project()
        if not p:
            return
        exts = " ".join(f"*{e}" for e in sorted(IMPORTABLE_IMAGE_EXTS))
        files, _ = QFileDialog.getOpenFileNames(self, "Import images", "", f"Images ({exts})")
        if files:
            run_task(self, importer.import_images, p, files, resize_max=self._resize_value(), title="Importing images...",
                     on_done=self._after_import)

    def import_training_material(self) -> None:
        project = self.require_project()
        if project:
            folder = project.root / "training_material"
            if not importer.find_images(folder, True):
                QMessageBox.information(self, "Training material", f"Drop screenshot files here and run this import again:\n\n{folder}")
                return
            run_task(self, importer.import_folder, project, folder, resize_max=self._resize_value(),
                     title="Importing training material...", on_done=self._after_import)

    def import_folder(self) -> None:
        p = self.require_project()
        if p and (d := QFileDialog.getExistingDirectory(self, "Import folder (recursive)")):
            run_task(self, importer.import_folder, p, d, resize_max=self._resize_value(), title="Importing folder...",
                     on_done=self._after_import)

    def import_sequence(self) -> None:
        p = self.require_project()
        if not p or not (d := QFileDialog.getExistingDirectory(self, "Image sequence folder")):
            return
        step, ok = QInputDialog.getInt(self, "Image sequence", "Keep every N-th frame:", 1, 1, 1000)
        if ok:
            run_task(self, importer.import_sequence, p, d, step=step, resize_max=self._resize_value(),
                     title="Importing sequence...", on_done=self._after_import)

    def import_video(self) -> None:
        p = self.require_project()
        if not p:
            return
        f, _ = QFileDialog.getOpenFileName(self, "Video", "", "Video (*.mp4 *.avi *.mov *.mkv *.webm *.wmv *.m4v *.mpg)")
        if not f:
            return
        try:
            dlg = VideoImportDialog(f, self)
        except ValueError as exc:
            QMessageBox.critical(self, "Video", str(exc))
            return
        if dlg.exec() == QDialog.DialogCode.Accepted:
            run_task(self, importer.import_video, p, f, title="Extracting frames...", on_done=self._after_import, **dlg.kwargs())

    def import_yolo(self) -> None:
        p = self.require_project()
        if p and (d := QFileDialog.getExistingDirectory(self, "YOLO dataset folder (contains data.yaml or classes.txt)")):
            verified = QMessageBox.question(self, "YOLO import", "Treat imported labels as verified ground truth?\n\n"
                                            "Choose 'No' to import them as suggestions that need review.") == \
                QMessageBox.StandardButton.Yes
            run_task(self, formats.import_yolo_dataset, p, Path(d), verified=verified, title="Importing YOLO dataset...",
                     on_done=self._after_import)

    def import_coco(self) -> None:
        p = self.require_project()
        if not p:
            return
        f, _ = QFileDialog.getOpenFileName(self, "COCO annotation JSON", "", "JSON (*.json)")
        if f:
            img_dir = QFileDialog.getExistingDirectory(self, "Images folder for this JSON", str(Path(f).parent)) or None
            run_task(self, formats.import_coco_dataset, p, Path(f), Path(img_dir) if img_dir else None,
                     title="Importing COCO dataset...", on_done=self._after_import)

    def export_yolo(self) -> None:
        self._export(formats.export_yolo, "YOLO")

    def export_coco(self) -> None:
        self._export(formats.export_coco, "COCO")

    def _export(self, fn: Any, name: str) -> None:
        p = self.require_project()
        if not p or not (d := QFileDialog.getExistingDirectory(self, f"Export {name} dataset to (empty folder)")):
            return
        target = Path(d) / f"{p.root.name}_{name.lower()}"

        def done(ds: Any) -> None:
            p.record_export(name.lower(), target, ds.to_dict())
            msg = f"Exported {sum(ds.counts.values())} images to {target}"
            if ds.warnings:
                msg += "\n\n" + "\n".join(ds.warnings)
            QMessageBox.information(self, "Export", msg)

        run_task(self, fn, p, target, title=f"Exporting {name}...", on_done=done)

    # ------------------------------------------------------------------ tools
    def auto_split(self) -> None:
        p = self.require_project()
        if not p:
            return
        dlg = SplitDialog(self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            res = analysis.assign_splits(p, dlg.train.value(), dlg.val.value(), dlg.test.value(), seed=dlg.seed.value(),
                                         only_unassigned=dlg.only_unassigned.isChecked())
            self.state.notify(f"Split assigned: {res}", "success")

    def find_duplicates(self) -> None:
        p = self.require_project()
        if not p:
            return
        dist, ok = QInputDialog.getInt(self, "Near-duplicates", "Max perceptual-hash distance (0 = identical, 5 = very "
                                       "similar, 10 = similar):", 4, 0, 20)
        if not ok:
            return

        def done(groups: list[list[int]]) -> None:
            if not groups:
                QMessageBox.information(self, "Near-duplicates", "No near-duplicate images found.")
                return
            extra = sum(len(g) - 1 for g in groups)
            ans = QMessageBox.question(self, "Near-duplicates", f"Found {len(groups)} groups ({extra} redundant images).\n\n"
                                       "Delete all but the first image of each group? (images with annotations are kept)")
            if ans == QMessageBox.StandardButton.Yes:
                to_delete = [i for g in groups for i in g[1:] if not p.get_annotations(i)]
                p.delete_images(to_delete)
                self.state.notify(f"Deleted {len(to_delete)} near-duplicates", "success")

        run_task(self, analysis.find_near_duplicates, p, dist, title="Comparing perceptual hashes...", on_done=done)

    def resize_all(self) -> None:
        p = self.require_project()
        if p:
            self._resize_ids([im.id for im in p.list_images()])

    def _resize_ids(self, ids: list[int]) -> None:
        p = self.project
        if not p:
            return
        size, ok = QInputDialog.getInt(self, "Downscale", "Longest side (pixels); annotations are scaled too:", 1280, 64, 8192)
        if not ok:
            return

        def work(progress: Any = None) -> int:
            n = 0
            for k, i in enumerate(ids):
                n += int(p.resize_image_in_place(i, size))
                if progress:
                    progress(k + 1, len(ids), "")
            return n

        run_task(self, work, title="Downscaling images...", on_done=lambda n: self.state.notify(f"Downscaled {n} images", "success"))

    def clamp_boxes(self) -> None:
        p = self.require_project()
        if p:
            n = analysis.clamp_annotations_to_image(p)
            self.state.notify(f"Clamped {n} boxes", "success")

    # ------------------------------------------------------------------ classes
    def load_classes(self) -> None:
        p = self.project
        if p is None:
            return
        counts = p.annotation_counts_by_class()
        img_counts = {r[0]: r[1] for r in p.db.query("SELECT class_id, COUNT(DISTINCT image_id) FROM annotations GROUP BY class_id")}
        classes = p.list_classes()
        fill_table(self.class_table, ["#", "Class", "Colour", "Boxes", "Images"],
                   [[i, c.name, c.color, counts.get(c.name, 0), img_counts.get(c.id, 0)] for i, c in enumerate(classes)],
                   [c.id for c in classes])
        for r, c in enumerate(classes):
            it = self.class_table.item(r, 2)
            if it:
                it.setIcon(theme.color_dot(c.color, 14))

    def _selected_class(self) -> int | None:
        sel = selected_data(self.class_table)
        return sel[0] if sel else None

    def add_class(self) -> None:
        p = self.require_project()
        if not p:
            return
        name, ok = QInputDialog.getText(self, "Add class", "Class name:")
        if ok and name.strip():
            try:
                p.add_class(name.strip())
            except ValueError as exc:
                QMessageBox.warning(self, "VisionLab", str(exc))

    def rename_class(self) -> None:
        p, cid = self.project, self._selected_class()
        if not p or cid is None:
            return
        old = next(c.name for c in p.list_classes() if c.id == cid)
        name, ok = QInputDialog.getText(self, "Rename class", "New name:", text=old)
        if ok and name.strip():
            try:
                p.rename_class(cid, name)
            except ValueError as exc:
                QMessageBox.warning(self, "VisionLab", str(exc))

    def recolor_class(self) -> None:
        p, cid = self.project, self._selected_class()
        if not p or cid is None:
            return
        cur = next(c.color for c in p.list_classes() if c.id == cid)
        col = QColorDialog.getColor(QColor(cur), self, "Class colour")
        if col.isValid():
            p.set_class_color(cid, col.name())

    def move_class(self, delta: int) -> None:
        p, cid = self.project, self._selected_class()
        if not p or cid is None:
            return
        ids = [c.id for c in p.list_classes()]
        i = ids.index(cid)
        j = max(0, min(len(ids) - 1, i + delta))
        ids[i], ids[j] = ids[j], ids[i]
        p.reorder_classes(ids)
        self.load_classes()
        self.class_table.selectRow(j)

    def delete_class(self) -> None:
        p, cid = self.project, self._selected_class()
        if not p or cid is None:
            return
        name = next(c.name for c in p.list_classes() if c.id == cid)
        n = p.annotation_counts_by_class().get(name, 0)
        if QMessageBox.question(self, "Delete class", f"Delete class '{name}' and its {n} boxes?") == QMessageBox.StandardButton.Yes:
            p.delete_class(cid)

    # ------------------------------------------------------------------ stats / validation
    def load_stats(self) -> None:
        p = self.project
        if p is None:
            return
        s = analysis.dataset_statistics(p)
        self.stat_tiles["images"].set(s["images"])
        self.stat_tiles["annotations"].set(s["annotations"])
        self.stat_tiles["per_image"].set(f"{s['boxes_per_image_mean']:.2f}")
        self.stat_tiles["small"].set(s["small_boxes"])
        self.stat_tiles["unverified"].set(s["unverified"])
        names = list(s["class_boxes"])
        self.class_chart.set_data(names, {"boxes": [s["class_boxes"][n] for n in names],
                                          "images": [s["class_images"][n] for n in names]})
        splits = ["train", "val", "test", "unassigned"]
        series = {n: [s["split_class_boxes"].get(sp, {}).get(n, 0) for sp in splits] for n in names}
        self.split_chart.set_data(splits, series or {"boxes": [0] * 4})
        areas = np.array(s["box_rel_area"]) if s["box_rel_area"] else np.zeros(0)
        bins = [0, 0.001, 0.005, 0.01, 0.05, 0.1, 0.25, 1.01]
        hist, _ = np.histogram(areas, bins=bins)
        self.size_chart.set_data(["<0.1%", "0.1-0.5%", "0.5-1%", "1-5%", "5-10%", "10-25%", ">25%"], {"boxes": hist.tolist()})
        st = s["status"]
        self.status_chart.set_data(list(st), {"images": list(st.values())},
                                   colors=[theme.STATUS_COLORS[k] for k in st])

    def run_validation(self) -> None:
        p = self.require_project()
        if not p:
            return
        rep = analysis.validate_annotations(p)
        fill_table(self.val_table, ["Image", "Severity", "Issue", "Annotation"],
                   [[i.image_id, i.severity, i.message, i.annotation_id] for i in rep.issues], [i.image_id for i in rep.issues])
        self.val_summary.setText(f"{rep.errors} errors, {rep.warnings} warnings, "
                                 f"{len(rep.issues) - rep.errors - rep.warnings} info. Double-click a row to open the image.")

    def _open_issue(self) -> None:
        sel = selected_data(self.val_table)
        if sel:
            self.state.navigate.emit("annotation", sel[0])
