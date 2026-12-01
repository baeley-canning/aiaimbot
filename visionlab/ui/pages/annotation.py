"""Annotation Studio: draw/edit boxes, review AI suggestions, keyboard-driven batch navigation.

Every edit is written to the project database immediately (automatic saving) through undoable commands.
Undo/redo history is per image.

Shortcuts
---------
W draw mode | E select mode | Esc cancel/deselect | Del delete selected | Ctrl+Z / Ctrl+Y undo / redo
A or Left previous image | D or Right next image | U next unlabeled | R next image needing review
1-9 choose class (and re-class the selected boxes) | V approve selected (Shift+V approve all on image)
X reject selected AI suggestions | N mark image negative (no objects) | F fit view | H hide/show unverified
"""
from __future__ import annotations

import copy
from typing import Any

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QKeySequence, QShortcut, QUndoCommand, QUndoStack
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from visionlab.core.project import Annotation, ImageRecord, Project
from visionlab.ui import theme
from visionlab.ui.annotation_canvas import AnnotationCanvas, BoxItem
from visionlab.ui.pages.base import BasePage
from visionlab.ui.widgets import Card, fill_table, make_table, muted, numpy_to_qimage


class Holder:
    """Stable identity for an annotation across delete/re-add cycles (database ids change)."""

    def __init__(self, ann_id: int | None) -> None:
        self.id = ann_id


class AddBoxCmd(QUndoCommand):
    def __init__(self, page: "AnnotationPage", ann: Annotation) -> None:
        super().__init__("add box")
        self.page, self.ann, self.holder = page, copy.copy(ann), Holder(None)

    def redo(self) -> None:
        a = copy.copy(self.ann)
        a.id = None
        self.holder.id = self.page.project.add_annotation(a)  # type: ignore[union-attr]
        self.page.holders[self.holder.id] = self.holder
        self.page.reload_boxes(select={self.holder.id})

    def undo(self) -> None:
        if self.holder.id is not None:
            self.page.project.delete_annotation(self.holder.id)  # type: ignore[union-attr]
        self.page.reload_boxes()


class DeleteBoxesCmd(QUndoCommand):
    def __init__(self, page: "AnnotationPage", anns: list[Annotation], text: str = "delete boxes") -> None:
        super().__init__(text)
        self.page = page
        self.items = [(page.holder_for(a.id), copy.copy(a)) for a in anns]

    def redo(self) -> None:
        for holder, _ann in self.items:
            if holder.id is not None:
                self.page.project.delete_annotation(holder.id)  # type: ignore[union-attr]
        self.page.reload_boxes()

    def undo(self) -> None:
        for holder, ann in self.items:
            a = copy.copy(ann)
            a.id = None
            holder.id = self.page.project.add_annotation(a)  # type: ignore[union-attr]
            self.page.holders[holder.id] = holder
        self.page.reload_boxes(select={h.id for h, _ in self.items if h.id is not None})


class EditBoxesCmd(QUndoCommand):
    def __init__(self, page: "AnnotationPage", before: list[Annotation], after: list[Annotation], text: str = "edit box") -> None:
        super().__init__(text)
        self.page = page
        self.items = [(page.holder_for(b.id), copy.copy(b), copy.copy(a)) for b, a in zip(before, after, strict=True)]

    def _apply(self, use_after: bool) -> None:
        ids = set()
        for holder, b, a in self.items:
            ann = copy.copy(a if use_after else b)
            ann.id = holder.id
            if ann.id is not None:
                self.page.project.update_annotation(ann)  # type: ignore[union-attr]
                ids.add(ann.id)
        self.page.reload_boxes(select=ids)

    def redo(self) -> None:
        self._apply(True)

    def undo(self) -> None:
        self._apply(False)


class AnnotationPage(BasePage):
    key = "annotation"
    topics = ("classes",)

    def __init__(self, state: Any) -> None:
        super().__init__(state)
        self.undo = QUndoStack(self)
        self.holders: dict[int, Holder] = {}
        self.images: list[ImageRecord] = []
        self.current: ImageRecord | None = None
        self.current_class: int | None = None
        self.hidden_classes: set[int] = set()
        self.hide_unverified = False
        self._class_cache: dict[int, tuple[str, str]] = {}

        root = QHBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 14)
        split = QSplitter(Qt.Orientation.Horizontal)
        root.addWidget(split)

        # ---------------- left: image list
        left = Card()
        left.setMinimumWidth(230)
        self.filter = QComboBox()
        self.filter.addItems(["All images", "unlabeled", "review", "labeled", "negative"])
        self.filter.currentIndexChanged.connect(lambda _i: self.load_images())
        left.add(self.filter)
        self.counts = muted("")
        left.add(self.counts)
        self.list = QListWidget()
        self.list.currentRowChanged.connect(self._row_changed)
        left.add(self.list, 1)
        split.addWidget(left)

        # ---------------- centre: toolbar + canvas
        centre = QWidget()
        cl = QVBoxLayout(centre)
        cl.setContentsMargins(6, 0, 6, 0)
        tb = QHBoxLayout()
        tb.setSpacing(4)
        self.btn_select = self._tool("Select", "annotation", checkable=True, slot=lambda: self.set_mode("select"), tip="Select / edit mode (E)")
        self.btn_draw = self._tool("Draw", "draw", checkable=True, slot=lambda: self.set_mode("draw"), tip="Draw boxes (W)")
        self.btn_select.setChecked(True)
        tb.addWidget(self.btn_select)
        tb.addWidget(self.btn_draw)
        tb.addSpacing(8)
        for ic, slot, tip in [("undo", self.undo.undo, "Undo (Ctrl+Z)"), ("redo", self.undo.redo, "Redo (Ctrl+Y)"),
                              ("zoom", self._fit, "Fit image (F)"), ("prev", lambda: self.step(-1), "Previous image (A / Left)"),
                              ("next", lambda: self.step(1), "Next image (D / Right)")]:
            tb.addWidget(self._tool("", ic, slot=slot, tip=tip))
        tb.addSpacing(8)
        tb.addWidget(self._tool("Unlabeled", "next", slot=lambda: self.next_with("unlabeled"), tip="Next unlabeled image (U)"))
        tb.addWidget(self._tool("Review", "next", slot=lambda: self.next_with("review"), tip="Next image with AI suggestions (R)"))
        tb.addStretch(1)
        neg = QPushButton("Negative")
        neg.setToolTip("Confirm this image contains no objects (N)")
        neg.clicked.connect(self.mark_negative)
        ai = QPushButton("AI assist")
        ai.setObjectName("primary")
        ai.clicked.connect(self.open_assist)
        tb.addWidget(neg)
        tb.addWidget(ai)
        cl.addLayout(tb)
        self.canvas = AnnotationCanvas()
        self.canvas.boxDrawn.connect(self._box_drawn)
        self.canvas.boxEdited.connect(self._box_edited)
        self.canvas.selectionChangedSig.connect(self._selection_changed)
        self.canvas.zoomChanged.connect(lambda z: self.zoom_label.setText(f"zoom {z * 100:.0f}%"))
        cl.addWidget(self.canvas, 1)
        info = QHBoxLayout()
        self.info = muted("")
        self.zoom_label = muted("")
        info.addWidget(self.info, 1)
        info.addWidget(self.zoom_label)
        cl.addLayout(info)
        split.addWidget(centre)

        # ---------------- right: classes + boxes
        right = QWidget()
        right.setMinimumWidth(280)
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        cls_card = Card("Classes")
        self.class_list = QListWidget()
        self.class_list.itemClicked.connect(self._class_clicked)
        self.class_list.itemChanged.connect(self._class_visibility)
        self.class_list.setMaximumHeight(240)
        cls_card.add(self.class_list)
        cls_card.add(muted("Click to choose the drawing class (keys 1-9). Untick to hide a class."))
        self.chk_unverified = QCheckBox("Hide unverified AI suggestions (H)")
        self.chk_unverified.toggled.connect(self._toggle_unverified)
        cls_card.add(self.chk_unverified)
        rl.addWidget(cls_card)
        box_card = Card("Boxes on this image")
        self.box_table = make_table(multi=True)
        self.box_table.itemSelectionChanged.connect(self._table_selection)
        box_card.add(self.box_table, 1)
        row1 = QHBoxLayout()
        b_ok = QPushButton("Approve (V)")
        b_ok.clicked.connect(self.approve_selected)
        b_all = QPushButton("Approve all")
        b_all.clicked.connect(self.approve_all)
        row1.addWidget(b_ok)
        row1.addWidget(b_all)
        box_card.add_layout(row1)
        row2 = QHBoxLayout()
        b_rej = QPushButton("Reject AI (X)")
        b_rej.clicked.connect(self.reject_selected)
        b_del = QPushButton("Delete (Del)")
        b_del.setObjectName("danger")
        b_del.clicked.connect(self.delete_selected)
        row2.addWidget(b_rej)
        row2.addWidget(b_del)
        box_card.add_layout(row2)
        self.issue_label = QLabel("")
        self.issue_label.setWordWrap(True)
        box_card.add(self.issue_label)
        rl.addWidget(box_card, 1)
        help_card = Card()
        help_card.add(muted("W draw · E select · Del delete · Ctrl+Z/Y undo/redo · A/D prev/next · U next unlabeled · "
                            "R next review · 1-9 class · V approve · X reject · N negative · F fit · wheel zoom · "
                            "middle-drag or Space+drag pan. Changes save automatically."))
        rl.addWidget(help_card)
        split.addWidget(right)
        split.setSizes([260, 1000, 300])

        self._install_shortcuts()

    # ------------------------------------------------------------------ ui helpers
    def _tool(self, text: str, icon_name: str, checkable: bool = False, slot: Any = None, tip: str = "") -> QPushButton:
        b = QPushButton(text)
        b.setIcon(theme.icon(icon_name, theme.TEXT, 14))
        b.setCheckable(checkable)
        b.setToolTip(tip or text)
        if not text:
            b.setFixedWidth(38)
        if slot:
            b.clicked.connect(slot)
        return b

    def _install_shortcuts(self) -> None:
        def sc(key: str | QKeySequence, fn: Any) -> None:
            s = QShortcut(QKeySequence(key), self)
            s.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            s.activated.connect(fn)

        sc("W", lambda: self.set_mode("draw"))
        sc("E", lambda: self.set_mode("select"))
        sc("Escape", self._escape)
        sc(QKeySequence.StandardKey.Delete, self.delete_selected)
        sc("Backspace", self.delete_selected)
        sc(QKeySequence.StandardKey.Undo, self.undo.undo)
        sc(QKeySequence.StandardKey.Redo, self.undo.redo)
        sc("Ctrl+Shift+Z", self.undo.redo)
        sc("A", lambda: self.step(-1))
        sc("Left", lambda: self.step(-1))
        sc("D", lambda: self.step(1))
        sc("Right", lambda: self.step(1))
        sc("U", lambda: self.next_with("unlabeled"))
        sc("R", lambda: self.next_with("review"))
        sc("V", self.approve_selected)
        sc("Shift+V", self.approve_all)
        sc("X", self.reject_selected)
        sc("N", self.mark_negative)
        sc("F", self._fit)
        sc("H", lambda: self.chk_unverified.toggle())
        for i in range(1, 10):
            sc(str(i), lambda i=i: self.choose_class_index(i - 1))

    def holder_for(self, ann_id: int | None) -> Holder:
        if ann_id is None:
            return Holder(None)
        if ann_id not in self.holders:
            self.holders[ann_id] = Holder(ann_id)
        return self.holders[ann_id]

    # ------------------------------------------------------------------ data loading
    def on_project_changed(self, project: Project | None) -> None:
        self.current = None
        self.undo.clear()
        self.holders.clear()
        self.canvas.set_image(None)

    def refresh(self) -> None:
        if self.project is None:
            self.list.clear()
            self.class_list.clear()
            self.counts.setText("No project open")
            return
        self.load_classes()
        self.load_images(keep=self.current.id if self.current else None)

    def load_classes(self) -> None:
        p = self.project
        if p is None:
            return
        self.class_list.blockSignals(True)
        self.class_list.clear()
        classes = p.list_classes()
        self._class_cache = {c.id: (c.name, c.color) for c in classes}
        for i, c in enumerate(classes):
            label = f"{i + 1}  {c.name}" if i < 9 else f"    {c.name}"
            it = QListWidgetItem(theme.color_dot(c.color, 14), label)
            it.setData(Qt.ItemDataRole.UserRole, c.id)
            it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            it.setCheckState(Qt.CheckState.Unchecked if c.id in self.hidden_classes else Qt.CheckState.Checked)
            self.class_list.addItem(it)
        if self.current_class not in self._class_cache:
            self.current_class = classes[0].id if classes else None
        self._highlight_class()
        self.class_list.blockSignals(False)

    def load_images(self, keep: int | None = None) -> None:
        p = self.project
        if p is None:
            return
        status = self.filter.currentText() if self.filter.currentIndex() else None
        self.images = p.list_images(status=status)
        counts = p.image_status_counts()
        self.counts.setText(" · ".join(f"<span style='color:{theme.STATUS_COLORS[k]}'>{k}</span> {v}" for k, v in counts.items()))
        self.list.blockSignals(True)
        self.list.clear()
        for im in self.images:
            it = QListWidgetItem(theme.color_dot(theme.STATUS_COLORS.get(im.status, "#888")),
                                 f"{im.id:>5}  {im.original_name or im.file_name}")
            it.setData(Qt.ItemDataRole.UserRole, im.id)
            self.list.addItem(it)
        self.list.blockSignals(False)
        row = next((i for i, im in enumerate(self.images) if im.id == keep), 0 if self.images else -1)
        if row >= 0:
            self.list.setCurrentRow(row)
            self._row_changed(row)
        else:
            self.current = None
            self.canvas.set_image(None)
            self.box_table.setRowCount(0)
            self.info.setText("No images match this filter")

    def navigate_to(self, argument: Any) -> None:
        if argument == "assist":
            self.open_assist()
            return
        if isinstance(argument, int):
            if self.project is None:
                return
            self.filter.blockSignals(True)
            self.filter.setCurrentIndex(0)
            self.filter.blockSignals(False)
            self.load_classes()
            self.load_images(keep=argument)

    def _row_changed(self, row: int) -> None:
        if row < 0 or row >= len(self.images) or self.project is None:
            return
        rec = self.project.get_image(self.images[row].id)
        if rec is None:
            return
        same = self.current is not None and self.current.id == rec.id
        self.current = rec
        if not same:
            self.undo.clear()
            self.holders.clear()
            img = self.project.load_image(rec)
            self.canvas.set_image(numpy_to_qimage(img) if img is not None else None)
        self.reload_boxes()

    def reload_boxes(self, select: set[int] | None = None) -> None:
        p, rec = self.project, self.current
        if p is None or rec is None:
            return
        anns = p.get_annotations(rec.id)
        boxes = []
        for a in anns:
            name, color = self._class_cache.get(a.class_id, ("?", "#ffffff"))
            visible = a.class_id not in self.hidden_classes and not (self.hide_unverified and not a.verified)
            boxes.append((a, color, name, visible))
        self.canvas.set_boxes(boxes, select)
        fill_table(self.box_table, ["Class", "Source", "Conf", "Verified"],
                   [[self._class_cache.get(a.class_id, ("?",))[0], a.source,
                     None if a.confidence is None else round(a.confidence, 3), "yes" if a.verified else "REVIEW"] for a in anns],
                   [a.id for a in anns])
        self.box_table.setSortingEnabled(False)
        fresh = p.get_image(rec.id)
        if fresh:
            self.current = fresh
            self._update_list_item(fresh)
        self._update_info()

    def _update_list_item(self, rec: ImageRecord) -> None:
        for i in range(self.list.count()):
            it = self.list.item(i)
            if it.data(Qt.ItemDataRole.UserRole) == rec.id:
                it.setIcon(theme.color_dot(theme.STATUS_COLORS.get(rec.status, "#888")))
                break

    def _update_info(self) -> None:
        rec = self.current
        if rec is None:
            return
        anns = self.project.get_annotations(rec.id) if self.project else []
        pending = sum(1 for a in anns if not a.verified)
        col = theme.STATUS_COLORS.get(rec.status, theme.MUTED)
        self.info.setText(f"{rec.original_name or rec.file_name}  ·  {rec.width}x{rec.height}  ·  split {rec.split}  ·  "
                          f"<span style='color:{col}'>{rec.status}</span>  ·  {len(anns)} boxes"
                          + (f"  ·  <span style='color:{theme.STATUS_COLORS['review']}'>{pending} to review</span>" if pending else ""))
        issues = []
        for a in anns:
            if a.w < 3 or a.h < 3:
                issues.append("tiny box")
            if a.x < -1 or a.y < -1 or a.x + a.w > rec.width + 1 or a.y + a.h > rec.height + 1:
                issues.append("box outside image")
        self.issue_label.setText(f"<span style='color:{theme.WARNING}'>Validation: {', '.join(sorted(set(issues)))}</span>"
                                 if issues else "")

    # ------------------------------------------------------------------ navigation
    def step(self, delta: int) -> None:
        if not self.images:
            return
        row = max(0, min(len(self.images) - 1, self.list.currentRow() + delta))
        self.list.setCurrentRow(row)

    def next_with(self, status: str) -> None:
        p = self.project
        if p is None:
            return
        ids = [im.id for im in p.list_images(status=status)]
        if not ids:
            self.state.notify(f"No images with status '{status}'", "info")
            return
        cur = self.current.id if self.current else -1
        target = next((i for i in ids if i > cur), ids[0])
        if not any(im.id == target for im in self.images):
            self.filter.blockSignals(True)
            self.filter.setCurrentIndex(0)
            self.filter.blockSignals(False)
        self.load_images(keep=target)

    def _fit(self) -> None:
        self.canvas.fit()

    def _escape(self) -> None:
        self.canvas.scene().clearSelection()
        self.set_mode("select")

    def set_mode(self, mode: str) -> None:
        self.canvas.set_mode(mode)
        self.btn_select.setChecked(mode == "select")
        self.btn_draw.setChecked(mode == "draw")
        self.canvas.setFocus()

    # ------------------------------------------------------------------ classes
    def _highlight_class(self) -> None:
        for i in range(self.class_list.count()):
            it = self.class_list.item(i)
            f = it.font()
            f.setBold(it.data(Qt.ItemDataRole.UserRole) == self.current_class)
            it.setFont(f)
            if it.data(Qt.ItemDataRole.UserRole) == self.current_class:
                self.class_list.setCurrentRow(i)
        if self.current_class in self._class_cache:
            from PySide6.QtGui import QColor

            self.canvas.draw_color = QColor(self._class_cache[self.current_class][1])

    def _class_clicked(self, item: QListWidgetItem) -> None:
        self.current_class = item.data(Qt.ItemDataRole.UserRole)
        self._highlight_class()
        self._reclass_selected()

    def choose_class_index(self, idx: int) -> None:
        if idx < self.class_list.count():
            self.current_class = self.class_list.item(idx).data(Qt.ItemDataRole.UserRole)
            self._highlight_class()
            self._reclass_selected()

    def _reclass_selected(self) -> None:
        sel = [it.ann for it in self.canvas.selected_boxes() if it.ann.class_id != self.current_class]
        if sel and self.current_class is not None:
            after = [copy.copy(a) for a in sel]
            for a in after:
                a.class_id = self.current_class
            self.undo.push(EditBoxesCmd(self, sel, after, "change class"))

    def _class_visibility(self, item: QListWidgetItem) -> None:
        cid = item.data(Qt.ItemDataRole.UserRole)
        if item.checkState() == Qt.CheckState.Checked:
            self.hidden_classes.discard(cid)
        else:
            self.hidden_classes.add(cid)
        self.reload_boxes()

    def _toggle_unverified(self, hide: bool) -> None:
        self.hide_unverified = hide
        self.reload_boxes()

    # ------------------------------------------------------------------ editing
    def _box_drawn(self, rect: QRectF) -> None:
        if self.current is None or self.project is None:
            return
        if self.current_class is None:
            QMessageBox.information(self, "VisionLab", "Add a class in the Dataset Manager first.")
            return
        ann = Annotation(self.current.id, self.current_class, rect.x(), rect.y(), rect.width(), rect.height(), source="manual")
        self.undo.push(AddBoxCmd(self, ann))

    def _box_edited(self, item: BoxItem, old: QRectF, new: QRectF) -> None:
        before = copy.copy(item.ann)
        after = copy.copy(item.ann)
        after.x, after.y, after.w, after.h = new.x(), new.y(), new.width(), new.height()
        before.x, before.y, before.w, before.h = old.x(), old.y(), old.width(), old.height()
        self.undo.push(EditBoxesCmd(self, [before], [after], "move/resize box"))

    def _selection_changed(self) -> None:
        ids = {it.ann.id for it in self.canvas.selected_boxes()}
        self.box_table.blockSignals(True)
        self.box_table.clearSelection()
        for r in range(self.box_table.rowCount()):
            it = self.box_table.item(r, 0)
            if it and it.data(Qt.ItemDataRole.UserRole) in ids:
                self.box_table.selectRow(r)
        self.box_table.blockSignals(False)

    def _table_selection(self) -> None:
        ids = {self.box_table.item(i.row(), 0).data(Qt.ItemDataRole.UserRole) for i in self.box_table.selectedIndexes()
               if self.box_table.item(i.row(), 0)}
        self.canvas.blockSignals(True)
        self.canvas.select_ids(ids)
        self.canvas.blockSignals(False)

    def _selected_anns(self) -> list[Annotation]:
        return [it.ann for it in self.canvas.selected_boxes()]

    def delete_selected(self) -> None:
        anns = self._selected_anns()
        if anns:
            self.undo.push(DeleteBoxesCmd(self, anns))

    def reject_selected(self) -> None:
        anns = [a for a in self._selected_anns() if not a.verified]
        if not anns and self.project and self.current:
            anns = [a for a in self.project.get_annotations(self.current.id) if not a.verified]
            if anns and QMessageBox.question(self, "Reject", f"Reject all {len(anns)} unverified suggestions on this image?") != \
                    QMessageBox.StandardButton.Yes:
                return
        if anns:
            self.undo.push(DeleteBoxesCmd(self, anns, "reject suggestions"))

    def approve_selected(self) -> None:
        anns = [a for a in self._selected_anns() if not a.verified]
        if not anns:
            self.approve_all()
            return
        after = [copy.copy(a) for a in anns]
        for a in after:
            a.verified = True
        self.undo.push(EditBoxesCmd(self, anns, after, "approve"))

    def approve_all(self) -> None:
        if not self.project or not self.current:
            return
        anns = [a for a in self.project.get_annotations(self.current.id) if not a.verified]
        if not anns:
            if self.current.status == "unlabeled" and not self.project.get_annotations(self.current.id):
                self.state.notify("No boxes: press N to confirm the image has no objects", "info")
            return
        after = [copy.copy(a) for a in anns]
        for a in after:
            a.verified = True
        self.undo.push(EditBoxesCmd(self, anns, after, "approve all"))

    def mark_negative(self) -> None:
        p, rec = self.project, self.current
        if not p or not rec:
            return
        anns = p.get_annotations(rec.id)
        if anns:
            if QMessageBox.question(self, "Mark negative", f"Delete the {len(anns)} box(es) on this image and mark it as a "
                                    "negative example (no objects)?") != QMessageBox.StandardButton.Yes:
                return
            self.undo.push(DeleteBoxesCmd(self, anns, "clear for negative"))
        p.mark_negative(rec.id)
        self.reload_boxes()
        self.state.notify("Marked as negative example", "success")

    # ------------------------------------------------------------------ AI assist
    def open_assist(self) -> None:
        p = self.require_project()
        if not p:
            return
        from visionlab.ui.pages.annotation_assist import AssistDialog

        filter_ids = [im.id for im in self.images]
        dlg = AssistDialog(self.state, p, self.current.id if self.current else None, filter_ids, self)
        if dlg.exec():
            self.filter.setCurrentText("review")
            self.load_images()
