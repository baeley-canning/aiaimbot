"""Interactive bounding-box canvas: draw, select, move, resize (8 handles), zoom and pan."""
from __future__ import annotations

from typing import Any

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QImage, QKeyEvent, QMouseEvent, QPainter, QPen, QPixmap, QWheelEvent
from PySide6.QtWidgets import QGraphicsItem, QGraphicsPixmapItem, QGraphicsRectItem, QGraphicsScene, QGraphicsView, QStyleOptionGraphicsItem, QWidget

from visionlab.core.project import Annotation
from visionlab.ui import theme

HANDLE_PX = 8
MIN_SIZE = 2.0

_CURSORS = {
    "l": Qt.CursorShape.SizeHorCursor, "r": Qt.CursorShape.SizeHorCursor, "t": Qt.CursorShape.SizeVerCursor,
    "b": Qt.CursorShape.SizeVerCursor, "tl": Qt.CursorShape.SizeFDiagCursor, "br": Qt.CursorShape.SizeFDiagCursor,
    "tr": Qt.CursorShape.SizeBDiagCursor, "bl": Qt.CursorShape.SizeBDiagCursor, "move": Qt.CursorShape.SizeAllCursor,
}


class BoxItem(QGraphicsRectItem):
    def __init__(self, ann: Annotation, color: str, label: str, canvas: "AnnotationCanvas") -> None:
        super().__init__(QRectF(ann.x, ann.y, ann.w, ann.h))
        self.ann = ann
        self.color = QColor(color)
        self.label = label
        self.canvas = canvas
        self.setFlags(QGraphicsItem.GraphicsItemFlag.ItemIsSelectable | QGraphicsItem.GraphicsItemFlag.ItemIsFocusable)
        self.setAcceptHoverEvents(True)
        self.setZValue(10 if ann.verified else 11)
        self._mode: str | None = None
        self._press_rect = QRectF()
        self._press_pos = QPointF()

    # ------------------------------------------------------------------ geometry helpers
    def _scale(self) -> float:
        return max(self.canvas.transform().m11(), 1e-6)

    def boundingRect(self) -> QRectF:
        m = HANDLE_PX / self._scale() + 2
        return self.rect().adjusted(-m, -m - 22 / self._scale(), m, m)

    def _hit(self, pos: QPointF) -> str:
        r = self.rect()
        tol = HANDLE_PX / self._scale()
        near_l, near_r = abs(pos.x() - r.left()) <= tol, abs(pos.x() - r.right()) <= tol
        near_t, near_b = abs(pos.y() - r.top()) <= tol, abs(pos.y() - r.bottom()) <= tol
        inside_x = r.left() - tol <= pos.x() <= r.right() + tol
        inside_y = r.top() - tol <= pos.y() <= r.bottom() + tol
        if near_t and near_l:
            return "tl"
        if near_t and near_r:
            return "tr"
        if near_b and near_l:
            return "bl"
        if near_b and near_r:
            return "br"
        if near_l and inside_y:
            return "l"
        if near_r and inside_y:
            return "r"
        if near_t and inside_x:
            return "t"
        if near_b and inside_x:
            return "b"
        return "move"

    # ------------------------------------------------------------------ painting
    def paint(self, painter: QPainter, option: QStyleOptionGraphicsItem, widget: QWidget | None = None) -> None:
        r = self.rect()
        sel = self.isSelected()
        pen = QPen(self.color, 3 if sel else 2)
        pen.setCosmetic(True)
        if not self.ann.verified:
            pen.setStyle(Qt.PenStyle.DashLine)
        painter.setPen(pen)
        fill = QColor(self.color)
        fill.setAlpha(55 if sel else 22)
        painter.setBrush(QBrush(fill))
        painter.drawRect(r)
        # label
        s = self._scale()
        text = self.label if self.ann.verified else f"? {self.label}" + (
            f" {self.ann.confidence:.2f}" if self.ann.confidence is not None else "")
        font = QFont("Segoe UI", 1)
        font.setPixelSize(max(1, int(12 / s)) if s > 0 else 12)
        painter.setFont(font)
        fm = painter.fontMetrics()
        tw, th = fm.horizontalAdvance(text) + 8 / s, fm.height() + 2 / s
        bg = QColor(self.color)
        bg.setAlpha(230)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(bg)
        painter.drawRect(QRectF(r.left(), r.top() - th, tw, th))
        lum = 0.299 * bg.red() + 0.587 * bg.green() + 0.114 * bg.blue()
        painter.setPen(QColor("black" if lum > 150 else "white"))
        painter.drawText(QRectF(r.left() + 4 / s, r.top() - th, tw, th), Qt.AlignmentFlag.AlignVCenter, text)
        if sel:
            hs = HANDLE_PX / s
            painter.setPen(QPen(QColor("white"), 1 / s))
            painter.setBrush(self.color)
            for p in (r.topLeft(), r.topRight(), r.bottomLeft(), r.bottomRight(), QPointF(r.center().x(), r.top()),
                      QPointF(r.center().x(), r.bottom()), QPointF(r.left(), r.center().y()), QPointF(r.right(), r.center().y())):
                painter.drawRect(QRectF(p.x() - hs / 2, p.y() - hs / 2, hs, hs))

    # ------------------------------------------------------------------ interaction
    def hoverMoveEvent(self, event: Any) -> None:
        if self.canvas.mode == "select":
            self.setCursor(_CURSORS[self._hit(event.pos())])
        super().hoverMoveEvent(event)

    def mousePressEvent(self, event: Any) -> None:
        if event.button() != Qt.MouseButton.LeftButton or self.canvas.mode != "select":
            event.ignore()
            return
        self._mode = self._hit(event.pos())
        self._press_rect = QRectF(self.rect())
        self._press_pos = event.scenePos()
        if not (event.modifiers() & Qt.KeyboardModifier.ControlModifier) and not self.isSelected():
            self.scene().clearSelection()
        self.setSelected(True)
        event.accept()

    def mouseMoveEvent(self, event: Any) -> None:
        if self._mode is None:
            return
        d = event.scenePos() - self._press_pos
        r = QRectF(self._press_rect)
        bounds = self.canvas.image_rect()
        if self._mode == "move":
            r.translate(d)
            if r.left() < bounds.left():
                r.moveLeft(bounds.left())
            if r.top() < bounds.top():
                r.moveTop(bounds.top())
            if r.right() > bounds.right():
                r.moveRight(bounds.right())
            if r.bottom() > bounds.bottom():
                r.moveBottom(bounds.bottom())
        else:
            p = event.scenePos()
            px = min(max(p.x(), bounds.left()), bounds.right())
            py = min(max(p.y(), bounds.top()), bounds.bottom())
            if "l" in self._mode:
                r.setLeft(min(px, r.right() - MIN_SIZE))
            if "r" in self._mode:
                r.setRight(max(px, r.left() + MIN_SIZE))
            if "t" in self._mode:
                r.setTop(min(py, r.bottom() - MIN_SIZE))
            if "b" in self._mode:
                r.setBottom(max(py, r.top() + MIN_SIZE))
        self.prepareGeometryChange()
        self.setRect(r.normalized())

    def mouseReleaseEvent(self, event: Any) -> None:
        if self._mode is not None and self.rect() != self._press_rect:
            self.canvas.boxEdited.emit(self, QRectF(self._press_rect), QRectF(self.rect()))
        self._mode = None
        event.accept()


class AnnotationCanvas(QGraphicsView):
    boxDrawn = Signal(QRectF)
    boxEdited = Signal(object, QRectF, QRectF)
    selectionChangedSig = Signal()
    zoomChanged = Signal(float)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setScene(QGraphicsScene(self))
        self.pix = QGraphicsPixmapItem()
        self.pix.setTransformationMode(Qt.TransformationMode.SmoothTransformation)
        self.pix.setZValue(0)
        self.scene().addItem(self.pix)
        self.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setViewportUpdateMode(QGraphicsView.ViewportUpdateMode.FullViewportUpdate)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.mode = "select"
        self._drawing: QGraphicsRectItem | None = None
        self._draw_start = QPointF()
        self._panning = False
        self._pan_last = QPointF()
        self._space = False
        self._mouse_scene = QPointF(-1, -1)
        self._has_image = False
        self.draw_color = QColor(theme.ACCENT)
        self.scene().selectionChanged.connect(self.selectionChangedSig.emit)

    # ------------------------------------------------------------------ content
    def set_image(self, img: QImage | None) -> None:
        for it in list(self.box_items()):
            self.scene().removeItem(it)
        if img is None:
            self.pix.setPixmap(QPixmap())
            self._has_image = False
            return
        self.pix.setPixmap(QPixmap.fromImage(img))
        self.scene().setSceneRect(QRectF(-50, -50, img.width() + 100, img.height() + 100))
        self._has_image = True
        self.fit()

    def image_rect(self) -> QRectF:
        return self.pix.boundingRect()

    def box_items(self) -> list[BoxItem]:
        return [it for it in self.scene().items() if isinstance(it, BoxItem)]

    def set_boxes(self, boxes: list[tuple[Annotation, str, str, bool]], keep_selection: set[int] | None = None) -> None:
        """boxes: (annotation, colour, label, visible)."""
        for it in self.box_items():
            self.scene().removeItem(it)
        for ann, color, label, visible in boxes:
            item = BoxItem(ann, color, label, self)
            item.setVisible(visible)
            self.scene().addItem(item)
            if keep_selection and ann.id in keep_selection:
                item.setSelected(True)
        self.viewport().update()

    def selected_boxes(self) -> list[BoxItem]:
        return [it for it in self.scene().selectedItems() if isinstance(it, BoxItem)]

    def select_ids(self, ids: set[int]) -> None:
        self.scene().clearSelection()
        for it in self.box_items():
            if it.ann.id in ids:
                it.setSelected(True)

    def set_mode(self, mode: str) -> None:
        self.mode = mode
        self.setCursor(Qt.CursorShape.CrossCursor if mode == "draw" else Qt.CursorShape.ArrowCursor)
        self.viewport().update()

    def fit(self) -> None:
        if self._has_image:
            self.fitInView(self.image_rect().adjusted(-10, -10, 10, 10), Qt.AspectRatioMode.KeepAspectRatio)
            self.zoomChanged.emit(self.transform().m11())

    # ------------------------------------------------------------------ events
    def wheelEvent(self, event: QWheelEvent) -> None:
        factor = 1.18 if event.angleDelta().y() > 0 else 1 / 1.18
        new = self.transform().m11() * factor
        if 0.02 < new < 60:
            self.scale(factor, factor)
            self.zoomChanged.emit(new)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_Space and not event.isAutoRepeat():
            self._space = True
            self.setCursor(Qt.CursorShape.OpenHandCursor)
            return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_Space and not event.isAutoRepeat():
            self._space = False
            self.set_mode(self.mode)
            return
        super().keyReleaseEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.MiddleButton or (event.button() == Qt.MouseButton.LeftButton and self._space):
            self._panning = True
            self._pan_last = event.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            return
        if event.button() == Qt.MouseButton.LeftButton and self.mode == "draw" and self._has_image:
            p = self.mapToScene(event.position().toPoint())
            r = self.image_rect()
            p = QPointF(min(max(p.x(), r.left()), r.right()), min(max(p.y(), r.top()), r.bottom()))
            self._draw_start = p
            self._drawing = QGraphicsRectItem(QRectF(p, p))
            pen = QPen(self.draw_color, 2, Qt.PenStyle.DashLine)
            pen.setCosmetic(True)
            self._drawing.setPen(pen)
            c = QColor(self.draw_color)
            c.setAlpha(40)
            self._drawing.setBrush(c)
            self._drawing.setZValue(100)
            self.scene().addItem(self._drawing)
            self.scene().clearSelection()
            return
        super().mousePressEvent(event)
        if event.button() == Qt.MouseButton.LeftButton and self.itemAt(event.position().toPoint()) in (None, self.pix):
            self.scene().clearSelection()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        self._mouse_scene = self.mapToScene(event.position().toPoint())
        if self._panning:
            delta = event.position() - self._pan_last
            self._pan_last = event.position()
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - int(delta.x()))
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - int(delta.y()))
            return
        if self._drawing is not None:
            r = self.image_rect()
            p = self._mouse_scene
            p = QPointF(min(max(p.x(), r.left()), r.right()), min(max(p.y(), r.top()), r.bottom()))
            self._drawing.setRect(QRectF(self._draw_start, p).normalized())
            return
        super().mouseMoveEvent(event)
        if self.mode == "draw":
            self.viewport().update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._panning:
            self._panning = False
            self.set_mode(self.mode)
            return
        if self._drawing is not None:
            rect = self._drawing.rect()
            self.scene().removeItem(self._drawing)
            self._drawing = None
            if rect.width() >= 3 and rect.height() >= 3:
                self.boxDrawn.emit(rect)
            return
        super().mouseReleaseEvent(event)

    def drawForeground(self, painter: QPainter, rect: QRectF) -> None:
        if not self._has_image:
            painter.resetTransform()
            painter.setPen(QColor(theme.MUTED))
            painter.drawText(self.viewport().rect(), Qt.AlignmentFlag.AlignCenter, "Select an image")
            return
        if self.mode == "draw" and self.image_rect().contains(self._mouse_scene) and self._drawing is None:
            pen = QPen(QColor(255, 255, 255, 120), 1, Qt.PenStyle.DashLine)
            pen.setCosmetic(True)
            painter.setPen(pen)
            r = self.image_rect()
            painter.drawLine(QPointF(r.left(), self._mouse_scene.y()), QPointF(r.right(), self._mouse_scene.y()))
            painter.drawLine(QPointF(self._mouse_scene.x(), r.top()), QPointF(self._mouse_scene.x(), r.bottom()))
