"""Reusable widgets: cards, stat tiles, page headers, charts (pyqtgraph) and a zoomable image view."""
from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from typing import Any

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPixmap, QWheelEvent
from PySide6.QtWidgets import (
    QFrame,
    QGraphicsPixmapItem,
    QGraphicsScene,
    QGraphicsView,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from visionlab.ui import theme

pg.setConfigOptions(antialias=True, background=theme.CARD, foreground=theme.MUTED)


# ---------------------------------------------------------------------------------------------- layout
class Card(QFrame):
    def __init__(self, title: str | None = None, parent: QWidget | None = None, margins: int = 14) -> None:
        super().__init__(parent)
        self.setObjectName("card")
        self.layout_ = QVBoxLayout(self)
        self.layout_.setContentsMargins(margins, margins, margins, margins)
        self.layout_.setSpacing(8)
        if title:
            lbl = QLabel(title)
            lbl.setObjectName("h2")
            self.layout_.addWidget(lbl)

    def add(self, widget: QWidget, stretch: int = 0) -> QWidget:
        self.layout_.addWidget(widget, stretch)
        return widget

    def add_layout(self, layout: Any) -> None:
        self.layout_.addLayout(layout)


class StatTile(QFrame):
    def __init__(self, label: str, value: str = "-", accent: str = theme.ACCENT, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("card")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 12, 16, 12)
        lay.setSpacing(2)
        bar = QFrame()
        bar.setFixedHeight(3)
        bar.setStyleSheet(f"background: {accent}; border-radius: 1px;")
        lay.addWidget(bar)
        self.value = QLabel(value)
        self.value.setObjectName("statValue")
        self.label = QLabel(label)
        self.label.setObjectName("statLabel")
        lay.addWidget(self.value)
        lay.addWidget(self.label)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def set(self, value: Any, label: str | None = None) -> None:
        self.value.setText(str(value))
        if label:
            self.label.setText(label)


def page_header(title: str, subtitle: str = "") -> QWidget:
    w = QWidget()
    lay = QVBoxLayout(w)
    lay.setContentsMargins(0, 0, 0, 6)
    lay.setSpacing(2)
    t = QLabel(title)
    t.setObjectName("h1")
    lay.addWidget(t)
    if subtitle:
        s = QLabel(subtitle)
        s.setObjectName("muted")
        s.setWordWrap(True)
        lay.addWidget(s)
    return w


def hbox(*widgets: Any, spacing: int = 8, stretch_last: bool = False) -> QHBoxLayout:
    lay = QHBoxLayout()
    lay.setSpacing(spacing)
    for w in widgets:
        if w is None:
            lay.addStretch(1)
        elif isinstance(w, QWidget):
            lay.addWidget(w)
        else:
            lay.addLayout(w)
    if stretch_last:
        lay.addStretch(1)
    return lay


def muted(text: str, wrap: bool = True) -> QLabel:
    lbl = QLabel(text)
    lbl.setObjectName("muted")
    lbl.setWordWrap(wrap)
    return lbl


def note(text: str, kind: str = "note") -> QLabel:
    lbl = QLabel(text)
    lbl.setObjectName(kind)
    lbl.setWordWrap(True)
    lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    return lbl


def fill_table(table: QTableWidget, headers: Sequence[str], rows: Sequence[Sequence[Any]], data: Sequence[Any] | None = None) -> None:
    table.setSortingEnabled(False)
    table.clear()
    table.setColumnCount(len(headers))
    table.setHorizontalHeaderLabels(list(headers))
    table.setRowCount(len(rows))
    for r, row in enumerate(rows):
        for c, val in enumerate(row):
            if isinstance(val, float):
                item = QTableWidgetItem(f"{val:.4g}")
                item.setData(Qt.ItemDataRole.EditRole, val)
            elif isinstance(val, int) and not isinstance(val, bool):
                item = QTableWidgetItem()
                item.setData(Qt.ItemDataRole.EditRole, val)
            else:
                item = QTableWidgetItem("" if val is None else str(val))
            item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            if c == 0 and data is not None:
                item.setData(Qt.ItemDataRole.UserRole, data[r])
            table.setItem(r, c, item)
    table.resizeColumnsToContents()
    table.horizontalHeader().setStretchLastSection(True)
    table.setSortingEnabled(True)


def make_table(selection_rows: bool = True, multi: bool = False) -> QTableWidget:
    t = QTableWidget()
    t.setAlternatingRowColors(True)
    t.verticalHeader().setVisible(False)
    t.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows if selection_rows else QTableWidget.SelectionBehavior.SelectItems)
    t.setSelectionMode(QTableWidget.SelectionMode.ExtendedSelection if multi else QTableWidget.SelectionMode.SingleSelection)
    t.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
    t.setShowGrid(False)
    return t


def selected_data(table: QTableWidget) -> list[Any]:
    rows = sorted({i.row() for i in table.selectedIndexes()})
    out = []
    for r in rows:
        item = table.item(r, 0)
        if item is not None:
            out.append(item.data(Qt.ItemDataRole.UserRole))
    return out


# ---------------------------------------------------------------------------------------------- images
def numpy_to_qimage(img: np.ndarray) -> QImage:
    """BGR/gray uint8 numpy -> QImage (copied, safe to keep)."""
    if img.ndim == 2:
        h, w = img.shape
        return QImage(np.ascontiguousarray(img).data, w, h, w, QImage.Format.Format_Grayscale8).copy()
    h, w, _ = img.shape
    bgr = np.ascontiguousarray(img)
    return QImage(bgr.data, w, h, bgr.strides[0], QImage.Format.Format_BGR888).copy()


class ImageView(QGraphicsView):
    """Zoom (wheel) / pan (drag) image viewer that keeps the zoom level between frames."""

    clicked = Signal(QPointF)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setScene(QGraphicsScene(self))
        self._item = QGraphicsPixmapItem()
        self._item.setTransformationMode(Qt.TransformationMode.SmoothTransformation)
        self.scene().addItem(self._item)
        self.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self._auto_fit = True
        self._size: tuple[int, int] | None = None
        self.setMinimumSize(320, 240)
        self._placeholder = "No image"

    def set_placeholder(self, text: str) -> None:
        self._placeholder = text
        self.viewport().update()

    def set_image(self, img: np.ndarray | QImage | None) -> None:
        if img is None:
            self._item.setPixmap(QPixmap())
            self._size = None
            self.viewport().update()
            return
        qimg = img if isinstance(img, QImage) else numpy_to_qimage(img)
        new_size = (qimg.width(), qimg.height())
        self._item.setPixmap(QPixmap.fromImage(qimg))
        if new_size != self._size:
            self._size = new_size
            self.scene().setSceneRect(QRectF(0, 0, *new_size))
            if self._auto_fit:
                self.fit()

    def fit(self) -> None:
        if self._size:
            self.fitInView(self.scene().sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)
            self._auto_fit = True

    def wheelEvent(self, event: QWheelEvent) -> None:
        factor = 1.2 if event.angleDelta().y() > 0 else 1 / 1.2
        self.scale(factor, factor)
        self._auto_fit = False

    def resizeEvent(self, event: Any) -> None:
        super().resizeEvent(event)
        if self._auto_fit:
            self.fit()

    def mouseDoubleClickEvent(self, event: Any) -> None:
        self.fit()

    def drawForeground(self, painter: QPainter, rect: QRectF) -> None:
        if self._size is None:
            painter.resetTransform()
            painter.setPen(QColor(theme.MUTED))
            painter.drawText(self.viewport().rect(), Qt.AlignmentFlag.AlignCenter, self._placeholder)


# ---------------------------------------------------------------------------------------------- charts
def styled_plot(title: str = "", left: str = "", bottom: str = "") -> pg.PlotWidget:
    w = pg.PlotWidget()
    w.setBackground(theme.CARD)
    pi = w.getPlotItem()
    pi.showGrid(x=True, y=True, alpha=0.12)
    if title:
        pi.setTitle(f"<span style='color:{theme.TEXT};font-size:10pt'>{title}</span>")
    if left:
        pi.setLabel("left", left)
    if bottom:
        pi.setLabel("bottom", bottom)
    pi.getAxis("left").setPen(pg.mkPen(theme.BORDER))
    pi.getAxis("bottom").setPen(pg.mkPen(theme.BORDER))
    pi.getAxis("left").setTextPen(pg.mkPen(theme.MUTED))
    pi.getAxis("bottom").setTextPen(pg.mkPen(theme.MUTED))
    w.setMinimumHeight(170)
    return w


class SeriesPlot(QWidget):
    """Line chart with named series that can be appended to (training curves, GPU history...)."""

    def __init__(self, title: str = "", left: str = "", bottom: str = "", maxlen: int | None = None,
                 parent: QWidget | None = None) -> None:
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.plot = styled_plot(title, left, bottom)
        self.legend = self.plot.getPlotItem().addLegend(offset=(-10, 10), labelTextColor=theme.MUTED)
        lay.addWidget(self.plot)
        self.maxlen = maxlen
        self._data: dict[str, tuple[deque[float], deque[float]]] = {}
        self._curves: dict[str, pg.PlotDataItem] = {}

    def _curve(self, name: str, color: str | None = None, dashed: bool = False) -> pg.PlotDataItem:
        if name not in self._curves:
            col = color or theme.SERIES[len(self._curves) % len(theme.SERIES)]
            pen = pg.mkPen(col, width=2, style=Qt.PenStyle.DashLine if dashed else Qt.PenStyle.SolidLine)
            self._curves[name] = self.plot.plot([], [], pen=pen, name=name, symbol="o" if not self.maxlen else None,
                                                symbolSize=4, symbolBrush=col, symbolPen=None)
            self._data[name] = (deque(maxlen=self.maxlen), deque(maxlen=self.maxlen))
        return self._curves[name]

    def append(self, name: str, x: float, y: float | None, color: str | None = None, dashed: bool = False) -> None:
        if y is None or (isinstance(y, float) and np.isnan(y)):
            return
        curve = self._curve(name, color, dashed)
        xs, ys = self._data[name]
        xs.append(float(x))
        ys.append(float(y))
        curve.setData(list(xs), list(ys))

    def set_series(self, name: str, xs: Sequence[float], ys: Sequence[float], color: str | None = None,
                   dashed: bool = False) -> None:
        curve = self._curve(name, color, dashed)
        self._data[name] = (deque(xs, maxlen=self.maxlen), deque(ys, maxlen=self.maxlen))
        curve.setData(list(xs), list(ys))

    def clear(self) -> None:
        self.plot.clear()
        self.legend.clear()
        self._curves.clear()
        self._data.clear()


class BarChart(QWidget):
    """Grouped bar chart: categories on x, one colour per series."""

    def __init__(self, title: str = "", left: str = "", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.plot = styled_plot(title, left)
        self.legend = self.plot.getPlotItem().addLegend(offset=(-10, 10), labelTextColor=theme.MUTED)
        lay.addWidget(self.plot)

    def set_data(self, categories: Sequence[str], series: dict[str, Sequence[float]],
                 colors: Sequence[str] | None = None) -> None:
        self.plot.clear()
        self.legend.clear()
        n = max(1, len(series))
        width = 0.8 / n
        x = np.arange(len(categories))
        for i, (name, vals) in enumerate(series.items()):
            col = (colors or theme.SERIES)[i % len(colors or theme.SERIES)]
            bars = pg.BarGraphItem(x=x - 0.4 + width * (i + 0.5), height=[float(v or 0) for v in vals], width=width * 0.9,
                                   brush=QColor(col), pen=pg.mkPen(None), name=name)
            self.plot.addItem(bars)
            if n > 1:
                self.legend.addItem(bars, name)
        ax = self.plot.getPlotItem().getAxis("bottom")
        ax.setTicks([[(i, str(c)[:18]) for i, c in enumerate(categories)]])
