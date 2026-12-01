"""Dark charcoal theme with blue/purple accents, plus icon helpers (Segoe Fluent / MDL2 icon fonts)."""
from __future__ import annotations

from PySide6.QtCore import QRectF, QSize, Qt
from PySide6.QtGui import QColor, QFont, QFontDatabase, QIcon, QPainter, QPalette, QPixmap
from PySide6.QtWidgets import QApplication

BG = "#101528"
SIDEBAR = "#101121"
PANEL = "#171d35"
CARD = "#202743"
CARD_HOVER = "#2d3354"
INPUT = "#151a31"
BORDER = "#394064"
TEXT = "#e6e8ef"
MUTED = "#8b91a3"
ACCENT = "#a779ef"
ACCENT_2 = "#bb6ddb"
SUCCESS = "#3ddc97"
WARNING = "#ffb347"
DANGER = "#ff6b8b"
STATUS_COLORS = {"unlabeled": "#ffb347", "labeled": "#3ddc97", "negative": "#8b91a3", "review": "#b48cff"}
SERIES = ["#6c8cff", "#9b6bff", "#3ddc97", "#ffb347", "#ff6b8b", "#4dd0e1", "#f06292", "#aed581", "#ffd54f", "#90a4ae"]

ICONS = {  # Segoe Fluent Icons / Segoe MDL2 Assets code points
    "dashboard": "", "projects": "", "datasets": "", "annotation": "",
    "models": "", "training": "", "detection": "", "tracking": "",
    "prediction": "", "benchmark": "", "settings": "", "hardware": "",
    "integrations": "", "play": "", "pause": "", "stop": "", "add": "",
    "delete": "", "folder": "", "save": "", "refresh": "", "export": "",
    "import": "", "check": "", "cancel": "", "next": "", "prev": "",
    "zoom": "", "camera": "", "video": "", "screen": "", "robot": "",
    "warning": "", "info": "", "undo": "", "redo": "", "draw": "",
}
_icon_font: str | None = None


def icon_font_family() -> str | None:
    global _icon_font
    if _icon_font is None:
        families = set(QFontDatabase.families())
        _icon_font = next((f for f in ("Segoe Fluent Icons", "Segoe MDL2 Assets") if f in families), "")
    return _icon_font or None


def icon(name: str, color: str = TEXT, size: int = 20) -> QIcon:
    glyph = ICONS.get(name, "")
    pm = QPixmap(QSize(size * 2, size * 2))
    pm.fill(Qt.GlobalColor.transparent)
    family = icon_font_family()
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setPen(QColor(color))
    if family and glyph:
        f = QFont(family)
        f.setPixelSize(int(size * 1.5))
        p.setFont(f)
        p.drawText(QRectF(0, 0, size * 2, size * 2), Qt.AlignmentFlag.AlignCenter, glyph)
    else:  # fallback: initial letter in a rounded square
        p.setBrush(QColor(color))
        p.drawRoundedRect(QRectF(size * 0.3, size * 0.3, size * 1.4, size * 1.4), 6, 6)
        p.setPen(QColor(BG))
        f = QFont("Segoe UI", int(size * 0.8), QFont.Weight.Bold)
        p.setFont(f)
        p.drawText(QRectF(0, 0, size * 2, size * 2), Qt.AlignmentFlag.AlignCenter, name[:1].upper())
    p.end()
    return QIcon(pm)


def color_dot(color: str, size: int = 12) -> QIcon:
    pm = QPixmap(size, size)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setBrush(QColor(color))
    p.setPen(Qt.PenStyle.NoPen)
    p.drawEllipse(1, 1, size - 2, size - 2)
    p.end()
    return QIcon(pm)


QSS = f"""
* {{ font-family: "Segoe UI Variable Text", "Segoe UI", sans-serif; font-size: 10pt; color: {TEXT}; }}
QMainWindow, QDialog {{ background: {BG}; }}
QWidget#page {{ background: {BG}; }}
QToolTip {{ background: {CARD}; color: {TEXT}; border: 1px solid {BORDER}; padding: 6px; border-radius: 6px; }}
QLabel {{ background: transparent; }}
QLabel#h1 {{ font-size: 18pt; font-weight: 600; }}
QLabel#h2 {{ font-size: 12.5pt; font-weight: 600; }}
QLabel#muted {{ color: {MUTED}; }}
QLabel#statValue {{ font-size: 19pt; font-weight: 600; }}
QLabel#statLabel {{ color: {MUTED}; font-size: 9pt; }}
QLabel#badge {{ background: {CARD_HOVER}; border-radius: 9px; padding: 2px 8px; color: {MUTED}; font-size: 8.5pt; }}
QLabel#error {{ background: rgba(255,107,139,0.12); border: 1px solid {DANGER}; border-radius: 8px; padding: 10px; color: #ffd0da; }}
QLabel#note {{ background: rgba(108,140,255,0.10); border: 1px solid #3b4a80; border-radius: 8px; padding: 8px; color: #cdd6ff; }}
QFrame#card {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: 12px; }}
QFrame#sidebar {{ background: {SIDEBAR}; border-right: 1px solid {BORDER}; }}
QListWidget#nav {{ background: transparent; border: none; outline: none; padding: 4px; }}
QListWidget#nav::item {{ padding: 9px 10px; margin: 1px 6px; border-radius: 8px; color: {MUTED}; }}
QListWidget#nav::item:hover {{ background: {CARD}; color: {TEXT}; }}
QListWidget#nav::item:selected {{ background: qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 rgba(108,140,255,0.28), stop:1 rgba(155,107,255,0.14)); color: {TEXT}; }}
QPushButton {{ background: {CARD_HOVER}; border: 1px solid {BORDER}; border-radius: 8px; padding: 6px 14px; }}
QPushButton:hover {{ background: #323644; border-color: #3d4252; }}
QPushButton:pressed {{ background: #2a2d38; }}
QPushButton:disabled {{ color: #5c6273; background: {CARD}; border-color: {CARD}; }}
QPushButton#primary {{ background: qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 {ACCENT}, stop:1 {ACCENT_2}); border: none; color: white; font-weight: 600; }}
QPushButton#primary:hover {{ background: qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 #7d9aff, stop:1 #aa80ff); }}
QPushButton#primary:disabled {{ background: #3a3f55; color: #8088a0; }}
QPushButton#danger {{ background: rgba(255,107,139,0.15); border: 1px solid #6b3443; color: #ffc2cf; }}
QPushButton#danger:hover {{ background: rgba(255,107,139,0.28); }}
QPushButton#danger:disabled {{ background: {CARD}; border-color: {CARD}; color: #5c6273; }}
QPushButton#flat {{ background: transparent; border: none; padding: 4px 8px; }}
QPushButton#flat:hover {{ background: {CARD_HOVER}; }}
QPushButton:checked {{ background: rgba(108,140,255,0.30); border-color: {ACCENT}; }}
QToolButton {{ background: transparent; border: 1px solid transparent; border-radius: 6px; padding: 4px; }}
QToolButton:hover {{ background: {CARD_HOVER}; border-color: {BORDER}; }}
QToolButton:checked {{ background: rgba(108,140,255,0.30); border-color: {ACCENT}; }}
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QPlainTextEdit, QTextEdit, QDateEdit {{
    background: {INPUT}; border: 1px solid {BORDER}; border-radius: 7px; padding: 5px 8px; selection-background-color: {ACCENT}; }}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus, QPlainTextEdit:focus {{ border-color: {ACCENT}; }}
QComboBox::drop-down {{ border: none; width: 22px; }}
QComboBox QAbstractItemView {{ background: {CARD}; border: 1px solid {BORDER}; selection-background-color: rgba(108,140,255,0.35); outline: none; }}
QSpinBox::up-button, QSpinBox::down-button, QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {{ width: 16px; border: none; background: transparent; }}
QCheckBox, QRadioButton {{ spacing: 8px; background: transparent; }}
QCheckBox::indicator, QRadioButton::indicator {{ width: 16px; height: 16px; border: 1px solid #4a4f60; background: {INPUT}; border-radius: 4px; }}
QRadioButton::indicator {{ border-radius: 8px; }}
QCheckBox::indicator:checked, QRadioButton::indicator:checked {{ background: {ACCENT}; border-color: {ACCENT}; }}
QTableWidget, QTableView, QTreeWidget, QListWidget, QListView {{ background: {PANEL}; alternate-background-color: #1f2128; border: 1px solid {BORDER};
    border-radius: 8px; gridline-color: {BORDER}; selection-background-color: rgba(108,140,255,0.32); selection-color: {TEXT}; outline: none; }}
QHeaderView::section {{ background: {CARD}; color: {MUTED}; border: none; border-bottom: 1px solid {BORDER}; padding: 6px 8px; font-weight: 600; }}
QTableCornerButton::section {{ background: {CARD}; border: none; }}
QTabWidget::pane {{ border: none; background: transparent; }}
QTabBar::tab {{ background: transparent; color: {MUTED}; padding: 8px 16px; border: none; border-bottom: 2px solid transparent; }}
QTabBar::tab:selected {{ color: {TEXT}; border-bottom: 2px solid {ACCENT}; }}
QTabBar::tab:hover {{ color: {TEXT}; }}
QProgressBar {{ background: {INPUT}; border: 1px solid {BORDER}; border-radius: 6px; text-align: center; height: 16px; font-size: 8.5pt; }}
QProgressBar::chunk {{ border-radius: 5px; background: qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 {ACCENT}, stop:1 {ACCENT_2}); }}
QSlider::groove:horizontal {{ height: 4px; background: {BORDER}; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: {ACCENT}; width: 14px; height: 14px; margin: -5px 0; border-radius: 7px; }}
QSlider::sub-page:horizontal {{ background: {ACCENT}; border-radius: 2px; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: #3a3e4c; border-radius: 4px; min-height: 30px; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 2px; }}
QScrollBar::handle:horizontal {{ background: #3a3e4c; border-radius: 4px; min-width: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}
QSplitter::handle {{ background: {BG}; }}
QSplitter::handle:hover {{ background: {ACCENT}; }}
QStatusBar {{ background: {SIDEBAR}; border-top: 1px solid {BORDER}; color: {MUTED}; }}
QStatusBar QLabel {{ color: {MUTED}; padding: 0 8px; }}
QMenu {{ background: {CARD}; border: 1px solid {BORDER}; padding: 4px; border-radius: 8px; }}
QMenu::item {{ padding: 6px 18px; border-radius: 5px; }}
QMenu::item:selected {{ background: rgba(108,140,255,0.3); }}
QGroupBox {{ border: 1px solid {BORDER}; border-radius: 10px; margin-top: 14px; padding: 10px; padding-top: 16px; background: {CARD}; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 12px; padding: 0 4px; color: {MUTED}; font-weight: 600; }}
QScrollArea {{ background: transparent; border: none; }}
QScrollArea > QWidget > QWidget {{ background: transparent; }}
QGraphicsView {{ background: #0f1014; border: 1px solid {BORDER}; border-radius: 8px; }}
"""


def apply_theme(app: QApplication) -> None:
    app.setStyle("Fusion")
    pal = QPalette()
    for role, col in [
        (QPalette.ColorRole.Window, BG), (QPalette.ColorRole.WindowText, TEXT), (QPalette.ColorRole.Base, INPUT),
        (QPalette.ColorRole.AlternateBase, PANEL), (QPalette.ColorRole.Text, TEXT), (QPalette.ColorRole.Button, CARD_HOVER),
        (QPalette.ColorRole.ButtonText, TEXT), (QPalette.ColorRole.Highlight, ACCENT),
        (QPalette.ColorRole.HighlightedText, "#ffffff"), (QPalette.ColorRole.ToolTipBase, CARD),
        (QPalette.ColorRole.ToolTipText, TEXT), (QPalette.ColorRole.PlaceholderText, MUTED),
    ]:
        pal.setColor(role, QColor(col))
    app.setPalette(pal)
    app.setStyleSheet(QSS)
