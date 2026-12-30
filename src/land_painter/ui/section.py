"""Sections: the titled, collapsible boxes a panel's content is divided into.

The app's windows nest as dock > panel > section. A :class:`Section` is a title bar with a
▼/▶ that folds the content beneath it away; folded, its title bar can carry a short summary,
so the key figures stay readable. A :class:`SectionStack` is a column of them, with no gaps.

Which sections are collapsed is remembered per computer, by each section's key, as the map
settings are (see ``map/renderer.py``).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from PySide6.QtCore import QPointF, QRect, QSize, Qt
from PySide6.QtGui import QColor, QPainter, QPalette, QPolygonF
from PySide6.QtWidgets import QAbstractButton, QLayout, QSizePolicy, QVBoxLayout, QWidget

ARROW = 9  # px, the ▼/▶
PAD = 6  # px, around the arrow and at the ends of the title bar
MARGINS = (8, 5, 8, 6)  # around a section's content
OUTWEIGH = 10_000  # a stretching section's share of spare height, to 1 for the space below them all


def settings_path() -> Path:
    base = os.environ.get("LOCALAPPDATA")
    return (Path(base) if base else Path.home() / ".local" / "share") / "LandPainter" / "sections.json"


def load_collapsed(path: Path | None = None) -> set[str]:
    """The keys of the sections last left collapsed."""
    try:
        data = json.loads((path or settings_path()).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return set()
    keys = data.get("collapsed") if isinstance(data, dict) else None
    return {k for k in keys if isinstance(k, str)} if isinstance(keys, list) else set()


def save_collapsed(key: str, collapsed: bool, path: Path | None = None) -> None:
    """Remember one section's state, leaving the others' as saved."""
    path = path or settings_path()
    keys = load_collapsed(path)
    keys = keys | {key} if collapsed else keys - {key}
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"collapsed": sorted(keys)}), encoding="utf-8")
    except OSError:
        pass  # a state that cannot be saved still holds for this run


def blend(a: QColor, b: QColor, share: float) -> QColor:
    """``a`` with ``share`` of ``b`` mixed in."""
    return QColor.fromRgbF(*(x + (y - x) * share for x, y in zip(a.getRgbF()[:3], b.getRgbF()[:3])))


def edge_color(palette: QPalette) -> QColor:
    return blend(palette.color(QPalette.ColorRole.Window), palette.color(QPalette.ColorRole.WindowText), 0.35)


class SectionTitle(QAbstractButton):
    """The title bar: ▼ (open) or ▶ (collapsed), the title, and the summary while collapsed.
    All of it is the button. The arrow is drawn, since some fonts show ▶ as an emoji."""

    def __init__(self, title: str, parent=None):
        super().__init__(parent)
        self.summary = ""
        self.setText(title)
        self.setCheckable(True)  # checked: open
        self.setChecked(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        font = self.font()
        font.setBold(True)
        self.setFont(font)

    def sizeHint(self) -> QSize:
        metrics = self.fontMetrics()
        return QSize(metrics.horizontalAdvance(self.text()) + ARROW + 3 * PAD, metrics.height() + 7)

    minimumSizeHint = sizeHint

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        palette = self.palette()
        window, ink = palette.color(QPalette.ColorRole.Window), palette.color(QPalette.ColorRole.WindowText)
        painter.fillRect(self.rect(), blend(window, ink, 0.20 if self.underMouse() else 0.13))
        if self.isChecked():
            painter.setPen(edge_color(palette))
            painter.drawLine(0, self.height() - 1, self.width(), self.height() - 1)

        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(ink)
        x, y, half = PAD + ARROW / 2, self.height() / 2, ARROW / 2
        shape = ([(-half, -half * .8), (half, -half * .8), (0, half * .9)] if self.isChecked()
                 else [(-half * .8, -half), (-half * .8, half), (half * .9, 0)])
        painter.drawPolygon(QPolygonF([QPointF(x + dx, y + dy) for dx, dy in shape]))

        text = self.rect().adjusted(ARROW + 2 * PAD, 0, -PAD, 0)
        painter.setPen(ink)
        painter.drawText(text, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, self.text())
        if self.summary and not self.isChecked():
            text.setLeft(text.left() + self.fontMetrics().horizontalAdvance(self.text()) + 2 * PAD)
            self._paint_summary(painter, text, blend(ink, window, 0.25))
        if self.hasFocus():
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(palette.color(QPalette.ColorRole.Highlight))
            painter.drawRect(self.rect().adjusted(0, 0, -1, -1))

    def _paint_summary(self, painter: QPainter, space: QRect, color: QColor) -> None:
        font = self.font()
        font.setBold(False)
        painter.setFont(font)
        painter.setPen(color)
        text = painter.fontMetrics().elidedText(self.summary, Qt.TextElideMode.ElideRight, space.width())
        painter.drawText(space, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, text)


class Section(QWidget):
    """A title bar over ``content``. ``key`` names it in the saved settings, so it must be
    unique in the app and stay the same if the title changes."""

    def __init__(self, title: str, key: str, content: QLayout, parent=None):
        super().__init__(parent)
        self.key = key
        self.title = SectionTitle(title)
        self.body = QWidget()
        content.setContentsMargins(*MARGINS)
        self.body.setLayout(content)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(1, 0, 1, 1)  # room for the outline
        layout.setSpacing(0)
        layout.addWidget(self.title)
        layout.addWidget(self.body, 1)
        self._open_policy = self.sizePolicy()
        self.title.toggled.connect(self._show_state)
        self.title.clicked.connect(lambda: save_collapsed(self.key, self.collapsed))  # the user's doing only
        self.set_collapsed(key in load_collapsed())

    @property
    def collapsed(self) -> bool:
        return not self.title.isChecked()

    def set_collapsed(self, collapsed: bool) -> None:
        self.title.setChecked(not collapsed)

    def set_summary(self, text: str) -> None:
        """What the title bar says while the section is collapsed: plain text, the key figures."""
        if text != self.title.summary:
            self.title.summary = text
            self.title.setAccessibleDescription(text)
            self.title.update()

    def _show_state(self, is_open: bool) -> None:
        self.body.setVisible(is_open)
        # Collapsed, it is only as tall as its title bar, however much room the panel has.
        self.setSizePolicy(self._open_policy if is_open
                           else QSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed))

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setPen(edge_color(self.palette()))
        right, bottom = self.width() - 1, self.height() - 1
        painter.drawLine(0, 0, 0, bottom)
        painter.drawLine(right, 0, right, bottom)
        painter.drawLine(0, bottom, right, bottom)  # the top edge is the section above's, or the stack's


class SectionStack(QWidget):
    """Sections one under another without gaps, sharing their edges."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 1, 0, 0)  # room for the top edge
        self._layout.setSpacing(0)
        self._layout.addStretch(1)  # spare height goes below the sections, unless one asks for it

    def add(self, section: Section, stretch: int = 0) -> None:
        """Add a section at the bottom. One with ``stretch`` takes up spare height while open."""
        self._layout.insertWidget(self._layout.count() - 1, section, stretch * OUTWEIGH)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setPen(edge_color(self.palette()))
        painter.drawLine(0, 0, self.width() - 1, 0)
