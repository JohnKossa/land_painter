"""Sections: the titled, collapsible boxes a panel's content is divided into.

The app's windows nest as dock > panel > section. A :class:`Section` is a title bar with a
▼/▶ that folds the content beneath it away; folded, its title bar can carry a short summary,
so the key figures stay readable. A :class:`SectionStack` is a column of them, with no gaps.
A panel's sections are laid out by a ``SectionBoard`` (``section_board.py``).

Which sections are collapsed, how each board is arranged, and how wide each docked panel is
(``dock_width.py``) are remembered per computer by
their keys, as the map settings are (see ``map/renderer.py``).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from PySide6.QtCore import QPoint, QPointF, QRect, QSize, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPalette, QPolygonF
from PySide6.QtWidgets import (
    QAbstractButton,
    QApplication,
    QLabel,
    QLayout,
    QSizePolicy,
    QTableWidget,
    QVBoxLayout,
    QWidget,
)

from .colors import BAD, themed

ARROW = 9  # px, the ▼/▶
PAD = 6  # px, around the arrow and at the ends of the title bar
GRIP = 8  # px, the dots that mark a title bar as one to drag by
MARGINS = (8, 5, 8, 6)  # around a section's content


def settings_path() -> Path:
    base = os.environ.get("LOCALAPPDATA")
    return (Path(base) if base else Path.home() / ".local" / "share") / "LandPainter" / "sections.json"


def _read() -> dict:
    try:
        data = json.loads(settings_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _write(data: dict) -> None:
    path = settings_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data), encoding="utf-8")
    except OSError:
        pass  # a state that cannot be saved still holds for this run


def _strings(value) -> list[str]:
    return [v for v in value if isinstance(v, str)] if isinstance(value, list) else []


def load_collapsed() -> set[str]:
    """The keys of the sections last left collapsed."""
    return set(_strings(_read().get("collapsed")))


def load_expanded() -> set[str]:
    """The keys of the sections last left open that start out collapsed."""
    return set(_strings(_read().get("expanded")))


def _save_key(listed: str, key: str, present: bool) -> None:
    data = _read()
    keys = set(_strings(data.get(listed)))
    _write({**data, listed: sorted(keys | {key} if present else keys - {key})})


def save_collapsed(key: str, collapsed: bool) -> None:
    """Remember one section's state, leaving everything else as saved."""
    _save_key("collapsed", key, collapsed)


def save_expanded(key: str, expanded: bool) -> None:
    """The same for a section that starts out collapsed."""
    _save_key("expanded", key, expanded)


def load_layout(board: str) -> tuple[list[str], list[str]] | None:
    """A board's saved arrangement: the section keys in order, and those in the right column."""
    layouts = _read().get("layouts")
    layout = layouts.get(board) if isinstance(layouts, dict) else None
    return (_strings(layout.get("order")), _strings(layout.get("right"))) if isinstance(layout, dict) else None


def save_layout(board: str, layout: tuple[list[str], list[str]] | None) -> None:
    """Remember a board's arrangement; None forgets it, for the default one."""
    data = _read()
    layouts = data.get("layouts")
    layouts = {k: v for k, v in layouts.items() if k != board} if isinstance(layouts, dict) else {}
    if layout is not None:
        layouts[board] = {"order": layout[0], "right": layout[1]}
    _write({**data, "layouts": layouts})


def load_width(panel: str) -> int | None:
    """The width the user last gave a docked panel."""
    widths = _read().get("widths")
    width = widths.get(panel) if isinstance(widths, dict) else None
    return width if type(width) is int and 0 < width < 10_000 else None


def save_width(panel: str, width: int) -> None:
    data = _read()
    widths = data.get("widths")
    _write({**data, "widths": {**(widths if isinstance(widths, dict) else {}), panel: width}})


def fit_rows(table: QTableWidget, least: int = 1, most: int | None = None, scrolls_sideways: bool = False) -> None:
    """Make ``table`` just as tall as its rows, between ``least`` and ``most`` of them (it
    scrolls beyond that), so that it neither wastes height nor scrolls within a scrolling panel."""
    rows = [table.rowHeight(r) for r in range(table.rowCount())][:most]
    rows += [table.verticalHeader().defaultSectionSize()] * (least - len(rows))
    height = table.horizontalHeader().sizeHint().height() + 2 * table.frameWidth() + sum(rows)
    if scrolls_sideways:
        height += table.horizontalScrollBar().sizeHint().height()
    table.setFixedHeight(height)


def blend(a: QColor, b: QColor, share: float) -> QColor:
    """``a`` with ``share`` of ``b`` mixed in."""
    return QColor.fromRgbF(*(x + (y - x) * share for x, y in zip(a.getRgbF()[:3], b.getRgbF()[:3])))


def edge_color(palette: QPalette) -> QColor:
    return blend(palette.color(QPalette.ColorRole.Window), palette.color(QPalette.ColorRole.WindowText), 0.35)


class SectionTitle(QAbstractButton):
    """The title bar: ▼ (open) or ▶ (collapsed), the title, and the summary while collapsed.
    All of it is the button. The arrow is drawn, since some fonts show ▶ as an emoji.

    When ``movable`` it is also what the section is dragged by: ``dragged`` follows the cursor
    (in screen coordinates), then comes ``dropped``, or ``dragCancelled`` on Esc."""

    dragged = Signal(QPoint)
    dropped = Signal()
    dragCancelled = Signal()

    def __init__(self, title: str, parent=None):
        super().__init__(parent)
        self.summary = ""
        self.warns = False  # the summary is a warning
        self.status: tuple[str, str | None] = ("", None)  # said while open, and its color
        self.movable = False
        self._pressed: QPoint | None = None  # where a press that may become a drag began
        self._dragging = False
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
        return QSize(self._text_start() + metrics.horizontalAdvance(self.text()) + PAD, metrics.height() + 7)

    minimumSizeHint = sizeHint

    def _text_start(self) -> int:
        return (GRIP if self.movable else 0) + ARROW + 2 * PAD

    # --- Dragging ------------------------------------------------------------------------------

    def mousePressEvent(self, event) -> None:
        if self.movable and event.button() == Qt.MouseButton.LeftButton:
            self._pressed = event.globalPosition().toPoint()
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        at = event.globalPosition().toPoint()
        if not self._dragging:
            if (self._pressed is None
                    or (at - self._pressed).manhattanLength() < QApplication.startDragDistance()):
                super().mouseMoveEvent(event)
                return
            self._dragging = True
            self.setDown(False)
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            self.grabKeyboard()  # for Esc
            self.update()
        self.dragged.emit(at)

    def mouseReleaseEvent(self, event) -> None:
        self._pressed = None
        if self._dragging:
            self._stop_dragging()
            self.dropped.emit()  # and no click: the section stays open or collapsed
        else:
            super().mouseReleaseEvent(event)

    def keyPressEvent(self, event) -> None:
        if self._dragging:
            if event.key() == Qt.Key.Key_Escape:
                self._pressed = None
                self._stop_dragging()
                self.dragCancelled.emit()
            return
        super().keyPressEvent(event)

    def _stop_dragging(self) -> None:
        self._dragging = False
        self.releaseKeyboard()
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.update()

    # --- Drawing -------------------------------------------------------------------------------

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        palette = self.palette()
        window, ink = palette.color(QPalette.ColorRole.Window), palette.color(QPalette.ColorRole.WindowText)
        fill = blend(window, ink, 0.20 if self.underMouse() else 0.13)
        if self._dragging:
            fill = blend(fill, palette.color(QPalette.ColorRole.Highlight), 0.45)
        painter.fillRect(self.rect(), fill)
        if self.isChecked():
            painter.setPen(edge_color(palette))
            painter.drawLine(0, self.height() - 1, self.width(), self.height() - 1)

        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        x, y, half = PAD + ARROW / 2, self.height() / 2, ARROW / 2
        if self.movable:
            painter.setBrush(blend(ink, window, 0.5))
            for dx in (0, 3):
                for dy in (-3, 0, 3):
                    painter.drawEllipse(QPointF(PAD - 1 + dx, y + dy), 0.9, 0.9)
            x += GRIP
        painter.setBrush(ink)
        shape = ([(-half, -half * .8), (half, -half * .8), (0, half * .9)] if self.isChecked()
                 else [(-half * .8, -half), (-half * .8, half), (half * .9, 0)])
        painter.drawPolygon(QPolygonF([QPointF(x + dx, y + dy) for dx, dy in shape]))

        text = self.rect().adjusted(self._text_start(), 0, -PAD, 0)
        painter.setPen(ink)
        painter.drawText(text, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, self.text())
        if self.summary and not self.isChecked():
            text.setLeft(text.left() + self.fontMetrics().horizontalAdvance(self.text()) + 2 * PAD)
            color = QColor(themed(BAD)) if self.warns else blend(ink, window, 0.25)
            self._paint_right(painter, text, self.summary, color, self.warns)
        elif self.status[0] and self.isChecked():
            text.setLeft(text.left() + self.fontMetrics().horizontalAdvance(self.text()) + 2 * PAD)
            said, color = self.status
            shade = QColor(themed(color)) if color else blend(ink, window, 0.25)
            self._paint_right(painter, text, said, shade, bool(color))
        if self.hasFocus():
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(palette.color(QPalette.ColorRole.Highlight))
            painter.drawRect(self.rect().adjusted(0, 0, -1, -1))

    def _paint_right(self, painter: QPainter, space: QRect, said: str, color: QColor, bold: bool) -> None:
        font = self.font()
        font.setBold(bold)
        painter.setFont(font)
        painter.setPen(color)
        text = painter.fontMetrics().elidedText(said, Qt.TextElideMode.ElideRight, space.width())
        painter.drawText(space, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, text)


class Section(QWidget):
    """A title bar over ``content``. ``key`` names it in the saved settings, so it must be
    unique in the app and stay the same if the title changes. One that ``starts_collapsed`` is
    so until the user opens it. Without a ``key`` it starts open and nothing is saved."""

    def __init__(self, title: str, key: str | None, content: QLayout, parent=None, starts_collapsed: bool = False):
        super().__init__(parent)
        self.key = key
        self._starts_collapsed = starts_collapsed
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
        if key is None:
            return
        self.title.clicked.connect(self._save)  # the user's doing only
        self.set_collapsed(key not in load_expanded() if starts_collapsed else key in load_collapsed())

    def _save(self) -> None:
        if self._starts_collapsed:
            save_expanded(self.key, not self.collapsed)
        else:
            save_collapsed(self.key, self.collapsed)

    @property
    def collapsed(self) -> bool:
        return not self.title.isChecked()

    def set_collapsed(self, collapsed: bool) -> None:
        self.title.setChecked(not collapsed)

    def open_width(self) -> int:
        """The least it needs when open, whether or not it is now."""
        self.body.ensurePolished()
        return max(self.title.minimumSizeHint().width(), self.body.layout().minimumSize().width()) + 2

    def set_summary(self, text: str, warns: bool = False) -> None:
        """What the title bar says while the section is collapsed: plain text, the key figures.
        One that ``warns`` stands out, so that a warning inside isn't missed."""
        if (text, warns) != (self.title.summary, self.title.warns):
            self.title.summary, self.title.warns = text, warns
            self.title.setAccessibleDescription(text)
            self.title.update()

    def set_status(self, text: str, color: str | None = None) -> None:
        """What the title bar says while the section is open, for one with something to do in it."""
        if (text, color) != self.title.status:
            self.title.status = (text, color)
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
    """Sections one under another without gaps, sharing their edges. ``when_empty`` is said in
    place of the sections when there are none to see."""

    def __init__(self, when_empty: str = "", parent=None):
        super().__init__(parent)
        self.sections: list[Section] = []
        self._hint = QLabel(when_empty)
        self._hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._hint.setWordWrap(True)
        self._hint.setEnabled(False)
        self._hint.setContentsMargins(*MARGINS)
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 1, 0, 0)  # room for the top edge
        self._layout.setSpacing(0)
        self._layout.addWidget(self._hint)
        self._layout.addStretch(1)  # spare height goes below the sections

    def set_sections(self, sections: list[Section], fills: Section | None = None) -> None:
        """Show these, in this order; a section in another stack moves here. While it is open,
        ``fills`` takes the spare height."""
        if sections != self.sections or any(s.parentWidget() is not self for s in sections):
            self.sections = list(sections)
            for i, section in enumerate(sections):
                hidden = section.isHidden() and section.testAttribute(Qt.WidgetAttribute.WA_WState_ExplicitShowHide)
                self._layout.insertWidget(i, section)
                section.setVisible(not hidden)  # at once: a widget given a new parent is hidden until told
        for section in self.sections:  # against the 1 of the space below, which a collapsed section leaves it all to
            self._layout.setStretchFactor(section, 1000 if section is fills else 0)
        self.show_hint()

    def show_hint(self) -> None:
        self._hint.setVisible(not self.shown())

    def shown(self) -> list[Section]:
        """The sections not hidden, top to bottom."""
        return [s for s in self.sections if not s.isHidden()]

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setPen(edge_color(self.palette()))
        painter.drawLine(0, 0, self.width() - 1, 0)
