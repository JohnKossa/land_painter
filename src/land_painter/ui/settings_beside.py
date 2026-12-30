"""A window's settings beside what they produce, or above it when the window is narrow.

The settings are sections in a column of a fixed width, and the main section has the rest. In
a narrow window all of them are one column, the main section last. Whoever uses this says how
wide the settings are and how much the main section should have for the two to be side by side.
"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QBoxLayout, QFrame, QHBoxLayout, QScrollArea, QWidget

from .section import Section, SectionStack

UNLIMITED = 16_777_215  # px, Qt's own largest width


def _scrolling(stack: SectionStack) -> QScrollArea:
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setFrameShape(QFrame.Shape.NoFrame)  # the sections have their own outline
    scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)  # wrap text instead
    scroll.setWidget(stack)
    return scroll


class SettingsBeside(QWidget):
    """``rows`` are layouts in the settings that run down when these are beside the main section
    and across when above it. ``main_height`` is the least the main section gets when it is below
    the settings, which then scroll away instead."""

    def __init__(self, settings: list[Section], main: Section, rows: list[QBoxLayout] = (), main_height: int = 0,
                 parent=None):
        super().__init__(parent)
        self.settings, self.main = settings, main
        self._rows, self._main_height = rows, main_height
        self.beside: bool | None = None  # not laid out yet
        self.first, self.second = SectionStack(), SectionStack()
        self.first_scroll, self.second_scroll = _scrolling(self.first), _scrolling(self.second)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.first_scroll)
        layout.addWidget(self.second_scroll, 1)

    @property
    def bar(self) -> int:
        """The width of a scroll bar."""
        return self.first_scroll.verticalScrollBar().sizeHint().width()

    def least_width(self, settings: int) -> int:
        """How narrow this can get, all in one column."""
        return max(settings, self.main.open_width() + self.bar)

    def width_for(self, settings: int, content: int) -> int:
        """The width at which the main section's content has ``content`` px beside the settings."""
        margins = self.main.body.layout().contentsMargins()
        return settings + self.layout().spacing() + 2 + margins.left() + margins.right() + content

    def arrange(self, width: int, settings: int, main: int) -> None:
        """Lay out for a window ``width``: side by side if the settings can have ``settings`` and
        the main section ``main``."""
        beside = width >= settings + max(main, self.main.open_width() + 2 * self.bar)
        if beside != self.beside:
            self.beside = beside
            for row in self._rows:
                row.setDirection(QBoxLayout.Direction.TopToBottom if beside else QBoxLayout.Direction.LeftToRight)
            self.first.set_sections(self.settings if beside else [*self.settings, self.main],
                                    None if beside else self.main)
            self.second.set_sections([self.main] if beside else [], self.main)
            self.second_scroll.setVisible(beside)
            self.main.body.setMinimumHeight(0 if beside else self._main_height)
        self.first_scroll.setMinimumWidth(settings)
        self.first_scroll.setMaximumWidth(settings if beside else UNLIMITED)


def widen(window: QWidget, needed: int) -> None:
    """Widen ``window`` to ``needed``, as far as its screen allows, about the same middle."""
    screen, frame = window.screen().availableGeometry(), window.frameGeometry()
    extra = frame.width() - window.width()
    width = max(window.width(), min(needed, screen.width() - extra))
    if width != window.width():
        left = frame.x() - (width - window.width()) // 2
        window.resize(width, window.height())
        window.move(max(screen.left(), min(left, screen.right() + 1 - width - extra)), frame.y())
