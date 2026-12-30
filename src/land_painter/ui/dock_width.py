"""Keeps docked panels at the width the user last gave them, between runs too.

Only a drag of the border beside the panel counts as giving it a width. It also gets narrower
or wider when the window is resized or another panel opens, and that must not be remembered.
"""

from __future__ import annotations

from PySide6.QtCore import QEvent, QObject, Qt, QTimer
from PySide6.QtWidgets import QDockWidget, QMainWindow

from .section import load_width, save_width

SIDES = (Qt.DockWidgetArea.LeftDockWidgetArea, Qt.DockWidgetArea.RightDockWidgetArea)


class DockWidth(QObject):
    """One width for ``docks``: a single panel, or several that share a place as tabs. ``key``
    names it in the saved settings; ``default`` is the width until the user chooses one."""

    def __init__(self, window: QMainWindow, docks: list[QDockWidget], key: str, default: int):
        super().__init__(window)
        self._window, self._key = window, key
        self._dock = docks[0]  # the one last brought into view
        self.width = load_width(key) or default
        self._before = 0  # the width when the mouse was pressed
        window.installEventFilter(self)  # the borders between docks belong to the window
        for dock in docks:
            dock.visibilityChanged.connect(lambda visible, dock=dock: visible and self._shown(dock))
            dock.topLevelChanged.connect(lambda floating: floating or QTimer.singleShot(0, self, self.restore))

    def _shown(self, dock: QDockWidget) -> None:
        self._dock = dock
        self.restore()

    def _docked(self) -> bool:
        return (self._dock.isVisible() and not self._dock.isFloating()
                and self._window.dockWidgetArea(self._dock) in SIDES)

    def restore(self) -> None:
        if self._docked():
            self._window.resizeDocks([self._dock], [self.width], Qt.Orientation.Horizontal)

    def eventFilter(self, watched, event) -> bool:
        if watched is self._window:
            if event.type() == QEvent.Type.MouseButtonPress:
                self._before = self._dock.width()
            elif event.type() == QEvent.Type.MouseButtonRelease:
                QTimer.singleShot(0, self, self._keep)  # once the window has finished moving the border
        return super().eventFilter(watched, event)

    def _keep(self) -> None:
        if self._docked() and self._dock.width() != self._before:
            self.width = self._dock.width()
            save_width(self._key, self.width)
