"""Keeps a docked panel at the width its user last gave it, between runs too.

Only a drag of the border beside the panel counts as giving it a width. It also gets narrower
or wider when the window is resized or another panel opens, and that must not be remembered.
"""

from __future__ import annotations

from PySide6.QtCore import QEvent, QObject, Qt, QTimer
from PySide6.QtWidgets import QDockWidget, QMainWindow

from .section import load_width, save_width

SIDES = (Qt.DockWidgetArea.LeftDockWidgetArea, Qt.DockWidgetArea.RightDockWidgetArea)


class DockWidth(QObject):
    """``key`` names the panel in the saved settings; ``default`` is its width until the user
    chooses one."""

    def __init__(self, window: QMainWindow, dock: QDockWidget, key: str, default: int):
        super().__init__(dock)
        self._window, self._dock, self._key = window, dock, key
        self.width = load_width(key) or default
        self._before = 0  # the width when the mouse was pressed
        window.installEventFilter(self)  # the borders between docks belong to the window
        dock.visibilityChanged.connect(lambda visible: visible and self.restore())
        dock.topLevelChanged.connect(lambda floating: floating or QTimer.singleShot(0, self, self.restore))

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
