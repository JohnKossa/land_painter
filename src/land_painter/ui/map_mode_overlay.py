"""A small always-visible control that floats over the map and picks what a
parcel click does: open the parcel's neighborhood, or inspect the parcel itself.

It is a plain ``QWidget`` parented to the ``QWebEngineView`` and raised above it.
A child widget over a web view needs that explicit ``raise_()`` to sit on top of
the Chromium render surface, and must be repositioned whenever the view resizes —
an event filter on the view handles that. The two buttons drive shared ``QAction``s
(the same ones the View menu holds), so the overlay and the menu stay in lockstep
without any extra wiring: checking one unchecks the other, from either place.
"""

from __future__ import annotations

from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QFrame, QHBoxLayout, QToolButton, QWidget

# Inset from the map's top-left corner, in device-independent pixels.
_MARGIN = 10

_STYLE = """
QFrame#mapModeOverlay {
    background: rgba(43, 45, 48, 235);
    border: 1px solid rgba(255, 255, 255, 30);
    border-radius: 6px;
}
QToolButton {
    color: #ddd;
    background: transparent;
    border: none;
    border-radius: 4px;
    padding: 5px 11px;
    font-size: 12px;
}
QToolButton:hover { background: rgba(255, 255, 255, 22); }
QToolButton:checked { background: #3b6ea5; color: white; }
"""


class MapModeOverlay(QFrame):
    """Floating segmented toggle for the map's click mode.

    ``neighborhood_action`` and ``parcel_action`` are the caller's exclusive,
    checkable actions; the buttons merely present them. Reparent to the map and
    call :meth:`attach` so the overlay tracks the map's geometry.
    """

    def __init__(self, neighborhood_action: QAction, parcel_action: QAction, clear_action: QAction | None = None,
                 parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("mapModeOverlay")
        self.setStyleSheet(_STYLE)
        # Let map drags that start outside the buttons fall through; the buttons
        # themselves are opaque and consume their own clicks.
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(3, 3, 3, 3)
        layout.setSpacing(3)
        for action in (neighborhood_action, parcel_action, clear_action):
            if action is None:
                continue
            button = QToolButton(self)
            button.setDefaultAction(action)
            button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            layout.addWidget(button)
        # Clearing the selection: shown only while there is one, which it also says.
        self.clear_button = button if clear_action is not None else None
        if self.clear_button is not None:
            self.clear_button.setVisible(False)

    def set_can_clear(self, can: bool) -> None:
        if self.clear_button is not None and can != self.clear_button.isVisibleTo(self):
            self.clear_button.setVisible(can)
            self._reposition()

    def attach(self, view: QWidget) -> None:
        """Parent the overlay to ``view`` and keep it pinned to the top-left as it resizes."""
        self.setParent(view)
        view.installEventFilter(self)
        self._reposition()
        self.show()
        self.raise_()

    def _reposition(self) -> None:
        self.adjustSize()
        self.move(_MARGIN, _MARGIN)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if event.type() in (QEvent.Type.Resize, QEvent.Type.Show):
            self._reposition()
            self.raise_()
        return super().eventFilter(watched, event)
