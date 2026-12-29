"""A number box that is easy to type in: plain digits while editing, commas when done."""

from __future__ import annotations

import re

from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QValidator
from PySide6.QtWidgets import QDoubleSpinBox

_NOT_NUMERIC = re.compile(r"[^0-9.\-]")
_IGNORED = re.compile(r"[$×,\s]")  # what a formatted or pasted figure may carry
_NUMBER = re.compile(r"-?\d*\.?\d*")
_KEYS_THAT_DO_NOT_EDIT = {Qt.Key.Key_Shift, Qt.Key.Key_Control, Qt.Key.Key_Alt, Qt.Key.Key_Meta,
                          Qt.Key.Key_Tab, Qt.Key.Key_Backtab, Qt.Key.Key_Escape}


def _plain(text: str) -> str:
    return _NOT_NUMERIC.sub("", text.replace("−", "-"))


class NumberBox(QDoubleSpinBox):
    """At rest the box reads "$ 12,345.00". While it is edited it reads "12345.00", and any
    character can be deleted, even the last; a box left empty goes back to its earlier value.

    Up, Down and the wheel step the digit beside the caret (the one to its left, if there is
    one). With everything selected, as after tabbing in, they take the box's ordinary step.

    Two decimals are shown, and more, up to `decimals`, only when the value has them. The
    wheel acts only once the box has focus, so scrolling a panel never changes a value.
    """

    _editing = False
    _symbol = ""
    _fewest = 2  # decimals always shown
    _kept = 0  # decimals held in view while a finer digit is being stepped
    _before = 0.0  # what an emptied box goes back to
    _stepped = None  # (text, caret, place) after a step, for when the stepped digit has vanished

    def __init__(self, symbol: str = "", decimals: int = 4, parent=None):
        super().__init__(parent)
        self._symbol = symbol
        self._fewest = min(2, decimals)
        self.setDecimals(decimals)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.lineEdit().installEventFilter(self)

    # --- Text and value ------------------------------------------------------------------------

    def textFromValue(self, value: float) -> str:
        value = round(value, self.decimals()) + 0.0  # + 0.0 turns -0.0 into 0.0
        text = f"{value:.{self.decimals()}f}" if self._editing else f"{value:,.{self.decimals()}f}"
        fewest = max(self._fewest, self._kept)
        while "." in text and text.endswith("0") and len(text) - text.index(".") - 1 > fewest:
            text = text[:-1]
        return text if self._editing else self._symbol + text

    def valueFromText(self, text: str) -> float:
        try:
            return round(float(_plain(text)), self.decimals())
        except ValueError:
            return self.value()

    def validate(self, text: str, pos: int):
        number = _IGNORED.sub("", text.replace("−", "-"))
        if not _NUMBER.fullmatch(number) or (number.startswith("-") and self.minimum() >= 0):
            return QValidator.State.Invalid, text, pos
        if not any(c.isdigit() for c in number):
            return QValidator.State.Intermediate, text, pos
        value = float(number)
        if self.minimum() <= value <= self.maximum():
            return QValidator.State.Acceptable, text, pos
        # Below a minimum above zero, more digits may still bring it into range.
        out_of_reach = value > self.maximum() or value < min(self.minimum(), 0)
        return (QValidator.State.Invalid if out_of_reach else QValidator.State.Intermediate), text, pos

    def fixup(self, text: str) -> str:
        return self.textFromValue(self._before)

    def setValue(self, value: float) -> None:
        """Being told the value it already has must not disturb what is being typed."""
        if (self._editing and round(value, self.decimals()) == self.value()
                and round(self.valueFromText(self.lineEdit().text()), self.decimals()) == self.value()):
            return
        super().setValue(value)

    # --- Editing and resting -------------------------------------------------------------------

    def _start_editing(self) -> None:
        """Take the symbol and commas out, keeping the caret or selection on the same digits."""
        if self._editing:
            return
        self._editing = True
        self._before = self.value()
        edit = self.lineEdit()
        text, caret = edit.text(), edit.cursorPosition()
        start, end = edit.selectionStart(), edit.selectionEnd()
        edit.setText(_plain(text))
        if start >= 0:
            first = len(_plain(text[:start]))
            edit.setSelection(first, len(_plain(text[:end])) - first)
        else:
            edit.setCursorPosition(len(_plain(text[:caret])))

    def _stop_editing(self) -> None:
        self._editing = False
        self._kept = 0
        self._stepped = None

    def focusInEvent(self, event) -> None:
        # A click must land on the text it was aimed at, so there the change waits for the release.
        if event.reason() != Qt.FocusReason.MouseFocusReason:
            self._start_editing()
        super().focusInEvent(event)

    def focusOutEvent(self, event) -> None:
        if event.reason() == Qt.FocusReason.PopupFocusReason:
            return  # the box's own Cut / Paste menu: editing goes on
        self._stop_editing()
        super().focusOutEvent(event)
        text = self.textFromValue(self.value())
        if self.lineEdit().text() != text:
            self.lineEdit().setText(text)

    def eventFilter(self, watched, event) -> bool:
        if event.type() == QEvent.Type.MouseButtonRelease and watched is self.lineEdit() and self.hasFocus():
            self._start_editing()
        return super().eventFilter(watched, event)

    def keyPressEvent(self, event) -> None:
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self._stop_editing()  # Qt takes the value, shows it formatted and selects it
        elif event.key() not in _KEYS_THAT_DO_NOT_EDIT:
            self._start_editing()
        super().keyPressEvent(event)

    def wheelEvent(self, event) -> None:
        if self.hasFocus():
            super().wheelEvent(event)
        else:
            event.ignore()  # let the table or panel scroll instead

    # --- Stepping ------------------------------------------------------------------------------

    def _place(self) -> int | None:
        """The power of ten of the digit beside the caret; None if all is selected or there is none."""
        edit = self.lineEdit()
        text, caret = edit.text(), edit.cursorPosition()
        if not text or edit.selectedText() == text:
            return None
        if self._stepped is not None and self._stepped[:2] == (text, caret):
            return self._stepped[2]
        beside = [i for i in range(caret - 1, -1, -1) if text[i].isdigit()][:1] or \
                 [i for i in range(caret, len(text)) if text[i].isdigit()][:1]
        if not beside:
            return None
        point = text.index(".") if "." in text else len(text)
        place = point - 1 - beside[0] if beside[0] < point else point - beside[0]
        return max(place, -self.decimals())

    def stepBy(self, steps: int) -> None:
        edit = self.lineEdit()
        if self.hasFocus() and not self._editing:  # an arrow button was clicked: no digit was chosen
            self._start_editing()
            edit.selectAll()
        elif self._editing and _plain(edit.text()) != edit.text():  # a figure pasted with its commas
            caret = len(_plain(edit.text()[:edit.cursorPosition()]))
            edit.setText(_plain(edit.text()))
            edit.setCursorPosition(caret)
        place = self._place() if self._editing else None
        if place is None:
            super().stepBy(steps)
            if self._editing:
                edit.selectAll()
            return
        self._kept = max(self._kept, -place)
        value = self.valueFromText(edit.text()) + steps * 10.0 ** place
        super().setValue(min(max(value, self.minimum()), self.maximum()))
        text = self.textFromValue(self.value())
        if edit.text() != text:
            edit.setText(text)
        point = text.index(".") if "." in text else len(text)
        digit = point - 1 - place if place >= 0 else point - place
        edit.setCursorPosition(max(digit + 1, 1 if text.startswith("-") else 0))
        self._stepped = (text, edit.cursorPosition(), place)
