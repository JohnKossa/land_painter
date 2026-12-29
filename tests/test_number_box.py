"""Typing into the land table's number boxes: plain digits while editing, commas when done."""

import os

import pytest
from mcp_fixtures import rich_session

from land_painter.land_table import FlatRate


@pytest.fixture(scope="module")
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


@pytest.fixture
def make(qapp):
    """A shown box beside another widget that can take the focus; `make.other` is that widget."""
    from PySide6.QtWidgets import QLineEdit, QVBoxLayout, QWidget

    from land_painter.ui.number_box import NumberBox

    holders = []

    def build(value, symbol="$ ", low=0, high=1e12, focus=True, **kwargs):
        holder = QWidget()
        layout = QVBoxLayout(holder)
        build.other, box = QLineEdit(), NumberBox(symbol, **kwargs)
        layout.addWidget(build.other)
        layout.addWidget(box)
        box.setRange(low, high)
        box.setValue(value)
        holder.show()
        holder.activateWindow()
        build.other.setFocus()
        if focus:
            box.setFocus()
        qapp.processEvents()
        holders.append(holder)
        return box

    yield build
    for holder in holders:
        holder.close()


def press(box, *keys):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    for key in keys:
        if isinstance(key, Qt.Key):
            QTest.keyClick(box, key)
        else:
            QTest.keyClicks(box, key)


def shown(box):
    edit = box.lineEdit()
    return edit.text()[:edit.cursorPosition()] + "|" + edit.text()[edit.cursorPosition():]


def caret(box, position):
    box.lineEdit().deselect()
    box.lineEdit().setCursorPosition(position)


def test_commas_and_symbol_show_only_at_rest(make):
    box = make(12345, focus=False)
    assert box.text() == "$ 12,345.00"
    box.setFocus()
    assert box.text() == "12345.00"
    make.other.setFocus()
    assert box.text() == "$ 12,345.00" and box.value() == 12345


@pytest.mark.parametrize("value, at, keys, text, result", [
    (10, 0, ["DEL", "2"], "2|0.00", 20),
    (10, 1, ["BACK", "2"], "2|0.00", 20),
    (1234, 0, ["DEL", "2"], "2|234.00", 2234),
    (1234, 1, ["BACK", "2"], "2|234.00", 2234),
    (12345, 2, ["DEL", "9"], "129|45.00", 12945),
    (12345, 2, ["BACK", "9"], "19|345.00", 19345),
    (10500, 0, ["DEL", "2"], "2|0500.00", 20500),
])
def test_replacing_a_digit(make, value, at, keys, text, result):
    from PySide6.QtCore import Qt

    box = make(value)
    caret(box, at)
    press(box, *({"DEL": Qt.Key.Key_Delete, "BACK": Qt.Key.Key_Backspace}.get(k, k) for k in keys))
    assert shown(box) == text and box.value() == result


def test_enter_takes_the_value_and_typing_then_replaces_it(make):
    from PySide6.QtCore import Qt

    box = make(10)
    box.selectAll()
    press(box, "12500", Qt.Key.Key_Return)
    assert box.text() == "$ 12,500.00" and box.value() == 12500
    press(box, "3")
    assert shown(box) == "3|"
    press(box, ".25", Qt.Key.Key_Return, Qt.Key.Key_Up)  # nothing chosen: the ordinary step
    assert box.value() == 4.25


def test_an_emptied_box_goes_back_to_its_earlier_value(make):
    from PySide6.QtCore import Qt

    box = make(12)
    caret(box, 5)
    press(box, *[Qt.Key.Key_Backspace] * 5)
    assert box.text() == ""
    make.other.setFocus()
    assert box.text() == "$ 12.00" and box.value() == 12

    box.setKeyboardTracking(False)
    box.setFocus()
    box.selectAll()
    press(box, Qt.Key.Key_Delete, Qt.Key.Key_Return)
    assert box.text() == "$ 12.00" and box.value() == 12


def test_two_decimals_unless_there_are_more(make):
    from PySide6.QtCore import Qt

    box = make(0.0115, focus=False)
    assert box.text() == "$ 0.0115"
    for value, text in ((2.5, "$ 2.50"), (2.125, "$ 2.125"), (7, "$ 7.00")):
        box.setValue(value)
        assert box.text() == text
    box.setFocus()
    box.selectAll()
    press(box, "1.23456", Qt.Key.Key_Return)
    assert box.value() == 1.2346 and box.text() == "$ 1.2346"


def test_pasted_figures_and_rejected_characters(make, qapp):
    from PySide6.QtCore import Qt

    box = make(10)
    box.selectAll()
    box.lineEdit().insert("$12,345.50")
    assert box.value() == 12345.5
    press(box, Qt.Key.Key_Return)
    assert box.text() == "$ 12,345.50"
    box.selectAll()
    press(box, "a-4.5.")
    assert box.text() == "4.5"  # no letters, no minus where the minimum is 0, one point
    signed = make(-3, symbol="", low=-100)
    assert signed.text() == "-3.00"


def test_up_and_down_step_the_digit_beside_the_caret(make):
    from PySide6.QtCore import Qt

    up, down = Qt.Key.Key_Up, Qt.Key.Key_Down
    box = make(10)
    caret(box, 0)
    press(box, up)
    assert shown(box) == "2|0.00" and box.value() == 20
    caret(box, 2)
    press(box, down)
    assert shown(box) == "19|.00"
    caret(box, 5)
    press(box, up)
    assert box.value() == 19.01 and shown(box) == "19.01|"

    box.setValue(95)
    caret(box, 1)
    press(box, up)
    assert shown(box) == "10|5.00"
    box.setValue(10)
    caret(box, 1)
    press(box, down)  # the stepped digit vanishes, but the step stays the same
    assert shown(box) == "|0.00"
    press(box, up)
    assert shown(box) == "1|0.00"
    press(box, down, down)
    assert box.value() == 0  # never below the minimum

    box.setValue(1.239)
    caret(box, 5)
    press(box, up)
    assert shown(box) == "1.240|"  # the digit being stepped stays in view
    make.other.setFocus()
    assert box.text() == "$ 1.24"


def test_a_click_puts_the_caret_where_it_was_aimed(make):
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest

    box = make(12345, focus=False)
    edit = box.lineEdit()
    edit.setCursorPosition(5)  # "$ 12,|345.00"
    x = edit.cursorRect().center().x()
    QTest.mouseClick(edit, Qt.MouseButton.LeftButton, pos=QPoint(x, edit.height() // 2))
    assert box.hasFocus() and shown(box) == "12|345.00"


def test_the_wheel_needs_focus(make, qapp):
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtGui import QWheelEvent

    def roll(box):
        at = QPointF(box.rect().center())
        qapp.sendEvent(box, QWheelEvent(at, box.mapToGlobal(at), QPoint(), QPoint(0, 120), Qt.MouseButton.NoButton,
                                        Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False))

    box = make(10, focus=False)
    roll(box)
    assert box.value() == 10
    box.setFocus()
    caret(box, 1)
    roll(box)
    assert box.value() == 20


def test_typing_a_rate_in_the_panel(qapp, tmp_path, monkeypatch):
    """The panel follows each keystroke without rewriting the box, and previews after a pause."""
    from PySide6.QtCore import Qt

    from land_painter import app

    monkeypatch.setattr(app, "_windows", [])
    window = app.MainWindow(rich_session(tmp_path))
    app._windows.append(window)
    window._select(1)
    panel = window.land_panel
    window.show()
    window.popup_dock.show()
    window.popup_dock.activateWindow()
    panel.rate.setFocus()
    qapp.processEvents()
    assert panel.rate.hasFocus()
    panel.rate.selectAll()
    before = panel.draft_summary.text()
    press(panel.rate, "2.75")
    assert panel.rate.text() == "2.75" and panel.draft.rate == FlatRate(2.75)
    assert panel._preview_timer.isActive() and panel.draft_summary.text() == before
    panel._update_state()
    assert "Ratio study" in panel.draft_summary.text() and panel.rate.text() == "2.75"

    # Changing the unit keeps a rate that is finer than the box can show.
    panel.draft = type(panel.draft)(panel.draft.unit, FlatRate(1.23456789), panel.draft.adjustments)
    panel._show_rate()
    panel._edited()
    assert panel.draft.rate == FlatRate(1.23456789)

    amount = panel.adjustments.cellWidget(0, 2)
    amount.setFocus()
    amount.selectAll()
    press(amount, "1.5")
    assert panel.draft.adjustments[0].amount == 1.5 and amount.text() == "1.5"

    # Enter settles the value into the draft and leaves the box ready to retype.
    panel.rate.setFocus()
    panel.rate.selectAll()
    press(panel.rate, "1234", Qt.Key.Key_Return)
    assert panel.draft.rate == FlatRate(1234.0)
    assert panel.rate.text() == "$ 1,234.00" and panel.rate.lineEdit().selectedText() == "$ 1,234.00"
    panel._revert()  # nothing unapplied to ask about on closing
    assert not panel.dirty
    window.popup_dock.close()
    window.hide()
