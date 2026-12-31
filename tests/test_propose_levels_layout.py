"""How the Propose Levels window is laid out: its sections, its width, and the columns held in view."""

import pytest
from test_propose_levels_dialog import HOODS, make, opened, qapp  # noqa: F401  (fixture)

from land_painter.ui import section as sections


@pytest.fixture(autouse=True)
def settings(tmp_path, monkeypatch):
    path = tmp_path / "state" / "sections.json"
    monkeypatch.setattr(sections, "settings_path", lambda: path)
    return path


def settle(app):
    for _ in range(5):
        app.processEvents()


def shown(qapp, tmp_path, width=None):  # noqa: F811
    dialog = opened(make(tmp_path))
    dialog.refresh = lambda: dialog.show_result(dialog.compute()())  # no busy dialog in a test
    dialog.show()
    if width is None:
        width = dialog._setup_width() + dialog.table.horizontalHeader().length() + 100
    dialog.resize(width, 760)
    settle(qapp)
    return dialog


def sections_of(dialog):
    return [*dialog.body.settings, dialog.body.main]


def test_beside_when_wide_and_above_when_narrow(qapp, tmp_path):  # noqa: F811
    dialog = shown(qapp, tmp_path)
    *setup, of_levels = sections_of(dialog)
    wide, beside = dialog.width(), dialog.body.first_scroll.width()
    assert dialog.body.first.sections == setup and dialog.body.second.sections == [of_levels]
    # Nothing is cut off: every column of both tables shows.
    assert dialog.table.horizontalScrollBar().maximum() == 0 and not dialog.table.holding
    assert dialog.k_table.horizontalHeader().length() <= dialog.k_table.viewport().width()
    assert dialog.k_table.sizeHintForColumn(0) <= dialog.k_table.columnWidth(0)
    assert dialog.k_table.verticalScrollBar().maximum() == 0

    dialog.resize(dialog.minimumWidth(), 760)
    settle(qapp)
    assert dialog.body.first.sections == [*setup, of_levels] and dialog.body.second_scroll.isHidden()
    assert dialog.body.first.width() <= dialog.body.first_scroll.viewport().width()
    # As narrow as its widest row allows, in whatever font this is: a fixed number of pixels
    # would test the machine (the offscreen font is about twice as wide as Segoe UI).
    rows = max(s.open_width() for s in sections_of(dialog)) + dialog.body.bar
    margins = dialog.layout().contentsMargins()
    assert dialog.width() <= max(rows, dialog._setup_width()) + margins.left() + margins.right() < wide
    assert dialog.table.height() > 150
    for section in setup:
        section.set_collapsed(True)
    settle(qapp)
    assert dialog.body.first_scroll.verticalScrollBar().maximum() == 0  # Levels has just what is left
    assert dialog.result.isVisible() and dialog.apply_button.isVisible()

    # Widened with everything collapsed, and only then opened: still nothing cut off.
    dialog.resize(wide, 760)
    settle(qapp)
    for section in setup:
        section.set_collapsed(False)
    settle(qapp)
    assert dialog.body.first_scroll.width() == beside and dialog.table.horizontalScrollBar().maximum() == 0
    assert dialog.body.first.sections == setup
    assert dialog.body.first.width() <= dialog.body.first_scroll.viewport().width()
    assert dialog.k_table.horizontalHeader().length() <= dialog.k_table.viewport().width()
    dialog.close()


def test_what_the_title_bars_say(qapp, tmp_path):  # noqa: F811
    from land_painter.metrics import VACANT
    from land_painter.ui import propose_levels as ui

    dialog = shown(qapp, tmp_path)
    said = {s.title.text(): s.title for s in sections_of(dialog)}
    assert said["Settings"].summary.startswith("Own tables") and not said["Settings"].warns
    assert said["Lean on the anchor"].summary.startswith("Vacant: ")
    assert said["Roll fit"].summary.startswith("per Size, COD")
    dialog.fill(ui.USE_VACANT)
    settle(qapp)
    assert said["Levels"].summary == f"{HOODS} of {HOODS} chosen"
    dialog.one_table.setChecked(True)
    assert said["Settings"].summary.startswith("Replaces every table with") and said["Settings"].warns

    dialog._weaker_than_it_looks = lambda proposal: proposal is dialog._found.markets[VACANT]
    dialog._show_summaries()
    assert said["Lean on the anchor"].summary.startswith("Vacant levels weaker") and said["Lean on the anchor"].warns
    dialog.close()


def test_roll_fit_starts_collapsed_and_is_remembered_open(qapp, tmp_path):  # noqa: F811
    session = make(tmp_path)
    dialog = opened(session)
    assert [s.collapsed for s in sections_of(dialog)] == [False, False, True, False]
    dialog.roll_section.title.click()
    dialog.settings_section.title.click()
    again = opened(session)
    assert [s.collapsed for s in sections_of(again)] == [True, False, False, False]
    again.roll_section.title.click()
    assert opened(session).roll_section.collapsed


def test_columns_held_in_view(qapp, tmp_path):  # noqa: F811
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QComboBox, QLineEdit

    from land_painter.ui import propose_levels as ui

    dialog = shown(qapp, tmp_path, 1)  # as narrow as it gets
    dialog.activateWindow()
    table, across = dialog.table, dialog.table.horizontalScrollBar()
    left, right = table._held
    assert table.holding and left.isVisible() and right.isVisible()
    across.setValue(across.maximum() // 2)
    settle(qapp)
    view = table.viewport()
    assert left.x() == view.x() and right.geometry().right() == view.geometry().right()
    assert left.verticalHeader().sectionSize(0) == table.rowHeight(0)
    assert left.horizontalHeader().height() == table.horizontalHeader().height()

    # The same cells: a click selects the row in all three, and leaves the keys with the table.
    QTest.mouseClick(left.viewport(), Qt.MouseButton.LeftButton, pos=left.visualRect(left.model().index(2, 0)).center())
    assert {i.row() for i in table.selectedIndexes()} == {2} and dialog.fill_label.text() == "1 selected:"
    assert table.hasFocus()

    # A double-click edits there, on the held column.
    at = right.visualRect(right.model().index(2, ui.NEW)).center()
    QTest.mouseClick(right.viewport(), Qt.MouseButton.LeftButton, pos=at)
    QTest.mouseDClick(right.viewport(), Qt.MouseButton.LeftButton, pos=at)
    editor = right.findChild(QLineEdit)
    assert editor is not None and table.viewport().findChild(QLineEdit) is None
    editor.setText("3.5")
    QTest.keyClick(editor, Qt.Key.Key_Return)
    settle(qapp)
    index = table.item(2, ui.NAME).data(Qt.ItemDataRole.UserRole)
    assert dialog.chosen()[index] == (ui.USE_TYPED, 3.5)

    # So does the keyboard, though the table has the focus.
    table.setFocus()
    table.setCurrentCell(3, ui.USE)
    QTest.keyClick(table, Qt.Key.Key_F2)
    settle(qapp)
    box = right.findChild(QComboBox)
    assert box is not None and table.viewport().findChild(QComboBox) is None
    box.setCurrentText(ui.USE_VACANT)
    QTest.keyClick(box, Qt.Key.Key_Return)
    settle(qapp)
    index = table.item(3, ui.NAME).data(Qt.ItemDataRole.UserRole)
    right.setCurrentIndex(right.model().index(4, ui.USE))
    settle(qapp)
    assert dialog.chosen()[index][0] == ui.USE_VACANT

    # Moving to a column in between brings it out from under the held ones, both ways.
    for column in (ui.I_PROPOSED, ui.CURRENT, ui.APART, ui.V_OWN):
        table.setCurrentIndex(table.model().index(1, column))
        x = table.columnViewportPosition(column)
        assert left.width() <= x and x + table.columnWidth(column) <= view.width() - right.width(), column

    # A double-click on the held name selects it on the map; its header sorts.
    chosen = []
    dialog.neighborhoodChosen.connect(chosen.append)
    at = left.visualRect(left.model().index(0, 0)).center()
    first = table.item(0, ui.NAME).data(Qt.ItemDataRole.UserRole)
    QTest.mouseClick(left.viewport(), Qt.MouseButton.LeftButton, pos=at)
    QTest.mouseDClick(left.viewport(), Qt.MouseButton.LeftButton, pos=at)
    assert chosen == [first]
    QTest.mouseClick(left.horizontalHeader().viewport(), Qt.MouseButton.LeftButton, pos=QPoint(20, 10))
    assert table.horizontalHeader().sortIndicatorOrder() == Qt.SortOrder.DescendingOrder
    assert table.item(HOODS - 1, ui.NAME).data(Qt.ItemDataRole.UserRole) == first

    # Down together.
    table.setFixedHeight(120)
    settle(qapp)
    table.verticalScrollBar().setValue(table.verticalScrollBar().maximum())
    last = table.model().index(HOODS - 1, 0)
    assert table.verticalScrollBar().maximum() > 0
    assert left.visualRect(last).y() == table.visualRect(last).y()
    dialog.close()


@pytest.mark.parametrize("screen", [2560, 1366])
def test_opens_wide_enough_for_every_column_or_as_wide_as_the_screen(qapp, tmp_path, screen):  # noqa: F811
    from types import SimpleNamespace

    from PySide6.QtCore import QRect

    from land_painter.ui.propose_levels import ProposeLevelsDialog

    dialog = ProposeLevelsDialog(make(tmp_path))
    dialog.refresh = lambda: dialog.show_result(dialog.compute()())  # no busy dialog in a test
    dialog.screen = lambda: SimpleNamespace(availableGeometry=lambda: QRect(0, 0, screen, 1000))
    dialog.show()
    settle(qapp)
    dialog.open_on(0)
    settle(qapp)
    frame = dialog.frameGeometry()
    assert frame.left() >= 0 and frame.right() < screen
    # Just wide enough for every column, if the screen has room: no wider. The width is reckoned
    # in the font at hand rather than fixed, as the offscreen one is about twice as wide as Segoe UI.
    table, margins = dialog.table, dialog.layout().contentsMargins()
    inside = table.horizontalHeader().length() + 2 * table.frameWidth() + table.verticalScrollBar().sizeHint().width()
    needed = dialog.body.width_for(dialog._setup_width(), inside) + margins.left() + margins.right()
    if needed + frame.width() - dialog.width() <= screen:
        assert table.horizontalScrollBar().maximum() == 0 and dialog.width() == max(needed, dialog.minimumWidth())
    else:
        assert frame.width() == screen

    own = dialog.minimumWidth() + 40  # the user's own width is kept
    dialog.resize(own, 700)
    dialog.open_on(0)
    settle(qapp)
    assert dialog.width() == own
    dialog.close()
