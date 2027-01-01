"""Collapsible sections, and the Neighborhood window built from them (offscreen)."""

import json

import pytest
from test_app import qapp, session  # noqa: F401  (fixtures)

from land_painter.land_table import FlatRate, LandTable
from land_painter.neighborhoods import ROOT
from land_painter.ui import section as sections
from land_painter.ui.section_board import SectionBoard, WheelGuard


@pytest.fixture(autouse=True)
def settings(tmp_path, monkeypatch):
    path = tmp_path / "state" / "sections.json"
    monkeypatch.setattr(sections, "settings_path", lambda: path)
    return path


def make(title="Evidence", key="test.evidence"):
    from PySide6.QtWidgets import QLabel, QVBoxLayout

    layout = QVBoxLayout()
    layout.addWidget(QLabel("content"))
    return sections.Section(title, key, layout)


def test_click_collapses_and_is_remembered(qapp, settings):  # noqa: F811
    s = make()
    assert not s.collapsed and not s.body.isHidden()
    s.title.click()
    assert s.collapsed and s.body.isHidden()
    assert json.loads(settings.read_text())["collapsed"] == ["test.evidence"]
    assert make().collapsed and not make(key="test.other").collapsed
    s.title.click()
    assert not s.collapsed and not s.body.isHidden() and not make().collapsed


def test_saving_one_section_keeps_the_others(settings):
    sections.save_collapsed("a", True)
    sections.save_collapsed("b", True)
    sections.save_collapsed("a", False)
    assert sections.load_collapsed() == {"b"}


@pytest.mark.parametrize("text", ["", "not json", "[]", '{"collapsed": 3}', '{"collapsed": [1, null]}'])
def test_a_damaged_settings_file_means_nothing_collapsed(settings, text):
    settings.parent.mkdir()
    settings.write_text(text)
    assert sections.load_collapsed() == set()


def make_board(keys="abcd", height=100):
    made = {k: make(f"Section {k}", k) for k in keys}
    for section in made.values():
        section.body.setMinimumHeight(height)
    return SectionBoard("test", list(made.values())), made


def columns(board):
    return ["".join(s.key for s in stack.sections) for stack in board.stacks]


def show(board, qapp, width, height=600):  # noqa: F811
    board.resize(width, height)
    board.show()
    settle(qapp)


def settle(qapp):  # noqa: F811
    for _ in range(4):  # sizes are worked out, then the sections flow
        qapp.processEvents()


def test_a_second_column_only_when_one_is_too_short(qapp):  # noqa: F811
    board, made = make_board()  # each a little over 100 tall
    seen = []
    board.columnsChanged.connect(seen.append)
    narrow, wide = board.column_width, 2 * board.column_width + 40
    show(board, qapp, narrow, 300)
    assert columns(board) == ["abcd", ""]  # no room beside: it scrolls
    stack = board.stacks[0]
    for above, below in zip(stack.sections, stack.sections[1:]):
        assert below.y() == above.geometry().bottom() + 1  # no gaps
    show(board, qapp, wide, 800)
    assert columns(board) == ["abcd", ""] and board._scrolls[1].isHidden()
    assert made["a"].width() == wide and seen == [2]  # all of the width
    show(board, qapp, wide, 400)
    assert columns(board) == ["abc", "d"] and all(s.isVisible() for s in made.values())  # the first is filled
    show(board, qapp, wide, 200)
    assert columns(board) == ["ab", "cd"]  # neither fits: even
    show(board, qapp, narrow, 300)
    assert columns(board) == ["abcd", ""] and seen == [2, 1]
    board.close()


def test_sections_flow_as_their_heights_change(qapp):  # noqa: F811
    from PySide6.QtWidgets import QLineEdit

    board, made = make_board()
    entry = QLineEdit(made["d"].body)
    wide = 2 * board.column_width + 40
    show(board, qapp, wide, 450)
    board.activateWindow()
    entry.show()
    entry.setFocus()
    settle(qapp)
    assert columns(board) == ["abc", "d"] and entry.hasFocus()
    made["a"].title.click()
    settle(qapp)
    assert columns(board) == ["abcd", ""] and board.width() == wide
    entry.setFocus()
    made["b"].body.setMinimumHeight(250)  # its panel has more to say
    settle(qapp)
    assert columns(board) == ["abc", "d"] and entry.hasFocus()  # typing isn't cut short by a move
    made["c"].hide()
    settle(qapp)
    assert columns(board) == ["abcd", ""]
    made["c"].show()
    settle(qapp)
    assert columns(board) == ["abc", "d"] and made["c"].isVisible()
    board.close()


def test_moving_is_remembered(qapp):  # noqa: F811
    board, made = make_board()
    show(board, qapp, 2 * board.column_width + 40, 400)
    board.move(made["d"], made["a"])
    assert columns(board) == ["dab", "c"]
    board.move(made["a"], None)
    assert columns(board) == ["dbc", "a"]
    board.close()

    again, _ = make_board()
    show(again, qapp, again.column_width)
    assert columns(again) == ["dbca", ""]
    again.reset()
    assert columns(again) == ["abcd", ""] and sections.load_layout("test") is None
    again.close()


def test_saved_layouts_survive_sections_coming_and_going(qapp):  # noqa: F811
    sections.save_layout("test", ["d", "gone", "a", "c"])
    sections.save_collapsed("a", True)  # keeps the layout
    board, _ = make_board("abcde")
    assert board.order == ["d", "e", "a", "b", "c"]


def drag(qapp, section, onto, y, cancel=False):  # noqa: F811
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest

    title, start = section.title, QPoint(60, 8)
    QTest.mousePress(title, Qt.MouseButton.LeftButton, pos=start)
    end = title.mapFromGlobal(onto.mapToGlobal(QPoint(60, y)))
    for at in (start + QPoint(0, 15), end):
        send_move(qapp, title, at)
    if cancel:
        QTest.keyClick(title, Qt.Key.Key_Escape)
    QTest.mouseRelease(title, Qt.MouseButton.LeftButton, pos=end)
    qapp.processEvents()


def send_move(qapp, widget, at):  # noqa: F811
    """QTest.mouseMove leaves the held button out."""
    from PySide6.QtCore import QEvent, QPointF, Qt
    from PySide6.QtGui import QMouseEvent

    qapp.sendEvent(widget, QMouseEvent(QEvent.Type.MouseMove, QPointF(at), QPointF(widget.mapToGlobal(at)),
                                       Qt.MouseButton.NoButton, Qt.MouseButton.LeftButton,
                                       Qt.KeyboardModifier.NoModifier))


def test_dragging_a_title_bar(qapp):  # noqa: F811
    board, made = make_board()
    show(board, qapp, board.column_width)
    drag(qapp, made["d"], made["b"], 3)  # the top half of b: above it
    assert columns(board) == ["adbc", ""] and not made["d"].collapsed  # a drag isn't a click
    assert board._marker.isHidden() and not board._scroller.isActive()
    drag(qapp, made["a"], made["c"], made["c"].height() + 100)  # below them all: last
    assert columns(board) == ["dbca", ""]
    drag(qapp, made["a"], made["d"], 1, cancel=True)
    assert columns(board) == ["dbca", ""] and board._marker.isHidden() and not made["a"].collapsed
    made["a"].title.click()
    assert made["a"].collapsed
    made["a"].title.click()
    show(board, qapp, 2 * board.column_width + 40, 400)
    assert columns(board) == ["dbc", "a"]
    drag(qapp, made["a"], made["b"], 3)  # across
    assert columns(board) == ["dab", "c"]
    drag(qapp, made["d"], board.stacks[1], 390)
    assert columns(board) == ["abc", "d"]
    drag(qapp, made["a"], board.stacks[0], 395)  # below the first column: between the two
    assert columns(board) == ["bca", "d"]
    board.close()


def test_the_title_bar_menu(qapp):  # noqa: F811
    board, made = make_board()
    show(board, qapp, 2 * board.column_width + 40, 400)

    def run(section, text):
        menu = board.menu(section)
        action = next(a for a in menu.actions() if a.text() == text)
        assert action.isEnabled()
        action.trigger()

    enabled = {a.text(): a.isEnabled() for a in board.menu(made["a"]).actions() if a.text()}
    assert not enabled["Move up"] and enabled["Move down"] and not enabled["Reset section order"]
    run(made["a"], "Move down")
    assert columns(board) == ["bac", "d"]
    run(made["a"], "Move up")
    assert columns(board) == ["abc", "d"]
    run(made["c"], "Move down")  # past the end of the column
    assert columns(board) == ["abd", "c"]
    run(made["a"], "Reset section order")
    assert columns(board) == ["abc", "d"]
    run(made["a"], "Collapse all")
    assert all(s.collapsed for s in made.values()) and sections.load_collapsed() == set("abcd")
    board.close()


def test_the_wheel_leaves_an_unfocused_input_alone(qapp):  # noqa: F811
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtGui import QWheelEvent
    from PySide6.QtWidgets import QComboBox

    combo = QComboBox()
    combo.addItems(["a", "b", "c"])
    guard = WheelGuard()
    guard.watch(combo)
    combo.show()

    def wheel():
        qapp.sendEvent(combo, QWheelEvent(QPointF(5, 5), QPointF(5, 5), QPoint(), QPoint(0, -120),
                                          Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier,
                                          Qt.ScrollPhase.NoScrollPhase, False))
    combo.clearFocus()
    wheel()
    assert combo.currentIndex() == 0
    combo.close()


def test_neighborhood_window_sections(qapp, session):  # noqa: F811
    from land_painter.app import MainWindow

    session.set_land_table(ROOT, LandTable("Area", FlatRate(5.0)))
    w = MainWindow(session)
    w.show()
    w.popup_dock.show()
    land, metrics = w.land_panel, w.metrics_panel
    assert land.picker.isVisible() and land.picker.currentText() == "Everything"
    assert "6 parcels" in land.info.text() and "2 vacant, 1 improved" in metrics.sales_info.text()
    assert land.rate_section.title.summary == "Area · $5.00"
    assert land.adjustments_section.title.summary == "None"
    assert metrics.ratio_section.title.summary.startswith("Median 0.")
    assert metrics.uniformity_section.title.summary.startswith("CHD ")
    assert metrics.roll_section.isHidden()  # no roll values mapped

    # Narrow enough for one column, everything still fits across it.
    board = w.popup.board
    w.popup_dock.setFloating(True)  # to be sized freely
    w.popup_dock.resize(w.popup.minimumWidth() + 4, 700)
    qapp.processEvents()
    assert board.columns == 1 and w.popup.more.isVisible() and not w.popup.delete.isVisible()
    for marginal in (False, True):
        land.rate_model.setCurrentIndex(int(marginal))
        qapp.processEvents()
        for s in board.stacks[0].shown():
            assert s.minimumSizeHint().width() <= board.column_width - board._bar_width(), s.key
    land._revert()
    w.popup._fill_menu()
    offered = [a.text() for a in w.popup.more.menu().actions()]
    assert offered == ["Rename…", "Split by filter…", "Merge into…", "Delete…"]
    w.popup_dock.resize(2 * w.popup.minimumWidth() + 60, 700)
    qapp.processEvents()
    assert board.columns == 2 and not w.popup.more.isVisible() and w.popup.delete.isVisible()

    # With everything collapsed, unapplied changes still show and can be applied.
    for s in (land.rate_section, land.adjustments_section, land.values_section):
        s.title.click()
    land.rate.setValue(6.0)
    assert land.values_section.title.summary == "Unapplied changes"
    assert land.apply_button.isVisible() and land.apply_button.isEnabled()
    land.apply_button.click()
    assert land.applied.rate == FlatRate(6.0) and land.values_section.title.summary.startswith("median")
    assert land.rate_section.collapsed  # applying re-reads the panel, but leaves the sections be

    land._remove_table()
    assert land.adjustments_section.isHidden() and land.remove_table_button.isHidden()
    assert land.rate_section.title.summary == "No land table"
    land._revert()
    w._discard_on_close = True  # no "save this session?" prompt
    w.close()


def test_the_panel_opens_docked_and_keeps_the_width_it_is_given(qapp, session):  # noqa: F811
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest

    from land_painter.app import MainWindow

    def open_window():
        w = MainWindow(session)
        w._discard_on_close = True
        w.sales_dock.hide()
        w.compare_pane.parentWidget().hide()
        w.resize(1800, 900)
        w.show()
        assert not w.popup_dock.isVisible()
        w._open_popup()
        settle()
        return w

    def settle():
        for _ in range(5):
            qapp.processEvents()

    w = open_window()
    dock = w.popup_dock
    assert not dock.isFloating() and w.popup.board.columns == 1
    first = dock.width()
    assert first == w._popup_width.width

    border = QPoint(dock.geometry().right() + 3, 400)
    QTest.mousePress(w, Qt.MouseButton.LeftButton, pos=border)
    send_move(qapp, w, border + QPoint(150, 0))
    settle()
    QTest.mouseRelease(w, Qt.MouseButton.LeftButton, pos=border + QPoint(150, 0))
    settle()
    given = dock.width()
    assert abs(given - first - 150) <= 3 and sections.load_width("neighborhood") == given

    # Squeezed by something other than the user, it is not remembered so, and it recovers.
    w.resizeDocks([dock], [first], Qt.Orientation.Horizontal)
    settle()
    assert dock.width() == first and sections.load_width("neighborhood") == given
    dock.setFloating(True)
    settle()
    dock.setFloating(False)
    settle()
    assert dock.width() == given
    dock.hide()
    w.close()

    again = open_window()
    assert again.popup_dock.width() == given
    again.close()


@pytest.mark.parametrize("width", ['"wide"', "true", "-5", "null", "1e9"])
def test_a_damaged_width_is_ignored(settings, width):
    settings.parent.mkdir()
    settings.write_text(f'{{"widths": {{"neighborhood": {width}}}}}')
    assert sections.load_width("neighborhood") is None
