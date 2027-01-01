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


def make_board(keys="abcd", right="cd"):
    made = {k: make(f"Section {k}", k) for k in keys}
    return SectionBoard("test", list(made.values()), [made[k] for k in right]), made


def columns(board):
    return ["".join(s.key for s in stack.sections) for stack in board.stacks]


def show(board, qapp, width, height=600):  # noqa: F811
    board.resize(width, height)
    board.show()
    qapp.processEvents()


def test_columns_follow_the_width_only(qapp):  # noqa: F811
    board, made = make_board()
    seen = []
    board.columnsChanged.connect(seen.append)
    narrow, wide = board.column_width, 2 * board.column_width + 40
    show(board, qapp, narrow)
    assert columns(board) == ["abcd", ""]
    stack = board.stacks[0]
    for above, below in zip(stack.sections, stack.sections[1:]):
        assert below.y() == above.geometry().bottom() + 1  # no gaps
    show(board, qapp, wide)
    assert columns(board) == ["ab", "cd"] and all(s.isVisible() for s in made.values())
    board.set_all_collapsed(True)
    qapp.processEvents()
    assert board.width() == wide and columns(board) == ["ab", "cd"]  # collapsing moves nothing across
    assert made["b"].y() == made["a"].title.height() + 2 and made["b"].height() == made["b"].title.height() + 1
    show(board, qapp, narrow)
    assert columns(board) == ["abcd", ""] and seen == [2, 1]
    board.close()


def test_moving_is_remembered_and_carries_between_widths(qapp):  # noqa: F811
    board, made = make_board()
    show(board, qapp, 2 * board.column_width + 40)
    board.move(made["d"], made["a"], 0)
    assert columns(board) == ["dab", "c"]
    board.move(made["a"], None, 1)
    assert columns(board) == ["db", "ca"]
    show(board, qapp, board.column_width)
    assert columns(board) == ["dbca", ""]
    board.move(made["b"], None)  # in one column: last, and it stays a left-hand section
    board.close()

    again, _ = make_board()
    show(again, qapp, again.column_width)
    assert columns(again) == ["dcab", ""]
    show(again, qapp, 2 * again.column_width + 40)
    assert columns(again) == ["db", "ca"]
    again.reset()
    assert columns(again) == ["ab", "cd"] and sections.load_layout("test") is None
    again.close()


def test_sections_flow_into_a_column_that_would_be_empty(qapp):  # noqa: F811
    board, made = make_board("abcde", "e")
    made["a"].body.setMinimumHeight(300)
    show(board, qapp, 2 * board.column_width + 40)
    assert columns(board) == ["abcd", "e"]  # uneven, but the user's own
    board.move(made["e"], None, 0)
    qapp.processEvents()
    assert columns(board) == ["a", "bcde"]  # a is as tall as the rest together
    made["a"].set_collapsed(True)
    qapp.processEvents()
    assert columns(board) == ["a", "bcde"]  # collapsing moves nothing across
    made["a"].set_collapsed(False)

    # Moving one starts from what is on screen, and the rest stay put.
    drag(qapp, made["e"], board.stacks[0], 2)
    assert columns(board) == ["ea", "bcd"] and set(board.right) == set("bcd")
    show(board, qapp, board.column_width)
    assert columns(board) == ["eabcd", ""]
    board.close()


def test_sections_flow_when_their_panel_hides_a_whole_column(qapp):  # noqa: F811
    board, made = make_board("abc", "c")
    show(board, qapp, 2 * board.column_width + 40)
    made["c"].hide()
    qapp.processEvents()
    assert columns(board) == ["a", "bc"]
    made["b"].hide()
    qapp.processEvents()
    assert board._scrolls[1].isHidden() and made["a"].width() > board.column_width * 1.5  # one takes it all
    made["b"].show()
    made["c"].show()
    qapp.processEvents()
    assert columns(board) == ["ab", "c"] and made["c"].isVisible()  # back to the user's own
    board.close()


def test_saved_layouts_survive_sections_coming_and_going(qapp):  # noqa: F811
    sections.save_layout("test", (["d", "gone", "a", "c"], ["gone", "c", "d"]))
    sections.save_collapsed("a", True)  # keeps the layout
    board, _ = make_board("abcde", "cde")
    assert board.order == ["d", "e", "a", "b", "c"] and set(board.right) == {"c", "d", "e"}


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
    show(board, qapp, 2 * board.column_width + 40)
    drag(qapp, made["b"], made["c"], 3)
    assert columns(board) == ["da", "bc"] or columns(board) == ["a", "dbc"]
    board.close()


def test_the_title_bar_menu(qapp):  # noqa: F811
    board, made = make_board()
    show(board, qapp, 2 * board.column_width + 40)

    def run(section, text):
        menu = board.menu(section)
        action = next(a for a in menu.actions() if a.text() == text)
        assert action.isEnabled()
        action.trigger()

    enabled = {a.text(): a.isEnabled() for a in board.menu(made["a"]).actions() if a.text()}
    assert not enabled["Move up"] and enabled["Move down"] and not enabled["Reset section order"]
    run(made["a"], "Move down")
    assert columns(board) == ["ba", "cd"]
    run(made["a"], "Move up")
    assert columns(board) == ["ab", "cd"]
    run(made["a"], "Move to the right column")
    assert columns(board) == ["b", "cda"]
    run(made["a"], "Reset section order")
    assert columns(board) == ["ab", "cd"]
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
