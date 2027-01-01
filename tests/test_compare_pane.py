"""The Compare tab's sections: what is always in view, and that it all fits a narrow panel."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from test_responsiveness import qapp, session  # noqa: F401 - fixtures

from land_painter.neighborhoods import ROOT


def settle(app):
    for _ in range(5):
        app.processEvents()


@pytest.fixture
def pane(qapp, session):  # noqa: F811
    from land_painter.ui.compare_pane import ComparePane

    n = len(session.dataset.parcels)
    for part in np.array_split(np.arange(n), 3)[:2]:
        session.create_neighborhood(ROOT, part)
    pane = ComparePane(session)
    pane.board.set_all_collapsed(False)  # a test before may have left them so
    pane.resize(pane.minimumWidth(), 900)
    pane.show()
    pane.map_selection = ROOT
    pane.attribute.setCurrentIndex(pane.attribute.findText("Area"))
    settle(qapp)
    yield pane
    pane.close()


def test_everything_fits_a_narrow_panel(qapp, pane):  # noqa: F811
    board = pane.board
    pane._children_of_selection()
    settle(qapp)
    assert board.columns == 1 and pane.width() == board.column_width + 12
    for section in board._sections.values():
        assert section.minimumSizeHint().width() <= board.column_width - board._bar_width(), section.key
    pane.resize(2 * pane.minimumWidth() + 40, 500)
    settle(qapp)
    assert board.columns == 2
    order = [s.key for stack in board.stacks for s in stack.sections]
    assert order == board.order and all(stack.shown() for stack in board.stacks)


def test_the_attribute_stays_with_every_section_collapsed(qapp, pane):  # noqa: F811
    pane._children_of_selection()
    pane.board.set_all_collapsed(True)
    settle(qapp)
    assert all(w.isVisible() for w in (pane.attribute, pane.population, pane.log))
    assert pane.hoods_section.title.summary == "2 checked"
    assert pane.chart_section.title.summary == "Area"
    assert pane.summary_section.title.summary.startswith("median")
    assert pane.matrix_section.title.summary.startswith("most: ")

    pane.attribute.setCurrentIndex(pane.attribute.findText("Land value"))  # still works while collapsed
    assert pane.chart_section.title.summary == "Land value"


def test_what_is_said_when_there_is_nothing_to_show(qapp, pane):  # noqa: F811
    pane._clear()
    assert pane.hoods_section.title.summary == "0 checked" and pane.matrix_section.title.summary == ""
    for note in (pane.message, pane.summary_note, pane.matrix_note):
        assert note.isVisible() and note.text().startswith("Check ")
    assert not pane.chart.isVisible() and not pane.summary.isVisible() and not pane.matrix.isVisible()

    pane._selection_vs_rest()  # the root has no parent: said beside the button, not in another section
    assert pane.notice.isVisible() and "no parent" in pane.notice.text()
    pane._children_of_selection()
    assert not pane.notice.isVisible() and pane.chart.isVisible() and pane.matrix.isVisible()


def test_tables_make_room_for_a_scroll_bar_only_when_they_need_one(qapp, pane):  # noqa: F811
    pane._children_of_selection()
    settle(qapp)
    table = pane.summary
    table.item(0, 0).setText("A neighborhood with a long name " * 3)
    pane.resize(pane.width() + 1, 900)
    settle(qapp)
    assert table.horizontalScrollBar().maximum() > 0  # too wide for the narrow panel
    narrow = table.height()
    # Wide enough for the table to fit: the board shows at most two columns, so the table gets
    # about half the pane. From its columns' width, since that depends on the font.
    content = sum(table.columnWidth(c) for c in range(table.columnCount()))
    pane.resize(max(3000, 2 * (content + 200)), 900)
    settle(qapp)
    assert table.horizontalScrollBar().maximum() == 0 and table.height() < narrow
    assert table.verticalScrollBar().maximum() == 0
