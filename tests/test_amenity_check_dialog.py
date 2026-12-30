"""The Check against market window: it runs when opened, says when it is out of date, and its layout."""

import pytest
from test_allocation_reading import CHILD, qapp, session  # noqa: F401  (fixtures)

from land_painter.allocation import AmenityCheck, Premium
from land_painter.ui import section as sections
from land_painter.ui.colors import BAD, GOOD, themed


@pytest.fixture(autouse=True)
def fresh(tmp_path, monkeypatch):
    from land_painter.ui.amenity_check import ALL, AmenityCheckDialog

    monkeypatch.setattr(sections, "settings_path", lambda: tmp_path / "state" / "sections.json")
    monkeypatch.setattr(AmenityCheckDialog, "remembered_scope", ALL)
    monkeypatch.setattr(AmenityCheckDialog, "remembered_controls", None)


def settle(app):
    for _ in range(5):
        app.processEvents()


def make(session, label="Lake"):  # noqa: F811
    from land_painter.ui.amenity_check import AmenityCheckDialog

    draft = session.neighborhoods.neighborhoods[CHILD].table
    return AmenityCheckDialog(session, CHILD, draft, draft.adjustments[0], label)


def faded(dialog):
    from PySide6.QtCore import Qt

    return dialog.table.item(0, 1).foreground().style() != Qt.BrushStyle.NoBrush


def premium(percent, dollars, beta=0.2, se=0.02):
    return Premium(beta, se, 100_000.0, percent, dollars)


def test_runs_when_opened_and_says_when_out_of_date(qapp, session, monkeypatch):  # noqa: F811
    from PySide6.QtCore import Qt

    dialog = make(session)
    monkeypatch.setattr(dialog, "exec", dialog.show)
    assert dialog.results_section.title.summary == "not run yet"
    dialog.check()
    settle(qapp)
    assert "60 improved sales" in dialog.summary.text() and dialog.stale.isHidden()
    assert dialog.run_button.text() == "Run" and not faded(dialog)
    assert not dialog.summary.graphicsEffect().isEnabled() and dialog.run_button.isDefault()

    before = dialog.summary.text()
    dialog.one_scope.setChecked(True)
    assert not dialog.stale.isHidden() and dialog.run_button.text() == "Run again"
    assert dialog.summary.graphicsEffect().isEnabled() and faded(dialog) and dialog.per.isEnabled()
    assert dialog.summary.text() == before  # the old results stay up
    assert dialog.results_section.title.warns and "out of date" in dialog.results_section.title.summary
    dialog.per.setCurrentIndex(0)  # applies at once, to the check that was run, which is still out of date
    assert dialog.table.horizontalHeaderItem(4).text() == "≈ $ per unit" and dialog.summary.text() == before
    assert not dialog.stale.isHidden()
    dialog.all_scope.setChecked(True)  # back as it was run
    assert dialog.stale.isHidden() and "out of date" not in dialog.results_section.title.summary

    item = dialog.controls.item(0)
    was = item.checkState()
    item.setCheckState(Qt.CheckState.Unchecked if was == Qt.CheckState.Checked else Qt.CheckState.Checked)
    assert not dialog.stale.isHidden()
    dialog.run_button.click()
    assert dialog.stale.isHidden() and dialog.run_button.text() == "Run"
    dialog.close()


def test_the_answer_is_green_only_when_the_assessment_agrees(qapp, session):  # noqa: F811
    dialog = make(session)
    market = premium(0.2, 20_000)
    for land, color, said in ((20_000, GOOD, "100% of it assessed"), (11_800, BAD, "59% of it assessed"),
                              (30_000, BAD, "150% of it assessed"), (-9_000, BAD, "-45% of it assessed")):
        dialog._show(AmenityCheck(100, 20, market=market, land=premium(0.1, land), building=premium(0.0, 0.0)))
        assert f"color:{themed(color)}" in dialog.summary.text().split("<br>")[0].replace(": ", ":"), land
        assert said in dialog._short[0] and dialog._short[1] == (color == BAD)
    dialog._show(AmenityCheck(100, 20, market=premium(0.2, 20_000, se=0.5), land=premium(0.1, 20_000)))
    assert dialog._short == ("can't be told from zero", True)
    dialog._show(AmenityCheck(3, 1, problem="Too few."))
    assert dialog._short == ("no estimate", True) and dialog.reading.isHidden()


def test_layout_and_title_bars(qapp, session, monkeypatch):  # noqa: F811
    from types import SimpleNamespace

    from PySide6.QtCore import QRect

    session.neighborhoods.neighborhoods[1].name = "R&D " + "long " * 20
    dialog = make(session, "Lake <b> & view")
    monkeypatch.setattr(dialog, "exec", dialog.show)
    dialog.screen = lambda: SimpleNamespace(availableGeometry=lambda: QRect(0, 0, 2560, 1400))
    dialog.check()
    settle(qapp)
    body, table = dialog.body, dialog.table
    assert body.beside and body.first.sections == body.settings and body.second.sections == [dialog.results_section]
    for button in (dialog.all_scope, dialog.parent_scope, dialog.one_scope):
        assert button.width() >= button.sizeHint().width()  # nothing cut off
    assert table.horizontalScrollBar().maximum() == 0 and table.verticalScrollBar().maximum() == 0
    assert body.second_scroll.verticalScrollBar().maximum() == 0
    assert dialog.parent_scope.text().startswith("R&&D") and "…" in dialog.parent_scope.text()

    dialog.resize(dialog.minimumWidth(), 640)
    settle(qapp)
    assert not body.beside and body.first.sections == [*body.settings, dialog.results_section]
    assert body.first.width() <= body.first_scroll.viewport().width()
    assert table.verticalScrollBar().maximum() == 0  # its rows all show, whether or not it scrolls sideways

    dialog.parent_scope.setChecked(True)
    assert dialog.sales_section.title.summary.endswith("and under")
    for i in range(dialog.controls.count()):
        dialog.controls.item(i).setCheckState(type(dialog.controls.item(i).checkState()).Unchecked)
    assert dialog.controls_section.title.summary == "none"
    dialog.close()
