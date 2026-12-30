"""Collapsible sections, and the Neighborhood window built from them (offscreen)."""

import json

import pytest
from test_app import qapp, session  # noqa: F401  (fixtures)

from land_painter.land_table import FlatRate, LandTable
from land_painter.neighborhoods import ROOT
from land_painter.ui import section as sections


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


def test_stack_has_no_gaps_and_collapsed_sections_pack_to_the_top(qapp):  # noqa: F811
    stack = sections.SectionStack()
    first, second, third = (make(key=f"test.{i}") for i in range(3))
    stack.add(first)
    stack.add(second, 1)
    stack.add(third)
    stack.resize(300, 600)
    stack.show()
    qapp.processEvents()
    assert second.y() == first.geometry().bottom() + 1 and third.y() == second.geometry().bottom() + 1
    assert third.geometry().bottom() == stack.height() - 1  # the stretching section took the spare height
    second.set_collapsed(True)
    qapp.processEvents()
    assert second.height() == second.title.height() + 1
    assert third.y() == second.geometry().bottom() + 1 and third.geometry().bottom() < 200
    stack.close()


def test_neighborhood_window_sections(qapp, session):  # noqa: F811
    from land_painter.app import MainWindow

    session.set_land_table(ROOT, LandTable("Area", FlatRate(5.0)))
    w = MainWindow(session)
    w.show()
    w.popup_dock.show()
    land, metrics = w.land_panel, w.metrics_panel
    assert land.picker.isVisible() and land.picker.currentText() == "Everything"
    assert "6 parcels" in land.info.text() and "2 vacant and 1 improved" in metrics.sales_info.text()
    assert land.rate_section.title.summary == "Area · $5.00"
    assert land.adjustments_section.title.summary == "None"
    assert metrics.ratio_section.title.summary.startswith("Median 0.")
    assert metrics.uniformity_section.title.summary.startswith("CHD ")
    assert metrics.roll_section.isHidden()  # no roll values mapped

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
