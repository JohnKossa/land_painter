"""Adding a unit of measure during onboarding: name and column chosen in one dialog."""

import os

import polars as pl
import pytest

from land_painter.data.config import ColumnRef


@pytest.fixture(scope="module")
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


@pytest.fixture
def options(tmp_path):
    path = tmp_path / "attrs.parquet"
    pl.DataFrame({"canal_ff": [0.0, 80.0, 120.0, None], "golf_ff": [0.0, 0.0, 0.0, 0.0],
                  "acres": [1.0, 2.0, 3.0, 4.0]}).write_parquet(path)
    return [(ColumnRef(str(path), c), c) for c in ("canal_ff", "golf_ff", "acres")]


def ok_enabled(dialog) -> bool:
    from PySide6.QtWidgets import QDialogButtonBox
    return dialog.buttons.button(QDialogButtonBox.StandardButton.Ok).isEnabled()


def test_columns_can_be_browsed_before_naming(qapp, options):
    from land_painter.ui.upload import AddUnitDialog

    dialog = AddUnitDialog(options, ["Area", "Road frontage"])
    assert not ok_enabled(dialog)

    dialog.search.setText("ff")
    visible = [dialog.columns.item(i).text() for i in range(dialog.columns.count())
               if not dialog.columns.item(i).isHidden()]
    assert visible == ["canal_ff", "golf_ff"]

    # Looking at a column shows what is in it and suggests a name while none is typed.
    dialog.columns.setCurrentRow(1)
    assert "no parcel has a value other than zero" in dialog.summary.text()
    assert dialog.unit_name() == "golf_ff"
    dialog.columns.setCurrentRow(0)
    assert "2 of 4 rows" in dialog.summary.text() and "largest 120" in dialog.summary.text()
    assert dialog.unit_name() == "canal_ff"  # the suggestion follows the column...

    dialog.name.setText("Canal frontage")
    dialog.columns.setCurrentRow(1)
    assert dialog.unit_name() == "Canal frontage"  # ...until the user names it
    dialog.columns.setCurrentRow(0)
    assert ok_enabled(dialog)
    assert dialog.ref() == options[0][0]


def test_names_already_taken_are_refused(qapp, options):
    from land_painter.ui.upload import AddUnitDialog

    dialog = AddUnitDialog(options, ["Area", "Road frontage"])
    dialog.columns.setCurrentRow(0)
    for taken in ("road frontage", "Lot"):
        dialog.name.setText(taken)
        assert not ok_enabled(dialog)
        assert dialog.problem.text()
    dialog.name.setText("Canal frontage")
    assert ok_enabled(dialog) and not dialog.problem.text()

    # A filter that hides the chosen column leaves nothing chosen.
    dialog.search.setText("acres")
    assert dialog.ref() is None and not ok_enabled(dialog)


def unit_list():
    from PySide6.QtWidgets import QComboBox

    from land_painter.ui.upload import UnitList

    units = UnitList()
    for name in ("Area", "Road frontage", "River frontage"):
        units.add(name, QComboBox())
    units.add("Lake frontage", QComboBox(), locked="Already part of the session")
    return units


def rename(units, old, new):
    edit = next(e for e, _, _ in units._rows if e.property("unit_name") == old)
    edit.setText(new)
    edit.editingFinished.emit()
    return edit


def test_a_unit_is_renamed_by_editing_its_name(qapp):
    units = unit_list()
    field = units.fields()["Road frontage"]
    edit = rename(units, "Road frontage", "  Street frontage ")
    assert units.names() == ["Area", "Street frontage", "River frontage", "Lake frontage"]
    assert units.fields()["Street frontage"] is field  # the column choice goes with it
    assert edit.text() == "Street frontage" and not units.problem.isVisibleTo(units)


@pytest.mark.parametrize("bad", ["", "lot", "area", "LAKE FRONTAGE"])
def test_a_rename_to_a_name_that_cannot_be_used_is_undone(qapp, bad):
    units = unit_list()
    edit = rename(units, "River frontage", bad)
    assert edit.text() == "River frontage" and "River frontage" in units.names()
    assert units.problem.isVisibleTo(units) and "keeps its name" in units.problem.text()


def test_a_unit_is_removed_with_its_button(qapp):
    units = unit_list()
    river = next(r for r in units._rows if r[0].property("unit_name") == "River frontage")
    river[2].click()
    assert units.names() == ["Area", "Road frontage", "Lake frontage"]


def test_a_locked_unit_keeps_its_name_and_its_place(qapp):
    units = unit_list()
    edit, _, remove = units._rows[-1]
    assert edit.isReadOnly() and not remove.isEnabled() and edit.toolTip() == "Already part of the session"
    units.remove("Area")
    assert units.names() == ["Road frontage", "River frontage", "Lake frontage"]
