"""Adding and replacing input files on an existing session (File > Data Sources)."""

import numpy as np
import polars as pl
import pytest
from test_core import synthetic

from land_painter.data.config import CATEGORICAL, CONTINUOUS, ColumnRef, parcel_only_config
from land_painter.data.dataset import build_dataset
from land_painter.data.review import ERROR, match_attribute_keys
from land_painter.data.sources import inspect
from land_painter.land_table import ADD, IN, Adjustment, Condition, FlatRate, LandTable
from land_painter.neighborhoods import ROOT
from land_painter.session import Session, SessionError
from land_painter.ui.data_sources import plan_replacement

N = 6


@pytest.fixture
def parcel_file(tmp_path):
    gdf = synthetic.make_parcels(N)
    gdf["key"] = [str(1000 + i) for i in range(N)]  # text keys that look like numbers, as in county data
    gdf["area"] = [100.0, 200.0, 300.0, 400.0, 500.0, 600.0]
    gdf["frontage"] = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0]
    gdf["zone"] = ["R1", "C", "R1", "C", "R1", "C"]
    path = tmp_path / "parcels.parquet"
    gdf.to_parquet(path)
    return path


@pytest.fixture
def waterfront(tmp_path):
    """Integer keys (the parcel key is text), one parcel missing, one unknown key."""
    path = tmp_path / "waterfront.parquet"
    pl.DataFrame({
        "key": [1000, 1001, 1002, 1003, 1004, 9999],
        "lake_ft": [0.0, 80.0, 0.0, 120.0, 0.0, 5.0],
        "water_type": ["NONE", "lake", "NONE", "lake", "NONE", "lake"],
    }).write_parquet(path)
    return str(path)


@pytest.fixture
def session(parcel_file, tmp_path):
    config = parcel_only_config(inspect(parcel_file))
    p = config.parcel_file
    config.units = {"Area": ColumnRef(p, "area"), "Road frontage": ColumnRef(p, "frontage")}
    config.characteristic_kinds = {f"{p}::zone": CATEGORICAL}
    s = Session.new(build_dataset(config))
    s.save_as(tmp_path / "s.lpsession")
    s.set_land_table(ROOT, LandTable("Area", FlatRate(2.0), (
        Adjustment(Condition(f"{p}::zone", IN, values=("C",)), ADD, 100.0),)))
    s.create_neighborhood(ROOT, np.array([0, 1]))
    return s


def test_key_match_compares_keys_as_text(session, waterfront):
    m = match_attribute_keys(session.dataset.config, waterfront, "key", session.dataset.parcels["key"])
    assert (m.matched, m.parcels) == (5, 6)
    text = " ".join(i.message for i in m.issues)
    assert "1 key not found" in text and "1 parcel have no row" in text
    bad = match_attribute_keys(session.dataset.config, waterfront, "lake_ft", session.dataset.parcels["key"])
    assert bad.matched == 0 and bad.issues[0].severity == ERROR


def test_add_attribute_file_keeps_work_and_adds_characteristics(session, waterfront):
    before_assignment = session.neighborhoods.assignment.copy()
    config = session.dataset.config
    copy = type(config).from_json(config.to_json())
    copy.add_attribute_file(waterfront, "key", {"lake_ft": CONTINUOUS, "water_type": CATEGORICAL})
    copy.units["Lake frontage"] = ColumnRef(waterfront, "lake_ft")
    with pytest.raises(ValueError):
        copy.add_attribute_file(waterfront, "key", {})

    rebuilt = session.rebuild(copy)
    assert np.array_equal(rebuilt.neighborhoods.assignment, before_assignment)
    assert np.allclose(rebuilt.land_values, session.land_values, equal_nan=True)  # nothing priced on it yet
    lake = rebuilt.dataset.characteristic(f"{waterfront}::lake_ft")
    assert lake[:5].tolist() == [0.0, 80.0, 0.0, 120.0, 0.0] and np.isnan(lake[5])
    assert rebuilt.dataset.unit_values("Lake frontage")[1] == 80.0
    assert any(label == "water_type" for _, label, _ in rebuilt.dataset.filter_fields())

    # the new work and the added file survive reopening the session file
    rebuilt.set_land_table(ROOT, LandTable("Lake frontage", FlatRate(1000.0)))
    reopened = Session.open(rebuilt.path)
    assert reopened.land_values[3] == 120_000.0
    assert np.array_equal(reopened.neighborhoods.assignment, before_assignment)


def test_rebuild_refuses_different_parcels_and_leaves_session_alone(session, tmp_path):
    other = tmp_path / "other.parquet"
    gdf = synthetic.make_parcels(N + 1)
    gdf["area"] = 1.0
    gdf["frontage"] = 1.0
    gdf["zone"] = "R1"
    gdf.to_parquet(other)
    config = type(session.dataset.config).from_json(session.dataset.config.to_json())
    config.relocate(config.parcel_file, str(other))
    stored = session.journal.get("import_config")
    with pytest.raises(SessionError):
        session.rebuild(config)
    assert session.journal.get("import_config") == stored


def test_replace_file_keeps_land_table_filters_working(session, parcel_file, tmp_path):
    old = session.dataset.config.parcel_file
    newer = tmp_path / "parcels_v2.parquet"
    gdf = synthetic.make_parcels(N)
    gdf["key"] = [str(1000 + i) for i in range(N)]
    gdf["area"] = [100.0, 200.0, 300.0, 400.0, 500.0, 600.0]
    gdf["frontage"] = [11.0, 21.0, 31.0, 41.0, 51.0, 61.0]  # updated
    gdf["zone"] = ["R1", "C", "R1", "C", "R1", "C"]
    gdf["corner"] = [True, False] * 3  # a new column
    gdf.to_parquet(newer)

    config, notes = plan_replacement(session, old, str(newer), inspect(newer))
    assert any("corner" in n for n in notes)
    rebuilt = session.rebuild(config)
    assert rebuilt.dataset.unit_values("Road frontage")[0] == 11.0
    # the journaled table still names the zone column by the old path; it resolves to the new file
    assert rebuilt.land_values[1] == session.land_values[1] == 2.0 * 200 + 100
    assert old in rebuilt.dataset.config.moved

    reopened = Session.open(rebuilt.path)
    assert reopened.land_values[1] == 500.0
    assert reopened.dataset.unit_values("Road frontage")[0] == 11.0


def test_replace_refuses_file_missing_used_columns(session, tmp_path):
    old = session.dataset.config.parcel_file
    newer = tmp_path / "no_zone.parquet"
    gdf = synthetic.make_parcels(N)
    gdf["key"] = [str(1000 + i) for i in range(N)]
    gdf["area"] = 1.0
    gdf["frontage"] = 1.0
    gdf.to_parquet(newer)
    with pytest.raises(ValueError, match="zone"):
        plan_replacement(session, old, str(newer), inspect(newer))


def test_relocate_chains_moves(session):
    config = type(session.dataset.config).from_json(session.dataset.config.to_json())
    a = config.parcel_file
    config.relocate(a, "b.parquet")
    config.relocate("b.parquet", "c.parquet")
    assert config.resolve_field(f"{a}::zone") == "c.parquet::zone"
    assert config.resolve_field("b.parquet::zone") == "c.parquet::zone"
    assert type(config).from_json(config.to_json()).moved == config.moved


@pytest.fixture(scope="module")
def qapp():
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def test_add_dialog_builds_a_usable_config(qapp, session, waterfront):
    from land_painter.ui.data_sources import AddSourceDialog

    dialog = AddSourceDialog(session, waterfront, inspect(waterfront))
    assert dialog.key.currentText() == "key" and dialog.match.matched == 5
    assert dialog.unit_changes() == {"Lake frontage": "lake_ft"}  # suggested for an unmapped unit only
    rebuilt = session.rebuild(dialog.build_config())
    labels = {label for _, label, _ in rebuilt.dataset.filter_fields()}
    assert {"lake_ft", "water_type", "zone"} <= labels
    assert rebuilt.dataset.unit_values("Lake frontage")[3] == 120.0


def test_add_dialog_adds_a_unit_named_after_browsing_columns(qapp, session, waterfront, monkeypatch):
    from PySide6.QtWidgets import QDialog

    from land_painter.ui import data_sources

    seen = {}

    class Chooser(data_sources.AddUnitDialog):
        def exec(self):
            seen["columns"] = [self.columns.item(i).text() for i in range(self.columns.count())]
            seen["taken"] = set(self._taken)
            self.columns.setCurrentRow(seen["columns"].index("lake_ft"))
            self.name.setText("Waterfront")
            return QDialog.DialogCode.Accepted

    monkeypatch.setattr(data_sources, "AddUnitDialog", Chooser)
    dialog = data_sources.AddSourceDialog(session, waterfront, inspect(waterfront))
    dialog._add_unit_clicked()
    assert "lake_ft" in seen["columns"] and "key" not in seen["columns"]  # this file's numbers, not its key
    assert "lake frontage" in seen["taken"]
    assert dialog.unit_changes()["Waterfront"] == "lake_ft"
    rebuilt = session.rebuild(dialog.build_config())
    assert rebuilt.dataset.unit_values("Waterfront")[3] == 120.0


def test_new_units_can_be_renamed_and_removed_but_the_sessions_own_cannot(qapp, session, waterfront, monkeypatch):
    from PySide6.QtWidgets import QDialog

    from land_painter.ui import data_sources

    class Chooser(data_sources.AddUnitDialog):
        def exec(self):
            self.columns.setCurrentRow([self.columns.item(i).text() for i in range(self.columns.count())]
                                       .index("lake_ft"))
            self.name.setText("Waterfront")
            return QDialog.DialogCode.Accepted

    monkeypatch.setattr(data_sources, "AddUnitDialog", Chooser)
    dialog = data_sources.AddSourceDialog(session, waterfront, inspect(waterfront))
    rows = {edit.property("unit_name"): (edit, remove) for edit, _, remove in dialog.unit_list._rows}
    for name in session.dataset.config.units:  # land tables may be priced per these by name
        edit, remove = rows[name]
        assert edit.isReadOnly() and not remove.isEnabled()

    dialog._add_unit_clicked()
    edit = next(e for e, _, _ in dialog.unit_list._rows if e.property("unit_name") == "Waterfront")
    edit.setText("Canal frontage")
    edit.editingFinished.emit()
    changes = dialog.unit_changes()
    assert changes["Canal frontage"] == "lake_ft" and "Waterfront" not in changes
    unmapped = [n for n in dialog.unit_list.names() if n not in session.dataset.config.units and n != "Canal frontage"]
    for name in unmapped:
        dialog.unit_list.remove(name)
    assert dialog.unit_list.names() == [*session.dataset.config.units, "Canal frontage"]
    assert dialog.unit_changes() == {"Canal frontage": "lake_ft"}  # a removed unit maps nothing
    rebuilt = session.rebuild(dialog.build_config())
    assert rebuilt.dataset.unit_values("Canal frontage")[3] == 120.0
