"""What each field describes: land, building, other or unknown. The guess, its storage, and what it changes."""

import os

import numpy as np
import polars as pl
import pytest
from test_core import synthetic

from land_painter.data.config import (
    BUILDING,
    CATEGORICAL,
    CONTINUOUS,
    LAND,
    OTHER,
    ROLE_SALES,
    UNKNOWN,
    ColumnRef,
    FileSpec,
    ImportConfig,
    SalesMapping,
    parcel_only_config,
)
from land_painter.data.dataset import build_dataset
from land_painter.data.review import guess_field_categories, vacant_parcel_keys
from land_painter.data.sources import inspect
from land_painter.land_table import MULTIPLY, Adjustment, Condition, Filter, FlatRate, LandTable
from land_painter.mcp import tools
from land_painter.mcp.tools import Context
from land_painter.neighborhoods import ROOT
from land_painter.session import Session

N = 60


def make_config(tmp_path, cost: bool = True) -> ImportConfig:
    """60 parcels: the even ones vacant (no building, a vacant sale), the odd ones built."""
    rng = np.random.default_rng(4)
    size = rng.uniform(1.0, 9.0, N).round(2)
    built = np.arange(N) % 2 == 1
    building = np.where(built, rng.uniform(800, 3_000, N).round(), 0.0)
    gdf = synthetic.make_parcels(N)
    gdf["size"], gdf["bldg_area"] = size, building
    gdf["bldg_style"] = np.where(built, "RANCH", None)  # text, empty on vacant land
    gdf["zone"] = np.array(["R1", "R1", "R2", "R2"] * (N // 4), dtype=object)
    gdf["rarely"] = np.where(np.arange(N) == 1, 5.0, 0.0)  # empty nearly everywhere: not a building field
    gdf["cost"], gdf["roll_land"], gdf["account"] = building * 50.0, size * 9_000, np.arange(N) + 1000.0
    parcels = tmp_path / "parcels.parquet"
    gdf.to_parquet(parcels)
    land = 10_000 * (1 + 0.3 * size) * rng.normal(1, 0.03, N)
    rows = ["key,price,date,vacant"] + [
        f"P{i},{land[i] + building[i] * 70:.2f},2024-01-01,{'N' if built[i] else 'Y'}" for i in range(N)]
    sales = tmp_path / "sales.csv"
    sales.write_text("\n".join(rows) + "\n")
    config = parcel_only_config(inspect(parcels))
    p = config.parcel_file
    config.files.append(FileSpec(str(sales), [ROLE_SALES]))
    config.sales = SalesMapping("key", "price", "date", "vacant", ["Y"])
    config.units = {"Size": ColumnRef(p, "size")}
    config.roll_land_value = [ColumnRef(p, "roll_land")]
    if cost:
        config.depreciated_cost = [ColumnRef(p, "cost")]
    config.characteristic_kinds = {
        f"{p}::size": CONTINUOUS, f"{p}::bldg_area": CONTINUOUS, f"{p}::bldg_style": CATEGORICAL,
        f"{p}::zone": CATEGORICAL, f"{p}::rarely": CONTINUOUS, f"{p}::roll_land": CONTINUOUS,
        f"{p}::account": CONTINUOUS, f"{p}::cost": CONTINUOUS}
    return config


@pytest.fixture
def config(tmp_path):
    return make_config(tmp_path)


@pytest.fixture
def session(config):
    session = Session.new(build_dataset(config))
    session.set_land_table(ROOT, LandTable("Size", FlatRate(4_000.0)))
    return session


def key(session_or_config, column: str) -> str:
    config = getattr(session_or_config, "dataset", None)
    config = config.config if config is not None else session_or_config
    return f"{config.parcel_file}::{column}"


# --- The guess --------------------------------------------------------------------------------------


def test_the_guess_reads_the_mappings_and_the_data_not_the_names(config):
    dataset = build_dataset(config)
    vacant = vacant_parcel_keys(dataset.parcels, dataset.sales)
    assert len(vacant) == 30 and set(vacant.to_list()) == {f"P{i}" for i in range(0, N, 2)}  # cost of zero
    guess = guess_field_categories(config, vacant)
    assert guess == {
        key(config, "size"): LAND,           # also mapped as a unit of measure
        key(config, "cost"): BUILDING,       # also mapped as a cost
        key(config, "roll_land"): OTHER,     # also mapped as a roll value
        key(config, "bldg_area"): BUILDING,  # zero on every vacant parcel, filled in on the built ones
        key(config, "bldg_style"): BUILDING,  # the same, as text
    }
    # zone and account say nothing either way, and a column empty nearly everywhere is not about buildings.
    assert key(config, "rarely") not in guess and key(config, "zone") not in guess
    # A column mapped as a unit of measure is land, unless the data says it is about buildings:
    # a measure of land is not zero on vacant land. (The import wizard suggests any "area" column.)
    config.units["Floor area"] = ColumnRef(config.parcel_file, "bldg_area")
    assert guess_field_categories(config, vacant)[key(config, "bldg_area")] == BUILDING
    assert guess_field_categories(config, None)[key(config, "bldg_area")] == LAND  # with no data to say otherwise


def test_without_a_cost_the_vacant_sales_say_which_parcels_are_vacant(tmp_path):
    config = make_config(tmp_path, cost=False)
    dataset = build_dataset(config)
    vacant = vacant_parcel_keys(dataset.parcels, dataset.sales)
    assert len(vacant) == 30
    assert guess_field_categories(config, vacant)[key(config, "bldg_area")] == BUILDING
    # Too few vacant parcels to tell: only what the mappings say.
    few = guess_field_categories(config, vacant.head(5))
    assert few == {key(config, "size"): LAND, key(config, "roll_land"): OTHER}
    assert guess_field_categories(config, None) == few
    assert vacant_parcel_keys(pl.DataFrame({"key": ["a"]}), None) is None


# --- Stored with the session ------------------------------------------------------------------------


def test_categories_are_part_of_the_import_configuration(config):
    assert config.field_categories is None and config.category_of(key(config, "zone")) == UNKNOWN
    config.field_categories = {key(config, "zone"): LAND}
    again = ImportConfig.from_json(config.to_json())
    assert again.field_categories == config.field_categories and again.category_of(key(config, "zone")) == LAND
    old = config.parcel_file
    again.relocate(old, old + ".moved")  # the file moves: the category follows, and the old key still resolves
    assert again.field_categories == {f"{old}.moved::zone": LAND} and again.category_of(f"{old}::zone") == LAND
    before = ('{"files": [], "parcel_key": "k", "attribute_keys": {}, "sales": null, "replacement_cost": [], '
              '"depreciated_cost": [], "units": {}, "neighborhood": null, "cleaning": {}, "characteristic_kinds": {}}')
    assert ImportConfig.from_json(before).field_categories is None  # a session from before categories


def test_a_session_from_before_categories_gets_the_guess_when_opened(session, tmp_path):
    assert session.dataset.config.field_categories is None  # nothing is guessed behind a new session's back
    path = tmp_path / "old.lpsession"
    session.save_as(path)
    session.journal.conn.close()
    opened = Session.open(path)
    dataset = opened.dataset
    assert dataset.field_category(key(opened, "bldg_area")) == BUILDING
    assert dataset.field_category(key(opened, "zone")) == UNKNOWN and dataset.field_category("unit:Size") == LAND
    # Changing one later is immediate, changes no value, is not an action, and is kept.
    revision, values, journal = opened.revision, opened.land_values.copy(), opened.journal.length
    opened.set_field_categories(dataset.config.field_categories | {key(opened, "zone"): LAND,
                                                                  key(opened, "bldg_area"): UNKNOWN})
    assert (opened.revision, opened.journal.length) == (revision, journal)
    np.testing.assert_array_equal(opened.land_values, values)
    opened.journal.conn.close()
    again = Session.open(path)
    assert again.dataset.field_category(key(again, "zone")) == LAND
    assert again.dataset.field_category(key(again, "bldg_area")) == UNKNOWN  # the correction stands: no new guess
    again.journal.conn.close()


# --- What a category changes --------------------------------------------------------------------------


def test_land_fields_come_first_and_building_fields_are_not_candidates(session):
    session.set_field_categories(session.guess_field_categories() | {key(session, "zone"): LAND,
                                                                     key(session, "account"): OTHER})
    dataset = session.dataset
    ordered = [label for _, label, _ in dataset.filter_fields_land_first()]
    assert ordered == ["size", "zone", "rarely", "bldg_area", "bldg_style", "cost", "account", "roll_land"]
    assert dataset.not_land_fields() == {key(session, c) for c in ("bldg_area", "bldg_style", "cost", "account",
                                                                   "roll_land")}

    def run(tool, **arguments):
        return tools.call(tools.spec(tool), Context(session), arguments)

    listed = {f["label"]: f["category"] for f in run("list_fields")["fields"]}
    assert listed == {"size": "land", "zone": "land", "rarely": "unknown", "bldg_area": "building",
                      "bldg_style": "building", "cost": "building", "account": "other", "roll_land": "other"}

    # The improved sales are what would rank the building fields: with the vacant sales gone, they still don't.
    from land_painter.sales import DISQUALIFIED
    session.set_sale_flags(np.arange(0, N, 2), DISQUALIFIED)
    ranked = run("rank_adjustment_candidates", neighborhood=ROOT)
    labels = [c["label"] for c in ranked["candidates"]]
    assert ranked["basis"] == "improved" and ranked["left_out"] == 5
    assert not {"bldg_area", "cost", "account", "roll_land"} & set(labels) and "size" in labels
    everything = run("rank_adjustment_candidates", neighborhood=ROOT, every_field=True)
    assert everything["left_out"] == 0 and "bldg_area" in [c["label"] for c in everything["candidates"]]


def test_a_model_is_warned_not_refused(session):
    session.set_field_categories(session.guess_field_categories() | {key(session, "account"): OTHER})

    def run(tool, **arguments):
        return tools.call(tools.spec(tool), Context(session), arguments)

    def table(field, name):
        return {"unit": "Size", "rate": {"type": "flat", "rate": 4000}, "adjustments": [
            {"name": name, "condition": {"terms": [{"field": field, "op": ">", "value": 1500}]},
             "kind": "multiply", "amount": 1.1}]}

    on_building = run("preview_land_table", neighborhood=ROOT, table=table("bldg_area", "Big house"))
    assert on_building["valid"] is True  # the assessor may know better: it can still be applied
    assert on_building["warnings"] == [
        "Adjustment 1 (Big house) uses bldg_area, which is categorised as describing the building. A land table "
        "adjusts for the land: check with the appraiser that this is meant."]
    assert "not a parcel attribute" in run("preview_land_table", neighborhood=ROOT,
                                           table=table("account", ""))["warnings"][0]
    assert run("preview_land_table", neighborhood=ROOT, table=table("rarely", "Odd"))["warnings"] == []  # unknown
    assert run("preview_land_table", neighborhood=ROOT, table=None)["warnings"] == []
    batch = run("preview_land_tables", tables={"t": table("bldg_area", "Big house")},
                edits=[{"neighborhood": ROOT, "table": "t"}])
    assert batch["valid"] and len(batch["warnings"]) == 1 and "Big house" in batch["warnings"][0]
    applied = tools.call(tools.spec("set_land_table"), Context(session, access=tools.FULL),
                         {"neighborhood": ROOT, "table": table("bldg_area", "Big house"), "rationale": "Asked for",
                          "session": 1})
    assert applied["changed"] is True
    per = LandTable("Size", FlatRate(1.0), (Adjustment(Filter.of(Condition(key(session, "size"), ">", 0.0)), "add",
                                                      2.0, "Per sq ft of house", key(session, "bldg_area")),))
    assert MULTIPLY and "Per sq ft of house" in tools._table_warnings(Context(session), per)[0]  # the "per" field too


# --- In the app -----------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def test_the_filter_s_field_list_puts_land_first_and_marks_the_rest(qapp, session):
    from land_painter.ui.land_table_panel import ConditionPicker

    session.set_field_categories(session.guess_field_categories() | {key(session, "zone"): LAND})
    picker = ConditionPicker(session, np.arange(N))
    shown = [picker.field.itemText(i) for i in range(picker.field.count())]
    assert shown == ["size", "zone", "account", "rarely", "bldg_area  (building)", "bldg_style  (building)",
                     "cost  (building)", "roll_land  (other)"]  # nothing hidden
    picker.set_field(key(session, "bldg_area"))  # and any of them can still be chosen
    assert picker.field.currentData()[0] == key(session, "bldg_area")
    picker.deleteLater()


def test_the_field_categories_dialog_guesses_and_stores(qapp, session):
    from land_painter.ui.data_sources import FieldCategoriesDialog

    dialog = FieldCategoriesDialog(session)
    assert dialog.table.rowCount() == 8 and set(dialog.categories.values()) == {UNKNOWN}
    row = next(r for r in range(8) if dialog.table.item(r, 0).text() == "zone")
    dialog.table.cellWidget(row, 3).setCurrentIndex(dialog.table.cellWidget(row, 3).findData(LAND))
    dialog._guess()
    assert dialog.categories[key(session, "zone")] == LAND  # only the unknown ones are touched
    assert dialog.categories[key(session, "bldg_area")] == BUILDING and "5 fields filled in" in dialog.guessed.text()
    row = next(r for r in range(8) if dialog.table.item(r, 0).text() == "bldg_area")
    assert dialog.table.cellWidget(row, 3).currentData() == BUILDING
    dialog.search.setText("bldg")
    assert sum(not dialog.table.isRowHidden(r) for r in range(8)) == 2
    revision = session.revision
    dialog._accept()
    assert session.dataset.field_category(key(session, "bldg_area")) == BUILDING and session.revision == revision
    assert session.dataset.field_category(key(session, "zone")) == LAND
    dialog.deleteLater()


def test_the_review_table_has_a_describes_column(qapp, config, tmp_path):
    from PySide6.QtWidgets import QTableWidget

    from land_painter.data.review import profile_characteristics
    from land_painter.ui.upload import CHARACTERISTIC_COLUMNS, show_characteristics

    profiles = profile_characteristics(config, {config.parcel_file: inspect(config.parcel_file)})
    table = QTableWidget(0, len(CHARACTERISTIC_COLUMNS))
    kinds: dict[str, str] = {}
    categories = {key(config, "bldg_area"): BUILDING}  # as the guess pre-fills it
    show_characteristics(table, profiles, kinds, categories)
    assert CHARACTERISTIC_COLUMNS[6] == "Describes"
    by_column = {table.item(r, 0).text(): table.cellWidget(r, 6) for r in range(table.rowCount())}
    assert by_column["bldg_area"].currentText() == "Building" and by_column["zone"].currentText() == "Unknown"
    by_column["zone"].setCurrentIndex(by_column["zone"].findData(LAND))
    assert categories[key(config, "zone")] == LAND  # the choice is written straight into the configuration
    table.deleteLater()


def test_a_guess_that_fails_never_keeps_a_session_from_opening(session, tmp_path, monkeypatch):
    path = tmp_path / "old.lpsession"
    session.save_as(path)
    session.journal.conn.close()

    def broken(self):
        raise RuntimeError("a column the guess can't read")

    monkeypatch.setattr(Session, "guess_field_categories", broken)
    opened = Session.open(path)
    assert opened.dataset.config.field_categories is None  # every field unknown, and nothing else is different
    assert opened.dataset.field_category(key(opened, "bldg_area")) == UNKNOWN
    assert opened.neighborhoods.neighborhoods[ROOT].table == LandTable("Size", FlatRate(4_000.0))
    opened.journal.conn.close()
