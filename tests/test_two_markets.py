"""Vacant and improved sales measured apart: the ranking of candidate fields and the Guess."""

import os

import numpy as np
import pytest
from mcp_fixtures import lake_table, rich_session
from test_core import synthetic

from land_painter.data.config import (
    CATEGORICAL,
    CONTINUOUS,
    ROLE_SALES,
    ColumnRef,
    FileSpec,
    SalesMapping,
    parcel_only_config,
)
from land_painter.data.dataset import build_dataset
from land_painter.data.sources import inspect
from land_painter.land_table import LOT, FlatRate, LandTable
from land_painter.metrics import (
    IMPROVED,
    VACANT,
    describe_where,
    guess_multiplier,
    per_unit_fit,
    residual_signal,
)
from land_painter.neighborhoods import ROOT
from land_painter.sales import DISQUALIFIED
from land_painter.session import Session

A = 1
N = 60


@pytest.fixture
def mixed(tmp_path) -> Session:
    """60 parcels, a vacant sale on the even ones and an improved sale on the odd. Land is worth
    more with size; the improved sales also carry a cost error that grows with the building."""
    rng = np.random.default_rng(4)
    size = rng.uniform(1.0, 9.0, N).round(2)
    building = np.where(np.arange(N) % 2 == 0, 0.0, rng.uniform(800, 3_000, N).round())  # none on vacant land
    zone = np.array(["R1", "R1", "R2", "R2"] * (N // 4), dtype=object)  # both zones among both kinds of sale
    zone[[0, 2]] = "RARE"  # two sales: too few to be a category
    gdf = synthetic.make_parcels(N)
    gdf["size"], gdf["size_gis"], gdf["bldg_area"] = size, size * 1.002, building
    gdf["zone"], gdf["cost"] = zone, building * 50.0
    parcels = tmp_path / "parcels.parquet"
    gdf.to_parquet(parcels)
    land = 10_000 * (1 + 0.3 * size) * rng.normal(1, 0.03, N)
    rows = ["key,price,date,vacant"]
    for i in range(N):
        price = land[i] if i % 2 == 0 else land[i] + building[i] * 50.0 * 1.4  # buildings sell for 1.4 times cost
        rows.append(f"P{i},{price:.2f},2024-01-01,{'Y' if i % 2 == 0 else 'N'}")
    sales = tmp_path / "sales.csv"
    sales.write_text("\n".join(rows) + "\n")
    config = parcel_only_config(inspect(parcels))
    p = config.parcel_file
    config.files.append(FileSpec(str(sales), [ROLE_SALES]))
    config.sales = SalesMapping("key", "price", "date", "vacant", ["Y"])
    config.depreciated_cost = [ColumnRef(p, "cost")]
    config.characteristic_kinds = {f"{p}::size": CONTINUOUS, f"{p}::size_gis": CONTINUOUS,
                                   f"{p}::bldg_area": CONTINUOUS, f"{p}::zone": CATEGORICAL}
    session = Session.new(build_dataset(config))
    session.set_land_table(ROOT, LandTable(LOT, FlatRate(20_000.0)))
    return session


def ranked(session, **kwargs):
    return residual_signal(session, np.arange(N), session.neighborhoods.neighborhoods[ROOT].table, **kwargs)


def test_a_building_field_no_longer_ranks_for_telling_the_sales_apart(mixed):
    signals = ranked(mixed)
    by_label = {s.label: s for s in signals}
    assert signals[0].label == "size" and signals[0].basis == VACANT and signals[0].direction == -1
    assert signals[0].vacant.n == 30 and signals[0].improved.n == 30 and signals[0].n == 30
    # Building area is 0 on every vacant sale: it says nothing about vacant land, so it isn't ranked.
    assert "bldg_area" not in by_label
    # Among the improved sales it does track the residual, which is the cost side talking.
    improved_only = {s.label: s for s in residual_signal(
        mixed, np.arange(1, N, 2), mixed.neighborhoods.neighborhoods[ROOT].table)}
    assert improved_only["bldg_area"].basis == IMPROVED and improved_only["bldg_area"].vacant is None
    assert improved_only["bldg_area"].improved.strength > 0.3


def test_twins_are_folded_and_thin_categories_left_out(mixed):
    signals = ranked(mixed)
    by_label = {s.label: s for s in signals}
    assert "size_gis" not in by_label and by_label["size"].also == ["size_gis"]  # one candidate, not two
    zone = by_label["zone"]
    assert zone.vacant.n == 28  # the two RARE sales are not a category
    assert zone.where is None or zone.where.category in ("R1", "R2")
    assert ranked(mixed, exclude=frozenset({signals[0].field}))[0].label == "size_gis"  # excluded by key


def test_where_the_effect_is(mixed):
    size = ranked(mixed)[0]
    assert size.where.category is None and 1.0 < size.where.cut < 9.0
    assert size.where.ratio < size.where.rest_ratio  # larger parcels are the under-valued ones
    text = describe_where(size)
    assert text.startswith(f"above {size.where.cut:,.6g}: under-valued (median ratio ") and "sales)" in text
    assert describe_where(type(size)("k", "x", CONTINUOUS, 0.5, 1, 9)) == ""


def test_too_few_vacant_sales_and_the_ranking_falls_back_to_improved(mixed):
    mixed.set_sale_flags(np.arange(0, N - 6, 2), DISQUALIFIED)  # leaves three vacant sales
    signals = ranked(mixed)
    assert signals and all(s.basis == IMPROVED for s in signals)
    assert {s.label for s in signals} >= {"size", "bldg_area"}
    mixed.set_sale_flags(np.arange(N), DISQUALIFIED)
    assert ranked(mixed) == []


def test_the_multiplier_guess_answers_once_for_each_market(tmp_path):
    session = rich_session(tmp_path)
    parcels = np.flatnonzero(session.neighborhoods.assignment == A)
    matched = (np.arange(80) // 2) % 4 == 0  # the lake parcels
    guess = guess_multiplier(session, parcels, LandTable("Area", FlatRate(2.0)), matched)
    assert guess.table_per_unit == 2.0 and guess.vacant.n == 10 and guess.improved.n == 10
    assert guess.vacant.amount == pytest.approx(1.3, rel=0.05)  # the lake premium in the vacant sales
    assert guess.improved.amount > guess.vacant.amount  # the fixture's buildings sell above cost
    for market in (guess.vacant, guess.improved):
        assert market.problem is None and market.market_per_unit == pytest.approx(2.0 * market.amount)
        assert market.ratio_before < market.ratio_after == pytest.approx(1.0, abs=0.05)
    # With additions in the base table the ratio after is not simply the ratio before times the amount.
    session.set_sale_flags(np.arange(0, 80, 2), DISQUALIFIED)  # no vacant sales left in A
    thin = guess_multiplier(session, parcels, LandTable("Area", FlatRate(2.0)), matched)
    assert thin.vacant.amount is None and "No usable vacant sales" in thin.vacant.problem
    assert thin.improved.amount == guess.improved.amount
    assert guess_multiplier(session, parcels, LandTable("Area", FlatRate(0.0)), matched).startswith("Matched parcels'")


def test_the_per_unit_fit_can_keep_to_one_market(tmp_path):
    session = rich_session(tmp_path)
    parcels = np.flatnonzero(session.neighborhoods.assignment == A)
    flat = LandTable("Area", FlatRate(2.0))
    pooled = per_unit_fit(session, parcels, flat, "unit:Area", 0.0)
    vacant = per_unit_fit(session, parcels, flat, "unit:Area", 0.0, "vacant")
    improved = per_unit_fit(session, parcels, flat, "unit:Area", 0.0, "improved")
    assert (pooled.n, vacant.n, improved.n) == (80, 40, 40) and vacant.slope != improved.slope
    session.set_sale_flags(np.arange(0, 78, 2), DISQUALIFIED)
    assert "usable vacant sales" in per_unit_fit(session, parcels, flat, "unit:Area", 0.0, "vacant")


# --- In the dialogs -------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def test_guess_offers_a_figure_for_each_market_and_fills_in_neither(qapp, tmp_path):
    from land_painter.land_table import IN, Condition, Filter
    from land_painter.ui.land_table_panel import AdjustmentDialog

    session = rich_session(tmp_path)
    parcels = np.flatnonzero(session.neighborhoods.assignment == A)
    dialog = AdjustmentDialog(session, parcels, lake_table(session).adjustments[0],
                              base_table=LandTable("Area", FlatRate(2.0)))
    assert dialog.guess_box.isHidden() and dialog.amount.value() == 1.2
    dialog._guess()
    expected = guess_multiplier(session, parcels, LandTable("Area", FlatRate(2.0)), (np.arange(80) // 2) % 4 == 0)
    assert not dialog.guess_box.isHidden() and dialog.amount.value() == 1.2  # nothing is chosen for you
    vacant, improved = dialog.guess_labels[VACANT].text(), dialog.guess_labels[IMPROVED].text()
    assert vacant.startswith(f"<b>Vacant sales:</b> × {expected.vacant.amount:.3f} — 10 sales")
    assert "Their median ratio:" in vacant and improved.startswith("<b>Improved sales:</b> × ")
    assert "Two markets, two answers" in dialog.guess_info.text()
    dialog.guess_buttons[IMPROVED].click()
    assert dialog.amount.value() == pytest.approx(expected.improved.amount, abs=1e-4)
    dialog.guess_buttons[VACANT].click()
    assert dialog.amount.value() == pytest.approx(expected.vacant.amount, abs=1e-4)

    # Per unit: the same two lines. A flat addition rests on no sales, so it stays one figure.
    dialog.add_per.setChecked(True)
    assert dialog.guess_box.isHidden()  # the earlier guess was for another kind
    dialog._guess()
    assert not dialog.guess_box.isHidden() and "per unit of" in dialog.guess_labels[VACANT].text()
    dialog.add.setChecked(True)
    dialog._guess()
    assert dialog.guess_box.isHidden() and dialog.guess_info.text().startswith("Aligns medians")

    # A market with too few sales is shown, greyed, and can't be used.
    session.set_sale_flags(np.arange(2, 80, 2), DISQUALIFIED)  # one vacant sale left in A, on the lake
    dialog.multiply.setChecked(True)
    dialog._guess()
    thin = dialog.guess_labels[VACANT].text()
    assert "1 sale at" in thin and "Too few sales to use" in thin and not dialog.guess_labels[VACANT].isEnabled()
    assert not dialog.guess_buttons[VACANT].isEnabled() and dialog.guess_buttons[IMPROVED].isEnabled()
    assert dialog.guess_info.text() == "Two markets, two answers. Use the one that represents these parcels."
    dialog.filters.load(Filter.of(Condition(f"{session.dataset.config.parcel_file}::view", IN, values=("NONE",))))
    assert dialog.guess_box.isHidden()  # a changed condition clears the guess
    dialog.deleteLater()


def test_the_ranking_dialog_shows_both_markets(qapp, mixed):
    from land_painter.ui.land_table_panel import _CandidatesDialog

    signals = ranked(mixed)
    dialog = _CandidatesDialog(signals)
    headers = [dialog.table.horizontalHeaderItem(c).text() for c in range(dialog.table.columnCount())]
    assert headers == ["Field", "Vacant", "Improved", "Where the effect is", "Sales (n)"]
    assert dialog.table.item(0, 0).text() == "size  (also size_gis)"
    assert dialog.table.item(0, 1).text() == f"{signals[0].vacant.strength:.2f}"
    assert dialog.table.item(0, 3).text() == describe_where(signals[0])
    dialog._use()
    assert dialog.chosen == signals[0].field
    dialog.deleteLater()


# --- A region at once ---------------------------------------------------------------------------------------


@pytest.fixture
def region(tmp_path) -> Session:
    """Two neighborhoods at very different levels. Inside each, land is worth more with size, and
    the east half of the map sells for more than the tables give it."""
    from land_painter.data.config import ColumnRef as Ref

    n = 120
    rng = np.random.default_rng(7)
    gdf = synthetic.make_parcels(n)
    east = gdf.geometry.centroid.x.to_numpy() > np.median(gdf.geometry.centroid.x.to_numpy())
    size = rng.uniform(1.0, 9.0, n).round(2)
    dear = np.arange(n) % 2 == 1  # every other parcel is in the dear neighborhood
    gdf["size"], gdf["nbhd"] = size, np.where(dear, "DEAR", "CHEAP")
    gdf["hood_code"] = np.where(dear, 7.0, 3.0)  # differs between the neighborhoods and nowhere inside them
    parcels = tmp_path / "parcels.parquet"
    gdf.to_parquet(parcels)
    land = np.where(dear, 60_000, 10_000) * (1 + 0.3 * size) * np.where(east, 1.5, 1.0) * rng.normal(1, 0.03, n)
    rows = ["key,price,date,vacant"] + [f"P{i},{land[i]:.2f},2024-01-01,Y" for i in range(n)]
    sales = tmp_path / "sales.csv"
    sales.write_text("\n".join(rows) + "\n")
    config = parcel_only_config(inspect(parcels))
    p = config.parcel_file
    config.files.append(FileSpec(str(sales), [ROLE_SALES]))
    config.sales = SalesMapping("key", "price", "date", "vacant", ["Y"])
    config.neighborhood = Ref(p, "nbhd")
    config.characteristic_kinds = {f"{p}::size": CONTINUOUS, f"{p}::hood_code": CONTINUOUS}
    session = Session.new(build_dataset(config))  # CHEAP is 1, DEAR is 2
    session.set_land_table(1, LandTable(LOT, FlatRate(25_000.0)))
    session.set_land_table(2, LandTable(LOT, FlatRate(150_000.0)))
    session.east = east
    return session


def test_a_region_is_ranked_on_what_differs_inside_its_neighborhoods(region):
    from land_painter.metrics import pooled_residual_signal

    signals = pooled_residual_signal(region, [1, 2])
    by_label = {s.label: s for s in signals}
    assert signals[0].label == "size" and signals[0].n == 120 and signals[0].direction == -1
    # The code tells the neighborhoods apart and nothing else. With each level taken out it explains nothing.
    assert "hood_code" not in by_label or by_label["hood_code"].strength < 0.1
    # One neighborhood alone gives much the same answer for size: the pooling adds sales, not a new question.
    alone = residual_signal(region, np.flatnonzero(region.neighborhoods.assignment == 1),
                            region.neighborhoods.neighborhoods[1].table)
    assert alone[0].label == "size" and alone[0].n == 60
    assert pooled_residual_signal(region, []) == [] and pooled_residual_signal(region, [0]) == []


def test_the_ranking_and_clustering_tools_take_a_set(region):
    from land_painter.mcp import tools
    from land_painter.mcp.server import ToolError
    from land_painter.mcp.tools import Context
    from land_painter.spatial import residual_autocorrelation

    def run(tool, **arguments):
        return tools.call(tools.spec(tool), Context(region), arguments)

    ranked = run("rank_adjustment_candidates", neighborhoods=[1, 2])
    assert (ranked["scope"], ranked["neighborhoods"], ranked["basis"]) == (None, 2, "vacant")
    assert ranked["candidates"][0]["label"] == "size" and ranked["candidates"][0]["sales"] == 120
    assert run("rank_adjustment_candidates", neighborhoods=[0], include_children=True)["neighborhoods"] == 3
    one = run("rank_adjustment_candidates", neighborhood=1)
    assert one["scope"] == {"id": 1, "name": "CHEAP"} and one["neighborhoods"] == 1
    with pytest.raises(ToolError, match="neighborhood or neighborhoods, not both"):
        run("rank_adjustment_candidates", neighborhood=1, neighborhoods=[2])
    with pytest.raises(ToolError, match="Give neighborhood .one id. or neighborhoods"):
        run("rank_adjustment_candidates")
    with pytest.raises(ToolError, match="table is for one neighborhood"):
        run("rank_adjustment_candidates", neighborhoods=[1, 2], table={"unit": "Lot", "rate": {"rate": 1}})

    # Clustering over the region: the east half sells high in both neighborhoods, across their boundary.
    mask = np.isin(region.neighborhoods.assignment, [1, 2])
    expected = residual_autocorrelation(region, mask, by_neighborhood=True)
    result = run("get_spatial_clustering", neighborhoods=[1, 2])
    assert (result["scope"], result["neighborhoods"], result["sales"]) == (None, 2, 120)
    assert result["all_pairs"]["rho"] == expected.all_pairs.rho and result["highlighted"] is True
    assert result["all_pairs"]["rho"] > 0.3
    # Without taking each level out, the two neighborhoods' levels would be what "clusters".
    assert residual_autocorrelation(region, mask).all_pairs.rho != expected.all_pairs.rho
    # And it says where: the sales whose surroundings run lowest are in the east, where land sells above the table.
    where = result["where"]
    assert len(where) == 10 and where[0]["nearby_ratio"] > 1 > where[-1]["nearby_ratio"]
    keys = region.layer.keys.tolist()
    assert all(region.east[keys.index(w["key"])] for w in where[5:])
    assert not any(region.east[keys.index(w["key"])] for w in where[:5])
    assert {w["neighborhood"]["name"] for w in where} <= {"CHEAP", "DEAR"}
    single = run("get_spatial_clustering", neighborhood=1)
    assert single["scope"] == {"id": 1, "name": "CHEAP"} and single["sales"] == 60
    quiet = run("get_spatial_clustering", neighborhood=0)
    assert quiet["defined"] is False and quiet["where"] == []  # where is given only for a significant result
