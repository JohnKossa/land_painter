"""Marginal rate tables: the rate model, its storage, and what the rest of the app makes of one."""

import json

import numpy as np
import pytest
from mcp_fixtures import lake_table, rich_session

from land_painter.export import land_table_tables, parcel_table
from land_painter.land_table import FlatRate, LandTable, MarginalRate, evaluate
from land_painter.mcp import serialize, tools, validate
from land_painter.mcp.server import ToolError
from land_painter.mcp.tools import Context
from land_painter.metrics import compute, improved_land_ratios, preview, ratio_studies, solve_rate
from land_painter.session import Session

A, B = 1, 2
CURVE = MarginalRate((4.0, 1.5, 0.4), (10_000, 40_000))


def test_rates_apply_only_to_the_units_in_their_stretch():
    units = np.array([0.0, 5_000, 10_000, 25_000, 40_000, 100_000])
    #                      first 10,000 at $4   next 30,000 at $1.50      the rest at $0.40
    expected = [0.0, 20_000, 40_000, 40_000 + 15_000 * 1.5, 85_000, 85_000 + 60_000 * 0.4]
    np.testing.assert_allclose(CURVE.value(units), expected)
    # Continuous: no jump on either side of a breakpoint.
    np.testing.assert_allclose(CURVE.value(np.array([9_999.999, 10_000.001])), [40_000, 40_000], atol=0.01)
    assert np.isnan(CURVE.value(np.array([np.nan]))[0])  # missing units give no value, as with a flat rate


def test_no_breakpoints_is_a_flat_rate_and_the_intercept_is_where_every_parcel_starts():
    units = np.array([0.0, 1.0, 12_345.0])
    np.testing.assert_allclose(MarginalRate((2.5,)).value(units), FlatRate(2.5).value(units))
    with_site_value = MarginalRate((4.0, 1.5, 0.4), (10_000, 40_000), 15_000)
    np.testing.assert_allclose(with_site_value.value(units), CURVE.value(units) + 15_000)
    assert MarginalRate().value(np.array([7.0]))[0] == 0 and MarginalRate().intercept == 0  # the default


def test_the_curve_as_corners():
    assert CURVE.points() == [(0.0, 0.0), (10_000.0, 40_000.0), (40_000.0, 85_000.0)]
    assert MarginalRate.from_points(CURVE.points(), 0.4) == CURVE
    # The editor moves a corner: only the rates on either side of it change.
    moved = MarginalRate.from_points([(0, 5_000), (10_000, 45_000), (40_000, 85_000)], 0.4)
    assert moved.intercept == 5_000 and moved.rates == (4.0, pytest.approx(40_000 / 30_000), 0.4)
    with pytest.raises(ValueError, match="first point must be at size 0"):
        MarginalRate.from_points([(5.0, 1.0)], 1.0)


def test_level_and_flattening():
    doubled = MarginalRate((4.0, 1.5, 0.4), (10_000, 40_000), 1_000).scaled(2)
    assert doubled == MarginalRate((8.0, 3.0, 0.8), (10_000, 40_000), 2_000)  # the same shape, another level
    units = np.array([3_000.0, 30_000, 90_000])
    np.testing.assert_allclose(CURVE.scaled(1.1).value(units), 1.1 * CURVE.value(units))
    assert FlatRate(2.0).scaled(1.5) == FlatRate(3.0)
    assert CURVE.average_rate() == 85_000 / 40_000  # from the low point to the last corner
    assert MarginalRate((4.0, 1.5, 0.4), (10_000, 40_000), 9_999).average_rate() == 85_000 / 40_000
    assert MarginalRate((3.0,)).average_rate() == 3.0


@pytest.mark.parametrize("rates, breakpoints, message", [
    ((1.0, 2.0), (), "one more rate"), ((1.0,), (5.0,), "one more rate"),
    ((1.0, 2.0, 3.0), (10.0, 10.0), "each larger"), ((1.0, 2.0, 3.0), (10.0, 5.0), "each larger"),
    ((1.0, 2.0), (0.0,), "above 0"),
])
def test_a_table_that_makes_no_sense_is_refused(rates, breakpoints, message):
    with pytest.raises(ValueError, match=message):
        MarginalRate(rates, breakpoints)


def test_it_is_stored_and_read_back():
    table = LandTable("Area", MarginalRate((4, 1.5, 0.4), [10_000, 40_000], 2_500))
    stored = json.loads(json.dumps(table.to_dict()))
    assert stored["rate"] == {"type": "marginal", "rates": [4.0, 1.5, 0.4], "breakpoints": [10_000.0, 40_000.0],
                              "intercept": 2_500.0}
    assert LandTable.from_dict(stored) == table
    del stored["rate"]["intercept"]
    assert LandTable.from_dict(stored).rate.intercept == 0


def test_adjustments_apply_to_the_curve_s_value(tmp_path):
    session = rich_session(tmp_path)
    flat, lake = lake_table(session, 2.0), session.dataset.characteristic(
        f"{session.dataset.config.parcel_file}::view") == "LAKE"
    table = LandTable("Area", MarginalRate((2.0, 1.0), (8_000,), 500.0), flat.adjustments)  # the lake at ×1.2
    parcels = np.arange(80)
    area = session.dataset.unit_values("Area")[parcels]
    base = 500 + np.where(area <= 8_000, 2.0 * area, 16_000 + (area - 8_000))
    np.testing.assert_allclose(evaluate(table, area, session.dataset.characteristic, parcels),
                               base * np.where(lake[:80], 1.2, 1.0))


def test_a_session_with_a_marginal_table_saves_reopens_and_undoes(tmp_path):
    session = rich_session(tmp_path)
    flat = session.neighborhoods.neighborhoods[A].table
    table = LandTable("Area", MarginalRate((3.0, 1.0), (8_000,)), flat.adjustments)
    assert session.set_land_table(A, table)
    values = session.land_values.copy()
    assert compute(session, session.neighborhoods.assignment == A, "Area").ratio.n == 40  # the metrics run on it
    path = tmp_path / "curve.lpsession"
    session.save_as(path)
    session.journal.conn.close()
    reopened = Session.open(path)
    assert reopened.neighborhoods.neighborhoods[A].table == table
    np.testing.assert_allclose(reopened.land_values, values, equal_nan=True)
    reopened.undo()
    assert reopened.neighborhoods.neighborhoods[A].table == flat
    reopened.journal.conn.close()


# --- In the tools ----------------------------------------------------------------------------------------

CURVE_JSON = {"type": "marginal", "rates": [3.0, 1.0], "breakpoints": [8_000]}
SHAPE = MarginalRate((3.0, 1.0), (8_000,))


@pytest.fixture
def session(tmp_path):
    return rich_session(tmp_path)


def run(session, tool, /, access=tools.READ_ONLY, **arguments):
    if access == tools.FULL:
        arguments.setdefault("session", 1)
    return tools.call(tools.spec(tool), Context(session, access=access, client="Test Model"), arguments)


def test_a_marginal_table_reads_as_it_is_written(session):
    table = LandTable("Area", SHAPE, lake_table(session).adjustments)
    session.set_land_table(A, table)
    shown = run(session, "get_neighborhood", neighborhood=A)["land_table"]
    assert shown["rate"] == {"type": "marginal", "rates": [3.0, 1.0], "breakpoints": [8_000.0], "intercept": 0.0}
    assert validate.land_table(session.dataset, shown) == table  # what a tool returns can be sent straight back
    for name, key in (("list_neighborhoods", "neighborhoods"), ("list_neighborhood_metrics", "rows")):
        rows = run(session, name)[key]
        assert rows[A]["rate"] is None and rows[A]["rate_model"] == "marginal"
        assert "rate_model" not in rows[B] and "rate_model" not in rows[0]  # said only where it explains a null
    assert run(session, "get_parcel", key="P0")["valuation"]["rate"] is None
    assert run(session, "get_metrics", neighborhood=A)["metrics"]["has_land_table"] is True
    assert "marginal rate table" in tools.INSTRUCTIONS and "breakpoints" in tools.INSTRUCTIONS


def test_validation_of_a_marginal_rate(session):
    def read(rate, unit="Area"):
        return validate.land_table(session.dataset, {"unit": unit, "rate": rate})

    assert read(CURVE_JSON).rate == SHAPE
    assert read({"rates": [3, 1], "breakpoints": [8000], "intercept": 500}).rate == MarginalRate((3, 1), (8000,), 500)
    assert read({"type": "marginal", "rates": [2.5]}).rate == MarginalRate((2.5,))  # no breakpoints: one rate
    for rate, message in [
        ({"type": "marginal", "rates": [3, 1, 0.5], "breakpoints": [8000]}, "one more entry than rate.breakpoints"),
        ({"type": "marginal", "rates": [3, 1], "breakpoints": [8000, 9000]}, "got 2 rates for 2 breakpoints"),
        ({"type": "marginal", "rates": [3, 1, 2], "breakpoints": [9000, 8000]}, "above 0 and ascending"),
        ({"type": "marginal", "rates": [3, 1], "breakpoints": [0]}, "above 0 and ascending"),
        ({"type": "marginal", "rates": [3, -1], "breakpoints": [8000]}, "rate.rates must be a list of numbers, 0"),
        ({"type": "marginal", "breakpoints": [8000]}, "rate.rates must be a list"),
        ({"type": "marginal", "rates": [3, 1], "breakpoints": "8000"}, "rate.breakpoints must be a list"),
        ({"type": "marginal", "rates": [3, 1], "breakpoints": [8000], "intercept": -1}, "rate.intercept must be"),
        ({"type": "marginal", "rates": [3, 1], "breakpoints": [8000], "rate": 2}, "Unknown key(s) in a marginal"),
        ({"type": "marginal", "rates": [1] * 14, "breakpoints": list(range(1, 14))}, "at most 12 breakpoints"),
    ]:
        with pytest.raises(validate.TableError, match=message.replace("(", ".").replace(")", ".")):
            read(rate)
    with pytest.raises(validate.TableError, match="every parcel is 1 Lot"):
        read(CURVE_JSON, unit="Lot")
    with pytest.raises(validate.TableError) as both:  # every problem at once, as for the rest of a table
        read({"type": "marginal", "rates": [], "breakpoints": [5, 4], "intercept": "x"})
    assert len(both.value.messages) == 3


def test_a_model_previews_and_applies_a_marginal_table(session):
    jsonschema = pytest.importorskip("jsonschema")
    table = {"unit": "Area", "rate": CURVE_JSON, "adjustments": []}
    jsonschema.validate(table, tools.spec("preview_land_table").input_schema["properties"]["table"])
    expected = preview(session, A, LandTable("Area", SHAPE))
    previewed = run(session, "preview_land_table", neighborhood=A, table=table)
    assert previewed["valid"] and previewed["table"]["rate"]["type"] == "marginal"
    assert previewed["metrics"]["ratio_study"]["land_tables"]["median"] == expected.metrics.ratio.median
    result = run(session, "set_land_table", access=tools.FULL, neighborhood=A, table=table, rationale="A size curve")
    assert result["changed"] and session.neighborhoods.neighborhoods[A].table == LandTable("Area", SHAPE)
    assert result["table_hash"] == serialize.table_hash(LandTable("Area", SHAPE))
    assert session.undo_label() == "Edit Land Table (Test Model)"


def test_a_batch_names_the_curve_once_and_gives_each_neighborhood_a_level(session):
    tables = {"curve": {"unit": "Area", "rate": CURVE_JSON}}
    edits = [{"neighborhood": A, "table": "curve", "scale": 0.9}, {"neighborhood": B, "table": "curve"}]
    previewed = run(session, "preview_land_tables", tables=tables, edits=edits, show="all")
    assert previewed["valid"] and previewed["changed"] == 2
    run(session, "set_land_tables", access=tools.FULL, tables=tables, edits=edits, rationale="One shape, two levels")
    hoods = session.neighborhoods.neighborhoods
    assert hoods[A].table == LandTable("Area", SHAPE.scaled(0.9)) and hoods[B].table == LandTable("Area", SHAPE)
    assert session.undo_label() == "Edit 2 Land Tables (Test Model)"

    # Re-levelling: a scale and no table keeps each neighborhood's own curve, and its shape.
    run(session, "set_land_tables", access=tools.FULL, rationale="Up 10%",
        edits=[{"neighborhood": A, "scale": 1.1}, {"neighborhood": B, "scale": 1.1}])
    assert hoods[A].table.rate == SHAPE.scaled(0.9).scaled(1.1) and hoods[B].table.rate == SHAPE.scaled(1.1)
    assert hoods[B].table.rate.breakpoints == (8_000.0,)
    # A scale works on a flat rate too.
    session.set_land_table(B, LandTable("Area", FlatRate(2.0)))
    run(session, "set_land_tables", access=tools.FULL, rationale="Up 5%", edits=[{"neighborhood": B, "scale": 1.05}])
    assert hoods[B].table.rate == FlatRate(2.0 * 1.05)


def test_batch_mistakes_with_a_marginal_rate(session):
    session.set_land_table(A, LandTable("Area", SHAPE))
    before = session.neighborhoods.neighborhoods[A].table
    tables = {"curve": {"unit": "Area", "rate": CURVE_JSON}, "bare": {"unit": "Area"}}
    wrong = run(session, "preview_land_tables", tables=tables, edits=[
        {"neighborhood": A, "rate": 2.0},  # a single rate would replace the curve it has
        {"neighborhood": B, "table": "curve", "rate": 2.0},  # and the named one
    ])
    text = " | ".join(wrong["errors"])
    assert not wrong["valid"] and len(wrong["errors"]) == 2
    assert "its land table has a marginal rate, which a single rate would replace. Give scale" in text
    assert 'table "curve" has a marginal rate, which a single rate would replace. Give scale' in text
    for edit_, message in [
        ({"neighborhood": B, "table": "curve", "rate": 2.0, "scale": 1.1}, "give rate or scale, not both"),
        ({"neighborhood": B, "table": "curve", "scale": 0}, "scale must be a number above 0"),
        ({"neighborhood": B, "table": "bare", "scale": 1.1}, "a scale needs a rate to multiply"),
        ({"neighborhood": B, "table": None, "scale": 1.1}, "a rate needs a table"),
        ({"neighborhood": B, "scale": 1.1}, "it has no land table to keep"),
    ]:
        result = run(session, "preview_land_tables", tables=tables, edits=[edit_])
        assert not result["valid"] and message in result["errors"][0], message
    with pytest.raises(ToolError, match="Nothing was changed: .*which a single rate would replace"):
        run(session, "set_land_tables", access=tools.FULL, rationale="Re-level", edits=[{"neighborhood": A, "rate": 2}])
    assert session.neighborhoods.neighborhoods[A].table == before


def test_solve_rate_solves_a_curve_s_level(session):
    model = session.neighborhoods
    mask = model.assignment == A
    table = LandTable("Area", SHAPE, lake_table(session).adjustments)
    on_vacant, on_improved = solve_rate(session, A, table)
    land = preview(session, A, LandTable("Area", SHAPE.scaled(on_vacant.rate), table.adjustments)).land
    assert ratio_studies(session, mask, land)[0].median == pytest.approx(1.0, abs=1e-9)
    land = preview(session, A, LandTable("Area", SHAPE.scaled(on_improved.rate), table.adjustments)).land
    assert float(np.median(improved_land_ratios(session, mask, land))) == pytest.approx(1.0, abs=1e-9)

    result = run(session, "solve_rate", neighborhood=A, table={"unit": "Area", "rate": CURVE_JSON,
                                                              "adjustments": []})
    assert result["solves"] == "scale" and result["vacant"]["rate"] is None
    assert result["vacant"]["scale"] == solve_rate(session, A, LandTable("Area", SHAPE))[0].rate
    assert result["vacant"]["at_this_rate"]["vacant"]["median"] == 1.0
    # The applied table is the default: once a curve is applied, its level is what is solved.
    session.set_land_table(A, table)
    applied = run(session, "solve_rate", neighborhood=A)
    assert applied["solves"] == "scale" and applied["vacant"]["scale"] == on_vacant.rate
    assert applied["current_rate"] is None
    # And a flat rate is still solved as a rate.
    flat = run(session, "solve_rate", neighborhood=A, table={"unit": "Area"})
    assert flat["solves"] == "rate" and flat["vacant"]["scale"] is None and flat["vacant"]["rate"] > 0


def test_the_export_writes_the_curve_out(session):
    session.set_land_table(A, LandTable("Area", SHAPE))
    session.set_land_table(B, LandTable("Area", FlatRate(2.0)))
    tables, _ = land_table_tables(session)
    by_name = {row["neighborhood"]: row for row in tables.iter_rows(named=True)}
    assert by_name["A"]["rate_model"] == "marginal" and by_name["A"]["rate"] is None
    assert json.loads(by_name["A"]["rate_table"]) == {"rates": [3.0, 1.0], "breakpoints": [8000.0], "intercept": 0.0}
    assert by_name["B"]["rate"] == 2.0 and by_name["B"]["rate_table"] is None
    values = parcel_table(session)
    assert values["rate"][0] is None and values["rate"][100] == 2.0  # no single rate per parcel under a curve
    assert values["base_value"][0] == pytest.approx(float(SHAPE.value(session.dataset.unit_values("Area")[:1])[0]))
