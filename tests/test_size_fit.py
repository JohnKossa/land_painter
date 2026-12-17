"""Fitting a marginal rate table to sales and to the roll."""

import numpy as np
import pytest
from mcp_fixtures import lake_table, rich_session

from land_painter.land_table import FlatRate, LandTable, MarginalRate
from land_painter.size_fit import (
    MAX_BREAKPOINTS,
    candidate_breakpoints,
    evidence,
    fit_curve,
    fit_market,
    nnls,
    roll_base_values,
)

A, B = 1, 2
TRUE = MarginalRate((4.0, 1.5, 0.4), (10_000, 40_000))


def points(n=400, noise=0.0, seed=0, low=2_000, high=120_000):
    rng = np.random.default_rng(seed)
    units = np.exp(rng.uniform(np.log(low), np.log(high), n))
    return units, TRUE.value(units) * np.exp(rng.normal(0, noise, n))


def test_nnls_matches_least_squares_when_nothing_is_negative_and_clamps_when_something_is():
    rng = np.random.default_rng(0)
    a = rng.uniform(0, 1, (50, 3))
    np.testing.assert_allclose(nnls(a, a @ np.array([2.0, 0.5, 1.0])), [2.0, 0.5, 1.0], atol=1e-8)
    clamped = nnls(a, a @ np.array([2.0, -1.0, 1.0]))
    assert clamped[1] == 0 and (clamped >= 0).all()
    assert (nnls(a, -np.ones(50)) == 0).all()  # nothing of 0 or more does better than nothing


def test_a_curve_is_recovered_from_points_on_it():
    units, value = points()
    fit = fit_curve(units, value, breakpoints=2)
    check = np.array([3_000.0, 8_000, 20_000, 60_000, 100_000])
    np.testing.assert_allclose(fit.rate.value(check), TRUE.value(check), rtol=0.03)  # breakpoints are round guesses
    assert len(fit.rate.breakpoints) == 2 and fit.rate.intercept == 0
    assert fit.n == 400 and fit.left_out == 0 and fit.cod < 2 and fit.flat_cod > 20  # what the curve buys
    assert all(a >= b for a, b in zip(fit.rate.rates, fit.rate.rates[1:]))  # rates never rise with size
    assert all(b == float(f"{b:.2g}") for b in fit.rate.breakpoints)  # at round sizes


def test_more_breakpoints_fit_no_worse_and_none_is_one_rate():
    units, value = points(noise=0.1)
    losses = [fit_curve(units, value, breakpoints=k).cod for k in range(MAX_BREAKPOINTS + 1)]
    assert losses[0] > losses[1] > losses[2] and losses[4] <= losses[2] + 0.5
    flat = fit_curve(units, value, breakpoints=0)
    assert flat.rate.breakpoints == () and flat.rate.rates[0] == pytest.approx(flat.flat_rate)
    assert flat.cod == pytest.approx(flat.flat_cod)
    with pytest.raises(ValueError, match="breakpoints must be from 0 to 4"):
        fit_curve(units, value, breakpoints=5)


def test_outliers_are_left_out_and_noise_does_not_bend_the_curve_upward():
    units, value = points(noise=0.08, seed=3)
    value[:6] *= 6  # six sales at six times the market
    fit = fit_curve(units, value, breakpoints=2)
    assert 6 <= fit.left_out <= 12 and fit.n == 400 - fit.left_out
    check = np.array([5_000.0, 30_000, 90_000])
    np.testing.assert_allclose(fit.rate.value(check), TRUE.value(check), rtol=0.08)
    # Value per unit that rises with size can't be followed: the best that never rises is one rate.
    rising = fit_curve(units, units ** 1.3, breakpoints=3)
    assert rising.rate.breakpoints == () and len(rising.rate.rates) == 1  # and no breakpoint that changes nothing


def test_an_intercept_is_fitted_only_when_asked_for():
    units, value = points()
    assert fit_curve(units, value + 20_000, breakpoints=2).rate.intercept == 0
    with_site = fit_curve(units, value + 20_000, breakpoints=2, intercept=True)
    assert with_site.rate.intercept == pytest.approx(20_000, rel=0.1) and with_site.cod < 2


def test_neighborhoods_share_a_shape_and_each_has_a_level():
    units, value = points(n=600, noise=0.05, seed=1)
    groups = np.arange(600) % 3
    true_levels = np.array([0.7, 1.0, 1.6])
    fit = fit_curve(units, value * true_levels[groups], breakpoints=2, groups=groups)
    assert fit.counts == {0: 200, 1: 200, 2: 200} or sum(fit.counts.values()) == fit.n
    assert fit.levels[1] == pytest.approx(1.0, rel=0.03)  # the middle level is 1
    assert fit.levels[0] == pytest.approx(0.7, rel=0.05) and fit.levels[2] == pytest.approx(1.6, rel=0.05)
    check = np.array([5_000.0, 30_000, 90_000])
    np.testing.assert_allclose(fit.rate.value(check), TRUE.value(check), rtol=0.06)  # not dragged up by the dear one
    pooled_blind = fit_curve(units, value * true_levels[groups], breakpoints=2)
    assert fit.cod < pooled_blind.cod / 2  # one level for all three fits far worse


def test_too_little_to_fit_is_said():
    assert "at least 5 points" in fit_curve(np.array([1.0, 2.0]), np.array([1.0, 2.0]))
    assert "at least 5 points" in fit_curve(np.arange(1.0, 9), -np.ones(8))  # no positive values
    assert "same size" in fit_curve(np.full(8, 5.0), np.arange(1.0, 9))
    sizes = np.array([1_234.0, 5_678, 9_876, 23_456, 54_321, 98_765])
    found = candidate_breakpoints(sizes)
    assert found == sorted(set(found)) and all(sizes.min() < b < sizes.max() for b in found)
    assert all(b == float(f"{b:.2g}") for b in found)  # round sizes, strictly inside the range
    few = fit_curve(np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]), np.array([2.0, 4.0, 6.0, 7.0, 8.0, 9.0]), breakpoints=4)
    assert len(few.rate.breakpoints) <= 4 and few.n == 6


# --- From a session's sales and roll ------------------------------------------------------------------


@pytest.fixture
def session(tmp_path):
    return rich_session(tmp_path)


def test_evidence_by_market(session):
    area = session.dataset.unit_values("Area")
    vacant = evidence(session, [A, B], "Area", "vacant")
    improved = evidence(session, [A, B], "Area", "improved")
    assert len(vacant[0]) == 60 and len(improved[0]) == 60
    assert set(vacant[2].tolist()) == {A, B} and int((vacant[2] == A).sum()) == 40
    price = session.dataset.sales["price"].to_numpy()
    assert vacant[0][0] == area[0] and vacant[1][0] == pytest.approx(price[0] / 1.2)  # A's lake ×1.2 divided out
    in_b = np.flatnonzero(vacant[2] == B)[0]
    assert vacant[1][in_b] == pytest.approx(price[80])  # B has no table, so nothing to take out

    units, value = roll_base_values(session, A, lake_table(session))
    roll = session.dataset.float_column("roll_land_value")
    assert len(units) == 80 and value[0] == pytest.approx(roll[0] / 1.2) and value[2] == pytest.approx(roll[2])
    by_roll = evidence(session, [A], "Area", "roll")
    assert len(by_roll[0]) == 80
    # The editor passes its draft: those adjustments are the ones taken out, not the applied table's.
    draft = evidence(session, [A], "Area", "vacant", LandTable("Area", FlatRate(2.0)))
    assert draft[1][0] == pytest.approx(price[0])
    with pytest.raises(ValueError):
        evidence(session, [A], "Area", "resale")


def test_each_market_is_fitted_on_its_own(session):
    # The fixture's land is worth $2 a unit, 30% more on the lake; the roll books $1.80 and 20%.
    vacant = fit_market(session, [A], "Area", "vacant", breakpoints=1)
    assert vacant.n == 40 and vacant.flat_rate == pytest.approx(2.0 * 1.3 / 1.2, rel=0.12)
    roll = fit_market(session, [A], "Area", "roll", breakpoints=1)
    assert roll.n == 80 and roll.flat_rate == pytest.approx(1.8, rel=1e-6) and roll.cod == pytest.approx(0, abs=1e-6)
    improved = fit_market(session, [A], "Area", "improved", breakpoints=1)
    assert improved.n == 40 and improved.flat_rate > vacant.flat_rate * 0.9
    both = fit_market(session, [A, B], "Area", "vacant", breakpoints=1)
    assert both.n + both.left_out == 60 and set(both.levels) == {A, B}
    assert "at least 5 points" in fit_market(session, [0], "Area", "vacant")  # nothing directly in the root


# --- The tool ---------------------------------------------------------------------------------------


def run(session, tool, /, **arguments):
    from land_painter.mcp import tools
    from land_painter.mcp.tools import Context

    return tools.call(tools.spec(tool), Context(session), arguments)


def test_fit_size_curve_tool(session):
    from land_painter.mcp import validate
    from land_painter.mcp.server import ToolError

    before = (session.revision, session.land_values.copy())
    result = run(session, "fit_size_curve", neighborhoods=[A], breakpoints=1)
    assert (result["neighborhoods"], result["unit"], result["breakpoints"]) == (1, "Area", 1)
    for market, n in (("vacant", 40), ("improved", 40), ("roll", 80)):
        expected = fit_market(session, [A], "Area", market, breakpoints=1)
        fit = result[market]
        assert fit["problem"] is None and fit["points"] + fit["left_out"] == n
        assert fit["rate"] == expected.rate.to_dict() and fit["flat_rate"] == expected.flat_rate
        assert fit["cod"] == round(expected.cod, 2) and fit["levels"] == []  # one neighborhood: no levels to give
        # What it returns is a rate a land table takes as it is.
        assert validate.land_table(session.dataset, {"unit": "Area", "rate": fit["rate"]}).rate == expected.rate
    assert session.revision == before[0]
    np.testing.assert_array_equal(session.land_values, before[1])

    # Several neighborhoods: one shape, and a scale for each that a batch edit takes.
    region = run(session, "fit_size_curve", neighborhoods=[A, B], breakpoints=1, market="vacant")
    assert region["improved"] is None and region["roll"] is None  # only the market asked for
    levels = region["vacant"]["levels"]
    assert [level["id"] for level in levels] == [A, B] and region["vacant"]["levels_total"] == 2  # most points first
    assert sum(level["points"] for level in levels) == region["vacant"]["points"]
    tables = {"curve": {"unit": "Area", "rate": region["vacant"]["rate"]}}
    edits = [{"neighborhood": level["id"], "table": "curve", "scale": level["scale"]} for level in levels]
    previewed = run(session, "preview_land_tables", tables=tables, edits=edits, show="all")
    assert previewed["valid"]
    medians = {n["id"]: n["median"] for n in previewed["neighborhoods"]}
    assert medians[B] == pytest.approx(1.0, abs=0.03)  # B has no adjustments: its level puts its median at 1
    assert run(session, "fit_size_curve", within=0, market="roll")["neighborhoods"] == 3

    with pytest.raises(ToolError, match="breakpoints must be from 0 to 4"):
        run(session, "fit_size_curve", neighborhoods=[A], breakpoints=9)
    with pytest.raises(ToolError, match="unit must be one of: Area"):
        run(session, "fit_size_curve", neighborhoods=[A], unit="Acres")
    with pytest.raises(ToolError, match="every parcel is 1 Lot"):
        run(session, "fit_size_curve", neighborhoods=[A], unit="Lot")
    with pytest.raises(ToolError, match="nothing to fit"):
        run(session, "fit_size_curve", name_contains="zzz")
    nothing = run(session, "fit_size_curve", neighborhoods=[0])
    assert "at least 5 points" in nothing["vacant"]["problem"] and nothing["vacant"]["rate"] is None


def test_thin_levels_are_called_out(session):
    from land_painter.sales import DISQUALIFIED

    session.set_sale_flags(np.arange(80, 116, 2), DISQUALIFIED)  # leaves B two vacant sales
    result = run(session, "fit_size_curve", neighborhoods=[A, B], breakpoints=1, market="vacant")
    assert {level["id"]: level["points"] for level in result["vacant"]["levels"]}[B] <= 2
    assert any("fewer than 5 points" in note and "region's level" in note for note in result["notes"])


# --- In the editor ----------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def qapp():
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def test_the_editor_fits_the_curve_to_a_market(qapp, session, monkeypatch):
    from land_painter import app

    monkeypatch.setattr(app, "_windows", [])
    window = app.MainWindow(session)
    app._windows.append(window)
    window._select(A)
    panel = window.land_panel
    panel.rate_model.setCurrentIndex(1)
    panel.breakpoints.setValue(1)
    assert panel.fit_note.isHidden() and len(panel.fit_button.menu().actions()) == 3

    panel._fit_curve("vacant")
    expected = fit_market(session, [A], "Area", "vacant", breakpoints=1, table=lake_table(session))
    sizes = np.array([4_000.0, 9_000, 14_000])
    np.testing.assert_allclose(panel.draft.rate.value(sizes), expected.rate.value(sizes), rtol=1e-9)
    assert panel.draft.rate.breakpoints == expected.rate.breakpoints and panel.curve.rate() == panel.draft.rate
    assert panel.dirty and session.neighborhoods.neighborhoods[A].table == lake_table(session)  # a draft, not applied
    note = panel.fit_note.text()
    assert not panel.fit_note.isHidden() and note.startswith(f"Fitted to {expected.n} vacant sales")
    assert f"COD of {expected.cod:.1f}" in note and "one rate of $" in note

    panel._fit_curve("roll")
    by_roll = fit_market(session, [A], "Area", "roll", breakpoints=1, table=lake_table(session)).rate
    np.testing.assert_allclose(panel.draft.rate.value(sizes), by_roll.value(sizes), rtol=1e-9)
    assert "parcels' roll values" in panel.fit_note.text()
    # The breakpoints entry can ask for more than the fit will try: it fits its most.
    panel.breakpoints.setValue(9)
    panel._fit_curve("improved")
    assert len(panel.draft.rate.breakpoints) <= 4 and "improved sales" in panel.fit_note.text()
    panel._revert()
    assert panel.fit_note.isHidden()

    # Nothing to fit is said, and the curve is left alone.
    window._select(0)
    panel.draft = LandTable("Area", MarginalRate((2.0,)))
    panel._show_draft()
    panel._fit_curve("vacant")
    assert panel.fit_note.text().startswith("No fit to the vacant sales: Needs at least 5 points")
    assert panel.draft.rate == MarginalRate((2.0,))
