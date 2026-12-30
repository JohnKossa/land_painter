"""Check against market: the reading, the minimum, and whose sales are used, in the app and the tool."""

import os

import numpy as np
import pytest
from mcp_fixtures import age_key, lake_table, rich_session

from land_painter.allocation import MIN_SIDE, amenity_allocation, verdict
from land_painter.land_table import IN, Adjustment, Condition, Filter, FlatRate, LandTable
from land_painter.mcp import tools
from land_painter.mcp.server import ToolError
from land_painter.mcp.tools import Context

A, B = 1, 2
LAKE = {"terms": [{"field": "view", "op": "in", "values": ["LAKE"]}]}


@pytest.fixture
def session(tmp_path):
    """A (with a child holding its first 40 parcels) and B, all with a land table."""
    session = rich_session(tmp_path)
    session.set_land_table(B, LandTable("Area", FlatRate(2.0)))
    session.create_neighborhood(A, np.arange(0, 40))
    return session


CHILD = 3


def run(session, **arguments):
    return tools.call(tools.spec("check_land_building_allocation"), Context(session), arguments)


def check(session, mask, condition=None):
    condition = condition or lake_table(session).adjustments[0].condition
    area = session.dataset.unit_values("Area")
    return amenity_allocation(session, condition, mask, {"Area": area}, quantity=area)


def test_the_reading_says_what_to_take_from_it(session):
    r = check(session, np.ones(120, dtype=bool))
    text = verdict(r)
    if r.market_distinguishable:
        assert text.startswith("Buyers pay about ") and f"books {r.assessed_over_market:.0%}" in text
    else:
        assert "can't be told from zero" in text and r.assessed_over_market is None
    assert r.market.low < r.market.percent < r.market.high


def test_no_premium_from_a_handful_of_sales(session):
    ages = session.dataset.characteristic(age_key(session))[1::2]
    oldest = np.unique(ages)[-2]
    few = int((ages > oldest).sum())
    assert 1 <= few < MIN_SIDE
    thin = check(session, np.ones(120, dtype=bool), Filter.of(Condition(age_key(session), ">", float(oldest))))
    assert thin.market is None and thin.land is None and thin.n_amenity == few
    assert f"have the amenity ({few})" in thin.problem and "needs 5 with and 5 without" in thin.problem
    assert verdict(thin).startswith("No estimate. Too few of the 60 improved sales")
    most = check(session, np.ones(120, dtype=bool), Filter.of(Condition(age_key(session), "<=", float(oldest))))
    assert f"lack it ({few})" in most.problem


def test_the_tool_takes_a_scope_or_a_named_set(session):
    everything = run(session, neighborhood=CHILD, condition=LAKE)
    assert (everything["sales_scope"], everything["sales"], everything["neighborhoods"]) == ("all", 60, 3)
    assert next(iter(everything)) == "verdict"  # the reading comes first
    around = run(session, neighborhood=CHILD, condition=LAKE, scope="parent")  # A and what is under it
    assert (around["sales_scope"], around["sales"], around["neighborhoods"]) == ("parent", 40, 2)
    alone = run(session, neighborhood=CHILD, condition=LAKE, scope="neighborhood")
    assert (alone["sales"], alone["sales_with_amenity"], alone["neighborhoods"]) == (20, 5, 1)
    named = run(session, neighborhood=CHILD, condition=LAKE, neighborhoods=[CHILD, B])  # the ones that are alike
    assert (named["sales_scope"], named["sales"], named["neighborhoods"]) == ("neighborhoods", 40, 2)
    expected = check(session, np.isin(session.neighborhoods.assignment, [CHILD, B]))
    assert named["market"]["percent"] == expected.market.percent and named["verdict"] == verdict(expected)

    with pytest.raises(ToolError, match="scope or neighborhoods, not both"):
        run(session, neighborhood=CHILD, condition=LAKE, scope="all", neighborhoods=[B])
    with pytest.raises(ToolError, match="no neighborhood 9"):
        run(session, neighborhood=CHILD, condition=LAKE, neighborhoods=[9])
    with pytest.raises(ToolError, match="root neighborhood has no parent"):
        run(session, neighborhood=0, condition=LAKE, scope="parent")
    spec = tools.spec("check_land_building_allocation")
    assert "not a check of whether an adjustment is the right size" in spec.description
    assert not any(s.name == "check_adjustment_against_market" for s in tools.SPECS)


@pytest.fixture(scope="module")
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def test_the_dialog_reads_the_same_and_has_the_middle_scope(qapp, session, monkeypatch):
    from land_painter.ui.amenity_check import ALL, PARENT, AmenityCheckDialog

    monkeypatch.setattr(AmenityCheckDialog, "remembered_scope", ALL)
    monkeypatch.setattr(AmenityCheckDialog, "remembered_controls", None)
    draft = session.neighborhoods.neighborhoods[CHILD].table
    dialog = AmenityCheckDialog(session, CHILD, draft, draft.adjustments[0], "Lake")
    assert dialog.all_scope.isChecked() and dialog.parent_scope.isEnabled()
    assert dialog.parent_scope.text() == "A and everything under it"

    dialog.parent_scope.setChecked(True)
    dialog._run()
    expected = check(session, session.neighborhoods.subtree_mask(A)[session.neighborhoods.assignment])
    summary = dialog.summary.text()
    assert summary.startswith("<b><span") and verdict(expected) in summary.split("<br>")[0]
    assert "40 improved sales (10 with the amenity) across 2 neighborhoods" in summary
    assert AmenityCheckDialog.remembered_scope == PARENT
    if not expected.market_distinguishable:
        assert "of the market premium" not in dialog.reading.text()  # no share of a premium that may be nothing
    again = AmenityCheckDialog(session, CHILD, draft, draft.adjustments[0], "Lake")
    assert again.parent_scope.isChecked()  # remembered for the next one
    again.deleteLater()

    # Too few sales with the amenity: no estimate, said in the same words as the tool's.
    ages = session.dataset.characteristic(age_key(session))[1:40:2]
    oldest = float(np.unique(ages)[-2])
    rare = Adjustment(Filter.of(Condition(age_key(session), ">", oldest)), "multiply", 1.1, "Old")
    thin = AmenityCheckDialog(session, CHILD, draft, rare, "Old")
    thin.one_scope.setChecked(True)
    thin._run()
    assert "No estimate. Too few of the 20 improved sales have the amenity" in thin.summary.text()
    assert thin.table.item(0, 1).text() == "—"
    thin.deleteLater()

    # The root has no parent, and a remembered scope it can't use falls back to all.
    monkeypatch.setattr(AmenityCheckDialog, "remembered_scope", PARENT)
    root = AmenityCheckDialog(session, 0, LandTable("Area", FlatRate(2.0), draft.adjustments),
                              draft.adjustments[0], "Lake")
    assert not root.parent_scope.isEnabled() and root.all_scope.isChecked()
    root.deleteLater()
    dialog.deleteLater()
    assert IN  # (the fixture's lake condition is an "in" filter)
