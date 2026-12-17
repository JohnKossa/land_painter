"""The marginal rate editor: the figure with its draggable curve, and the land table panel around it."""

import os

import numpy as np
import pytest
from mcp_fixtures import lake_table, rich_session

from land_painter.land_table import LOT, FlatRate, LandTable, MarginalRate, evaluate
from land_painter.metrics import base_value_evidence

A, B = 1, 2
CURVE = MarginalRate((4.0, 1.5, 0.4), (10_000, 40_000))


@pytest.fixture(scope="module")
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


@pytest.fixture
def session(tmp_path):
    return rich_session(tmp_path)


@pytest.fixture
def window(qapp, session, monkeypatch):
    from land_painter import app

    monkeypatch.setattr(app, "_windows", [])
    window = app.MainWindow(session)
    app._windows.append(window)
    window._select(A)
    return window


# --- The rate model: adding and removing breakpoints ------------------------------------------------


def test_a_new_breakpoint_changes_no_value_until_it_is_moved():
    units = np.array([0.0, 3_000, 10_000, 22_000, 40_000, 90_000])
    for size in (5_000, 25_000, 60_000):
        added = CURVE.with_breakpoint(size)
        assert len(added.breakpoints) == 3 and size in added.breakpoints
        np.testing.assert_allclose(added.value(units), CURVE.value(units))
    assert MarginalRate((2.0,)).with_breakpoint(8_000) == MarginalRate((2.0, 2.0), (8_000,))
    with pytest.raises(ValueError, match="above 0 and not at an existing one"):
        CURVE.with_breakpoint(10_000)


def test_removing_a_breakpoint_leaves_the_other_corners_where_they_are():
    first_gone = CURVE.without_breakpoint(0)
    assert first_gone.points() == [(0.0, 0.0), (40_000.0, 85_000.0)] and first_gone.rates == (85_000 / 40_000, 0.4)
    last_gone = CURVE.without_breakpoint(1)
    assert last_gone == MarginalRate((4.0, 0.4), (10_000,))  # the last rate now starts a corner earlier
    assert MarginalRate((4.0, 0.4), (10_000,), 500).without_breakpoint(0) == MarginalRate((0.4,), (), 500)


# --- What the figure plots ----------------------------------------------------------------------------


def test_sales_are_drawn_as_the_base_value_they_imply(session):
    table = lake_table(session)  # Area at $2, the lake at ×1.2
    evidence = base_value_evidence(session, A, table)
    assert len(evidence.sale) == 80 and int(evidence.vacant.sum()) == 40
    sales = session.dataset.sales
    price = sales["price"].to_numpy()
    cost = session.dataset.float_column("depreciated_cost")
    area = session.dataset.unit_values("Area")
    by_sale = {int(s): (u, v) for s, u, v in zip(evidence.sale, evidence.units, evidence.value)}
    assert by_sale[0] == (area[0], pytest.approx(price[0] / 1.2))  # a vacant lake sale: the ×1.2 divided out
    assert by_sale[1] == (area[1], pytest.approx((price[1] - cost[1]) / 1.2))  # improved: price less cost
    assert by_sale[2] == (area[2], pytest.approx(price[2]))  # no adjustment matches: the price itself
    # An addition is taken off before the multipliers are divided out.
    from land_painter.land_table import ADD, IN, Adjustment, Condition

    lake = Condition(f"{session.dataset.config.parcel_file}::view", IN, values=("LAKE",))
    with_addition = LandTable("Area", FlatRate(2.0), (*table.adjustments, Adjustment(lake, ADD, 1_000.0)))
    assert base_value_evidence(session, A, with_addition).value[0] == pytest.approx((price[0] - 1_000) / 1.2)
    assert len(base_value_evidence(session, 0, table).sale) == 0  # nothing is directly in the root


# --- The figure ----------------------------------------------------------------------------------------


@pytest.fixture
def curve(qapp):
    from land_painter.ui.rate_curve import RateCurve

    widget = RateCurve()
    widget.resize(520, 260)
    widget.set_parcel_units(np.linspace(2_000, 60_000, 200))
    widget.set_rate(CURVE)
    return widget


def test_the_figure_holds_the_curve_as_its_corners(curve):
    assert curve.points() == CURVE.points() and curve.last_rate == 0.4 and curve.rate() == CURVE
    for log in (False, True):
        curve.set_log(log)
        size, value = curve.from_pixel(curve.to_pixel(25_000, 30_000))
        assert (size, value) == (pytest.approx(25_000), pytest.approx(30_000))
    curve.set_log(False)
    edge, value = curve.tail()
    assert edge > 40_000 and value == pytest.approx(85_000 + 0.4 * (edge - 40_000))


def test_a_moved_corner_moves_alone_and_stays_in_order(curve):
    from land_painter.ui.rate_curve import TAIL

    curve.move_point(1, 12_000, 50_000)
    assert curve.points() == [(0.0, 0.0), (12_000.0, 50_000.0), (40_000.0, 85_000.0)]
    assert curve.rate().rates == (pytest.approx(50_000 / 12_000), pytest.approx(35_000 / 28_000), 0.4)
    # It can't pass its neighbours, drop below the corner before it, or rise above the one after.
    curve.move_point(1, 90_000, 500_000)
    size, value = curve.points()[1]
    assert size < 40_000 and value == 85_000
    curve.move_point(1, -5, -5)
    size, value = curve.points()[1]
    assert 0 < size < 1 and value == 0
    curve.move_point(2, 1, 0)  # nor can the last corner cross back over it
    assert curve.points()[2][0] > curve.points()[1][0] and curve.points()[2][1] == 0
    assert all(rate >= 0 for rate in curve.rate().rates)

    curve.set_rate(CURVE)
    curve.move_point(0, 7_000, 5_000)  # the intercept only moves up and down
    assert curve.points()[0] == (0.0, 5_000.0)
    curve.move_point(0, 0, 999_999)
    assert curve.points()[0] == (0.0, 40_000.0)  # no higher than the first breakpoint's value
    curve.set_rate(CURVE)
    edge, value = curve.tail()
    curve.move_point(TAIL, 0, value + 0.6 * (edge - 40_000))  # the handle at the right edge sets the last rate
    assert curve.last_rate == pytest.approx(1.0) and curve.points() == CURVE.points()
    curve.move_point(TAIL, 0, 0)
    assert curve.last_rate == 0


def test_dragging_a_handle_with_the_mouse(curve):
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest

    edits, picks = [], []
    curve.edited.connect(lambda: edits.append(curve.rate()))
    curve.picked.connect(picks.append)
    start = curve.to_pixel(10_000, 40_000).toPoint()
    assert curve.handle_at(curve.to_pixel(10_000, 40_000)) == 1
    assert curve.handle_at(curve.to_pixel(25_000, 5_000)) is None

    QTest.mousePress(curve, Qt.MouseButton.LeftButton, pos=QPoint(start.x() + 40, start.y() + 60))  # empty space
    assert picks == [] and curve.selected is None
    QTest.mouseRelease(curve, Qt.MouseButton.LeftButton, pos=QPoint(start.x() + 40, start.y() + 60))

    target = QPoint(start.x() + 30, start.y() - 20)
    QTest.mousePress(curve, Qt.MouseButton.LeftButton, pos=start)
    QTest.mouseMove(curve, target)
    QTest.mouseRelease(curve, Qt.MouseButton.LeftButton, pos=target)
    assert picks == [1] and curve.selected == 1 and len(edits) >= 1
    size, value = curve.points()[1]
    assert size > 10_000 and value > 40_000
    assert (size, value) == (pytest.approx(curve.from_pixel(target)[0]), pytest.approx(curve.from_pixel(target)[1]))
    assert curve.points()[0] == (0.0, 0.0) and curve.points()[2] == (40_000.0, 85_000.0) and curve.last_rate == 0.4


def test_the_figure_paints_whatever_it_is_given(curve):
    from land_painter.ui.rate_curve import compact

    rng = np.random.default_rng(0)
    units = rng.uniform(1_000, 200_000, 60)
    curve.set_sales(units, CURVE.value(units) * rng.normal(1, 0.2, 60), np.arange(60) % 2 == 0)
    assert not curve.grab().isNull()
    assert curve.off_chart() > 0  # the chart runs to the 98th percentile; the rest is tallied, not hidden
    curve.set_markets(True, False)
    curve.set_log(True)
    curve.select(1)
    assert not curve.grab().isNull()
    curve.set_sales(np.zeros(0), np.zeros(0), np.zeros(0, dtype=bool))
    curve.set_parcel_units(np.zeros(0))
    curve.set_rate(MarginalRate())
    assert not curve.grab().isNull() and curve.off_chart() == 0
    assert (compact(85_000), compact(1_250_000), compact(4.5)) == ("85k", "1.25M", "4.5")


def test_a_new_breakpoint_is_suggested_in_the_widest_stretch(curve):
    curve.set_rate(MarginalRate((2.0,)))
    first = curve.suggest_breakpoint()
    assert 0 < first < curve.tail()[0]
    curve.set_rate(MarginalRate((2.0, 2.0), (first,)))
    second = curve.suggest_breakpoint()
    assert second != first and second > 0


# --- In the land table panel ---------------------------------------------------------------------------


def values_of(session, table):
    parcels = np.flatnonzero(session.neighborhoods.assignment == A)
    return evaluate(table, session.dataset.unit_values(table.unit)[parcels], session.dataset.characteristic, parcels)


def test_choosing_marginal_rate_changes_nothing_until_the_curve_is_edited(window, session):
    panel = window.land_panel
    flat = lake_table(session)
    assert panel.rate_model.currentData() == "flat" and panel.curve_box.isHidden()
    assert panel._form.isRowVisible(panel._rate_row)

    panel.rate_model.setCurrentIndex(1)
    assert panel.draft == LandTable("Area", MarginalRate((2.0,)), flat.adjustments)
    assert not panel.curve_box.isHidden() and not panel._form.isRowVisible(panel._rate_row)
    np.testing.assert_allclose(values_of(session, panel.draft), values_of(session, flat))
    assert len(panel.curve._units) == 80  # the neighborhood's sales are on the figure
    assert not panel.point_size.isEnabled() and "Touch a point" in panel.point_label.text()

    panel.breakpoints.setValue(2)  # added on the curve as it stands
    assert len(panel.draft.rate.breakpoints) == 2
    np.testing.assert_allclose(values_of(session, panel.draft), values_of(session, flat))
    # A curve means nothing for the Lot unit, and Lot is not on offer while there is one.
    assert not panel.unit.model().item(panel.unit.findText(LOT)).isEnabled()
    panel.rate_model.setCurrentIndex(0)
    assert panel.unit.model().item(panel.unit.findText(LOT)).isEnabled() and panel.curve_box.isHidden()


def test_a_touched_point_can_be_typed(window, session):
    from land_painter.ui.rate_curve import TAIL

    panel = window.land_panel
    panel.rate_model.setCurrentIndex(1)
    panel._set_curve(MarginalRate((3.0, 1.0), (8_000,)))
    panel.curve.select(1)
    panel.curve.picked.emit(1)  # as a press on the handle does
    assert (panel.point_size.value(), panel.point_value.value(), panel.point_rate.value()) == (8_000, 24_000, 3.0)
    assert "Breakpoint 1 of 1" in panel.point_label.text() and panel.point_size.isEnabled()

    panel.point_size.setValue(10_000)  # a clean number, without dragging to it
    panel.point_value.setValue(25_000)
    assert panel.draft.rate == MarginalRate((2.5, 1.0), (10_000,))
    panel.point_rate.setValue(2.0)  # or the stretch's rate: the value follows
    assert panel.draft.rate == MarginalRate((2.0, 1.0), (10_000,)) and panel.point_value.value() == 20_000
    assert panel.dirty and panel.apply_button.isEnabled()

    panel.curve.select(TAIL)
    panel.curve.picked.emit(TAIL)
    assert panel.point_rate.isEnabled() and not panel.point_size.isEnabled() and panel.point_rate.value() == 1.0
    panel.point_rate.setValue(0.25)
    assert panel.draft.rate == MarginalRate((2.0, 0.25), (10_000,))

    panel.curve.select(0)
    panel.curve.picked.emit(0)
    assert "intercept" in panel.point_label.text() and not panel.point_size.isEnabled()
    panel.point_value.setValue(1_500)
    assert panel.draft.rate.intercept == 1_500 and panel.draft.rate.points()[1] == (10_000.0, 20_000.0)
    assert "$1,500 to start" in panel.curve_note.text()


def test_dragging_updates_the_draft_and_previews_after_a_pause(window, session):
    panel = window.land_panel
    panel.rate_model.setCurrentIndex(1)
    panel._set_curve(MarginalRate((3.0, 1.0), (8_000,)))
    panel.curve.selected = 1
    panel.curve.move_point(1, 9_000, 30_000)
    panel.curve.edited.emit()  # what a mouse move does
    assert panel.draft.rate.points()[1] == (9_000.0, 30_000.0)
    assert panel._preview_timer.isActive()  # the costly preview waits for the drag to settle
    assert panel.point_size.value() == 9_000 and panel.point_value.value() == 30_000  # the boxes follow the drag
    panel._update_state()
    assert "Ratio study" in panel.draft_summary.text()


def test_breakpoints_are_removed_and_rates_scaled(window, session):
    panel = window.land_panel
    panel.rate_model.setCurrentIndex(1)
    panel._set_curve(MarginalRate((4.0, 1.5, 0.4), (6_000, 12_000), 500.0))
    panel.curve.select(1)
    panel.breakpoints.setValue(1)  # removes the selected one, not the last
    assert panel.draft.rate.breakpoints == (12_000,) and panel.curve.selected is None
    assert panel.draft.rate.points() == [(0.0, 500.0), (12_000.0, 33_500.0)]
    panel.breakpoints.setValue(0)
    assert panel.draft.rate == MarginalRate((0.4,), (), 500.0)

    panel._set_curve(MarginalRate((4.0, 1.0), (6_000,), 500.0))
    before = values_of(session, panel.draft)
    panel.scale.setValue(1.1)
    panel.scale_button.click()
    np.testing.assert_allclose(values_of(session, panel.draft), 1.1 * before)  # the same shape, 10% higher
    assert panel.draft.rate.intercept == pytest.approx(550) and panel.scale.value() == 1.0

    panel._set_curve(MarginalRate((1.0, 3.0), (6_000,)))
    assert "The rate rises with size after 6,000" in panel.curve_note.text()
    panel._set_curve(MarginalRate((3.0, 1.0), (6_000,)))
    assert "rises" not in panel.curve_note.text() and "$3.00 to 6,000 · $1.00 beyond" in panel.curve_note.text()


def test_a_marginal_table_is_applied_undone_and_shown_again(window, session):
    panel = window.land_panel
    flat = lake_table(session)
    panel.rate_model.setCurrentIndex(1)
    curve = MarginalRate((3.0, 1.0), (8_000,))
    panel._set_curve(curve)
    panel._apply()
    applied = session.neighborhoods.neighborhoods[A].table
    assert applied == LandTable("Area", curve, flat.adjustments) and not panel.dirty
    np.testing.assert_allclose(session.land_values[:80], values_of(session, applied))
    assert window.undo_action.text() == "Undo Edit Land Table"

    window.undo()
    assert session.neighborhoods.neighborhoods[A].table == flat
    assert panel.rate_model.currentData() == "flat" and panel.curve_box.isHidden() and panel.rate.value() == 2.0
    window.redo()
    assert panel.rate_model.currentData() == "marginal" and panel.curve.rate() == curve
    assert panel.breakpoints.value() == 1

    # Back to a flat rate: one rate, from the curve's low point to its last corner.
    panel.rate_model.setCurrentIndex(0)
    assert panel.draft.rate == FlatRate(3.0) and panel.rate.value() == 3.0
    panel._revert()
    panel._set_curve(MarginalRate((4.0, 1.0, 0.5), (5_000, 10_000)))
    panel.rate_model.setCurrentIndex(0)
    assert panel.draft.rate == FlatRate(25_000 / 10_000)


def test_marginal_rate_is_not_offered_for_the_lot_unit(window, session):
    panel = window.land_panel
    session.set_land_table(B, LandTable(LOT, FlatRate(20_000.0)))
    window._select(B)
    assert panel.draft.unit == LOT and not panel.rate_model.model().item(1).isEnabled()
    panel.unit.setCurrentText("Area")
    assert panel.rate_model.model().item(1).isEnabled()


def test_changing_an_adjustment_redraws_the_sales(window, session):
    panel = window.land_panel
    panel.rate_model.setCurrentIndex(1)
    with_lake = panel.curve._values.copy()
    panel._set_adjustments([])  # no lake multiplier to divide out any more
    assert len(panel.curve._values) == 80 and not np.allclose(panel.curve._values, with_lake)
    assert panel.curve._values[0] == pytest.approx(session.dataset.sales["price"][0])
