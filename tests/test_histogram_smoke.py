import os

import numpy as np
import pytest
from test_core import synthetic

from land_painter.data.config import CATEGORICAL, CONTINUOUS, ColumnRef, parcel_only_config
from land_painter.data.dataset import build_dataset
from land_painter.data.sources import inspect
from land_painter.neighborhoods import ROOT
from land_painter.session import Session


@pytest.fixture(scope="module")
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


@pytest.fixture
def session(tmp_path):
    gdf = synthetic.make_parcels(10)
    gdf["area"] = [100.0] * 9 + [None]
    gdf["zone"] = ["R1", "R2", "C"] * 3 + ["R1"]
    gdf["acres"] = np.arange(10, dtype=float)
    path = tmp_path / "parcels.parquet"
    gdf.to_parquet(path)
    config = parcel_only_config(inspect(path))
    p = config.parcel_file
    config.units = {"Area": ColumnRef(p, "area")}
    config.characteristic_kinds = {f"{p}::zone": CATEGORICAL, f"{p}::acres": CONTINUOUS}
    return Session.new(build_dataset(config))


def test_histogram_binding(qapp, session):
    from land_painter.ui.land_table_panel import ConditionPicker
    parcels = np.flatnonzero(session.neighborhoods.assignment == ROOT)
    picker = ConditionPicker(session, parcels)
    # Select the continuous field (acres).
    picker.set_field(f"{session.dataset.config.parcel_file}::acres")

    hist = picker.histogram
    assert hist.has_data
    # acres = 0..9 has no outliers, so the Tukey fences leave the whole range visible.
    assert hist.vmin == 0.0 and hist.vmax == 9.0
    assert hist._below == 0 and hist._above == 0
    # Field change seeded a visible line (median), not the stale default 0.
    assert hist.vmin <= picker.value.value() <= hist.vmax
    assert hist.percentile(50) == pytest.approx(4.5)

    # Dragging the line writes back to the value box.
    hist.thresholdChanged.emit(6.0)
    assert picker.value.value() == pytest.approx(6.0)
    assert picker.condition_value().value == pytest.approx(6.0)

    # Typing in the value box moves the line.
    picker.value.setValue(3.0)
    assert hist._threshold == pytest.approx(3.0)

    # A percentile preset snaps the cutoff to that percentile of the field.
    picker._set_percentile(90)
    assert picker.value.value() == pytest.approx(8.1)


def test_outlier_does_not_crush_view(qapp, session):
    from land_painter.ui.histogram_slider import HistogramSlider
    hist = HistogramSlider()
    hist.set_values(np.array([1000.0] * 50 + [1_000_000.0]))  # a market at 1k with one 1M outlier
    assert hist.vmax < 2000  # the outlier is clipped out of the view, not stretching it to 1M
    assert hist._above == 1  # but it is disclosed, not dropped


def test_adjustment_dialog_per_unit(qapp, session):
    from land_painter.land_table import ADD, FlatRate, LandTable
    from land_painter.ui.land_table_panel import AdjustmentDialog

    parcels = np.flatnonzero(session.neighborhoods.assignment == ROOT)
    base = LandTable("Lot", FlatRate(1000.0))
    dialog = AdjustmentDialog(session, parcels, base_table=base)
    try:
        assert not dialog.per.isVisibleTo(dialog)  # hidden until "per unit" is chosen
        dialog.add_per.setChecked(True)
        assert dialog.per.isVisibleTo(dialog) and dialog.per.currentData() == "unit:Area"
        dialog.amount.setValue(2.0)
        dialog.use_above.setChecked(True)
        dialog.above.setValue(40.0)
        assert dialog.use_above.text() == "Only count area above"
        info = dialog.per_info.text()
        assert "over 40" in info and "gets $120" in info
        result = dialog.result_adjustment()
        assert (result.kind, result.amount, result.per, result.above) == (ADD, 2.0, "unit:Area", 40.0)
    finally:
        dialog.deleteLater()

    reopened = AdjustmentDialog(session, parcels, result, base_table=base)
    try:
        assert reopened.add_per.isChecked() and reopened.use_above.isChecked()
        assert reopened.result_adjustment() == result
    finally:
        reopened.deleteLater()


def test_inline_amount_edit_updates_draft_in_place(qapp, session):
    from land_painter.land_table import ADD, MULTIPLY, Adjustment, Condition, FlatRate, LandTable
    from land_painter.ui.land_table_panel import LandTablePanel

    p = session.dataset.config.parcel_file
    table = LandTable("Lot", FlatRate(1000.0), (
        Adjustment(Condition(f"{p}::acres", ">=", 5), MULTIPLY, 1.2),
        Adjustment(Condition(f"{p}::acres", ">=", 0), ADD, 3.0, per="unit:Area", above=40.0),
    ))
    session.set_land_table(ROOT, table)
    panel = LandTablePanel(session)
    panel.reload()
    try:
        assert panel.adjustments.item(1, 1).text() == "+ $ / area over 40"
        spin = panel.adjustments.cellWidget(0, 2)
        assert spin.value() == 1.2 and spin.singleStep() == 0.01
        spin.setValue(1.5)
        # The draft changes at once, the row's spin box survives, and the preview is pending.
        assert panel.draft.adjustments[0].amount == 1.5 and panel.dirty
        assert panel.adjustments.cellWidget(0, 2) is spin
        assert panel.apply_button.isEnabled() and panel._preview_timer.isActive()
        panel._preview_timer.timeout.emit()
        assert panel.draft_summary.text() != "(no unapplied changes)"
        # Everything else about the adjustments is untouched.
        assert panel.draft.adjustments[1] == table.adjustments[1]
        panel._revert()
        assert not panel.dirty and panel.adjustments.cellWidget(0, 2).value() == 1.2
    finally:
        panel.deleteLater()


def test_amenity_check_defaults_to_the_adjustments_per_unit_field(qapp, session):
    from land_painter.land_table import ADD, Adjustment, Condition, FlatRate, LandTable
    from land_painter.ui.amenity_check import AmenityCheckDialog

    p = session.dataset.config.parcel_file
    adjustment = Adjustment(Condition(f"{p}::acres", ">=", 5), ADD, 3.0, per="unit:Area", above=40.0)
    draft = LandTable("Lot", FlatRate(1000.0), (adjustment,))
    dialog = AmenityCheckDialog(session, ROOT, draft, adjustment, "acres >= 5")
    try:
        assert dialog.per.currentData() == "unit:Area"
        dialog._per_key = dialog.per.currentData()
        assert dialog._per_label() == "area over 40"
        dialog._run()  # no sales in this fixture: reports the problem without crashing
        assert dialog.table.horizontalHeaderItem(4).text() == "≈ $ per area over 40"
    finally:
        dialog.deleteLater()
