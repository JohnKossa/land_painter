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
