"""The shortcuts that keep editing a large neighborhood responsive give the same answers as
the long way round: land values recalculated only where they changed, value-list filters
matched on codes, the clustering test kept between calls and worked out off the UI thread,
and an undo that refreshes only what the undone action touched."""

import os
import time

import numpy as np
import pytest
from mcp_fixtures import lake_table, rich_session, view_key

from land_painter import spatial
from land_painter.land_table import ADD, IN, MULTIPLY, Adjustment, Condition, Filter, FlatRate, LandTable
from land_painter.neighborhoods import ROOT
from land_painter.sales import DISQUALIFIED
from land_painter.spatial import residual_autocorrelation

A, B = 1, 2  # the neighborhoods rich_session imports


@pytest.fixture
def session(tmp_path):
    return rich_session(tmp_path)


@pytest.fixture(scope="module")
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def wait_for(qapp, condition, seconds=10.0):
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        qapp.processEvents()
        time.sleep(0.005)


# --- Land values ----------------------------------------------------------------------------


def assert_values_current(session):
    """The land values kept up to date step by step equal a recalculation from scratch."""
    kept = session.land_values.copy()
    session.recompute_values(everything=True)
    np.testing.assert_array_equal(kept, session.land_values)


def test_land_values_stay_current_through_edits_and_undo(session):
    lake = Condition(view_key(session), IN, values=("LAKE",))
    steps = [
        lambda: session.set_land_table(B, LandTable("Area", FlatRate(3.0))),
        lambda: session.set_land_table(A, lake_table(session, rate=2.5, lake=1.4)),
        lambda: session.set_land_tables([(A, LandTable("Lot", FlatRate(9000.0))), (B, None)]),
        lambda: session.set_land_table(A, lake_table(session)),
        lambda: session.convert_adjustment(A, 0, "Lake"),
        lambda: session.split_neighborhood(B, lake, "B lake"),
        lambda: session.set_land_table(B, LandTable("Area", FlatRate(1.0), (Adjustment(lake, ADD, 500.0),))),
        lambda: session.apply_table_to_children(B),
        lambda: session.create_neighborhood(A, np.arange(10)),
        lambda: session.reassign(B, np.arange(30)),
        lambda: session.rename_neighborhood(A, "Renamed"),
        lambda: session.merge_neighborhood(A, B),
        lambda: session.set_land_table(ROOT, LandTable("Lot", FlatRate(1.0))),
    ]
    for step in steps:
        step()
        assert_values_current(session)
    done = session.journal.cursor
    while session.undo() is not None:
        assert_values_current(session)
    for _ in range(done):
        assert session.redo() is not None
        assert_values_current(session)


def test_a_table_edit_recalculates_only_its_neighborhood(session, monkeypatch):
    import land_painter.session as session_module

    evaluated = []
    evaluate = session_module.evaluate
    monkeypatch.setattr(session_module, "evaluate",
                        lambda table, units, data, parcels: evaluated.append(len(parcels)) or
                        evaluate(table, units, data, parcels))
    session.set_land_table(B, LandTable("Area", FlatRate(3.0)))
    assert evaluated == [int((session.neighborhoods.assignment == B).sum())]


# --- Value-list filters on codes ---------------------------------------------------------------


def test_coded_filter_matches_text_filter(session):
    dataset, key = session.dataset, view_key(session)
    parcels = np.arange(session.layer.n_parcels)[::-1].copy()  # any order, any subset
    as_text = lambda k: dataset.characteristic(k)  # not a Dataset method, so matched on the text
    for values in (("LAKE",), ("NONE", "LAKE"), ("NOWHERE",), ()):
        filt = Filter.of(Condition(key, IN, values=values))
        np.testing.assert_array_equal(filt.mask(parcels, dataset.characteristic), filt.mask(parcels, as_text))
    assert Filter.of(Condition(key, IN, values=("LAKE",))).mask(parcels, dataset.characteristic).any()


def test_codes_mark_missing_values_and_skip_numeric_fields(session):
    dataset, key = session.dataset, view_key(session)
    codes, code_of = dataset.coded(key)
    assert set(code_of) == {"LAKE", "NONE"} and codes.min() >= 0
    assert dataset.coded("unit:Area") is None
    assert dataset.coded(key.replace("::view", "::age")) is None  # continuous
    # A missing value has code −1 and matches nothing, whatever is asked for.
    condition = Condition(key, IN, values=("LAKE", "NONE"))
    assert condition.mask_coded(np.array([0, -1, 1, -1]), code_of).tolist() == [True, False, True, False]
    assert Adjustment(condition, MULTIPLY, 1.0).condition.fields == (key,)


# --- Clustering test -----------------------------------------------------------------------------


def test_prepare_and_run_give_the_test(session):
    mask = session.neighborhoods.assignment == A
    prepared = spatial.prepare(session, mask)
    assert isinstance(prepared, spatial.Prepared)
    assert spatial.run(prepared) == residual_autocorrelation(session, mask)
    # Nothing to work out for a neighborhood without a land table: the result comes straight back.
    assert isinstance(spatial.prepare(session, session.neighborhoods.assignment == B), spatial.SpatialTest)


def test_the_test_is_worked_out_once_per_set_of_residuals(session, monkeypatch):
    mask = session.neighborhoods.assignment == A
    calls = []
    test = spatial._test
    monkeypatch.setattr(spatial, "_test", lambda *args: calls.append(1) or test(*args))
    searches = []
    search = spatial._neighbor_pair
    monkeypatch.setattr(spatial, "_neighbor_pair", lambda *args: searches.append(1) or search(*args))

    session.set_land_table(A, lake_table(session, rate=2.0, lake=1.31))  # values nothing has seen yet
    first = residual_autocorrelation(session, mask)
    worked, searched = len(calls), len(searches)
    assert residual_autocorrelation(session, mask) == first
    assert (len(calls), len(searches)) == (worked, searched)  # the same again: nothing redone

    session.set_land_table(A, lake_table(session, rate=2.0, lake=1.07))  # other residuals, same sales
    changed = residual_autocorrelation(session, mask)
    assert len(calls) > worked and len(searches) == searched  # permutations again, neighbors kept
    assert changed.all_pairs.rho != first.all_pairs.rho

    vacant = np.flatnonzero(session.dataset.sales["vacant"].fill_null(False).to_numpy()
                            & mask[session.dataset.sales["parcel"].to_numpy()])
    session.set_sale_flags(vacant[:1], DISQUALIFIED)  # another set of sales: neighbors searched again
    assert residual_autocorrelation(session, mask).n_sales == changed.n_sales - 1
    assert len(searches) > searched


def test_time_controlled_neighbors_come_from_the_same_pass():
    rng = np.random.default_rng(3)
    xy, parcel = rng.uniform(size=(40, 2)), np.arange(40)
    days = rng.integers(0, 400, 40).astype(float)
    days[::9] = np.nan
    all_pairs, timed = spatial._neighbor_pair(xy, parcel, days, 5)
    for found, expected in ((all_pairs, spatial._neighbors(xy, parcel, None, 5)),
                            (timed, spatial._neighbors(xy, parcel, days, 5))):
        np.testing.assert_array_equal(found[0], expected[0])
        np.testing.assert_array_equal(found[1], expected[1])
    assert not np.array_equal(all_pairs[0], timed[0])


# --- Off the UI thread ---------------------------------------------------------------------------


def test_latest_only_delivers_the_last_request(qapp):
    from land_painter.ui.tasks import LatestOnly

    job = LatestOnly()
    started, delivered = [], []

    def work(n):
        started.append(n)
        time.sleep(0.05)
        return n

    for n in range(5):
        job.start(lambda n=n: work(n), delivered.append)
    wait_for(qapp, lambda: not job.busy)
    assert delivered == [4]
    assert started == [0, 4]  # the one under way, then the latest; those between never ran

    job.start(lambda: work(9), delivered.append)
    job.cancel()
    wait_for(qapp, lambda: not job.busy)
    assert delivered == [4]


def test_window_fills_in_a_slow_clustering_test_later(qapp, session, monkeypatch):
    from land_painter.app import MainWindow
    from land_painter.ui.metrics_panel import spatial_html

    monkeypatch.setattr(spatial, "QUICK_SALES", -1)  # every test counts as slow
    session.set_land_table(A, lake_table(session, rate=2.0, lake=1.53))  # not worked out before
    w = MainWindow(session)
    w.show()
    w.popup_dock.show()
    w._select(A)
    assert w.metrics_panel.spatial.text() == spatial_html(None, pending=True)
    assert w.metrics_panel.sales_info.text()  # the rest of the panel did not wait
    wait_for(qapp, lambda: not w._spatial_job.busy)
    expected = spatial_html(residual_autocorrelation(session, session.neighborhoods.assignment == A))
    assert w.metrics_panel.spatial.text() == expected

    w._select(A)  # worked out already: shown at once
    assert w.metrics_panel.spatial.text() == expected and not w._spatial_job.busy
    w._discard_on_close = True  # no "save this session?" prompt
    w.close()


def test_undoing_a_table_edit_leaves_the_map_alone(qapp, session):
    from land_painter.app import MainWindow

    w = MainWindow(session)
    w._select(A)
    before = session.land_values.copy()
    assert w.apply_land_table(A, lake_table(session, rate=5.0))
    drawn = w.map_controller._assignment_version
    w.undo()
    np.testing.assert_array_equal(session.land_values, before)
    assert w.land_panel.applied == lake_table(session)
    w.redo()
    assert w.land_panel.applied == lake_table(session, rate=5.0)
    assert w.flag_sales(np.array([0]), DISQUALIFIED)
    w.undo()
    assert session.sale_flags[0] != DISQUALIFIED
    assert w.map_controller._assignment_version == drawn  # none of these redrew the neighborhoods

    child = session.create_neighborhood(A, np.arange(5))
    w._assignment_changed()
    drawn = w.map_controller._assignment_version
    w._select(child)
    w.undo()  # the neighborhood goes away: the map and the selection follow
    assert w.map_controller._assignment_version > drawn and w.selected == ROOT
    w._discard_on_close = True  # no "save this session?" prompt
    w.close()
