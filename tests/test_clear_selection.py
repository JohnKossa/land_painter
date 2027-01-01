"""Clearing the selection: Escape on the map or its ✕ button, and only there (offscreen).

Escape is handled in the map page, which gets keys only while the map has the keyboard focus,
so Escape in a panel keeps meaning whatever it means there.
"""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402
from test_map_fallback import qapp, session, spin  # noqa: F401, E402 - fixtures

from land_painter.map import renderer as rendering  # noqa: E402
from land_painter.neighborhoods import ROOT  # noqa: E402


@pytest.fixture
def window(qapp, session):  # noqa: F811
    from land_painter.app import MainWindow

    w = MainWindow(session)
    w._discard_on_close = True
    yield w
    w.close()


def halves(w):
    """Two neighborhoods side by side; returns the left one."""
    x0, _, x1, _ = w.layer.bounds
    middle = (x0 + x1) / 2
    left = w.lasso([[-180, -85], [middle, -85], [middle, 85], [-180, 85]])
    w._select(ROOT)
    w.lasso([[middle, -85], [180, -85], [180, 85], [middle, 85]])
    return left


def test_clearing_selects_nothing_and_puts_the_panel_away(window):
    w = window
    button = w.map_mode_overlay.clear_button
    assert not button.isVisibleTo(w.map_mode_overlay)  # nothing to clear yet
    left = halves(w)
    w._select(left)
    w._open_popup()
    assert button.isVisibleTo(w.map_mode_overlay) and not w.popup_dock.isHidden()
    button.click()
    assert w.selected == ROOT and w.map_controller._selected == ROOT
    assert w.popup_dock.isHidden() and not button.isVisibleTo(w.map_mode_overlay)


def test_moving_parcels_needs_a_neighborhood_selected(window):
    w = window
    halves(w)
    w._select(ROOT)
    before = w.session.neighborhoods.assignment.copy()
    assert w.lasso([[-180, -85], [180, -85], [180, 85], [-180, 85]], mode="reassign") is None
    assert (w.session.neighborhoods.assignment == before).all()  # not taken out of their neighborhoods
    assert "Select a neighborhood first" in w.statusBar().currentMessage()


@pytest.fixture
def drawn(qapp, window):  # noqa: F811
    """The window with the tile map drawn (no GPU needed), the left half selected."""
    w = window
    w.resize(2000, 900)  # the map gets what the panels leave, and the offscreen font is wide
    w.show()
    timings = []
    w.timing.connect(lambda name, ms: timings.append(name))
    w.map.start(rendering.TILES)
    assert spin(qapp, lambda: "first_render" in timings, seconds=60)
    w.left = halves(w)
    w._select(w.left)
    return w


def map_target(w):
    """Where mouse and key events for the map page go: the web view's focus proxy."""
    return w.map.focusProxy() or w.map


def press_escape(qapp, widget):  # noqa: F811
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    QTest.keyClick(widget, Qt.Key.Key_Escape)
    spin(qapp, lambda: False, seconds=0.3)


def on_screen(qapp, w, lng, lat):  # noqa: F811
    """Where (lng, lat) is on the tile map, in its CSS pixels (map2d.js: project)."""
    import json
    import math

    result = []
    w.map.page().runJavaScript("JSON.stringify([LP.state.view, LP.state.width, LP.state.height])", result.append)
    assert spin(qapp, lambda: bool(result))
    view, width, height = json.loads(result[0])
    world_x = (lng + 180) / 360
    world_y = 0.5 - math.log(math.tan(math.pi / 4 + lat * math.pi / 360)) / (2 * math.pi)
    scale = 512 * 2 ** view["zoom"]
    return (world_x - view["x"]) * scale + width / 2, (world_y - view["y"]) * scale + height / 2


def click_a_parcel(qapp, w):  # noqa: F811
    """Click, as a person would, a parcel of the left neighborhood."""
    import numpy as np
    import shapely
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest

    layer = w.layer
    parcel = int(np.flatnonzero(w.session.neighborhoods.assignment == w.left)[0])
    part = int(np.flatnonzero(layer.part_parcel == parcel)[0])
    point = shapely.point_on_surface(layer.parts[part])
    x, y = on_screen(qapp, w, point.x, point.y)
    target = map_target(w)
    clicked = []
    w.map.bridge.partClicked.connect(clicked.append)
    at = QPoint(round(x), round(y))
    QTest.mouseMove(target, at)
    QTest.mousePress(target, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, at)
    QTest.mouseRelease(target, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, at)
    assert spin(qapp, lambda: bool(clicked), seconds=10), f"the click at {at} did not reach a parcel"


def test_escape_on_the_map_clears(qapp, drawn):  # noqa: F811
    w = drawn
    map_target(w).setFocus()
    press_escape(qapp, map_target(w))
    assert spin(qapp, lambda: w.selected == ROOT, seconds=5)


def test_the_map_keeps_the_focus_when_a_click_opens_the_panel(qapp, drawn):  # noqa: F811
    """Docked. Floating, too, on Windows (the panel is shown without activating it); but the
    offscreen platform activates every window it shows, so that is not something to test here."""
    from PySide6.QtWidgets import QApplication

    w = drawn
    w.popup_dock.hide()
    w._select(ROOT)
    click_a_parcel(qapp, w)
    assert w.selected == w.left and w.popup_dock.isVisible()
    assert QApplication.focusWidget() is map_target(w)  # so Escape now is for the map
    press_escape(qapp, map_target(w))
    assert spin(qapp, lambda: w.selected == ROOT, seconds=5) and not w.popup_dock.isVisible()


def test_escape_during_a_drag_only_cancels_the_drag(qapp, drawn):  # noqa: F811
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest

    w = drawn
    target = map_target(w)
    target.setFocus()
    drawn_outlines = []
    w.map.bridge.lassoDrawn.connect(lambda coords, mode: drawn_outlines.append(mode))
    shift = Qt.KeyboardModifier.ShiftModifier
    QTest.mousePress(target, Qt.MouseButton.LeftButton, shift, QPoint(40, 40))
    for x, y in ((120, 40), (120, 120), (40, 120)):
        QTest.mouseMove(target, QPoint(x, y))
    spin(qapp, lambda: False, seconds=0.2)
    press_escape(qapp, target)
    QTest.mouseRelease(target, Qt.MouseButton.LeftButton, shift, QPoint(40, 120))
    spin(qapp, lambda: False, seconds=0.3)
    assert w.selected == w.left and drawn_outlines == []  # the drag is gone, the selection is not
    press_escape(qapp, target)  # and the next Escape clears
    assert spin(qapp, lambda: w.selected == ROOT, seconds=5)


def test_escape_in_a_panel_is_the_panels_own(qapp, drawn):  # noqa: F811
    w = drawn
    w._open_popup()
    picker = w.land_panel.picker.lineEdit()  # a text box in the neighborhood panel
    picker.setFocus()
    assert picker.hasFocus()
    press_escape(qapp, picker)
    assert w.selected == w.left and w.popup_dock.isVisible()
    if w.sales_pane is not None:
        w.sales_pane.table.setFocus()
        press_escape(qapp, w.sales_pane.table)
        assert w.selected == w.left
