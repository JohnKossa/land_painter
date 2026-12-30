"""The sale-ratio map overlay: per-sale land ratios and their diverging colours."""

from __future__ import annotations

import numpy as np
import pytest

from land_painter.sales import SHAPE_IMPROVED, SHAPE_UNKNOWN, SHAPE_VACANT, sale_land_ratios, sale_shapes
from land_painter.ui.colors import (
    RATIO_MID,
    RATIO_MIN_BOUND,
    RATIO_NODATA,
    RATIO_OVER,
    RATIO_STEPS,
    RATIO_UNDER,
    ratio_colors,
)


def _pixels(data: bytes) -> np.ndarray:
    return np.frombuffer(data, dtype=np.uint8).reshape(-1, 4)


def test_sale_land_ratios_vacant_uses_price_improved_uses_residual():
    land = np.array([100.0, 200.0, 400.0])
    parcel = np.array([0, 1, 2])
    price = np.array([100.0, 1000.0, 50.0])
    vacant = np.array([True, False, True])
    known = np.array([True, True, True])
    cost = np.array([np.nan, 800.0, np.nan])
    r = sale_land_ratios(land, parcel, price, vacant, known, cost)
    assert r[0] == 1.0          # vacant: 100 / 100
    assert r[1] == 1.0          # improved: 200 / (1000 - 800)
    assert r[2] == 8.0          # vacant: 400 / 50


def test_sale_land_ratios_undefined_cases():
    land = np.array([np.nan, 100.0, 100.0, 100.0])
    parcel = np.array([0, 1, 2, 3])
    price = np.array([100.0, 100.0, 0.0, 500.0])
    vacant = np.array([True, True, True, False])
    known = np.array([True, False, True, True])
    cost = np.array([np.nan, np.nan, np.nan, 600.0])  # last: price - cost < 0
    r = sale_land_ratios(land, parcel, price, vacant, known, cost)
    assert np.isnan(r[0])       # no land value
    assert np.isnan(r[1])       # sale type unknown
    assert np.isnan(r[2])       # non-positive price
    assert np.isnan(r[3])       # improved residual <= 0


def test_sale_land_ratios_improved_without_cost_is_undefined():
    r = sale_land_ratios(np.array([100.0]), np.array([0]), np.array([500.0]),
                         np.array([False]), np.array([True]), np.array([np.nan]))
    assert np.isnan(r[0])


def test_sale_shapes_by_type():
    vacant = np.array([True, False, False, True])
    known = np.array([True, True, False, False])
    shapes = sale_shapes(vacant, known)
    assert shapes.dtype == np.uint8
    assert shapes.tolist() == [SHAPE_VACANT, SHAPE_IMPROVED, SHAPE_UNKNOWN, SHAPE_UNKNOWN]
    assert (SHAPE_VACANT, SHAPE_IMPROVED, SHAPE_UNKNOWN) == (0, 1, 2)  # LP.SALE_SHAPES in boot.js


def test_ratio_colors_come_in_steps():
    overlay = ratio_colors(np.geomspace(0.5, 2.0, 1000))
    assert len(np.unique(_pixels(overlay.rgba), axis=0)) <= 2 * RATIO_STEPS + 1


def test_ratio_colors_centres_on_one():
    ratios = np.array([np.nan, 0.5, 1.0, 2.0])
    overlay = ratio_colors(ratios)
    assert overlay.median == 1.0
    assert overlay.n == 3
    px = _pixels(overlay.rgba)
    assert tuple(px[0]) == RATIO_NODATA           # NaN -> no-data grey
    assert tuple(px[2][:3]) == RATIO_MID          # 1.0 sits at the midpoint colour
    assert px[1][2] > px[3][2]                     # below 1.0 is bluer than above
    assert px[3][0] > px[1][0]                     # above 1.0 is redder than below
    assert (px[:, 3] == np.array([RATIO_NODATA[3], 255, 255, 255])).all()


def test_ratio_colors_stay_centred_on_one_when_every_ratio_is_high():
    # A neighborhood valued 20-40% over the market: the old median-centred scale showed it as
    # balanced; now every sale is red, and the one at 1.0 (not the median) is white.
    overlay = ratio_colors(np.array([1.0, 1.2, 1.3, 1.3, 1.4]))
    px = _pixels(overlay.rgba)
    assert overlay.median == 1.3
    assert tuple(px[0][:3]) == RATIO_MID
    assert all(p[0] > p[2] for p in px[1:])        # redder than blue
    assert tuple(px[4][:3]) == RATIO_OVER          # the farthest sale is full red


def test_ratio_colors_symmetric_log_spread():
    # 0.5 and 2.0 are symmetric in log space about 1.0, so they saturate equally.
    overlay = ratio_colors(np.array([0.5, 1.0, 2.0]))
    px = _pixels(overlay.rgba)
    assert tuple(px[0][:3]) == RATIO_UNDER
    assert tuple(px[2][:3]) == RATIO_OVER
    assert overlay.high == pytest.approx(2.0)
    assert overlay.low == pytest.approx(0.5)


def test_ratio_colors_an_outlier_does_not_wash_out_the_scale():
    # 40 sales between 0.8 and 1.25, and one wild sale at 8.0. Scaling to the maximum would
    # make 1.25 nearly white; the 95th percentile keeps it close to full colour.
    ratios = np.concatenate([np.geomspace(0.8, 1.25, 40), [8.0]])
    overlay = ratio_colors(ratios)
    px = _pixels(overlay.rgba)
    assert overlay.high < 1.5                      # set by the bulk of the sales, not by 8.0
    assert tuple(px[-1][:3]) == RATIO_OVER         # the outlier is simply full red
    assert px[39][1] < 60                          # 1.25 is strongly red (green channel low)


def test_ratio_colors_a_tight_neighborhood_stays_pale():
    # Every sale within 3% of 1.0: the scale is held at ±10%, so nothing reaches full colour.
    overlay = ratio_colors(np.array([0.97, 0.99, 1.0, 1.01, 1.03]))
    px = _pixels(overlay.rgba)
    assert overlay.high == pytest.approx(RATIO_MIN_BOUND)
    assert overlay.low == pytest.approx(1 / RATIO_MIN_BOUND)
    assert all(min(p[:3]) > 150 for p in px)       # all light tints


def test_ratio_colors_no_usable_ratios():
    overlay = ratio_colors(np.array([np.nan, -1.0, 0.0]))
    assert overlay.median is None
    assert overlay.n == 0
    assert overlay.high == RATIO_MIN_BOUND
    assert all(tuple(p) == RATIO_NODATA for p in _pixels(overlay.rgba))


def test_ratio_colors_a_single_sale_is_coloured_against_one():
    overlay = ratio_colors(np.array([1.37]))
    assert overlay.median == 1.37
    assert overlay.n == 1
    assert tuple(_pixels(overlay.rgba)[0][:3]) == RATIO_OVER  # its own distance sets the scale


def test_relative_ratio_colors_centre_on_the_median():
    # Improved sales sitting near a 0.3 allocation: absolute colouring makes them all blue;
    # relative colouring puts the median at white and shows which are high and low.
    ratios = np.array([0.15, 0.25, 0.3, 0.36, 0.6])
    absolute, relative = ratio_colors(ratios), ratio_colors(ratios, relative=True)
    assert all(p[2] > p[0] for p in _pixels(absolute.rgba))   # every sale bluer than red
    px = _pixels(relative.rgba)
    assert relative.center == relative.median == 0.3
    assert tuple(px[2][:3]) == RATIO_MID
    assert px[0][2] > px[0][0] and px[4][0] > px[4][2]          # low is blue, high is red
    assert tuple(px[0][:3]) == RATIO_UNDER and tuple(px[4][:3]) == RATIO_OVER  # half and double
    assert relative.low == pytest.approx(0.15) and relative.high == pytest.approx(0.6)


def test_relative_ratio_colors_keep_both_guards_about_the_median():
    tight = ratio_colors(np.array([0.49, 0.5, 0.51]), relative=True)
    assert tight.spread == pytest.approx(RATIO_MIN_BOUND)        # held at ×/÷ 1.10 of the median
    assert all(min(p[:3]) > 150 for p in _pixels(tight.rgba))
    wild = ratio_colors(np.concatenate([np.geomspace(0.4, 0.625, 40), [4.0]]), relative=True)
    assert wild.spread < 1.5                                     # the 4.0 doesn't set the scale


def test_ratio_colors_a_single_sale_at_one_is_white():
    assert tuple(_pixels(ratio_colors(np.array([1.0])).rgba)[0][:3]) == RATIO_MID
