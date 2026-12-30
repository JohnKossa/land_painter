"""Shared colour palette (One Dark), so the panels agree on good/bad/muted.

Panels import the semantic names (``GOOD``/``BAD``/``MUTED``) or the raw palette
(``GREEN``/``AMBER``/``RED``/``GREY``) rather than re-declaring hex codes.

These are the shades for a dark background. Text drawn in one goes through :func:`themed`
(or :func:`span`, which does so), which swaps in a darker shade under a light theme.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PySide6.QtGui import QPalette
from PySide6.QtWidgets import QApplication

from .. import format as formats

# Raw palette
GREEN = "#98c379"
AMBER = "#e5c07b"
RED = "#e06c75"
GREY = "#cccccc"
MUTED = "#888"
CAPTION = "#aaaaaa"  # labels drawn in a chart

# Semantic roles
GOOD = GREEN   # within target / known-good / info
BAD = AMBER    # outside target / warning
ERROR = RED    # error / disqualified

# The same colours for text on a light background: each at least 4.5:1 on #f0f0f0
ON_LIGHT = {GREEN: "#3a7320", AMBER: "#8f5a00", RED: "#b3262f", GREY: "#555555", MUTED: "#666666",
            CAPTION: "#666666"}


def is_dark() -> bool:
    """Whether the app is drawn light on dark (as the system theme decides)."""
    if QApplication.instance() is None:
        return True
    return QApplication.palette().color(QPalette.ColorRole.Window).lightness() < 128


def themed(color: str) -> str:
    """``color`` (one of the palette above) in the shade that reads on the current theme."""
    return color if is_dark() else ON_LIGHT.get(color, color)


def span(text: str, color: str) -> str:
    """``text`` in a palette colour, as HTML, in the shade for the current theme."""
    return formats.span(text, themed(color))


# --- Sale-ratio overlay -----------------------------------------------------------------
# A diverging ramp (ColorBrewer RdBu endpoints) for colouring sale points by their land
# ratio, near-white at a centre, blue below it and red above. Two centres:
# - absolute: 1.0, so blue is land value below the market and red above, and raising a
#   rate visibly shifts the map toward red (for vacant sales, which should sit at 1.0);
# - relative: the median of the shown sales, so high and low clusters stand out however
#   the whole set sits (for improved sales, whose land ratio sits near the allocation).
# Distance from the centre is measured in log space because ratios are multiplicative
# (half is as far below as double is above). The colour range flexes with the data,
# symmetric about the centre: it reaches the RATIO_SCALE_PERCENTILE-th percentile of the
# sales' distance from it (so a stray outlier can't wash the map out), and never less than
# ×/÷ RATIO_MIN_BOUND (so a tight neighborhood stays pale rather than looking alarming).

RATIO_UNDER = (33, 102, 172)      # blue: below the centre
RATIO_MID = (247, 247, 247)       # near-white: at the centre
RATIO_OVER = (178, 24, 43)        # red: above the centre
RATIO_NODATA = (150, 150, 150, 120)  # translucent grey: no usable ratio
RATIO_CENTER = 1.0                # the absolute centre
RATIO_SCALE_PERCENTILE = 95       # distance from the centre at this percentile maps to full colour…
RATIO_MIN_BOUND = 1.10            # …but full colour is never closer to the centre than ×/÷ this
RATIO_STEPS = 32                  # shades on each side of the centre


@dataclass(frozen=True)
class RatioOverlay:
    """Sale-point colours and what the legend needs to explain them."""

    rgba: bytes
    median: float | None  # of the usable ratios; None when there are none
    n: int                # sales with a usable ratio
    center: float         # the white ratio: 1.0, or the median when relative
    spread: float         # full colour is at center × spread (red) and center ÷ spread (blue)
    relative: bool

    @property
    def high(self) -> float:
        return self.center * self.spread

    @property
    def low(self) -> float:
        return self.center / self.spread


def ratio_colors(ratios: np.ndarray, relative: bool = False) -> RatioOverlay:
    """RGBA colours for each ratio by its log-distance from 1.0, or from the median when
    ``relative`` (see above). Undefined or non-positive ratios get ``RATIO_NODATA``."""
    ratios = np.asarray(ratios, dtype=float)
    rgba = np.empty((len(ratios), 4), dtype=np.uint8)
    rgba[:] = RATIO_NODATA
    valued = ~np.isnan(ratios) & (ratios > 0)
    k = int(valued.sum())
    floor = float(np.log(RATIO_MIN_BOUND))
    if not k:
        return RatioOverlay(rgba.tobytes(), None, 0, RATIO_CENTER, RATIO_MIN_BOUND, relative)
    median = float(np.median(ratios[valued]))
    center = median if relative else RATIO_CENTER
    deviation = np.log(ratios[valued] / center)
    scale = max(float(np.percentile(np.abs(deviation), RATIO_SCALE_PERCENTILE)), floor)
    # In RATIO_STEPS steps each side: indistinguishable from a smooth ramp, and the map
    # without a GPU draws one stamp per colour, so it needs few colours.
    t = np.round(np.clip(deviation / scale, -1.0, 1.0) * RATIO_STEPS) / RATIO_STEPS
    mid, under, over = (np.asarray(c, dtype=float) for c in (RATIO_MID, RATIO_UNDER, RATIO_OVER))
    tt = t[:, None]
    rgb = np.where(tt < 0, mid + (under - mid) * -tt, mid + (over - mid) * tt)
    block = np.empty((k, 4), dtype=np.uint8)
    block[:, :3] = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
    block[:, 3] = 255
    rgba[valued] = block
    return RatioOverlay(rgba.tobytes(), median, k, center, float(np.exp(scale)), relative)


def css_hex(rgb: tuple[int, int, int]) -> str:
    """``(r, g, b)`` as a CSS hex string, for stylesheet gradients."""
    return "#{:02x}{:02x}{:02x}".format(*rgb)
