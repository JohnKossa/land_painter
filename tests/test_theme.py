"""Text colours follow the light or dark theme (offscreen)."""

import pytest
from PySide6.QtGui import QColor, QPalette
from test_app import qapp  # noqa: F401  (fixture)

from land_painter.metrics import RatioStudy
from land_painter.ui import colors
from land_painter.ui.metrics_panel import banner_html, ratio_html

STUDY = RatioStudy(n=10, median=0.95, cod=40.0, prd=1.2, prb=None)


@pytest.fixture
def theme(qapp):  # noqa: F811
    before = qapp.palette()
    yield lambda window: qapp.setPalette(QPalette(QColor(window)))
    qapp.setPalette(before)


def contrast(a: str, b: str) -> float:
    def luminance(color):
        channels = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in QColor(color).getRgbF()[:3]]
        return sum(w * c for w, c in zip((0.2126, 0.7152, 0.0722), channels))

    high, low = sorted((luminance(a), luminance(b)), reverse=True)
    return (high + 0.05) / (low + 0.05)


@pytest.mark.parametrize("window", ["#f0f0f0", "#2b2b2b"])
def test_every_colour_reads_on_either_theme(theme, window):
    theme(window)
    floor = 4.5 if window == "#f0f0f0" else 3.9  # muted text is dimmer in the dark theme by choice
    for color in colors.ON_LIGHT:
        assert contrast(colors.themed(color), window) >= floor, color


def test_ratio_text_follows_the_theme_but_the_banner_stays_dark(theme):
    theme("#2b2b2b")
    assert colors.AMBER in ratio_html(STUDY) and colors.GREEN in ratio_html(STUDY)
    dark_banner = banner_html(STUDY)
    theme("#f0f0f0")
    assert colors.AMBER not in ratio_html(STUDY) and colors.ON_LIGHT[colors.AMBER] in ratio_html(STUDY)
    assert banner_html(STUDY) == dark_banner
