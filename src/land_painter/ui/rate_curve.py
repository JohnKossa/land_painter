"""The marginal rate editor's figure: a neighborhood's sales, size against value, with the
rate curve drawn over them and its corners draggable.

Drawn with ``QPainter`` (no plotting dependency), like the histogram slider. The curve is
held as its corners, (size, value) points starting at size 0, plus the rate beyond the last
one: dragging a corner moves that corner alone, so only the rates on either side of it change.
A handle at the right edge sets the last rate, which has no corner of its own. The owning
panel keeps the land table; this widget only reports that the curve was edited and which
handle was touched.

Sales are whatever the panel gives it: their value is already the *base* value they imply
(the table's adjustments taken out), so they can be compared with the curve directly.
"""

from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QSizePolicy, QWidget

from ..land_table import MarginalRate
from .colors import AMBER, CAPTION, themed

TAIL = -1  # the handle at the right edge that sets the last rate

_VACANT = QColor(152, 195, 121, 200)
_IMPROVED = QColor(97, 175, 239, 220)
_AXIS = QColor(120, 125, 135)
_STRIP = QColor(120, 125, 135, 160)
_HANDLE_FILL = QColor(40, 44, 52)

_LEFT, _RIGHT, _TOP, _BOTTOM = 52, 16, 10, 38
_STRIP_HEIGHT = 9
_HIT = 10.0  # pixels within which a press picks a handle
_VIEW_PERCENTILE = 98  # the chart runs to this percentile of sizes and values; the rest is tallied
_LOG_DECADES = 4  # a log size axis starts no lower than this many decades under its top


def compact(value: float) -> str:
    """A short axis label: 85000 → "85k", 1250000 → "1.25M"."""
    magnitude = abs(value)
    for size, suffix in ((1e9, "B"), (1e6, "M"), (1e3, "k")):
        if magnitude >= size:
            return f"{value / size:.3g}{suffix}"
    return f"{value:.3g}"


def _ticks(low: float, high: float, count: int = 4) -> list[float]:
    """Round numbers spanning low..high."""
    if not high > low:
        return []
    raw = (high - low) / count
    power = 10 ** math.floor(math.log10(raw))
    step = next(m * power for m in (1, 2, 5, 10) if m * power >= raw)
    first = math.ceil(low / step) * step
    return [first + i * step for i in range(int((high - first) / step) + 1)]


class RateCurve(QWidget):
    edited = Signal()  # the user moved a handle
    picked = Signal(int)  # a handle was touched: a corner's position, or TAIL

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(210)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setMouseTracking(True)
        self._points: list[list[float]] = [[0.0, 0.0]]
        self._last_rate = 0.0
        self.selected: int | None = None
        self._dragging = False
        self._units = np.zeros(0)  # sales: size
        self._values = np.zeros(0)  # sales: the base value each implies
        self._vacant = np.zeros(0, dtype=bool)
        self._parcel_units = np.zeros(0)
        self._show_vacant = self._show_improved = True
        self._log = False
        self._xmin, self._xmax, self._ymax = 1.0, 1.0, 1.0

    # --- The curve ---------------------------------------------------------------------------

    def rate(self) -> MarginalRate:
        return MarginalRate.from_points([(x, y) for x, y in self._points], self._last_rate)

    def set_rate(self, rate: MarginalRate) -> None:
        self._points = [[x, y] for x, y in rate.points()]
        self._last_rate = rate.rates[-1]
        if self.selected is not None and self.selected != TAIL and self.selected >= len(self._points):
            self.selected = None
        self.fit_view()

    def points(self) -> list[tuple[float, float]]:
        return [(x, y) for x, y in self._points]

    @property
    def last_rate(self) -> float:
        return self._last_rate

    def tail(self) -> tuple[float, float]:
        """Where the last-rate handle sits: the curve at the right edge of the view."""
        x, y = self._points[-1]
        edge = max(self._xmax, x)
        return edge, y + self._last_rate * (edge - x)

    def move_point(self, index: int, size: float, value: float) -> None:
        """Move a handle, as far as the curve allows: a corner stays between its neighbours
        and never below the one before it or above the one after (no negative rate); the
        first corner (size 0, the intercept) and the tail only move up and down."""
        if index == TAIL:
            x, y = self._points[-1]
            edge = self.tail()[0]
            if edge > x:
                self._last_rate = max(0.0, (value - y) / (edge - x))
            return
        below = self._points[index - 1] if index > 0 else None
        above = self._points[index + 1] if index + 1 < len(self._points) else None
        gap = max(1e-9, 1e-6 * self._xmax)
        if below is None:
            size = 0.0
        else:
            size = max(size, below[0] + gap)
            if above is not None:
                size = min(size, above[0] - gap)
        value = max(value, below[1] if below is not None else 0.0)
        if above is not None:
            value = min(value, above[1])
        self._points[index] = [float(size), float(value)]

    def set_last_rate(self, rate: float) -> None:
        self._last_rate = max(0.0, float(rate))

    def select(self, index: int | None) -> None:
        self.selected = index
        self.update()

    def suggest_breakpoint(self) -> float:
        """Where a new breakpoint would be most use: the middle of the widest stretch in view,
        as a round number when one fits."""
        edges = [x for x, _ in self._points] + [max(self._xmax, self._points[-1][0] * 2, 1.0)]
        low, high = max(zip(edges, edges[1:]), key=lambda pair: pair[1] - pair[0])
        middle = (low + high) / 2
        digits = -int(math.floor(math.log10(middle))) + 1 if middle > 0 else 0
        rounded = round(middle, digits)
        return rounded if low < rounded < high else middle

    # --- Data --------------------------------------------------------------------------------

    def set_sales(self, units: np.ndarray, values: np.ndarray, vacant: np.ndarray) -> None:
        self._units, self._values = np.asarray(units, dtype=float), np.asarray(values, dtype=float)
        self._vacant = np.asarray(vacant, dtype=bool)
        self.fit_view()

    def set_parcel_units(self, units: np.ndarray) -> None:
        units = np.asarray(units, dtype=float)
        self._parcel_units = units[np.isfinite(units) & (units > 0)]
        self.fit_view()

    def set_markets(self, vacant: bool, improved: bool) -> None:
        self._show_vacant, self._show_improved = vacant, improved
        self.fit_view()

    def set_log(self, log: bool) -> None:
        self._log = log
        self.fit_view()

    def _shown(self) -> np.ndarray:
        return np.where(self._vacant, self._show_vacant, self._show_improved) if len(self._vacant) else \
            np.zeros(0, dtype=bool)

    def off_chart(self) -> int:
        """Shown sales that lie beyond the chart's range."""
        shown = self._shown()
        if not len(shown):
            return 0
        outside = (self._units > self._xmax) | (self._values > self._ymax) | (self._values < 0)
        return int((shown & outside).sum())

    def fit_view(self) -> None:
        """Choose the chart's range from the parcels, the shown sales and the curve. Not while
        a handle is being dragged, so the axes don't move under the cursor."""
        if self._dragging:
            return
        shown = self._shown()
        sizes = [self._parcel_units, self._units[shown] if len(shown) else np.zeros(0)]
        sizes = np.concatenate([s[np.isfinite(s) & (s > 0)] for s in sizes])
        xmax = float(np.percentile(sizes, _VIEW_PERCENTILE)) if len(sizes) else 1.0
        self._xmax = max(xmax, self._points[-1][0] * 1.25, 1e-9)
        self._xmin = max(float(sizes.min()) if len(sizes) else self._xmax / 100, self._xmax / 10 ** _LOG_DECADES)
        values = self._values[shown] if len(shown) else np.zeros(0)
        values = values[np.isfinite(values) & (values > 0)]
        top = float(np.percentile(values, _VIEW_PERCENTILE)) if len(values) else 0.0
        self._ymax = max(top, self.tail()[1], 1e-9) * 1.08
        self.update()

    # --- Pixels ------------------------------------------------------------------------------

    def _plot(self) -> QRectF:
        return QRectF(_LEFT, _TOP, max(1.0, self.width() - _LEFT - _RIGHT), max(1.0, self.height() - _TOP - _BOTTOM))

    def _x_fraction(self, size: float) -> float:
        if self._log:
            low, high = math.log(self._xmin), math.log(self._xmax)
            return (math.log(max(size, self._xmin)) - low) / (high - low) if high > low else 0.0
        return size / self._xmax

    def to_pixel(self, size: float, value: float) -> QPointF:
        plot = self._plot()
        return QPointF(plot.left() + self._x_fraction(size) * plot.width(),
                       plot.bottom() - value / self._ymax * plot.height())

    def from_pixel(self, position: QPointF) -> tuple[float, float]:
        plot = self._plot()
        fraction = min(1.0, max(0.0, (position.x() - plot.left()) / plot.width()))
        if self._log:
            size = math.exp(math.log(self._xmin) + fraction * (math.log(self._xmax) - math.log(self._xmin)))
        else:
            size = fraction * self._xmax
        return size, min(1.0, max(0.0, (plot.bottom() - position.y()) / plot.height())) * self._ymax

    def _handles(self) -> list[tuple[int, QPointF]]:
        handles = [(i, self.to_pixel(x, y)) for i, (x, y) in enumerate(self._points)]
        return [*handles, (TAIL, self.to_pixel(*self.tail()))]

    def handle_at(self, position: QPointF) -> int | None:
        best, nearest = None, _HIT
        for index, point in self._handles():
            distance = math.hypot(point.x() - position.x(), point.y() - position.y())
            if distance <= nearest:
                best, nearest = index, distance
        return best

    # --- Mouse -------------------------------------------------------------------------------

    def mousePressEvent(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            return
        index = self.handle_at(event.position())
        if index is None:
            return
        self.selected, self._dragging = index, True
        self.picked.emit(index)
        self.update()

    def mouseMoveEvent(self, event) -> None:
        if not self._dragging:
            over = self.handle_at(event.position()) is not None
            self.setCursor(Qt.CursorShape.SizeAllCursor if over else Qt.CursorShape.ArrowCursor)
            return
        self.move_point(self.selected, *self.from_pixel(event.position()))
        self.update()
        self.edited.emit()

    def mouseReleaseEvent(self, event) -> None:
        if self._dragging:
            self._dragging = False
            self.fit_view()

    # --- Painting ----------------------------------------------------------------------------

    def _curve_polygon(self) -> QPolygonF:
        corners = [*self._points, list(self.tail())]
        polygon = QPolygonF()
        for (x0, y0), (x1, y1) in zip(corners, corners[1:]):
            steps = 24 if self._log else 1  # a straight stretch is a curve on a log axis
            for step in range(steps):
                t = step / steps
                polygon.append(self.to_pixel(x0 + t * (x1 - x0), y0 + t * (y1 - y0)))
        polygon.append(self.to_pixel(*corners[-1]))
        return polygon

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        plot = self._plot()
        painter.setPen(QPen(_AXIS, 1))
        painter.drawLine(plot.bottomLeft(), plot.bottomRight())
        painter.drawLine(plot.bottomLeft(), plot.topLeft())

        font = painter.font()
        font.setPointSizeF(max(6.5, font.pointSizeF() - 1.5))
        painter.setFont(font)
        painter.setPen(QColor(themed(CAPTION)))
        for value in _ticks(0, self._ymax):
            y = self.to_pixel(0, value).y()
            painter.drawText(QRectF(0, y - 8, _LEFT - 5, 16),
                             Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, "$" + compact(value))
        if self._log:
            low, high = math.floor(math.log10(self._xmin)), math.floor(math.log10(self._xmax))
            marks = [10.0 ** power for power in range(low, high + 1) if self._xmin <= 10.0 ** power <= self._xmax]
        else:
            marks = _ticks(0, self._xmax)
        label_top = plot.bottom() + _STRIP_HEIGHT + 3
        for size in marks:
            x = self.to_pixel(size, 0).x()
            painter.drawText(QRectF(x - 30, label_top, 60, 14), Qt.AlignmentFlag.AlignHCenter, compact(size))

        # Where the neighborhood's parcels are, along the size axis.
        if len(self._parcel_units):
            inside = self._parcel_units[self._parcel_units <= self._xmax]
            bins = max(8, int(plot.width() / 4))
            fractions = np.array([self._x_fraction(u) for u in inside]) if len(inside) else np.zeros(0)
            counts, _ = np.histogram(fractions, bins=bins, range=(0.0, 1.0))
            peak = counts.max() if len(counts) else 0
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(_STRIP)
            for i, count in enumerate(counts):
                if count:
                    height = max(1.0, _STRIP_HEIGHT * count / peak)
                    painter.drawRect(QRectF(plot.left() + i * plot.width() / bins, plot.bottom() + 2 + _STRIP_HEIGHT
                                            - height, plot.width() / bins, height))

        # Sales, already as the base value each implies.
        painter.setClipRect(plot.adjusted(-4, -4, 4, 4))
        shown = self._shown()
        for i in np.flatnonzero(shown):
            size, value = self._units[i], self._values[i]
            if not (0 < size <= self._xmax and 0 <= value <= self._ymax):
                continue
            point = self.to_pixel(size, value)
            if self._vacant[i]:
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(_VACANT)
            else:
                painter.setPen(QPen(_IMPROVED, 1.2))
                painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(point, 3.0, 3.0)
        painter.setClipping(False)

        painter.setPen(QPen(QColor(themed(AMBER)), 2))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPolyline(self._curve_polygon())
        for index, point in self._handles():
            chosen = index == self.selected
            painter.setPen(QPen(QColor(themed(AMBER)), 2))
            painter.setBrush(QColor(themed(AMBER)) if chosen else _HANDLE_FILL)
            if index == TAIL:  # a diamond: it sets a rate, not a corner
                r = 6.0
                painter.drawPolygon(QPolygonF([QPointF(point.x(), point.y() - r), QPointF(point.x() + r, point.y()),
                                               QPointF(point.x(), point.y() + r), QPointF(point.x() - r, point.y())]))
            else:
                painter.drawEllipse(point, 5.5 if chosen else 4.5, 5.5 if chosen else 4.5)

        beyond = self.off_chart()
        if beyond:
            painter.setPen(QColor(themed(CAPTION)))
            painter.drawText(plot.adjusted(0, 0, -4, 0), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop,
                             f"{beyond:,} sale{'s' if beyond != 1 else ''} off the chart")
        painter.end()
