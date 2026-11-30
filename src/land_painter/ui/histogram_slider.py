"""A compact histogram of a numeric characteristic with a draggable threshold line.

Drawn with ``QPainter`` (no plotting dependency). It shows how a continuous
field is distributed across the neighborhood's parcels and marks where the
condition's cutoff falls, shading the side the operator would match. Dragging the
line — or arrow keys — emits :attr:`thresholdChanged`; the owning picker keeps it
and the value spin box in step, so the text entry stays the source of truth.
"""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

# The view trims outliers past Tukey fences (Q1/Q3 ± K·IQR) so they don't crush the
# bulk. K=3 ("far out") is conservative: it leaves ordinary right-skew fully visible
# and only clips genuine extremes, which are then disclosed as edge tallies.
TUKEY_K = 3.0

# Operators that shade to one side of the line; "=" / "≠" just show the line.
_RIGHT = {">", ">="}
_LEFT = {"<", "<="}

_BAR = QColor(120, 125, 135)          # unmatched bars
_BAR_MATCH = QColor(90, 140, 200)     # bars on the matched side
_LINE = QColor(229, 192, 123)         # threshold line (matches the "draft" accent)
_LABEL = QColor(170, 170, 170)

_MARGIN_X = 6
_MARGIN_TOP = 18   # room for the threshold readout
_MARGIN_BOTTOM = 16  # room for the min / max labels


def _fmt(v: float) -> str:
    if not np.isfinite(v):
        return "—"
    if abs(v - round(v)) < 1e-9 and abs(v) < 1e15:
        return f"{int(round(v)):,}"
    return f"{v:,.2f}"


class HistogramSlider(QWidget):
    thresholdChanged = Signal(float)  # emitted only on user interaction, never programmatically

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(96)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._values = np.zeros(0)  # all valid values, kept for exact percentiles
        self._counts = np.zeros(0)
        self._edges = np.zeros(0)
        self._vmin = 0.0  # the *displayed* range (tails clipped), not the true min/max
        self._vmax = 1.0
        self._below = 0  # parcels left of the clipped view (disclosed, not hidden)
        self._above = 0  # parcels right of it
        self._threshold = 0.0
        self._op = ">"
        self._n = 0

    # --- Data in ---------------------------------------------------------------

    def set_values(self, values: np.ndarray) -> None:
        """Load the field's values for the neighborhood (NaNs are dropped).

        The view trims values past the Tukey fences so a lone 1M outlier can't crush
        the bulk into one pixel. Trimmed parcels still count toward the match — they're
        only dropped from the *drawing*, and disclosed as edge tallies.
        """
        valid = np.asarray(values, dtype=float)
        valid = valid[np.isfinite(valid)]
        self._values = valid
        self._n = int(valid.size)
        if self._n == 0:
            self._counts = np.zeros(0)
            self._edges = np.zeros(0)
            self._vmin, self._vmax = 0.0, 1.0
            self._below = self._above = 0
            self.update()
            return
        data_min, data_max = float(valid.min()), float(valid.max())
        q1, q3 = (float(x) for x in np.percentile(valid, (25, 75)))
        iqr = q3 - q1
        # Fences, clamped to the real extent so we never show empty margin.
        lo = max(data_min, q1 - TUKEY_K * iqr)
        hi = min(data_max, q3 + TUKEY_K * iqr)
        if hi <= lo:  # heavy ties collapse the fences: show just the bulk value
            lo = hi = q1
        self._below = int((valid < lo).sum())
        self._above = int((valid > hi).sum())
        if hi <= lo:  # a single displayed value: give the axis a hair of width to draw on
            hi = lo + 1.0
        self._vmin, self._vmax = lo, hi
        nbins = int(min(50, max(10, round(np.sqrt(self._n)))))
        # range= excludes the clipped tails from the bars; they live in _below/_above.
        self._counts, self._edges = np.histogram(valid, bins=nbins, range=(lo, hi))
        self.update()

    def set_threshold(self, value: float) -> None:
        self._threshold = float(value)
        self.update()

    def set_op(self, op: str) -> None:
        self._op = op
        self.update()

    def percentile(self, p: float) -> float | None:
        """The value below which ``p`` percent of the loaded parcels fall (None if no data)."""
        if self._n == 0:
            return None
        return float(np.percentile(self._values, p))

    def median(self) -> float | None:
        """Median of the loaded values, or None if there were none (a sensible default line)."""
        return self.percentile(50)

    @property
    def has_data(self) -> bool:
        return self._n > 0

    @property
    def vmin(self) -> float:
        return self._vmin

    @property
    def vmax(self) -> float:
        return self._vmax

    # --- Geometry --------------------------------------------------------------

    def _plot_rect(self) -> QRectF:
        return QRectF(_MARGIN_X, _MARGIN_TOP,
                      max(1.0, self.width() - 2 * _MARGIN_X),
                      max(1.0, self.height() - _MARGIN_TOP - _MARGIN_BOTTOM))

    def _value_to_x(self, v: float, rect: QRectF) -> float:
        frac = (v - self._vmin) / (self._vmax - self._vmin)
        return rect.left() + min(1.0, max(0.0, frac)) * rect.width()

    def _x_to_value(self, x: float, rect: QRectF) -> float:
        frac = (x - rect.left()) / rect.width()
        return self._vmin + min(1.0, max(0.0, frac)) * (self._vmax - self._vmin)

    # --- Painting --------------------------------------------------------------

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        rect = self._plot_rect()

        if self._n == 0:
            painter.setPen(_LABEL)
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter,
                             "No values for this field in this neighborhood")
            return

        peak = max(1, int(self._counts.max()))
        centers = (self._edges[:-1] + self._edges[1:]) / 2
        matched = self._matched_mask(centers)
        painter.setPen(Qt.PenStyle.NoPen)
        for i, count in enumerate(self._counts):
            x0 = self._value_to_x(self._edges[i], rect)
            x1 = self._value_to_x(self._edges[i + 1], rect)
            h = (count / peak) * rect.height()
            painter.setBrush(_BAR_MATCH if matched[i] else _BAR)
            painter.drawRect(QRectF(x0, rect.bottom() - h, max(1.0, x1 - x0 - 1), h))

        # Baseline.
        painter.setPen(QPen(QColor(90, 90, 90), 1))
        painter.drawLine(QPointF(rect.left(), rect.bottom()), QPointF(rect.right(), rect.bottom()))

        # Threshold line + readout.
        lx = self._value_to_x(self._threshold, rect)
        painter.setPen(QPen(_LINE, 2))
        painter.drawLine(QPointF(lx, rect.top() - 4), QPointF(lx, rect.bottom() + 2))
        painter.setPen(_LINE)
        label = f"{self._op} {_fmt(self._threshold)}"
        tw = painter.fontMetrics().horizontalAdvance(label)
        tx = min(max(rect.left(), lx - tw / 2), rect.right() - tw)
        painter.drawText(QPointF(tx, _MARGIN_TOP - 6), label)

        # Min / max axis labels — these are the clipped bounds, with a tally of any
        # parcels beyond them so the hidden tails are disclosed, not silently dropped.
        painter.setPen(_LABEL)
        left = _fmt(self._vmin) + (f"  ◂{self._below:,}" if self._below else "")
        right = (f"{self._above:,}▸  " if self._above else "") + _fmt(self._vmax)
        painter.drawText(QRectF(rect.left(), rect.bottom() + 2, rect.width() / 2, _MARGIN_BOTTOM),
                         Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, left)
        painter.drawText(QRectF(rect.center().x(), rect.bottom() + 2, rect.width() / 2, _MARGIN_BOTTOM),
                         Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, right)

    def _matched_mask(self, centers: np.ndarray) -> np.ndarray:
        v = self._threshold
        if self._op in _RIGHT:
            return centers > v if self._op == ">" else centers >= v
        if self._op in _LEFT:
            return centers < v if self._op == "<" else centers <= v
        return np.zeros(centers.shape, dtype=bool)  # "=" / "≠": no directional shading

    # --- Interaction -----------------------------------------------------------

    def _set_from_x(self, x: float) -> None:
        if self._n == 0:
            return
        self.thresholdChanged.emit(self._x_to_value(x, self._plot_rect()))

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._set_from_x(event.position().x())

    def mouseMoveEvent(self, event) -> None:
        if event.buttons() & Qt.MouseButton.LeftButton:
            self._set_from_x(event.position().x())

    def keyPressEvent(self, event) -> None:
        if self._n == 0 or event.key() not in (Qt.Key.Key_Left, Qt.Key.Key_Right):
            super().keyPressEvent(event)
            return
        step = (self._vmax - self._vmin) / 100
        delta = -step if event.key() == Qt.Key.Key_Left else step
        self.thresholdChanged.emit(min(self._vmax, max(self._vmin, self._threshold + delta)))
