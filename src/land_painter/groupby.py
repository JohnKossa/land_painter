"""Group-by summaries: counts and medians of something, by the values of something else.

The grouping half turns a per-item array into a group number per item plus the groups' labels:
a categorical field's values, a numeric field cut into quantile bins, or sale dates by period.
The summarising half reduces a numeric array per group. No session knowledge here: callers
pass arrays aligned to whatever they are counting (parcels, or sales).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

PERIODS = ("year", "quarter", "month")
MISSING = -1  # the group number of an item with no value to group by


@dataclass
class Groups:
    codes: np.ndarray  # per item: its group's position in ``labels``, or MISSING
    labels: list[str]
    ordered: bool  # the labels have a natural order (bins, periods); otherwise sort by size

    def sizes(self) -> np.ndarray:
        return np.bincount(self.codes[self.codes != MISSING], minlength=len(self.labels))


def by_category(values: np.ndarray) -> Groups:
    """Group by the text values of an object array (None where missing)."""
    present = np.array([v is not None for v in values], dtype=bool)
    codes = np.full(len(values), MISSING, dtype=np.int64)
    if not present.any():
        return Groups(codes, [], False)
    labels, inverse = np.unique(values[present].astype(str), return_inverse=True)
    codes[present] = inverse
    return Groups(codes, [str(label) for label in labels], False)


def _number(value: float) -> str:
    return f"{value:,.0f}" if abs(value) >= 1000 or float(value).is_integer() else f"{value:,.4g}"


def by_quantile(values: np.ndarray, bins: int) -> Groups:
    """Group a numeric array (NaN where missing) into up to ``bins`` groups of about equal size.
    Fewer when the values repeat too much to cut that finely."""
    values = values.astype(float)
    present = np.isfinite(values)
    codes = np.full(len(values), MISSING, dtype=np.int64)
    if not present.any():
        return Groups(codes, [], True)
    edges = np.unique(np.quantile(values[present], np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:
        codes[present] = 0
        return Groups(codes, [_number(edges[0])], True)
    codes[present] = np.searchsorted(edges[1:-1], values[present], side="right")
    labels = [f"{_number(low)} to {_number(high)}" for low, high in zip(edges[:-1], edges[1:])]
    return Groups(codes, labels, True)


def by_period(dates: pl.Series, period: str) -> Groups:
    """Group dates by calendar year, quarter ("2024-Q3") or month ("2024-07"), oldest first."""
    if period not in PERIODS:
        raise ValueError(period)
    if not dates.dtype.is_temporal():
        raise ValueError("The dates were not read as dates")
    year = dates.dt.year().to_numpy().astype(float)
    month = dates.dt.month().to_numpy().astype(float)
    present = np.isfinite(year)
    codes = np.full(len(year), MISSING, dtype=np.int64)
    if not present.any():
        return Groups(codes, [], True)
    y, m = year[present].astype(int), month[present].astype(int)
    if period == "year":
        keys, text = y, lambda k: str(k)
    elif period == "quarter":
        keys, text = y * 4 + (m - 1) // 3, lambda k: f"{k // 4}-Q{k % 4 + 1}"
    else:
        keys, text = y * 12 + (m - 1), lambda k: f"{k // 12}-{k % 12 + 1:02d}"
    found, inverse = np.unique(keys, return_inverse=True)
    codes[present] = inverse
    return Groups(codes, [text(int(k)) for k in found], True)


@dataclass
class Summary:
    n: int  # items with a value
    median: float
    q25: float
    q75: float
    mean: float
    total: float


def summarize(values: np.ndarray) -> Summary | None:
    """Of the finite ``values``; None when there are none."""
    values = values[np.isfinite(values)]
    if not len(values):
        return None
    q25, median, q75 = (float(q) for q in np.percentile(values, [25, 50, 75]))
    return Summary(len(values), median, q25, q75, float(values.mean()), float(values.sum()))


def members(groups: Groups) -> list[np.ndarray]:
    """The item positions of each group, in label order."""
    order = np.argsort(groups.codes, kind="stable")
    ordered = groups.codes[order]
    bounds = np.searchsorted(ordered, np.arange(len(groups.labels) + 1))
    return [order[bounds[g]:bounds[g + 1]] for g in range(len(groups.labels))]
