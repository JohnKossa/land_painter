"""Residual spatial autocorrelation of land ratios within one neighborhood.

Asks whether sale ratios cluster in space after the neighborhood's level is
removed, i.e. whether the land table misses a location gradient inside it.

1. Residual per sale: r = ln(land value / price) − median ln(ratio) over the
   neighborhood's sales (the ratio study's sales: usable vacant sales with a
   positive land value).
2. Neighbors: each sale's K nearest other sales in the neighborhood, never on
   the same parcel (a resale would be its own neighbor by construction).
3. Spatial lag: the mean of the neighbors' residuals.
4. Statistic: ρ = corr(r, lag), Moran's I with row-standardized weights in
   correlation form (so not on Moran's scale).
5. Null: residuals permuted among the neighborhood's sales; the p-value is
   one-sided, for positive clustering.
6. Time control: the same, with neighbors within WINDOW_DAYS of a sale's date
   excluded and refilled with the next-nearest eligible sales, so a surviving
   ρ is not nearby sales sharing a market moment. Pairs with a missing date are
   kept, since their timing can't be checked.

Computed only for the selected neighborhood (never county-wide, never for the
land table draft preview). The cost grows with the square of the number of sales
(the neighbor search) and with sales × permutations, so a neighborhood with ten
thousand vacant sales takes a second where one with a few hundred takes
milliseconds. Two things keep that off the common paths:

- the neighbors depend only on which sales are in the test and where and when
  they sold, not on any land value, so they are kept between calls: editing a
  land table reruns the permutations but not the neighbor search;
- the whole result is kept for the residuals it was computed from, so selecting
  a neighborhood again, or a change elsewhere in the county, costs nothing.

What is left (the first look at a large neighborhood, and each edit to its land
table) can be taken off the UI thread: ``prepare`` reads the session and is
cheap, ``run`` does the work from what it read and touches no session state.
"""

from __future__ import annotations

import hashlib
import threading
from collections import OrderedDict
from dataclasses import dataclass, field

import numpy as np
import polars as pl

from .sales import sales_in_scope

K = 8  # neighbors per sale (fewer if the neighborhood has fewer eligible sales)
WINDOW_DAYS = 90  # time control: neighbors sold within this many days are excluded
PERMUTATIONS = 999
SIGNIFICANCE = 0.05  # p-value below which clustering is highlighted
SEED = 0  # fixed, so the same neighborhood always reports the same p-value
_ROW_CHUNK = 1024  # rows of the distance matrix held at once
_PERM_CHUNK = 128  # permutations evaluated at once
_KEPT_NEIGHBORS = 8  # neighbor sets kept between calls (a few MB each for the largest neighborhoods)
_KEPT_RESULTS = 64  # test results kept between calls (small)
QUICK_SALES = 400  # a test on this many sales or fewer takes a few tens of ms: not worth a thread


@dataclass
class Autocorrelation:
    n: int  # sales with at least one neighbor
    rho: float | None
    null_mean: float | None  # mean ρ over the permutations
    p_value: float | None  # one-sided: share of permutations with ρ ≥ observed


@dataclass
class SpatialTest:
    n_sales: int  # sales in the test (ratio study sales)
    k: int  # neighbors per sale used (K, or fewer for small neighborhoods)
    all_pairs: Autocorrelation
    time_controlled: Autocorrelation  # neighbors within WINDOW_DAYS excluded
    # Where the clustering is, for saying which part of the map to look at: for each sale in the
    # test, its row in the sales table, its residual, and the mean residual of its neighbors.
    sale: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64), compare=False)
    residual: np.ndarray = field(default_factory=lambda: np.zeros(0), compare=False)
    lag: np.ndarray = field(default_factory=lambda: np.zeros(0), compare=False)  # NaN for a sale with no neighbors


def _digest(*arrays: np.ndarray | None) -> bytes:
    """Identifies the contents of the arrays, for keeping what was computed from them."""
    h = hashlib.blake2b(digest_size=16)
    for a in arrays:
        if a is None:
            h.update(b"-")
        else:
            a = np.ascontiguousarray(a)
            h.update(f"{a.dtype.str}{a.shape}".encode())
            h.update(a.data)
    return h.digest()


class _Kept:
    """The last few results by key, so the same question is not worked out twice."""

    def __init__(self, size: int):
        self.size = size
        self.items: OrderedDict[bytes, object] = OrderedDict()
        self.lock = threading.Lock()  # ``run`` may be on a worker thread

    def get(self, key: bytes):
        with self.lock:
            if key in self.items:
                self.items.move_to_end(key)
                return self.items[key]
            return None

    def put(self, key: bytes, value) -> None:
        with self.lock:
            self.items[key] = value
            self.items.move_to_end(key)
            while len(self.items) > self.size:
                self.items.popitem(last=False)


_neighbor_sets = _Kept(_KEPT_NEIGHBORS)
_results = _Kept(_KEPT_RESULTS)


def _nearest(d: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """The k smallest of each row of ``d`` (unordered), and which of them are finite."""
    nearest = np.argpartition(d, k - 1, axis=1)[:, :k] if k < d.shape[1] else np.argsort(d, axis=1)[:, :k]
    return nearest, np.isfinite(np.take_along_axis(d, nearest, axis=1))


def _neighbor_pair(xy: np.ndarray, parcel: np.ndarray, days: np.ndarray | None,
                   k: int) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray] | None]:
    """Nearest eligible neighbors, as (n, k) indices and a validity mask, twice: among all
    pairs, and (None without ``days``) with pairs sold within WINDOW_DAYS of each other left
    out, unless a date is missing. Pairs on the same parcel are never neighbors.

    The two share one pass over the distances, which is most of the work.
    """
    n = len(xy)
    x, y = np.ascontiguousarray(xy[:, 0]), np.ascontiguousarray(xy[:, 1])
    index, valid = np.zeros((n, k), dtype=np.int64), np.zeros((n, k), dtype=bool)
    timed = (np.zeros((n, k), dtype=np.int64), np.zeros((n, k), dtype=bool)) if days is not None else None
    for start in range(0, n, _ROW_CHUNK):
        rows = slice(start, min(start + _ROW_CHUNK, n))
        d = x[rows, None] - x[None, :]
        d *= d
        dy = y[rows, None] - y[None, :]
        dy *= dy
        d += dy
        d[parcel[rows, None] == parcel[None, :]] = np.inf  # includes the sale itself
        index[rows], valid[rows] = _nearest(d, k)
        if timed is not None:
            with np.errstate(invalid="ignore"):
                d[np.abs(days[rows, None] - days[None, :]) <= WINDOW_DAYS] = np.inf  # NaN compares False
            timed[0][rows], timed[1][rows] = _nearest(d, k)
    return (index, valid), timed


def _neighbors(xy: np.ndarray, parcel: np.ndarray, days: np.ndarray | None, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Nearest eligible neighbors: (n, k) indices and a validity mask.

    Pairs on the same parcel are never neighbors; with ``days`` given, neither
    are pairs sold within WINDOW_DAYS of each other (unless a date is missing).
    """
    all_pairs, timed = _neighbor_pair(xy, parcel, days, k)
    return all_pairs if timed is None else timed


def _rows_corr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pearson correlation of each row of ``a`` with the same row of ``b`` (NaN if constant)."""
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    denom = np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return (a * b).sum(axis=1) / denom


def _test(r: np.ndarray, index: np.ndarray, valid: np.ndarray) -> Autocorrelation:
    has = valid.any(axis=1)
    if has.sum() < 3:  # a correlation needs 3 points to mean anything
        return Autocorrelation(int(has.sum()), None, None, None)
    index, weights = index[has], valid[has].astype(float)
    count = weights.sum(axis=1)
    complete = bool(valid[has].all())  # every sale has all k neighbors: the usual case

    def rho(residuals: np.ndarray) -> np.ndarray:  # residuals: (m, n_all)
        # Gathered sale by sale (rows of the transpose), which reads memory in order: about
        # twice as fast as picking the neighbors' columns out of each permutation.
        gathered = np.ascontiguousarray(residuals.T)[index]  # (n, k, m)
        if not complete:
            gathered *= weights[:, :, None]
        lag = gathered.sum(axis=1).T / count
        return _rows_corr(residuals[:, has], lag)

    observed = rho(r[None, :])[0]
    if np.isnan(observed):  # all residuals (or lags) equal
        return Autocorrelation(int(has.sum()), None, None, None)
    rng = np.random.default_rng(SEED)
    null = []
    for start in range(0, PERMUTATIONS, _PERM_CHUNK):
        m = min(_PERM_CHUNK, PERMUTATIONS - start)
        null.append(rho(rng.permuted(np.broadcast_to(r, (m, len(r))), axis=1)))
    null = np.concatenate(null)
    null = null[~np.isnan(null)]
    p = (1 + int((null >= observed).sum())) / (1 + len(null))
    return Autocorrelation(int(has.sum()), float(observed), float(null.mean()) if len(null) else None, p)


@dataclass
class Prepared:
    """What the test needs from the session, read out of it: ``run`` works from this alone."""
    chosen: np.ndarray  # rows of the sales in the test
    parcel: np.ndarray  # their parcels
    r: np.ndarray  # their residuals
    xy: np.ndarray  # where they are
    days: np.ndarray | None  # when they sold (days since epoch, NaN where missing); None without dates
    k: int
    where: bytes  # identifies the neighbor search (see ``_neighbor_sets``)
    what: bytes  # identifies the whole test (see ``_results``)

    @property
    def quick(self) -> bool:
        """Whether ``run`` returns at once: already worked out, or few enough sales."""
        return len(self.chosen) <= QUICK_SALES or _results.get(self.what) is not None


def prepare(session, parcel_mask: np.ndarray, by_neighborhood: bool = False) -> Prepared | SpatialTest:
    """Read the test's inputs from the session: cheap, and the only part that touches it.
    Returns the result itself where there is nothing to work out (too few sales)."""
    empty = SpatialTest(0, 0, Autocorrelation(0, None, None, None), Autocorrelation(0, None, None, None))
    sales = session.dataset.sales
    if sales is None:
        return empty
    scope = sales_in_scope(session.sale_flags, sales, parcel_mask)
    sale_parcel, price = scope.parcel, scope.price
    land = session.land_values[sale_parcel]
    with np.errstate(invalid="ignore"):
        ok = scope.ok & scope.vacant & (land > 0)
    chosen = np.flatnonzero(ok)
    if len(chosen) < 2:
        return SpatialTest(len(chosen), 0, empty.all_pairs, empty.time_controlled)

    log_ratio = np.log(land[chosen] / price[chosen])
    parcel = sale_parcel[chosen]
    r = log_ratio - np.median(log_ratio)
    if by_neighborhood:
        hood = session.neighborhoods.assignment[parcel]
        for g in np.unique(hood):
            r[hood == g] = log_ratio[hood == g] - np.median(log_ratio[hood == g])
    lng_lat = session.layer.parcel_points(parcel)
    # Equirectangular projection: fine for ranking distances within a neighborhood
    xy = np.column_stack([lng_lat[:, 0] * np.cos(np.radians(lng_lat[:, 1].mean())), lng_lat[:, 1]])
    dates = sales["date"][chosen]
    days = (dates.cast(pl.Date).cast(pl.Int32).cast(pl.Float64).fill_null(np.nan).to_numpy()
            if dates.dtype.is_temporal() else None)  # days since epoch, NaN where missing
    k = min(K, len(chosen) - 1)
    where = _digest(xy, parcel, days, np.array([k]))
    return Prepared(chosen, parcel, r, xy, days, k, where, _digest(np.frombuffer(where, dtype=np.uint8), r))


def run(prepared: Prepared) -> SpatialTest:
    """Work the test out. Reads nothing but ``prepared``, so it can run on a worker thread."""
    r, k = prepared.r, prepared.k
    pair = _neighbor_sets.get(prepared.where)
    if pair is None:
        pair = _neighbor_pair(prepared.xy, prepared.parcel, prepared.days, k)
        _neighbor_sets.put(prepared.where, pair)
    (index, valid), timed_neighbors = pair
    tests = _results.get(prepared.what)
    if tests is None:
        tests = (_test(r, index, valid),
                 _test(r, *timed_neighbors) if timed_neighbors is not None else Autocorrelation(0, None, None, None))
        _results.put(prepared.what, tests)
    all_pairs, timed = tests
    count = valid.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        lag = np.where(count > 0, (r[index] * valid).sum(axis=1) / count, np.nan)
    return SpatialTest(len(prepared.chosen), k, all_pairs, timed, prepared.chosen, r, lag)


def residual_autocorrelation(session, parcel_mask: np.ndarray, by_neighborhood: bool = False) -> SpatialTest:
    """The test for the parcels in ``parcel_mask`` and their sales: one neighborhood, or, with
    ``by_neighborhood``, a region of several. Each sale's residual is then taken from its own
    neighborhood's median, so that neighborhoods sitting at different levels (a rate question)
    don't count as clustering, while a sale's neighbors can still lie across a boundary: what
    is left is a pattern in space that the neighborhoods and their tables don't explain."""
    prepared = prepare(session, parcel_mask, by_neighborhood)
    return prepared if isinstance(prepared, SpatialTest) else run(prepared)
