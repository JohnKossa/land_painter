"""Metrics, tests, and evidence for land tables.

A statistic is ``None`` ("Undefined" in the UI) only when it cannot be
computed for lack of sales (or a zero divisor that follows from it).

Sales used: not disqualified, with a positive price and a known vacant /
improved value. Allocation ratios use the depreciated cost of improvements.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .data.config import CONTINUOUS, DEPRECIATED_COST, ROLL_LAND
from .land_table import LOT, FlatRate, LandTable, MarginalRate, components, evaluate, excess_quantity
from .sales import KNOWN_GOOD, sales_in_scope

# --- Statistics -----------------------------------------------------------------------


# Horizontal uniformity (CHD), after the Center for Land Economics' "Mass Appraisal for
# the Masses": no official standard, so these are its rules of thumb.
CHD_TARGET = 15.0  # median CHD at or below this is good
CHD_MIN_PARCELS = 15  # fewer parcels make a CHD unreliable


# Acceptable ranges, from the IAAO Standard on Ratio Studies (vacant land COD upper bound;
# PRD and PRB general guidance). Values outside are highlighted wherever they are shown.
TARGETS = {
    "median": (0.90, 1.10),
    "cod": (0.0, 25.0),
    "prd": (0.98, 1.03),
    "prb": (-0.05, 0.05),
    "chd": (0.0, CHD_TARGET),  # rule of thumb, not an IAAO standard
}
RATIO_STATS = ("median", "cod", "prd", "prb")


def in_target(name: str, value: float | None) -> bool | None:
    """Whether ``value`` is inside the target range for ``name``; None when it is undefined."""
    if value is None:
        return None
    low, high = TARGETS[name]
    return low <= value <= high


@dataclass
class RatioStudy:
    n: int
    median: float | None
    cod: float | None
    prd: float | None
    prb: float | None

    def outside_targets(self) -> list[str]:
        """The statistics that are defined and outside their target range (the highlighted ones)."""
        return [name for name in RATIO_STATS if in_target(name, getattr(self, name)) is False]


def cod(values: np.ndarray) -> float | None:
    """Coefficient of dispersion about the median, in percent."""
    if len(values) == 0:
        return None
    median = np.median(values)
    if median == 0:
        return None
    return float(100 * np.mean(np.abs(values - median)) / median)


def cov(values: np.ndarray) -> float | None:
    """Coefficient of variation (sample standard deviation / mean), in percent."""
    if len(values) < 2:
        return None
    mean = np.mean(values)
    if mean == 0:
        return None
    return float(100 * np.std(values, ddof=1) / mean)


def ratio_study(assessed: np.ndarray, price: np.ndarray) -> RatioStudy:
    """IAAO ratio statistics for assessed (land) values against sale prices."""
    n = len(price)
    if n == 0:
        return RatioStudy(0, None, None, None, None)
    ratios = assessed / price
    median = float(np.median(ratios))
    total_assessed = assessed.sum()
    prd = float(np.mean(ratios) / (total_assessed / price.sum())) if total_assessed != 0 else None
    prb = None
    if n >= 2 and median != 0:
        proxy = 0.5 * price + 0.5 * assessed / median
        if np.all(proxy > 0):
            x = np.log2(proxy)
            if np.ptp(x) > 0:
                y = (ratios - median) / median
                prb = float(np.polyfit(x, y, 1)[0])
    return RatioStudy(n, median, cod(ratios), prd, prb)


@dataclass
class Range:
    n: int
    minimum: float
    mean: float
    maximum: float


def value_range(values: np.ndarray) -> Range | None:
    if len(values) == 0:
        return None
    return Range(len(values), float(values.min()), float(values.mean()), float(values.max()))


def _median(values: np.ndarray) -> float | None:
    return float(np.median(values)) if len(values) else None


# --- Unit of measure scoring --------------------------------------------------------------
# Spread is measured on log(value per unit): scale-free like COV (its SD is
# roughly the COV for small spreads) and tolerant of the usual right skew.
# Non-positive cost residuals have no log and are left out.

MIN_SALES = 5  # per group (vacant / improved) for that group's spread to count
NOISE_FLOOR = 1e-6  # smallest log variance used as a group's noise, so weights stay finite


def log_variance(values: np.ndarray) -> float | None:
    """Sample variance of log(values); None with fewer than MIN_SALES values."""
    if len(values) < MIN_SALES:
        return None
    return float(np.var(np.log(values), ddof=1))


def as_percent(variance: float | None) -> float | None:
    """A log variance as its SD in percent, comparable to a COV."""
    return None if variance is None else float(100 * np.sqrt(variance))


def weighted_log_spread(groups: list[tuple[np.ndarray, float]]) -> float:
    """Weighted SD (in percent) of log(values) around one shared weighted mean.

    ``groups`` is (values, weight per value). Weights are reliability weights,
    so the variance uses the matching small-sample correction. Because every
    group is measured against the same mean, a level gap between groups adds
    to the spread.
    """
    x = np.concatenate([np.log(values) for values, _ in groups])
    w = np.concatenate([np.full(len(values), weight) for values, weight in groups])
    total = w.sum()
    mean = (w * x).sum() / total
    variance = (w * (x - mean) ** 2).sum() / (total - (w ** 2).sum() / total)
    return float(100 * np.sqrt(variance))


# --- Neighborhood metrics ------------------------------------------------------------------


# A unit of measure is only suggested when at least this share of the parcels has a value above
# zero under it: a land table on a unit most parcels lack would leave most of them without land.
# A field that sits on few parcels can still fit the few sales it is on very well, which is why
# coverage is checked first and the spread only compared among the units that pass.
MIN_UNIT_COVERAGE = 0.90


def unit_coverage(dataset, unit: str, parcels: np.ndarray) -> float:
    """Share of ``parcels`` with a value above zero in ``unit`` (1.0 when there are none)."""
    if not len(parcels):
        return 1.0
    with np.errstate(invalid="ignore"):
        return float((dataset.unit_values(unit)[parcels] > 0).mean())


@dataclass
class UnitEvidence:
    unit: str
    vacant: Range | None  # sale price / units, usable vacant sales
    residual: Range | None  # (sale price − depreciated cost) / units, usable improved sales
    vacant_spread: float | None = None  # SD of log(vacant price per unit), percent; None below MIN_SALES
    residual_spread: float | None = None  # same for positive residuals per unit
    residuals_dropped: int = 0  # improved sales with a residual ≤ 0 (no log), left out of the spreads
    score: float | None = None  # precision-weighted spread of both groups, percent; lowest is best
    roll: Range | None = None  # previous roll land value / units across the parcels; a reference, not scored
    coverage: float = 1.0  # share of the parcels with a value above zero; below MIN_UNIT_COVERAGE it isn't suggested

    @property
    def covers(self) -> bool:
        return self.coverage >= MIN_UNIT_COVERAGE


# Previous roll comparison. A parcel whose land value moved more than this
# share either way counts as a big mover. One constant for now; meant to
# become a user setting.
MOVE_THRESHOLD = 0.25


@dataclass
class RollComparison:
    """This neighborhood's land values against the previous roll's (when roll land value is mapped)."""
    n_compared: int  # parcels with both a positive roll value and a new land value
    n_no_roll: int  # parcels with a new land value but no positive roll value
    n_no_value: int  # parcels with a positive roll value but no new land value
    median_change: float | None  # median of new / roll − 1
    q25: float | None
    q75: float | None
    threshold: float
    n_up: int  # change > +threshold
    n_down: int  # change < −threshold
    roll_ratio: RatioStudy  # the roll's land values against the same vacant sales


@dataclass
class UnitWeights:
    """Per-sale weights for the unit score, fixed per neighborhood (the same for every unit).

    A group's noise is its lowest log variance across the candidate units: the
    spread left even under the best-fitting unit. Each sale is weighted by the
    inverse of its group's noise. None means the group has too few sales.
    """
    vacant_noise: float | None = None  # as SD in percent
    improved_noise: float | None = None
    vacant_weight: float | None = None  # per sale
    improved_weight: float | None = None


@dataclass
class Metrics:
    n_parcels: int
    n_vacant: int  # usable vacant sales in scope
    n_improved: int  # usable improved sales in scope
    ratio: RatioStudy  # vacant sales with a land value
    spread_unit: str | None  # unit used for the CHD (and the vacant-sales allocation)
    chd: float | None  # coefficient of horizontal dispersion: COD of land value per unit across parcels
    allocation_table: float | None  # median land allocation of built parcels, land from the land table
    allocation_vacant: float | None  # same, land from vacant sales' mean price per unit
    allocation_sales: float | None  # median (price − cost) / price of improved sales
    over_price: int  # usable sales whose land value exceeds the sale price
    over_price_checked: int  # usable sales with a land value
    evidence: list[UnitEvidence] = field(default_factory=list)
    best_unit: str | None = None  # lowest precision-weighted spread (UnitEvidence.score)
    weights: UnitWeights = field(default_factory=UnitWeights)
    chd_n: int = 0  # parcels in the CHD (a land value and positive units)
    roll: RollComparison | None = None  # None when roll land value isn't mapped

    @property
    def has_cost(self) -> bool:
        return self.allocation_table is not None or self.allocation_sales is not None


def _unit_evidence(dataset, sale_parcel, price, cost, vacant_sales: np.ndarray,
                   improved_sales: np.ndarray, parcels: np.ndarray) -> tuple[list[UnitEvidence], str | None,
                                                                             UnitWeights]:
    """Evidence for every unit, the best unit, and the weights used to pick it.

    Only units that cover MIN_UNIT_COVERAGE of ``parcels`` can be the best unit; the others
    are still scored and shown. Scoring: per group, the noise is the lowest log variance across units
    (fixed per neighborhood, so all units are scored with the same weights);
    each sale is weighted by 1 / its group's noise; the score is the weighted
    spread of log(value per unit) of both groups around one shared mean. A
    unit is scored only if every group with a noise estimate has at least
    MIN_SALES usable values under it, so the scores stay comparable.
    """
    rows = []  # (name, vacant per unit, all residuals per unit, positive residuals per unit)
    for name in dataset.unit_names():
        units = dataset.unit_values(name)
        v_units = units[sale_parcel[vacant_sales]] if len(vacant_sales) else np.zeros(0)
        v_ok = v_units > 0
        per_unit = price[vacant_sales][v_ok] / v_units[v_ok] if len(vacant_sales) else np.zeros(0)
        residual = np.zeros(0)
        if cost is not None and len(improved_sales):
            i_units = units[sale_parcel[improved_sales]]
            i_cost = cost[sale_parcel[improved_sales]]
            i_ok = (i_units > 0) & ~np.isnan(i_cost)
            residual = (price[improved_sales][i_ok] - i_cost[i_ok]) / i_units[i_ok]
        rows.append((name, per_unit, residual, residual[residual > 0]))

    v_vars = [log_variance(v) for _, v, _, _ in rows]
    r_vars = [log_variance(r) for _, _, _, r in rows]
    known_v, known_r = [v for v in v_vars if v is not None], [v for v in r_vars if v is not None]
    v_noise = max(min(known_v), NOISE_FLOOR) if known_v else None
    r_noise = max(min(known_r), NOISE_FLOOR) if known_r else None
    weights = UnitWeights(as_percent(v_noise), as_percent(r_noise),
                          1 / v_noise if v_noise else None, 1 / r_noise if r_noise else None)

    evidence = []
    for (name, per_unit, residual, positive), v_var, r_var in zip(rows, v_vars, r_vars):
        groups = []
        complete = v_noise is not None or r_noise is not None
        if v_noise is not None:
            complete &= v_var is not None
            groups.append((per_unit, weights.vacant_weight))
        if r_noise is not None:
            complete &= r_var is not None
            groups.append((positive, weights.improved_weight))
        score = weighted_log_spread(groups) if complete else None
        evidence.append(UnitEvidence(
            name, value_range(per_unit), value_range(residual) if cost is not None else None,
            as_percent(v_var), as_percent(r_var), len(residual) - len(positive), score,
            coverage=unit_coverage(dataset, name, parcels)))
    scored = [e for e in evidence if e.score is not None and e.covers]
    best_unit = min(scored, key=lambda e: e.score).unit if scored else None
    return evidence, best_unit, weights


def roll_land_values(dataset) -> np.ndarray | None:
    """The previous roll's land value per parcel (NaN where missing), or None if not mapped."""
    if ROLL_LAND not in dataset.parcels.columns:
        return None
    return dataset.float_column(ROLL_LAND)


def roll_change(roll: np.ndarray, land: np.ndarray, parcels: np.ndarray) -> np.ndarray:
    """new ÷ roll − 1 for those of ``parcels`` with a positive roll value and a new land value
    (a new value of 0 is a real −100% move)."""
    old, new = roll[parcels], land[parcels]
    with np.errstate(invalid="ignore"):
        both = (old > 0) & ~np.isnan(new)
    return new[both] / old[both] - 1


def roll_comparison(roll: np.ndarray, land: np.ndarray, parcels: np.ndarray, vacant_land_roll: np.ndarray,
                    vacant_price: np.ndarray, threshold: float = MOVE_THRESHOLD) -> RollComparison:
    """Compare new land values with the roll's on ``parcels``; the roll's ratio study on the given sales."""
    old, new = roll[parcels], land[parcels]
    with np.errstate(invalid="ignore"):
        has_old, has_new = old > 0, ~np.isnan(new)
        both = has_old & has_new
    change = roll_change(roll, land, parcels)
    q25, median, q75 = (float(q) for q in np.percentile(change, [25, 50, 75])) if len(change) else (None,) * 3
    with np.errstate(invalid="ignore"):
        priced = vacant_land_roll > 0
    return RollComparison(int(both.sum()), int((has_new & ~has_old).sum()), int((has_old & ~has_new).sum()),
                          median, q25, q75, threshold, int((change > threshold).sum()),
                          int((change < -threshold).sum()),
                          ratio_study(vacant_land_roll[priced], vacant_price[priced]))


def _sales_arrays(session, parcel_mask: np.ndarray):
    """(sale parcel, price, vacant-sale indices, improved-sale indices) in scope.

    The arrays are None / empty when the session has no sales, so every metric
    block can treat "no sales" uniformly.
    """
    sales = session.dataset.sales
    if sales is None:
        empty = np.zeros(0, dtype=np.int64)
        return None, None, empty, empty
    scope = sales_in_scope(session.sale_flags, sales, parcel_mask)
    return scope.parcel, scope.price, scope.vacant_sales, scope.improved_sales


def _vacant_ratio_study(land, sale_parcel, price, vacant_sales) -> RatioStudy:
    """Ratio study over the vacant sales whose parcel has a land value."""
    if not len(vacant_sales):
        return ratio_study(np.zeros(0), np.zeros(0))
    v_land = land[sale_parcel[vacant_sales]]
    valued = ~np.isnan(v_land)
    return ratio_study(v_land[valued], price[vacant_sales][valued])


def _roll_ratio_study(roll, sale_parcel, price, vacant_sales) -> RatioStudy:
    """The previous roll's ratio study over the vacant sales whose parcel has a positive roll value."""
    if not len(vacant_sales):
        return ratio_study(np.zeros(0), np.zeros(0))
    v_roll = roll[sale_parcel[vacant_sales]]
    with np.errstate(invalid="ignore"):
        priced = v_roll > 0
    return ratio_study(v_roll[priced], price[vacant_sales][priced])


def ratio_studies(session, parcel_mask: np.ndarray,
                  land: np.ndarray | None = None) -> tuple[RatioStudy, RatioStudy | None]:
    """The ratio study on the usable vacant sales of the masked parcels, and the previous roll's
    on the same sales (None when roll land value isn't mapped). The mask can span any set of
    neighborhoods; for one neighborhood these equal ``compute``'s ``ratio`` and ``roll.roll_ratio``.
    ``land`` overrides the session's land values."""
    land = session.land_values if land is None else land
    sale_parcel, price, vacant_sales, _ = _sales_arrays(session, parcel_mask)
    study = _vacant_ratio_study(land, sale_parcel, price, vacant_sales)
    roll = roll_land_values(session.dataset)
    return study, None if roll is None else _roll_ratio_study(roll, sale_parcel, price, vacant_sales)


def ratio_by_neighborhood(session, neighborhoods, land: np.ndarray | None = None) -> dict[int, RatioStudy]:
    """The vacant-sale ratio study of each of ``neighborhoods`` (the parcels directly in each),
    grouping the sales once. ``land`` overrides the session's land values."""
    land = session.land_values if land is None else land
    sales = session.dataset.sales
    if sales is None:
        return {int(n): ratio_study(np.zeros(0), np.zeros(0)) for n in neighborhoods}
    scope = sales_in_scope(session.sale_flags, sales)
    vacant = scope.vacant_sales
    grouped = _group(vacant, session.neighborhoods.assignment[scope.parcel[vacant]])
    none = np.zeros(0, dtype=np.int64)
    return {int(n): _vacant_ratio_study(land, scope.parcel, scope.price, grouped.get(int(n), none))
            for n in neighborhoods}


def improved_land_ratios(session, parcel_mask: np.ndarray, land: np.ndarray | None = None) -> np.ndarray:
    """Land value ÷ (price − depreciated cost) for the usable improved sales of the masked
    parcels that have a land value, a cost and a positive residual. Empty without a cost."""
    dataset = session.dataset
    if dataset.sales is None or DEPRECIATED_COST not in dataset.parcels.columns:
        return np.zeros(0)
    land = session.land_values if land is None else land
    scope = sales_in_scope(session.sale_flags, dataset.sales, parcel_mask)
    improved = scope.improved_sales
    parcel = scope.parcel[improved]
    residual = scope.price[improved] - dataset.float_column(DEPRECIATED_COST)[parcel]
    with np.errstate(invalid="ignore"):
        ok = (residual > 0) & ~np.isnan(land[parcel])
    return land[parcel][ok] / residual[ok]


def _chd(dataset, unit, parcels, land) -> tuple[float | None, int]:
    """Horizontal uniformity: (COD of land value per unit across parcels, parcel count)."""
    units = dataset.unit_values(unit)[parcels]
    p_land = land[parcels]
    ok = ~np.isnan(p_land) & (units > 0)
    return cod(p_land[ok] / units[ok]), int(ok.sum())


def _allocations(dataset, unit, parcels, land, cost, sale_parcel, price,
                 vacant_sales, improved_sales) -> tuple[float | None, float | None, float | None]:
    """Median land allocation of built parcels, from the land table, vacant sales, and improved sales."""
    if cost is None:
        return None, None, None
    p_land, p_cost = land[parcels], cost[parcels]
    units = dataset.unit_values(unit)[parcels]
    built = p_cost > 0
    allocation_vacant = allocation_sales = None
    with np.errstate(divide="ignore", invalid="ignore"):
        table_ok = built & ~np.isnan(p_land)
        allocation_table = _median(p_land[table_ok] / (p_land[table_ok] + p_cost[table_ok]))
        vacant_units = dataset.unit_values(unit)[sale_parcel[vacant_sales]] if len(vacant_sales) else np.zeros(0)
        rate_ok = vacant_units > 0
        if rate_ok.any():
            rate = np.mean(price[vacant_sales][rate_ok] / vacant_units[rate_ok])
            implied = rate * units
            implied_ok = built & ~np.isnan(implied)
            allocation_vacant = _median(implied[implied_ok] / (implied[implied_ok] + p_cost[implied_ok]))
        if len(improved_sales):
            s_cost = cost[sale_parcel[improved_sales]]
            s_ok = s_cost > 0
            allocation_sales = _median(1 - s_cost[s_ok] / price[improved_sales][s_ok])
    return allocation_table, allocation_vacant, allocation_sales


def _over_price(land, sale_parcel, price, vacant_sales, improved_sales) -> tuple[int, int]:
    """(sales whose land value exceeds their price, sales with a land value) over all usable sales."""
    all_sales = np.concatenate([vacant_sales, improved_sales])
    if not len(all_sales):
        return 0, 0
    s_land = land[sale_parcel[all_sales]]
    valued = ~np.isnan(s_land)
    return int((s_land[valued] > price[all_sales][valued]).sum()), int(valued.sum())


def _roll_evidence_and_comparison(dataset, evidence, parcels, land, sale_parcel, price, vacant_sales,
                                  move_threshold) -> RollComparison | None:
    """Fill each evidence row's roll range and return the roll comparison; None if roll land isn't mapped."""
    roll = roll_land_values(dataset)
    if roll is None:
        return None
    p_roll = roll[parcels]
    for e in evidence:
        e_units = dataset.unit_values(e.unit)[parcels]
        with np.errstate(invalid="ignore"):
            ok = (p_roll > 0) & (e_units > 0)
        e.roll = value_range(p_roll[ok] / e_units[ok])
    v_parcels = sale_parcel[vacant_sales] if len(vacant_sales) else np.zeros(0, dtype=np.int64)
    v_price = price[vacant_sales] if len(vacant_sales) else np.zeros(0)
    return roll_comparison(roll, land, parcels, roll[v_parcels], v_price, move_threshold)


def compute(session, parcel_mask: np.ndarray, unit: str | None = None, land: np.ndarray | None = None,
            move_threshold: float = MOVE_THRESHOLD) -> Metrics:
    """Metrics for the parcels in ``parcel_mask`` (and the sales on them).

    ``unit`` is the land table's unit of measure, used for the land value
    spread and the vacant-sales allocation; None picks the best unit.
    ``land`` overrides the session's land values (e.g. to preview a draft).
    ``move_threshold`` is the change from the previous roll that counts as a big mover.
    """
    dataset = session.dataset
    land = session.land_values if land is None else land
    cost = dataset.float_column(DEPRECIATED_COST) if DEPRECIATED_COST in dataset.parcels.columns else None
    parcels = np.flatnonzero(parcel_mask)
    sale_parcel, price, vacant_sales, improved_sales = _sales_arrays(session, parcel_mask)

    evidence, best_unit, weights = _unit_evidence(dataset, sale_parcel, price, cost, vacant_sales, improved_sales,
                                                  parcels)
    unit = unit or best_unit or LOT

    ratio = _vacant_ratio_study(land, sale_parcel, price, vacant_sales)
    chd, chd_n = _chd(dataset, unit, parcels, land)
    allocation_table, allocation_vacant, allocation_sales = _allocations(
        dataset, unit, parcels, land, cost, sale_parcel, price, vacant_sales, improved_sales)
    over, checked = _over_price(land, sale_parcel, price, vacant_sales, improved_sales)
    comparison = _roll_evidence_and_comparison(
        dataset, evidence, parcels, land, sale_parcel, price, vacant_sales, move_threshold)

    return Metrics(len(parcels), len(vacant_sales), len(improved_sales), ratio, unit, chd,
                   allocation_table, allocation_vacant, allocation_sales, over, checked, evidence, best_unit,
                   weights, chd_n, comparison)


@dataclass
class Preview:
    """A neighborhood under a candidate land table (e.g. the panel's draft), nothing applied."""
    parcels: np.ndarray  # the parcels directly in the neighborhood
    values: np.ndarray  # their land values under the candidate
    land: np.ndarray  # every parcel's land value, with the candidate's in place
    metrics: Metrics  # the neighborhood's metrics under the candidate


def preview(session, neighborhood: int, table: LandTable | None,
            move_threshold: float = MOVE_THRESHOLD) -> Preview:
    """What ``neighborhood`` would look like with ``table`` applied. Changes nothing."""
    parcels, values = session.values_for(neighborhood, table)
    land = session.land_values.copy()
    land[parcels] = values
    mask = np.zeros(len(land), dtype=bool)
    mask[parcels] = True
    return Preview(parcels, values, land,
                   compute(session, mask, table.unit if table else None, land, move_threshold))


# --- Every neighborhood at once -------------------------------------------------------------
# One row of headline metrics per neighborhood, to find where to look. It computes only these
# columns, grouping the sales once, instead of running ``compute`` (with its evidence for every
# unit) per neighborhood. Each value equals what ``compute`` reports for that neighborhood.


@dataclass
class NeighborhoodRow:
    index: int
    name: str
    path: str  # names from the root down, e.g. "Everything / North / Lakefront"
    n_parcels: int  # directly in it
    unit: str | None  # the land table's unit; None without a land table
    rate: float | None  # the land table's flat rate
    n_adjustments: int
    n_vacant: int  # usable vacant sales
    ratio: RatioStudy  # those with a land value
    chd: float | None
    chd_n: int
    over_price: int  # usable sales whose land value exceeds the sale price
    over_price_checked: int
    roll_change: float | None  # median change from the previous roll; None when not mapped or not comparable
    roll_ratio: RatioStudy | None = None  # the previous roll's ratio study on the same sales; None when not mapped


def _group(indices: np.ndarray, keys: np.ndarray) -> dict[int, np.ndarray]:
    """``indices`` split by their ``keys``."""
    order = np.argsort(keys, kind="stable")
    found, starts = np.unique(keys[order], return_index=True)
    return {int(k): part for k, part in zip(found, np.split(indices[order], starts[1:]))}


def neighborhood_table(session) -> list[NeighborhoodRow]:
    """A row for every live neighborhood, covering the parcels directly in it."""
    dataset, model, land = session.dataset, session.neighborhoods, session.land_values
    roll = roll_land_values(dataset)
    members = dict(session.parcel_groups())
    none = np.zeros(0, dtype=np.int64)
    sale_parcel = price = None
    vacant: dict[int, np.ndarray] = {}
    improved: dict[int, np.ndarray] = {}
    if dataset.sales is not None:
        scope = sales_in_scope(session.sale_flags, dataset.sales)
        sale_parcel, price = scope.parcel, scope.price
        of_sale = model.assignment[sale_parcel]
        vacant = _group(scope.vacant_sales, of_sale[scope.vacant_sales])
        improved = _group(scope.improved_sales, of_sale[scope.improved_sales])

    rows = []
    for index in model.live():
        neighborhood = model.neighborhoods[index]
        table = neighborhood.table
        parcels = members.get(index, none)
        v, i = vacant.get(index, none), improved.get(index, none)
        chd, chd_n = _chd(dataset, table.unit if table else LOT, parcels, land)
        over, checked = _over_price(land, sale_parcel, price, v, i)
        change = roll_change(roll, land, parcels) if roll is not None else none
        rows.append(NeighborhoodRow(
            index, neighborhood.name, model.path(index), len(parcels), table.unit if table else None,
            getattr(table.rate, "rate", None) if table else None, len(table.adjustments) if table else 0,
            len(v), _vacant_ratio_study(land, sale_parcel, price, v), chd, chd_n, over, checked,
            float(np.median(change)) if len(change) else None,
            _roll_ratio_study(roll, sale_parcel, price, v) if roll is not None else None))
    return rows


# --- Sales against the rate model ---------------------------------------------------------------
# For drawing a neighborhood's sales beside its rate (a flat rate's line, a marginal rate
# table's curve). The rate model gives a parcel's *base* value, before adjustments, so each
# sale is brought back to the base value it implies: its market land value with the table's
# additions taken off and its multipliers divided out. A lake sale under a ×1.3 lake adjustment
# then sits on the curve if the table is right, not 30% above it.


@dataclass
class BaseValueEvidence:
    units: np.ndarray  # the sold parcel's quantity of the table's unit
    value: np.ndarray  # the base value the sale implies
    vacant: np.ndarray  # True for a vacant sale; improved sales use price − depreciated cost
    sale: np.ndarray  # sale row of each


def base_value_evidence(session, neighborhood: int, table: LandTable) -> BaseValueEvidence:
    """The usable sales directly in ``neighborhood``, each as (units, implied base value) under
    ``table``'s unit and adjustments. Left out: sales on parcels without positive units, with a
    multiplier of 0 or less, and improved sales without a depreciated cost."""
    dataset = session.dataset
    none = BaseValueEvidence(np.zeros(0), np.zeros(0), np.zeros(0, dtype=bool), np.zeros(0, dtype=np.int64))
    if dataset.sales is None:
        return none
    parcels = np.flatnonzero(session.neighborhoods.assignment == neighborhood)
    if not len(parcels):
        return none
    units = np.full(session.layer.n_parcels, np.nan)
    multiplier = np.full(session.layer.n_parcels, np.nan)
    addition = np.full(session.layer.n_parcels, np.nan)
    units[parcels] = dataset.unit_values(table.unit)[parcels]
    _, multiplier[parcels], addition[parcels] = components(table, units[parcels], dataset.characteristic, parcels)
    mask = np.zeros(session.layer.n_parcels, dtype=bool)
    mask[parcels] = True
    scope = sales_in_scope(session.sale_flags, dataset.sales, mask)
    market = np.where(scope.vacant, scope.price, np.nan)
    if DEPRECIATED_COST in dataset.parcels.columns:
        market = np.where(scope.vacant, scope.price, scope.price - dataset.float_column(DEPRECIATED_COST)[scope.parcel])
    parcel = scope.parcel
    with np.errstate(invalid="ignore", divide="ignore"):
        value = (market - addition[parcel]) / multiplier[parcel]
        keep = scope.ok & np.isfinite(value) & (units[parcel] > 0) & (multiplier[parcel] > 0)
    chosen = np.flatnonzero(keep)
    return BaseValueEvidence(units[parcel[chosen]], value[chosen], scope.vacant[chosen], chosen)


# --- Solving for the rate ---------------------------------------------------------------------
# The flat rate that puts a neighborhood's median ratio on target, for a given unit and set of
# adjustments. Solved separately on each market, because they often disagree and which one
# represents the neighborhood is a judgment: on vacant sales the ratio is land value ÷ price,
# on improved sales land value ÷ (price − depreciated cost).
#
# A parcel's land value is rate × (units × multipliers) + additions, so each sale's ratio is a
# straight line in the rate and the median ratio rises with it. Without additions the answer
# is exact; with them it is found by bisection.


@dataclass
class RateSolution:
    rate: float | None  # None when no rate reaches the target (see ``problem``)
    n: int  # sales it was solved on
    problem: str | None = None


def _solve_rate(slope: np.ndarray, offset: np.ndarray, target: float) -> RateSolution:
    """The rate r at which median(r × slope + offset) is ``target``."""
    n = len(slope)
    if n == 0:
        return RateSolution(None, 0, "No usable sales with units to solve on.")
    if np.any(slope < 0):
        return RateSolution(None, n, "A negative multiplier makes some values fall as the rate rises.")

    def median_at(rate: float) -> float:
        return float(np.median(rate * slope + offset))

    if not np.any(offset):
        typical = float(np.median(slope))
        if typical <= 0:
            return RateSolution(None, n, "Most of the sales have no value at any rate (zero units or a zero "
                                         "multiplier).")
        return RateSolution(target / typical, n)
    if median_at(0.0) > target:
        return RateSolution(None, n, "The additions alone put the median ratio above the target, so no rate "
                                     "of 0 or more reaches it.")
    high = 1.0
    for _ in range(200):
        if median_at(high) >= target:
            break
        high *= 2
    else:
        return RateSolution(None, n, "No rate reaches the target: most of the sales have no value from the "
                                     "rate (zero units or a zero multiplier).")
    low = 0.0
    for _ in range(100):
        middle = (low + high) / 2
        if median_at(middle) >= target:
            high = middle
        else:
            low = middle
    return RateSolution(high, n)


def solve_rate(session, neighborhood: int, table: LandTable, target: float = 1.0) -> tuple[RateSolution, RateSolution]:
    """(on vacant sales, on improved sales): what puts the median ratio of the sales directly
    in ``neighborhood`` at ``target``, with ``table``'s unit and adjustments. For a flat rate
    that is the rate itself (the table's own is ignored). For a marginal rate table it is the
    factor to scale the curve by: its shape is kept and its level solved. Changes nothing."""
    dataset = session.dataset
    sales = dataset.sales
    if sales is None:
        none = RateSolution(None, 0, "This session has no sales.")
        return none, none
    parcels = np.flatnonzero(session.neighborhoods.assignment == neighborhood)
    per_rate = np.full(session.layer.n_parcels, np.nan)  # land value per dollar of rate
    fixed = np.full(session.layer.n_parcels, np.nan)  # the additions
    shape = table.rate if isinstance(table.rate, MarginalRate) else FlatRate(1.0)
    unit_table = LandTable(table.unit, shape, table.adjustments)
    base, multiplier, addition = components(unit_table, dataset.unit_values(table.unit)[parcels],
                                            dataset.characteristic, parcels)
    per_rate[parcels], fixed[parcels] = base * multiplier, addition
    mask = np.zeros(session.layer.n_parcels, dtype=bool)
    mask[parcels] = True
    scope = sales_in_scope(session.sale_flags, sales, mask)

    def solve(chosen: np.ndarray, market: np.ndarray) -> RateSolution:
        parcel = scope.parcel[chosen]
        with np.errstate(invalid="ignore"):
            ok = np.isfinite(per_rate[parcel]) & np.isfinite(fixed[parcel]) & (market > 0)
        return _solve_rate(per_rate[parcel][ok] / market[ok], fixed[parcel][ok] / market[ok], target)

    vacant = scope.vacant_sales
    on_vacant = solve(vacant, scope.price[vacant])
    if DEPRECIATED_COST not in dataset.parcels.columns:
        return on_vacant, RateSolution(None, 0, "No depreciated cost is mapped, so improved sales have no "
                                                "market land value.")
    improved = scope.improved_sales
    cost = dataset.float_column(DEPRECIATED_COST)[scope.parcel[improved]]
    return on_vacant, solve(improved, scope.price[improved] - cost)


def per_unit_land_evidence(session, parcel_mask: np.ndarray, unit: str) -> np.ndarray:
    """Per-unit land-value observations from sales on the masked parcels.

    Vacant sales contribute ``price / units``; improved sales contribute the land
    residual ``(price − depreciated cost) / units``. Used to calibrate a
    multiplier to market evidence. Only usable sales with a positive price and
    positive units count; improved sales also need a depreciated cost.
    """
    dataset = session.dataset
    sales = dataset.sales
    if sales is None:
        return np.zeros(0)
    scope = sales_in_scope(session.sale_flags, sales, parcel_mask)
    sale_parcel, price = scope.parcel, scope.price
    units_all = dataset.unit_values(unit)
    samples = []
    v = scope.vacant_sales
    if len(v):
        u = units_all[sale_parcel[v]]
        m = u > 0
        samples.append(price[v][m] / u[m])
    if DEPRECIATED_COST in dataset.parcels.columns:
        i = scope.improved_sales
        if len(i):
            cost = dataset.float_column(DEPRECIATED_COST)
            u = units_all[sale_parcel[i]]
            c = cost[sale_parcel[i]]
            m = (u > 0) & ~np.isnan(c)
            samples.append((price[i][m] - c[m]) / u[m])
    return np.concatenate(samples) if samples else np.zeros(0)


def over_price_sales(session, parcel_mask: np.ndarray) -> np.ndarray:
    """Indices of usable sales in scope whose land value exceeds the sale price."""
    sales = session.dataset.sales
    if sales is None:
        return np.zeros(0, dtype=np.int64)
    scope = sales_in_scope(session.sale_flags, sales, parcel_mask)
    land = session.land_values[scope.parcel]
    with np.errstate(invalid="ignore"):
        hit = scope.ok & (land > scope.price)
    return np.flatnonzero(hit)


# --- Per-unit addition fit ---------------------------------------------------------------
# Guess for a per-unit addition: on the sales of the parcels the adjustment matches, fit the
# table's dollar residual (market land − table land, the table *without* this adjustment)
# against the quantity the adjustment counts (excess over its threshold). Weighted least
# squares with an intercept; only the slope becomes the amount. The intercept soaks up any
# overall level error of the matched group so it doesn't leak into the slope, and is
# reported back as a hint. Known-good sales count extra; disqualified ones are already out.

KNOWN_GOOD_WEIGHT = 3.0
LARGE_INTERCEPT_SHARE = 0.10  # intercept beyond this share of median market land is worth a hint


@dataclass
class PerUnitFit:
    slope: float         # suggested amount per unit
    intercept: float     # leftover flat offset of the matched group (not applied)
    r2: float            # weighted R²
    n: int               # sales used
    n_known_good: int    # of which known good
    typical_land: float  # median market land of those sales, for judging the intercept

    @property
    def large_intercept(self) -> bool:
        return abs(self.intercept) > LARGE_INTERCEPT_SHARE * abs(self.typical_land)


def weighted_line(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> tuple[float, float, float] | None:
    """(slope, intercept, R²) of the weighted least-squares line y ≈ a + b·x; None when x is constant."""
    sw = float(w.sum())
    xm, ym = float((w * x).sum()) / sw, float((w * y).sum()) / sw
    dx, dy = x - xm, y - ym
    sxx = float((w * dx * dx).sum())
    if sxx <= 1e-12 * max(1.0, sw * xm * xm):
        return None
    slope = float((w * dx * dy).sum()) / sxx
    intercept = ym - slope * xm
    syy = float((w * dy * dy).sum())
    resid = dy - slope * dx
    r2 = 1.0 - float((w * resid * resid).sum()) / syy if syy > 0 else 1.0
    return slope, intercept, r2


def per_unit_fit(session, parcels: np.ndarray, base_table: LandTable, per: str,
                 above: float, market: str | None = None) -> PerUnitFit | str:
    """Fit a per-unit addition for ``parcels`` (the ones the adjustment matches), or a
    message explaining why it can't be fitted. ``market`` keeps the fit to the vacant sales
    ("vacant") or the improved ones ("improved"); None pools both."""
    dataset = session.dataset
    sales = dataset.sales
    if sales is None:
        return "There are no sales to fit against."
    mask = np.zeros(session.layer.n_parcels, dtype=bool)
    mask[parcels] = True
    scope = sales_in_scope(session.sale_flags, sales, mask)

    value = np.full(sales.height, np.nan)  # each sale's market land value
    if market != "improved":
        value[scope.vacant_sales] = scope.price[scope.vacant_sales]
    if market != "vacant" and DEPRECIATED_COST in dataset.parcels.columns:
        cost = dataset.float_column(DEPRECIATED_COST)
        improved = scope.improved_sales
        value[improved] = scope.price[improved] - cost[scope.parcel[improved]]

    table_land = np.full(session.layer.n_parcels, np.nan)
    units = dataset.unit_values(base_table.unit)[parcels]
    table_land[parcels] = evaluate(base_table, units, dataset.characteristic, parcels)
    tland = table_land[scope.parcel]

    use = np.flatnonzero(np.isfinite(value) & np.isfinite(tland))
    if len(use) < SIGNAL_MIN_SALES:
        kind = f"{market} " if market else ""
        return (f"Need at least {SIGNAL_MIN_SALES} usable {kind}sales on the matched parcels "
                f"(found {len(use)}).")
    sold = scope.parcel[use]
    x = excess_quantity(dataset.characteristic(per)[sold], above)
    y = value[use] - tland[use]
    known_good = session.sale_flags[use] == KNOWN_GOOD
    w = np.where(known_good, KNOWN_GOOD_WEIGHT, 1.0)
    line = weighted_line(x, y, w)
    if line is None:
        return "The matched sales all count the same quantity, so there's no slope to fit."
    slope, intercept, r2 = line
    return PerUnitFit(slope, intercept, r2, len(use), int(known_good.sum()), float(np.median(value[use])))


# --- Flat addition and multiplier guesses ---------------------------------------------------
# The adjustment dialog's Guess for the other two kinds. ``parcels`` are the neighborhood's own
# parcels, ``matched`` marks the ones the adjustment's filter matches, and ``base_table`` is the
# land table without the adjustment. Each returns its guess, or a message saying why there is none.


@dataclass
class AdditionGuess:
    """A flat shift that brings the matched parcels' median land value to the rest's."""
    amount: float
    matched_median: float
    rest_median: float
    n_matched: int  # valued parcels the filter matches
    n_rest: int  # valued parcels it doesn't


@dataclass
class MarketMultiplier:
    """The multiplier one market's sales support for the matched parcels."""
    amount: float | None  # None when this market has nothing to say (see ``problem``)
    market_per_unit: float | None  # median market land value per unit on the matched sales
    n: int  # sales it rests on
    ratio_before: float | None = None  # the matched sales' median land ÷ market under the base table
    ratio_after: float | None = None  # and with this multiplier applied
    problem: str | None = None


@dataclass
class MultiplierGuess:
    """The matched parcels' per-unit table value calibrated to their market per-unit value,
    once for each market. They are not blended: the two often disagree, the blend would depend
    on how many of each happened to sell, and which to follow is the appraiser's call."""
    table_per_unit: float  # median, under the base table
    vacant: MarketMultiplier  # market = sale price
    improved: MarketMultiplier  # market = sale price − depreciated cost


def guess_addition(session, parcels: np.ndarray, base_table: LandTable,
                   matched: np.ndarray) -> AdditionGuess | str:
    dataset = session.dataset
    land = evaluate(base_table, dataset.unit_values(base_table.unit)[parcels], dataset.characteristic, parcels)
    matched_lv = land[matched][~np.isnan(land[matched])]
    rest_lv = land[~matched][~np.isnan(land[~matched])]
    if not len(matched_lv) or not len(rest_lv):
        return "Need parcels with a land value in both the matched group and the rest of the neighborhood."
    m_med, r_med = float(np.median(matched_lv)), float(np.median(rest_lv))
    return AdditionGuess(r_med - m_med, m_med, r_med, len(matched_lv), len(rest_lv))


def guess_multiplier(session, parcels: np.ndarray, base_table: LandTable,
                     matched: np.ndarray) -> MultiplierGuess | str:
    dataset = session.dataset
    units = dataset.unit_values(base_table.unit)[parcels]
    base, multiplier, addition = components(base_table, units, dataset.characteristic, parcels)
    land = base * multiplier + addition
    table_ok = matched & ~np.isnan(land) & (units > 0)
    if not table_ok.any():
        return "No matched parcels with a land value and positive units."
    table_pu = float(np.median(land[table_ok] / units[table_ok]))
    if table_pu == 0:
        return "Matched parcels' per-unit table value is $0 — can't compute a multiplier."
    sales = dataset.sales
    if sales is None:
        none = MarketMultiplier(None, None, 0, problem="This session has no sales.")
        return MultiplierGuess(table_pu, none, none)

    n = session.layer.n_parcels
    size, scaled, fixed = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    chosen = parcels[matched]
    size[chosen], scaled[chosen], fixed[chosen] = units[matched], (base * multiplier)[matched], addition[matched]
    mask = np.zeros(n, dtype=bool)
    mask[chosen] = True
    scope = sales_in_scope(session.sale_flags, sales, mask)

    def market(sold: np.ndarray, value: np.ndarray, name: str) -> MarketMultiplier:
        parcel = scope.parcel[sold]
        with np.errstate(invalid="ignore"):
            ok = (size[parcel] > 0) & np.isfinite(value)
        if not ok.any():
            return MarketMultiplier(None, None, 0, problem=f"No usable {name} sales on the matched parcels.")
        market_pu = float(np.median(value[ok] / size[parcel][ok]))
        if market_pu <= 0:
            return MarketMultiplier(None, market_pu, int(ok.sum()),
                                    problem=f"The {name} sales give a per-unit value of $0 or less.")
        amount = market_pu / table_pu
        with np.errstate(invalid="ignore", divide="ignore"):
            priced = ok & (value > 0) & np.isfinite(scaled[parcel])
            before = (scaled[parcel] + fixed[parcel])[priced] / value[priced]
            after = (scaled[parcel] * amount + fixed[parcel])[priced] / value[priced]
        return MarketMultiplier(amount, market_pu, int(ok.sum()),
                                float(np.median(before)) if len(before) else None,
                                float(np.median(after)) if len(after) else None)

    vacant = scope.vacant_sales
    on_vacant = market(vacant, scope.price[vacant], "vacant")
    if DEPRECIATED_COST not in dataset.parcels.columns:
        return MultiplierGuess(table_pu, on_vacant, MarketMultiplier(
            None, None, 0, problem="No depreciated cost is mapped, so improved sales have no market land value."))
    improved = scope.improved_sales
    cost = dataset.float_column(DEPRECIATED_COST)[scope.parcel[improved]]
    return MultiplierGuess(table_pu, on_vacant, market(improved, scope.price[improved] - cost, "improved"))


# --- Ranking candidate adjustment fields -----------------------------------------------
# A screening hint for which adjustment to add next: for each characteristic, how strongly
# it tracks where the land table over- or under-values relative to the neighborhood's sales
# (the residual). This is *marginal* association — it does not account for overlap between
# fields — and is only as reliable as the sale count. It points to a field to look at; the
# user still chooses the filter and amount.

SIGNAL_MIN_SALES = 3  # fewest residual observations before a field is ranked at all
SIGNAL_MIN_CATEGORY = 3  # sales a category needs before it counts in a categorical field's ranking
DUPLICATE_RHO = 0.98  # numeric fields that track each other this closely are one candidate, not two
VACANT, IMPROVED = "vacant", "improved"


@dataclass
class MarketSignal:
    """How strongly a field tracks the residuals of one market's sales."""
    strength: float     # |Spearman ρ| (continuous) or ε² (categorical), both 0..1
    direction: int      # +1/-1: table over-/under-values as the field rises; 0 for categorical
    n: int              # residual observations used


@dataclass
class Where:
    """Where a field's effect is largest, to say what a filter on it might be."""
    category: str | None  # a categorical field: the value that stands furthest from the rest
    cut: float | None     # a continuous field: the effect is between the sales above this and those at or below
    ratio: float          # median land value ÷ market land value in that group (the category, or above the cut)
    rest_ratio: float     # and among the rest
    n: int                # sales in that group


@dataclass
class ResidualSignal:
    field: str          # characteristic key ("path::column")
    label: str
    kind: str           # CONTINUOUS / CATEGORICAL / FLAG
    strength: float     # in the market the ranking is sorted by (``basis``)
    direction: int
    n: int
    basis: str = VACANT  # VACANT, or IMPROVED when the neighborhood has too few vacant sales to rank on
    vacant: MarketSignal | None = None    # None where that market has too few sales for this field
    improved: MarketSignal | None = None
    where: Where | None = None
    also: list[str] = field(default_factory=list)  # labels of near-identical fields folded into this one


def _rank(a: np.ndarray) -> np.ndarray:
    """Average ranks (1-based); ties share their mean rank (like scipy.stats.rankdata)."""
    order = np.argsort(a, kind="stable")
    _, inverse, counts = np.unique(a[order], return_inverse=True, return_counts=True)
    ends = np.cumsum(counts)
    mean_ranks = (2 * ends - counts + 1) / 2  # mean of the 1-based ranks within each tie group
    ranks = np.empty(len(a), dtype=float)
    ranks[order] = mean_ranks[inverse]
    return ranks


def _spearman(x: np.ndarray, y: np.ndarray) -> float | None:
    """Spearman's rank correlation; None when either side is constant (undefined)."""
    rx, ry = _rank(x), _rank(y)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = np.sqrt(float((rx * rx).sum()) * float((ry * ry).sum()))
    return float((rx * ry).sum() / denom) if denom else None


def _kruskal_epsilon2(labels: np.ndarray, y: np.ndarray) -> float | None:
    """Rank-based group-difference effect size (epsilon-squared, 0..1); None with <2 groups."""
    ranks = _rank(y)
    groups = [ranks[labels == g] for g in np.unique(labels)]
    if len(groups) < 2:
        return None
    n = len(y)
    h = 12 / (n * (n + 1)) * sum(float(g.sum()) ** 2 / len(g) for g in groups) - 3 * (n + 1)
    return max(0.0, h / (n - 1))


def _usable(values: np.ndarray, kind: str) -> tuple[np.ndarray, np.ndarray]:
    """(which sales count for this field, their values): numeric values that are present, or
    categories with at least SIGNAL_MIN_CATEGORY sales (a category with a sale or two would
    score high by construction)."""
    if kind == CONTINUOUS:
        numbers = values.astype(float)
        ok = ~np.isnan(numbers)
        return ok, numbers[ok]
    present = np.array([v is not None for v in values], dtype=bool)
    text = values[present].astype(str)
    names, counts = np.unique(text, return_counts=True) if len(text) else (np.zeros(0), np.zeros(0))
    kept = np.isin(text, names[counts >= SIGNAL_MIN_CATEGORY])
    ok = present.copy()
    ok[present] = kept
    return ok, text[kept]


def _measure(values: np.ndarray, residual: np.ndarray, kind: str) -> MarketSignal | None:
    ok, used = _usable(values, kind)
    if int(ok.sum()) < SIGNAL_MIN_SALES:
        return None
    if kind == CONTINUOUS:
        rho = _spearman(used, residual[ok])
        return None if rho is None else MarketSignal(abs(rho), int(np.sign(rho)), int(ok.sum()))
    eps2 = _kruskal_epsilon2(used, residual[ok])
    return None if eps2 is None else MarketSignal(eps2, 0, int(ok.sum()))


def _where(values: np.ndarray, residual: np.ndarray, kind: str) -> Where | None:
    """The category furthest from the rest, or the cut (a quartile of the field) across which
    the residuals differ most. Residuals are ln(table ÷ market), so medians are given as ratios."""
    ok, used = _usable(values, kind)
    res = residual[ok]
    best, widest = None, 0.0
    if kind == CONTINUOUS:
        for cut in np.unique(np.percentile(used, [25, 50, 75])):
            above = used > cut
            if min(int(above.sum()), int((~above).sum())) < SIGNAL_MIN_CATEGORY:
                continue
            high, low = float(np.median(res[above])), float(np.median(res[~above]))
            if abs(high - low) > widest:
                best, widest = Where(None, float(cut), float(np.exp(high)), float(np.exp(low)), int(above.sum())), \
                    abs(high - low)
        return best
    for name in np.unique(used):
        inside = used == name
        if inside.all():
            continue
        own, rest = float(np.median(res[inside])), float(np.median(res[~inside]))
        if abs(own - rest) > widest:
            best, widest = Where(str(name), None, float(np.exp(own)), float(np.exp(rest)), int(inside.sum())), \
                abs(own - rest)
    return best


def describe_where(signal: ResidualSignal) -> str:
    """Where a ranked field's effect is largest, in words: "LAKE: under-valued (median ratio
    0.82, against 1.01 for the rest; 10 sales)"."""
    where = signal.where
    if where is None:
        return ""
    side = "over-valued" if where.ratio > where.rest_ratio else "under-valued"
    if where.category is not None:
        return (f"{where.category}: {side} (median ratio {where.ratio:.2f}, against {where.rest_ratio:.2f} for the "
                f"rest; {where.n:,} sales)")
    return (f"above {where.cut:,.6g}: {side} (median ratio {where.ratio:.2f}, against {where.rest_ratio:.2f} at or "
            f"below; {where.n:,} sales)")


def residual_signal(session, parcels: np.ndarray, table: LandTable | None,
                    exclude: frozenset[str] = frozenset()) -> list[ResidualSignal]:
    """Rank candidate fields by how strongly each tracks ``table``'s residuals on the sales.

    Residual is ln(table land value / market land value) per usable sale on ``parcels``. The
    two markets are measured apart: vacant sales (market = price) and improved sales (market =
    price − depreciated cost). Pooled, any field that is empty on vacant land would separate
    the two kinds of sale and rank first, which says nothing about land. Each field gets a
    strength in each market; the list is sorted by the vacant one, or by the improved one when
    the neighborhood has fewer than MIN_SALES vacant sales to rank on (``basis`` says which).

    Each row also says where the effect is largest (``where``), and near-identical numeric
    fields are folded into the strongest of them (``also``). ``exclude`` drops fields by key.
    Empty when there's no table, no sales, or too few residual observations.
    """
    dataset = session.dataset
    sales = dataset.sales
    if table is None or sales is None or not len(parcels):
        return []
    mask = np.zeros(session.layer.n_parcels, dtype=bool)
    mask[parcels] = True
    scope = sales_in_scope(session.sale_flags, sales, mask)

    table_land = np.full(session.layer.n_parcels, np.nan)
    units = dataset.unit_values(table.unit)[parcels]
    table_land[parcels] = evaluate(table, units, dataset.characteristic, parcels)

    def residuals(chosen: np.ndarray, market: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        tland = table_land[scope.parcel[chosen]]
        with np.errstate(invalid="ignore", divide="ignore"):
            ok = (market > 0) & (tland > 0)
        return scope.parcel[chosen][ok], np.log(tland[ok] / market[ok])

    vacant = scope.vacant_sales
    markets = {VACANT: residuals(vacant, scope.price[vacant]), IMPROVED: (np.zeros(0, dtype=np.int64), np.zeros(0))}
    if DEPRECIATED_COST in dataset.parcels.columns:
        improved = scope.improved_sales
        cost = dataset.float_column(DEPRECIATED_COST)[scope.parcel[improved]]
        markets[IMPROVED] = residuals(improved, scope.price[improved] - cost)
    return _rank_fields(dataset, markets, exclude)


def _rank_fields(dataset, markets: dict[str, tuple[np.ndarray, np.ndarray]],
                 exclude: frozenset[str]) -> list[ResidualSignal]:
    """Rank the filter fields against each market's (sold parcel, residual) pairs."""
    basis = VACANT if len(markets[VACANT][1]) >= MIN_SALES or len(markets[IMPROVED][1]) < SIGNAL_MIN_SALES \
        else IMPROVED
    sold, residual = markets[basis]
    if len(residual) < SIGNAL_MIN_SALES:
        return []

    signals: list[ResidualSignal] = []
    values_of: dict[str, np.ndarray] = {}
    for key, label, kind in dataset.filter_fields():
        if key in exclude:
            continue
        values = dataset.characteristic(key)
        found = {name: _measure(values[where], res, kind) if len(res) >= SIGNAL_MIN_SALES else None
                 for name, (where, res) in markets.items()}
        ranked = found[basis]
        if ranked is None:
            continue
        values_of[key] = values[sold]
        signals.append(ResidualSignal(key, label, kind, ranked.strength, ranked.direction, ranked.n, basis,
                                      found[VACANT], found[IMPROVED], _where(values[sold], residual, kind)))
    signals.sort(key=lambda s: s.strength, reverse=True)

    # Fold numeric fields that say the same thing (an area, its GIS twin, its log) into the strongest.
    kept: list[ResidualSignal] = []
    for candidate in signals:
        twin = None
        if candidate.kind == CONTINUOUS:
            mine = values_of[candidate.field].astype(float)
            for other in kept:
                if other.kind != CONTINUOUS:
                    continue
                theirs = values_of[other.field].astype(float)
                both = ~np.isnan(mine) & ~np.isnan(theirs)
                rho = _spearman(mine[both], theirs[both]) if int(both.sum()) >= SIGNAL_MIN_SALES else None
                if rho is not None and abs(rho) >= DUPLICATE_RHO:
                    twin = other
                    break
        if twin is None:
            kept.append(candidate)
        else:
            twin.also.append(candidate.label)
    return kept


def pooled_residual_signal(session, neighborhoods, exclude: frozenset[str] = frozenset()) -> list[ResidualSignal]:
    """``residual_signal`` over a set of neighborhoods taken together, each under its own
    applied land table: which fields track the residuals across a region.

    Each neighborhood's level is taken out first (its median residual, in each market), so
    what is ranked is what explains the differences *within* neighborhoods. Without that, any
    field that differs between neighborhoods would rank for the neighborhoods being at
    different levels, which is a rate question and not an adjustment. A neighborhood with a
    single sale in a market has nothing left once its level is removed, and is left out of it.
    """
    dataset = session.dataset
    sales = dataset.sales
    chosen = [int(n) for n in neighborhoods]
    if sales is None or not chosen:
        return []
    assignment = session.neighborhoods.assignment
    scope = sales_in_scope(session.sale_flags, sales, np.isin(assignment, chosen))
    land = session.land_values

    def residuals(sold: np.ndarray, market: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        parcel = scope.parcel[sold]
        with np.errstate(invalid="ignore", divide="ignore"):
            ok = (market > 0) & (land[parcel] > 0)
        parcel, residual = parcel[ok], np.log(land[parcel][ok] / market[ok])
        keep = np.zeros(len(parcel), dtype=bool)
        for members in _group(np.arange(len(parcel)), assignment[parcel]).values():
            if len(members) > 1:
                residual[members] -= np.median(residual[members])
                keep[members] = True
        return parcel[keep], residual[keep]

    vacant = scope.vacant_sales
    markets = {VACANT: residuals(vacant, scope.price[vacant]), IMPROVED: (np.zeros(0, dtype=np.int64), np.zeros(0))}
    if DEPRECIATED_COST in dataset.parcels.columns:
        improved = scope.improved_sales
        cost = dataset.float_column(DEPRECIATED_COST)[scope.parcel[improved]]
        markets[IMPROVED] = residuals(improved, scope.price[improved] - cost)
    return _rank_fields(dataset, markets, exclude)
