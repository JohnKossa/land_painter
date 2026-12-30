"""Fitting a marginal rate table to evidence: the size curve the sales (or the roll) trace out.

The evidence is points (units, base value): what each sale, or each parcel's previous roll
value, says the *base* value of a parcel of that size is, with the land table's adjustments
taken out (see ``metrics.base_value_evidence``). The fit is the marginal rate table that
passes closest to them.

How it is fitted, and what that assumes:

- **Relative error.** The fit minimises the squared error of (curve ÷ evidence − 1), so a
  $20,000 lot and a $2,000,000 tract count alike, as they do in a ratio study.
- **Rates never rise with size.** The curve is fitted as a sum of terms min(units, cap), each
  with a weight of 0 or more, which is exactly the set of marginal rate tables whose rates are
  0 or more and fall (or hold) from each stretch to the next. That keeps noise from producing a
  curve that wiggles. A table whose rates rise can still be drawn by hand.
- **Breakpoints at round sizes.** Candidates are the deciles of the evidence's sizes, rounded
  to two significant digits; every way of choosing the asked-for number of them is tried and
  the best kept, then each is nudged among finer candidates (every 2.5%) while that helps.
  At most ``MAX_BREAKPOINTS``.
- **No breakpoint that changes nothing.** Where the fitted rates either side of a breakpoint
  come out the same, the breakpoint is dropped, so a fit can return fewer than were asked for:
  evidence that follows one rate gets one rate.
- **One round of trimming.** After a first fit, points whose log error is more than
  ``TRIM_SDS`` robust standard deviations from the middle are left out and the curve refitted.
  A point within ``TRIM_WITHIN`` of the curve is never an outlier, however tight the rest are.
- **Several neighborhoods share a shape, not a level.** Given groups, the fit alternates
  between the shared curve and a level per group (the median of evidence ÷ curve in that
  group), so a region's neighborhoods can be fitted together without the dear ones dragging
  the curve up. The levels are scaled so that their middle is 1. They are plain medians: a
  group with two sales gets a level from two sales.

Each market is fitted on its own (vacant sales, improved sales' price less cost, the previous
roll), because they often disagree and which to follow is the appraiser's call.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np

from .data.config import ROLL_LAND
from .land_table import FlatRate, LandTable, MarginalRate, components
from .metrics import MIN_UNIT_COVERAGE, base_value_evidence, cod, unit_coverage

MARKETS = ("vacant", "improved", "roll")
MAX_BREAKPOINTS = 4  # every choice of breakpoints is tried, so the fit keeps to a few
MIN_POINTS = 5
TRIM_SDS = 3.0
TRIM_WITHIN = 0.25  # a point this close to the curve (as a share of its value) is kept whatever the spread
LEVEL_ROUNDS = 5


@dataclass
class CurveFit:
    rate: MarginalRate  # the fitted curve, at the level where the groups' middle level is 1
    n: int  # points the fit rests on
    left_out: int  # points trimmed as outliers
    cod: float | None  # COD of (curve ÷ evidence) about its median: how tightly the points follow the curve
    flat_rate: float  # the one rate fitted to the same points, for comparison
    flat_cod: float | None  # the same COD under that one rate: what the curve buys
    levels: dict[int, float] = field(default_factory=dict)  # group → factor on ``rate``
    counts: dict[int, int] = field(default_factory=dict)  # group → points used


def nnls(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The x of 0 or more minimising ‖a·x − b‖ (Lawson and Hanson's active set method)."""
    n = a.shape[1]
    x = np.zeros(n)
    passive = np.zeros(n, dtype=bool)
    tolerance = 1e-10 * max(1.0, float(np.abs(a).max()))
    for _ in range(3 * n):
        gradient = a.T @ (b - a @ x)
        gradient[passive] = -np.inf
        best = int(np.argmax(gradient))
        if gradient[best] <= tolerance:
            break
        passive[best] = True
        while True:
            step = np.zeros(n)
            step[passive] = np.linalg.lstsq(a[:, passive], b, rcond=None)[0]
            if step[passive].min() > 0:
                x = step
                break
            shrinking = passive & (step <= 0)
            alpha = np.min(x[shrinking] / (x[shrinking] - step[shrinking]))
            x = x + alpha * (step - x)
            passive &= x > tolerance
            x[~passive] = 0.0
            if not passive.any():
                break
    return x


def _fit_rates(units: np.ndarray, value: np.ndarray, breakpoints: tuple[float, ...],
               intercept: bool) -> tuple[MarginalRate, float]:
    """(the best table with these breakpoints, its loss): rates of 0 or more that never rise."""
    columns = [np.minimum(units, cap) for cap in (*breakpoints, np.inf)]
    if intercept:
        columns.append(np.ones_like(units))
    design = np.column_stack(columns) / value[:, None]  # relative error: every row aims at 1
    weights = nnls(design, np.ones(len(units)))
    k = len(breakpoints)
    rates = np.cumsum(weights[:k + 1][::-1])[::-1]  # a stretch's rate is the sum of the terms still rising in it
    loss = float(((design @ weights - 1) ** 2).sum())
    return MarginalRate(tuple(rates), breakpoints, float(weights[k + 1]) if intercept else 0.0), loss


def _simplified(rate: MarginalRate) -> MarginalRate:
    """``rate`` without the breakpoints whose rates are the same on both sides."""
    keep = [i for i, (a, b) in enumerate(zip(rate.rates, rate.rates[1:])) if abs(a - b) > 1e-9 * max(a, b, 1e-300)]
    return MarginalRate((*(rate.rates[i] for i in keep), rate.rates[-1]),
                        tuple(rate.breakpoints[i] for i in keep), rate.intercept)


def _round(value: float, digits: int = 2) -> float:
    return float(f"{value:.{digits}g}")


def candidate_breakpoints(units: np.ndarray, step: float = 10.0) -> list[float]:
    """Round sizes at every ``step`` percent of ``units`` (the deciles), strictly inside its range."""
    low, high = float(units.min()), float(units.max())
    found = sorted({_round(q) for q in np.percentile(units, np.arange(step, 100, step))})
    return [b for b in found if low < b < high]


def _choose_breakpoints(units: np.ndarray, value: np.ndarray, count: int, intercept: bool) -> tuple[float, ...]:
    candidates = candidate_breakpoints(units)
    count = min(count, len(candidates))
    best, least = (), np.inf
    for chosen in itertools.combinations(candidates, count):
        _, loss = _fit_rates(units, value, chosen, intercept)
        if loss < least - 1e-12:
            best, least = chosen, loss
    # Nudge each breakpoint among finer candidates, keeping them in order, while that helps.
    finer = candidate_breakpoints(units, 2.5)
    for _ in range(2):
        for position in range(len(best)):
            below = best[position - 1] if position else -np.inf
            above = best[position + 1] if position + 1 < len(best) else np.inf
            for size in finer:
                if below < size < above and size != best[position]:
                    trial = (*best[:position], size, *best[position + 1:])
                    _, loss = _fit_rates(units, value, trial, intercept)
                    if loss < least - 1e-12:
                        best, least = trial, loss
    return best


def fit_curve(units: np.ndarray, value: np.ndarray, breakpoints: int = 2, groups: np.ndarray | None = None,
              intercept: bool = False) -> CurveFit | str:
    """Fit a marginal rate table with up to ``breakpoints`` breakpoints to the points
    (units, value), or say why it can't be. ``groups`` labels each point (a neighborhood) when
    several share the shape and each has its own level."""
    units, value = np.asarray(units, dtype=float), np.asarray(value, dtype=float)
    groups = np.zeros(len(units), dtype=np.int64) if groups is None else np.asarray(groups)
    if not 0 <= breakpoints <= MAX_BREAKPOINTS:
        raise ValueError(f"breakpoints must be from 0 to {MAX_BREAKPOINTS}")
    with np.errstate(invalid="ignore"):
        usable = np.isfinite(units) & np.isfinite(value) & (units > 0) & (value > 0)
    units, value, groups = units[usable], value[usable], groups[usable]
    if len(units) < MIN_POINTS:
        return f"Needs at least {MIN_POINTS} points with a size and a positive value (found {len(units)})."
    if float(units.min()) == float(units.max()):
        return "Every point is the same size, so there is no curve to fit."

    def levels_of(curve: MarginalRate, keep: np.ndarray) -> np.ndarray:
        """A level per point: its group's median of evidence ÷ curve, with the middle level at 1."""
        level = np.ones(len(units))
        against = value / curve.value(units)
        for g in np.unique(groups):
            inside = (groups == g) & keep
            if inside.any():
                level[groups == g] = float(np.median(against[inside]))
        middle = float(np.median(level[keep]))
        return level / middle if middle > 0 else level

    def fit(keep: np.ndarray, chosen: tuple[float, ...], level: np.ndarray) -> tuple[MarginalRate, np.ndarray]:
        curve, _ = _fit_rates(units[keep], value[keep] / level[keep], chosen, intercept)
        if len(np.unique(groups)) > 1:
            for _ in range(LEVEL_ROUNDS):
                level = levels_of(curve, keep)
                curve, _ = _fit_rates(units[keep], value[keep] / level[keep], chosen, intercept)
        return curve, level

    everything = np.ones(len(units), dtype=bool)
    per_unit = value / units  # a first guess at the levels: each group's typical value per unit
    level = np.ones(len(units))
    if len(np.unique(groups)) > 1:
        for g in np.unique(groups):
            level[groups == g] = float(np.median(per_unit[groups == g]))
        level /= float(np.median(level))
    chosen = _choose_breakpoints(units, value / level, breakpoints, intercept)
    curve, level = fit(everything, chosen, level)

    error = np.log(value / (level * curve.value(units)))
    spread = 1.4826 * float(np.median(np.abs(error - np.median(error))))
    keep = everything
    if spread > 0:
        within = np.abs(error - np.median(error)) <= max(TRIM_SDS * spread, float(np.log1p(TRIM_WITHIN)))
        if not within.all() and within.sum() >= MIN_POINTS:
            keep = within
            curve, level = fit(keep, chosen, level)

    curve = _simplified(curve)
    per_value = units[keep] * level[keep] / value[keep]
    flat = float(per_value.sum() / (per_value ** 2).sum())  # the one rate with the least relative error
    found = np.unique(groups[keep])
    return CurveFit(
        curve, int(keep.sum()), int(len(units) - keep.sum()),
        cod(level[keep] * curve.value(units[keep]) / value[keep]), flat,
        cod(level[keep] * flat * units[keep] / value[keep]),
        {int(g): float(level[(groups == g) & keep][0]) for g in found},
        {int(g): int(((groups == g) & keep).sum()) for g in found})


# --- Evidence ---------------------------------------------------------------------------------


def roll_base_values(session, neighborhood: int, table: LandTable) -> tuple[np.ndarray, np.ndarray]:
    """(units, the base value the previous roll implies) for the parcels directly in
    ``neighborhood`` with a positive roll land value: the roll's value with ``table``'s
    additions taken off and its multipliers divided out. Empty when no roll land is mapped."""
    dataset = session.dataset
    if ROLL_LAND not in dataset.parcels.columns:
        return np.zeros(0), np.zeros(0)
    parcels = np.flatnonzero(session.neighborhoods.assignment == neighborhood)
    units = dataset.unit_values(table.unit)[parcels]
    _, multiplier, addition = components(table, units, dataset.characteristic, parcels)
    roll = dataset.float_column(ROLL_LAND)[parcels]
    with np.errstate(invalid="ignore", divide="ignore"):
        value = (roll - addition) / multiplier
        keep = (roll > 0) & (units > 0) & (multiplier > 0) & np.isfinite(value)
    return units[keep], value[keep]


def evidence(session, neighborhoods: list[int], unit: str, market: str,
             table: LandTable | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(units, base value, neighborhood) of every point of ``market`` in ``neighborhoods``,
    sized in ``unit``. Each neighborhood's own applied adjustments are taken out of its
    points, or ``table``'s when one is given (the editor's draft)."""
    if market not in MARKETS:
        raise ValueError(market)
    model = session.neighborhoods
    all_units, all_values, all_groups = [], [], []
    for n in neighborhoods:
        own = table if table is not None else model.neighborhoods[n].table
        shape = LandTable(unit, FlatRate(0.0), own.adjustments if own is not None else ())
        if market == "roll":
            units, value = roll_base_values(session, n, shape)
        else:
            found = base_value_evidence(session, n, shape)
            pick = found.vacant if market == "vacant" else ~found.vacant
            units, value = found.units[pick], found.value[pick]
        all_units.append(units)
        all_values.append(value)
        all_groups.append(np.full(len(units), n, dtype=np.int64))
    if not all_units:
        return np.zeros(0), np.zeros(0), np.zeros(0, dtype=np.int64)
    return np.concatenate(all_units), np.concatenate(all_values), np.concatenate(all_groups)


def fit_market(session, neighborhoods: list[int], unit: str, market: str, breakpoints: int = 2,
               intercept: bool = False, table: LandTable | None = None) -> CurveFit | str:
    """The size curve of one market over ``neighborhoods``; see the module's notes."""
    units, value, groups = evidence(session, neighborhoods, unit, market, table)
    return fit_curve(units, value, breakpoints, groups, intercept)


# --- What the roll did --------------------------------------------------------------------------


@dataclass
class RollUnit:
    """How well one unit of measure reproduces the previous roll's land values."""
    unit: str
    n: int  # parcels with a roll value and this unit
    flat_rate: float | None  # the one rate (for Lot, the one value) nearest the roll
    flat_cod: float | None  # COD of that ÷ the roll: how far the roll is from one rate
    fit: CurveFit | None  # the size curve nearest the roll; None for Lot, or with a problem
    problem: str | None = None
    coverage: float = 1.0  # share of the neighborhoods' parcels with a value above zero in this unit

    @property
    def covers(self) -> bool:
        """Whether enough parcels have this unit for it to be suggested (metrics.MIN_UNIT_COVERAGE)."""
        return self.coverage >= MIN_UNIT_COVERAGE

    @property
    def cod(self) -> float | None:
        """The better of the curve and the one rate: how closely this unit reproduces the roll."""
        return self.fit.cod if self.fit is not None else self.flat_cod


def replicate_roll(session, neighborhoods: list[int], breakpoints: int = 2) -> list[RollUnit]:
    """For each unit of measure, the rate and the size curve that come closest to the previous
    roll's land values over ``neighborhoods`` (sharing a shape, each at its own level), best
    first. Units on too few of the parcels (``RollUnit.covers``) come after every unit that
    covers them, however well they fit. This describes the roll's unit and its curve and
    nothing more: no adjustment is taken out and none is looked for, since any field tied to
    location would pass for one. Empty when no roll land value is mapped."""
    dataset = session.dataset
    if ROLL_LAND not in dataset.parcels.columns:
        return []
    parcels = np.flatnonzero(np.isin(session.neighborhoods.assignment, neighborhoods))
    found = []
    for unit in dataset.unit_names():
        bare = LandTable(unit, FlatRate(0.0))  # no adjustments: the roll as it stands
        units, value, groups = evidence(session, neighborhoods, unit, "roll", bare)
        if len(units) < MIN_POINTS:
            found.append(RollUnit(unit, len(units), None, None, None,
                                  f"Needs at least {MIN_POINTS} parcels with a roll value (found {len(units)})."))
            continue
        fit = fit_curve(units, value, breakpoints, groups)
        if isinstance(fit, CurveFit):
            found.append(RollUnit(unit, fit.n, fit.flat_rate, fit.flat_cod, fit))
            continue
        # Every parcel the same size (the Lot unit): one value per neighborhood is all there is to fit.
        level = np.ones(len(units))
        for g in np.unique(groups):
            level[groups == g] = float(np.median(value[groups == g]))
        middle = float(np.median(level))
        found.append(RollUnit(unit, len(units), middle / float(np.median(units)), cod(level / value), None, fit))
    for r in found:
        r.coverage = unit_coverage(dataset, r.unit, parcels)
    return sorted(found, key=lambda r: (not r.covers, r.cod is None, r.cod if r.cod is not None else 0.0))
