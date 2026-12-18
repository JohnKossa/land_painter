"""Proposing a level for each of a set of neighborhoods that share a structure.

A neighborhood with plenty of sales can take its level from them. One with two sales cannot,
and one with none has nothing to take it from. So each neighborhood's level is a blend of two
estimates:

- **its own sales**: the median, over its sales in one market, of what each sale says the level
  is (the sale's implied base value ÷ the structure's value for that parcel at level 1);
- **an anchor**: where the previous roll put the neighborhood, moved by how far that market has
  shifted from the roll across the whole set. (Without roll land values, the set's own level.)

The weight on a neighborhood's own sales is n ÷ (n + k) for its n sales: k is the number of
sales at which its sales are trusted as much as the anchor. Nobody has to supply k. Each
candidate k is scored by **leave-one-out**: every sale is predicted from a level worked out
without it, and the k whose predictions scatter least is taken. The whole table of candidates
is returned, so it can be seen whether leaning on the anchor helps here at all, and overridden.

Vacant and improved sales are separate markets and get separate proposals; they are never
blended, because choosing between them is a judgment about one place at one time.

Every proposal carries a **margin**: roughly how far off it could be. There is no line drawn at
some number of sales. The margin narrows with the number of sales, widens with how much they
disagree, and narrows again as the sales become a large share of the neighborhood's parcels in
that market (four sales out of eight parcels is nearly a census). A neighborhood with no sales
has the anchor's margin: how far neighborhoods' own levels typically sit from their anchors.
It is approximate, and not a formal confidence interval.

This proposes. It applies nothing, and a proposal is not a rate until someone states it.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field, replace

import numpy as np

from .data.config import DEPRECIATED_COST, ROLL_LAND
from .land_table import FlatRate, LandTable, MarginalRate
from .metrics import IMPROVED, VACANT, base_value_evidence, cod
from .size_fit import roll_base_values

K_CANDIDATES = (0.0, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, math.inf)  # 0 is sales only; infinity is the anchor only
MIN_SALES_TO_PROPOSE = 5  # in the whole set, in a market
ROLL, REGION = "roll", "region"
MARGIN_ERRORS = 2.0  # a margin is this many standard errors either side
ROBUST_SD = 1.4826  # a median absolute deviation as a standard deviation
MEDIAN_ERROR = 1.2533  # a median's standard error against a mean's


@dataclass
class NeighborhoodLevel:
    neighborhood: int
    n: int  # its sales in this market
    own: float | None  # the level its sales alone give; None without sales
    roll: float | None  # the level the previous roll had it at; None without roll values
    anchor: float  # what it leans on
    weight: float  # on its own sales: n ÷ (n + k)
    level: float  # the proposal
    parcels: int = 0  # the neighborhood's parcels in this market
    error: float | None = None  # the proposal's standard error, in logs; None where it can't be said

    @property
    def margin(self) -> float | None:
        """Roughly how far off the proposal could be, as a fraction of it (0.06: within about 6%)."""
        return None if self.error is None else math.exp(MARGIN_ERRORS * self.error) - 1


@dataclass
class KScore:
    k: float
    loo_cod: float | None  # COD of land ÷ market when each sale is predicted without itself
    loo_median: float | None
    cod: float | None  # the same with every sale helping to set its own neighborhood's level
    median: float | None


@dataclass
class LevelProposal:
    market: str
    anchor: str  # ROLL or REGION: what the neighborhoods lean on
    shift: float | None  # ROLL: the market's level ÷ the roll's, across the set
    k: float
    k_given: bool  # the caller chose k; otherwise leave-one-out did
    scores: list[KScore] = field(default_factory=list)
    levels: list[NeighborhoodLevel] = field(default_factory=list)
    n: int = 0  # sales in the set
    skipped: list[int] = field(default_factory=list)  # neighborhoods with no structure to level
    scatter: float | None = None  # how far a sale typically sits from its neighborhood's level, in logs
    anchor_error: float | None = None  # how far a neighborhood's level typically sits from its anchor, in logs

    @property
    def anchor_margin(self) -> float | None:
        """The margin of a neighborhood that has only its anchor to go on."""
        return None if self.anchor_error is None else math.exp(MARGIN_ERRORS * self.anchor_error) - 1
    problem: str | None = None

    def score(self) -> KScore | None:
        return next((s for s in self.scores if s.k == self.k), None)


def at_level_one(table: LandTable) -> LandTable:
    """``table`` as the structure to level: a flat rate becomes 1, so its level is the rate
    itself; a marginal rate table stays as it is, so its level is a scale on it."""
    return replace(table, rate=table.rate if isinstance(table.rate, MarginalRate) else FlatRate(1.0))


def at_level(table: LandTable, level: float) -> LandTable:
    """``table`` moved to ``level``, in the terms ``at_level_one`` proposes it in."""
    return replace(table, rate=table.rate.scaled(level) if isinstance(table.rate, MarginalRate) else FlatRate(level))


def loo_medians(values: np.ndarray) -> np.ndarray:
    """For each value, the median of the others (NaN for a lone value)."""
    n = len(values)
    if n < 2:
        return np.full(n, np.nan)
    order = np.argsort(values, kind="stable")
    ranked = values[order]
    position = np.empty(n, dtype=np.int64)
    position[order] = np.arange(n)

    def without(rank: np.ndarray, at: int) -> np.ndarray:
        """Element ``at`` of the sorted values once the one ranked ``rank`` is taken out."""
        return ranked[np.where(at < rank, at, at + 1)]

    low, high = (n - 2) // 2, (n - 1) // 2
    return (without(position, low) + without(position, high)) / 2


def _blend(own: np.ndarray, anchor: np.ndarray, n: np.ndarray, k: float) -> np.ndarray:
    """The level between a neighborhood's own sales and its anchor, in logs; ``n`` sales."""
    if math.isinf(k):
        return anchor
    with np.errstate(invalid="ignore", divide="ignore"):
        weight = np.where(n > 0, n / (n + k), 0.0) if k > 0 else (n > 0).astype(float)
        return np.where(weight > 0, np.exp(weight * np.log(own) + (1 - weight) * np.log(anchor)), anchor)


def standard_errors(level: np.ndarray, group: np.ndarray, own: np.ndarray, anchors: np.ndarray,
                    population: np.ndarray, k: float) -> tuple[np.ndarray, float, float]:
    """(each neighborhood's standard error of its blended level, the set's typical scatter of a
    sale about its neighborhood's level, the anchor's standard error), all in logs; NaN where it
    can't be said.

    ``level`` is what each sale says its neighborhood's level is and ``group`` its neighborhood;
    ``own``, ``anchors`` and ``population`` (parcels in this market) are per neighborhood.

    A neighborhood's own level is a median of n sales, so its error is the sales' scatter ÷ √n,
    times √(1 − n ÷ parcels) because sales that are most of the neighborhood leave little unseen.
    The scatter is the neighborhood's own, with the set's typical scatter counted as one more
    sale: one or two sales can't say how much they disagree. The anchor's error is how far own
    levels sit from their anchors across the set, less what the sales' own errors account for.
    The blend's error combines the two by the blend's weight.
    """
    count = len(own)
    counts = np.bincount(group, minlength=count)
    n = counts.astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        # A deviation from a median the sale helped set runs small: n ÷ (n − 1) puts that back.
        away = np.abs(np.log(level) - np.log(own)[group]) * np.sqrt(n[group] / np.maximum(n[group] - 1, 1))
    several = counts[group] >= 2
    pooled = ROBUST_SD * float(np.median(away[several])) if several.any() else math.nan
    spread = np.zeros(count)
    for g in np.flatnonzero(counts >= 2):
        spread[g] = ROBUST_SD * float(np.median(away[group == g]))
    with np.errstate(invalid="ignore", divide="ignore"):
        scatter = np.sqrt(((n - 1) * spread ** 2 + pooled ** 2) / n)
        unseen = np.sqrt(np.clip(1 - n / np.where(population > 0, population, np.inf), 0, 1))
        sales_error = np.where(counts > 0, MEDIAN_ERROR * scatter / np.sqrt(n) * unseen, np.nan)

    sold = counts > 0
    anchor_error = math.nan
    if sold.sum() >= 2:
        apart = ROBUST_SD * float(np.median(np.abs(np.log(own[sold] / anchors[sold]))))
        known = sales_error[sold][np.isfinite(sales_error[sold])]
        explained = float(np.median(known ** 2)) if len(known) else 0.0
        # Never below the error of the set's own level, which every anchor is built on.
        floor = MEDIAN_ERROR * ROBUST_SD * float(np.median(np.abs(np.log(level / anchors[group])))) / math.sqrt(
            len(level))
        anchor_error = math.sqrt(max(apart ** 2 - explained, floor ** 2))

    if math.isinf(k):
        weight = np.zeros(count)
    elif k == 0:
        weight = sold.astype(float)
    else:
        weight = n / (n + k)
    errors = np.full(count, math.nan)
    for g in range(count):
        w = weight[g]
        parts = ([(w * sales_error[g]) ** 2] if w > 0 else []) + ([((1 - w) * anchor_error) ** 2] if w < 1 else [])
        errors[g] = math.sqrt(sum(parts))
    return errors, pooled, anchor_error


def _parcels_in_market(session, neighborhood: int, market: str) -> int:
    """The neighborhood's parcels in one market: those without a depreciated cost are the vacant
    ones. Where no cost is mapped every parcel counts (and only vacant sales can be used)."""
    parcels = np.flatnonzero(session.neighborhoods.assignment == neighborhood)
    if DEPRECIATED_COST not in session.dataset.parcels.columns:
        return len(parcels)
    built = session.dataset.float_column(DEPRECIATED_COST)[parcels] > 0
    return int((~built).sum() if market == VACANT else built.sum())


def propose_levels(session, neighborhoods: list[int], market: str,
                   structure: Callable[[int], LandTable | None], k: float | None = None,
                   anchor: str = ROLL) -> LevelProposal:
    """A level for each of ``neighborhoods`` in one market (VACANT or IMPROVED).

    ``structure(neighborhood)`` is that neighborhood's land table *at level 1*: its unit, its
    rate model as the shape (a flat rate of 1 when the level is to be the rate itself) and its
    adjustments; None for a neighborhood to leave out. ``k`` fixes the weighting; None lets
    leave-one-out choose it. ``anchor`` is ROLL (falling back to REGION where no roll land is
    mapped) or REGION.
    """
    if market not in (VACANT, IMPROVED):
        raise ValueError(market)
    if anchor == ROLL and ROLL_LAND not in session.dataset.parcels.columns:
        anchor = REGION
    proposal = LevelProposal(market, anchor, None, math.nan, k is not None)

    used, own_levels, roll_levels, sale_group, sale_level, population = [], [], [], [], [], []
    for g in neighborhoods:
        table = structure(g)
        if table is None:
            proposal.skipped.append(g)
            continue
        found = base_value_evidence(session, g, table)
        pick = found.vacant if market == VACANT else ~found.vacant
        with np.errstate(invalid="ignore", divide="ignore"):
            implied = found.value[pick] / table.rate.value(found.units[pick])
        implied = implied[np.isfinite(implied) & (implied > 0)]
        roll = None
        if anchor == ROLL:
            units, value = roll_base_values(session, g, table)
            with np.errstate(invalid="ignore", divide="ignore"):
                against = value / table.rate.value(units)
            against = against[np.isfinite(against) & (against > 0)]
            roll = float(np.median(against)) if len(against) else None
        used.append(g)
        population.append(_parcels_in_market(session, g, market))
        own_levels.append(float(np.median(implied)) if len(implied) else None)
        roll_levels.append(roll)
        sale_group.append(np.full(len(implied), len(used) - 1, dtype=np.int64))
        sale_level.append(implied)
    if not used:
        proposal.problem = "None of these neighborhoods has a land table to level, and no structure was given."
        return proposal
    group, level = np.concatenate(sale_group), np.concatenate(sale_level)
    proposal.n = len(level)
    if len(level) < MIN_SALES_TO_PROPOSE:
        proposal.problem = (f"Only {len(level)} {market} sale{'s' if len(level) != 1 else ''} in the whole set: too "
                            f"few to propose levels from (it needs {MIN_SALES_TO_PROPOSE}).")
        return proposal

    # The anchor: where the roll had each neighborhood, moved by the market's shift from the roll
    # across the set. A neighborhood the roll says nothing about leans on the set's own level.
    region = float(np.median(level))
    rolls = np.array([r if r is not None else np.nan for r in roll_levels])
    anchors = np.full(len(used), region)
    if anchor == ROLL:
        with_roll = np.isfinite(rolls[group])
        if with_roll.sum() >= MIN_SALES_TO_PROPOSE:
            proposal.shift = float(np.median(level[with_roll] / rolls[group][with_roll]))
            anchors = np.where(np.isfinite(rolls), rolls * proposal.shift, region)
        else:
            proposal.anchor = REGION  # the roll covers too few of the sold neighborhoods to measure a shift

    counts = np.bincount(group, minlength=len(used))
    own = np.array([o if o is not None else np.nan for o in own_levels])
    held_out = np.full(len(level), np.nan)  # each sale's neighborhood level without that sale
    for g in range(len(used)):
        inside = group == g
        held_out[inside] = loo_medians(level[inside])

    def score(candidate: float) -> KScore:
        fitted = _blend(own, anchors, counts, candidate)[group] / level
        without = _blend(held_out, anchors[group], counts[group] - 1, candidate) / level
        return KScore(candidate, cod(without), float(np.median(without)), cod(fitted), float(np.median(fitted)))

    proposal.scores = [score(candidate) for candidate in K_CANDIDATES]
    if k is None:
        proposal.k = min(proposal.scores, key=lambda s: (s.loo_cod, -s.k if math.isfinite(s.k) else -1e9)).k
    else:
        proposal.k = float(k)
        if proposal.k not in K_CANDIDATES:
            proposal.scores.append(score(proposal.k))
            proposal.scores.sort(key=lambda s: s.k)
    levels = _blend(own, anchors, counts, proposal.k)
    errors, scatter, anchor_error = standard_errors(level, group, own, anchors, np.array(population), proposal.k)
    proposal.scatter = scatter if math.isfinite(scatter) else None
    proposal.anchor_error = anchor_error if math.isfinite(anchor_error) else None
    for g, neighborhood in enumerate(used):
        n = int(counts[g])
        weight = 0.0 if n == 0 or math.isinf(proposal.k) else (1.0 if proposal.k == 0 else n / (n + proposal.k))
        proposal.levels.append(NeighborhoodLevel(neighborhood, n, own_levels[g], roll_levels[g], float(anchors[g]),
                                                 weight, float(levels[g]), population[g],
                                                 float(errors[g]) if math.isfinite(errors[g]) else None))
    return proposal
