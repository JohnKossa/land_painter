"""Core results → plain JSON for tool results.

Missing and undefined values become ``null`` (never NaN, which JSON can't hold). Wherever the
UI highlights a value, the result carries a matching flag, so a model sees the same warnings
as the human. No Qt and no MCP imports.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math

import numpy as np

from ..allocation import AmenityCheck, Premium
from ..land_table import IN, Adjustment, Condition, Filter, LandTable
from ..metrics import CHD_MIN_PARCELS, CHD_TARGET, TARGETS, Metrics, Range, RatioStudy, RollComparison, in_target
from ..spatial import SIGNIFICANCE, WINDOW_DAYS, Autocorrelation, SpatialTest

Z95 = 1.96
BUILDING_SHARE_FLAG = 0.5  # a building share of an amenity's assessed premium above this is highlighted


def jsonable(value):
    """``value`` with dataclasses, NumPy types, tuples and non-finite floats made JSON-safe."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return jsonable(float(value))
    if isinstance(value, np.ndarray):
        return [jsonable(v) for v in value.tolist()]
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: jsonable(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [jsonable(v) for v in value]
    return str(value)  # dates, paths


def number(value) -> float | None:
    """A float, or None when missing or not finite."""
    if value is None:
        return None
    value = float(value)
    return value if math.isfinite(value) else None


# --- Land tables -----------------------------------------------------------------------------


def condition(c: Condition) -> dict:
    """A filter term without its unused half (``values`` for a comparison, ``value`` for a list)."""
    if c.op == IN:
        return {"field": c.field, "op": c.op, "values": list(c.values)}
    return {"field": c.field, "op": c.op, "value": c.value}


def filter_(f: Filter) -> dict:
    return {"terms": [condition(term) for term in f.terms]}


def adjustment(a: Adjustment) -> dict:
    d = {"name": a.name, "condition": filter_(a.condition), "kind": a.kind, "amount": a.amount}
    if a.per is not None:
        d |= {"per": a.per, "above": a.above}
    return d


def describe_adjustment(session, a: Adjustment) -> str:
    """e.g. "Waterfront: View is LAKE, CANAL → × 1.35"."""
    where = session.describe_condition(a.condition)
    return f"{a.name + ': ' if a.name else ''}{where} → {a.describe(session.dataset.field_label)}"


def land_table(session, table: LandTable | None, parcels: np.ndarray) -> dict | None:
    """The table in the journal's format, each adjustment with a readable ``description`` and
    how many of ``parcels`` (the neighborhood's own) it ``matches``. Those two keys are
    informational: they are ignored when a table is sent back."""
    if table is None:
        return None
    adjustments = []
    for a in table.adjustments:
        matches = int(a.condition.mask(parcels, session.dataset.characteristic).sum())
        adjustments.append(adjustment(a) | {"description": describe_adjustment(session, a), "matches": matches})
    return {"unit": table.unit, "rate": table.rate.to_dict(), "adjustments": adjustments}


def table_hash(table: LandTable | None) -> str | None:
    """A short fingerprint of a land table as stored: equal tables have equal hashes. Lets a
    model check what is applied without the table being sent back to it."""
    if table is None:
        return None
    return hashlib.sha256(json.dumps(table.to_dict(), sort_keys=True).encode()).hexdigest()[:8]


def value_summary(values: np.ndarray) -> dict:
    """Land values of a set of parcels: the panel's "median · total · without a value · negative"."""
    valid = values[~np.isnan(values)]
    return {
        "parcels": len(values),
        "valued": len(valid),
        "without_value": len(values) - len(valid),
        "negative": int((valid < 0).sum()),
        "median": number(np.median(valid)) if len(valid) else None,
        "total": number(valid.sum()) if len(valid) else None,
        "minimum": number(valid.min()) if len(valid) else None,
        "maximum": number(valid.max()) if len(valid) else None,
    }


# --- Metrics ---------------------------------------------------------------------------------


def ratio_study(study: RatioStudy) -> dict:
    """``highlighted`` lists the statistics outside their IAAO range, as the UI colours them."""
    return {"n": study.n, "median": study.median, "cod": study.cod, "prd": study.prd, "prb": study.prb,
            "highlighted": study.outside_targets()}


def rounded(value, digits: int) -> float | None:
    return None if value is None else round(float(value), digits)


def headline(study: RatioStudy) -> dict:
    """A ratio study in one short line, rounded as the app displays it, for results that carry
    one per row. ``flags`` names the statistics outside their range (judged before rounding)."""
    return {"sales": study.n, "median": rounded(study.median, 4), "cod": rounded(study.cod, 2),
            "prd": rounded(study.prd, 4), "prb": rounded(study.prb, 4), "flags": study.outside_targets()}


def targets() -> dict:
    return {name: {"low": low, "high": high} for name, (low, high) in TARGETS.items()}


def value_range(r: Range | None) -> dict | None:
    return None if r is None else {"n": r.n, "minimum": r.minimum, "mean": r.mean, "maximum": r.maximum}


def roll(r: RollComparison | None) -> dict | None:
    if r is None:
        return None
    return {
        "compared": r.n_compared, "no_roll_value": r.n_no_roll, "no_new_value": r.n_no_value,
        "median_change": r.median_change, "q25": r.q25, "q75": r.q75,
        "threshold": r.threshold, "moved_up": r.n_up, "moved_down": r.n_down,
        "highlighted": bool(r.n_up or r.n_down),
    }


def metrics(m: Metrics, table_unit: str | None, evidence: bool = True) -> dict:
    """Everything the metrics panel shows for one neighborhood (bar the spatial test). The
    per-unit evidence leaves out units with nothing to show, and is left out altogether with
    ``evidence=False`` (it describes the sales, so it is the same under any land table)."""
    weights = m.weights
    result = {
        "parcels": m.n_parcels,
        "vacant_sales": m.n_vacant,
        "improved_sales": m.n_improved,
        "has_land_table": table_unit is not None,
        "ratio_study": {
            "land_tables": ratio_study(m.ratio),
            "previous_roll": ratio_study(m.roll.roll_ratio) if m.roll is not None else None,
        },
        "chd": {
            "value": m.chd, "unit": m.spread_unit, "parcels": m.chd_n, "target": CHD_TARGET,
            "highlighted": in_target("chd", m.chd) is False,
            "unreliable": m.chd is not None and m.chd_n < CHD_MIN_PARCELS,
        },
        "land_allocation": {
            "cost_mapped": m.has_cost or m.allocation_vacant is not None,
            "from_land_table": m.allocation_table,
            "from_vacant_sales": m.allocation_vacant,
            "from_improved_sales": m.allocation_sales,
        },
        "land_value_over_price": {"count": m.over_price, "checked": m.over_price_checked,
                                  "highlighted": m.over_price > 0},
        "roll_change": roll(m.roll),
        "evidence": {
            "best_unit": m.best_unit,
            "units": [{
                "unit": e.unit, "is_best": e.unit == m.best_unit, "is_table_unit": e.unit == table_unit,
                "vacant_price_per_unit": value_range(e.vacant),
                "cost_residual_per_unit": value_range(e.residual),
                "previous_roll_per_unit": value_range(e.roll),
                "vacant_spread": e.vacant_spread, "improved_spread": e.residual_spread,
                "residuals_left_out": e.residuals_dropped, "score": e.score,
            } for e in m.evidence if e.vacant is not None or e.residual is not None or e.roll is not None],
            "weights": {"vacant_noise": weights.vacant_noise, "improved_noise": weights.improved_noise,
                        "vacant_weight": weights.vacant_weight, "improved_weight": weights.improved_weight},
        },
    }
    if not evidence:
        del result["evidence"]
    return result


def autocorrelation(a: Autocorrelation) -> dict:
    return {"n": a.n, "rho": a.rho, "null_mean": a.null_mean, "p_value": a.p_value,
            "significant": a.p_value is not None and a.rho is not None and a.p_value < SIGNIFICANCE}


def spatial(test: SpatialTest) -> dict:
    main = autocorrelation(test.all_pairs)
    return {
        "defined": test.n_sales >= 3 and test.all_pairs.rho is not None,
        "sales": test.n_sales, "neighbors_per_sale": test.k,
        "all_pairs": main,
        "time_controlled": autocorrelation(test.time_controlled),
        "window_days": WINDOW_DAYS, "significance": SIGNIFICANCE,
        "highlighted": main["significant"],
    }


# --- Amenity check ---------------------------------------------------------------------------


def premium(p: Premium | None, check: AmenityCheck) -> dict | None:
    if p is None:
        return None
    return {
        "percent": p.percent,
        "low": number(math.expm1(p.beta - Z95 * p.se)), "high": number(math.expm1(p.beta + Z95 * p.se)),
        "dollars": p.dollars, "dollars_per_unit": check.per_unit(p.dollars), "median_value": p.median,
        "t": number(p.t),
    }


def amenity(r: AmenityCheck) -> dict:
    """The "Check against market" table and its reading."""
    assessed, share, market = r.assessed_dollars, r.building_share, r.market
    versus = None
    if assessed is not None and market is not None and market.dollars != 0:
        versus = assessed / market.dollars
    return {
        "problem": r.problem,
        "sales": r.n_sales, "sales_with_amenity": r.n_amenity, "neighborhoods": r.n_groups,
        "controls": list(r.controls),
        "market": premium(r.market, r), "land": premium(r.land, r), "building": premium(r.building, r),
        "assessed_dollars": assessed, "assessed_dollars_per_unit": r.per_unit(assessed),
        "mean_quantity": r.mean_quantity,
        "building_share": share,
        "building_share_highlighted": share is not None and share > BUILDING_SHARE_FLAG,
        "opposite_signs": r.land is not None and r.building is not None and share is None,
        "market_distinguishable": None if market is None else abs(market.t) >= Z95,
        "assessed_over_market": versus,
        "assessed_highlighted": None if versus is None else not 0.75 <= versus <= 1.25,
    }
