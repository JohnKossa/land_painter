"""Land tables and land value calculation.

A land table has a single unit of measure, a rate model, and adjustments:

    land value = rate_model(units) × Π(multipliers) + Σ(additions)

Multipliers apply only to the value implied by the unit of measure; additions
are applied after all multiplications. Each adjustment targets the parcels
matching a filter on characteristics: comparisons for continuous fields, or a
set of values for categorical (and yes/no) fields.

An addition is either a flat amount, or an amount *per unit* of a numeric field
(a mapped unit of measure or a continuous characteristic), optionally counting
only the quantity above a threshold — e.g. "+$10 per front foot" on a per-lot
table, or "+$5,000 per acre over 1 acre" for excess land. A missing quantity
counts as zero, so a gap in the data drops the add-on instead of the land value.

Land tables are immutable, so a child neighborhood can share its parent's
table object; editing produces a new table.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np

LOT = "Lot"  # every parcel is exactly 1 lot
OPS = (">", ">=", "<", "<=", "=", "≠")
IN = "in"
MULTIPLY, ADD = "multiply", "add"
UNIT_PREFIX = "unit:"  # field keys for mapped units of measure (matches data.config.unit_field)


@dataclass(frozen=True)
class Condition:
    field: str  # characteristic key, "path::column"
    op: str  # one of OPS (continuous fields) or IN (categorical / yes-no fields)
    value: float | None = None  # for OPS
    values: tuple[str, ...] = ()  # for IN

    def mask(self, data: np.ndarray) -> np.ndarray:
        """Which entries of ``data`` match. Missing values never match."""
        if self.op == IN:
            present = (np.array([v is not None for v in data], dtype=bool)
                       if data.dtype == object else np.ones(len(data), bool))
            return present & np.isin(data.astype(str), list(self.values))
        x, v = data.astype(float), float(self.value)
        with np.errstate(invalid="ignore"):
            result = {">": x > v, ">=": x >= v, "<": x < v, "<=": x <= v, "=": x == v, "≠": x != v}[self.op]
        return result & ~np.isnan(x)

    def mask_coded(self, codes: np.ndarray, code_of: dict[str, int]) -> np.ndarray:
        """``mask`` for a value list, on a text column held as integer codes (−1 where missing;
        ``code_of`` maps each value in the column to its code). The same answer as ``mask`` on
        the text itself, without comparing text for every parcel."""
        wanted = np.zeros(len(code_of) + 1, dtype=bool)  # the spare last slot is where −1 lands: never wanted
        wanted[[code_of[v] for v in self.values if v in code_of]] = True
        return wanted[codes]

    def describe(self, field_label: str) -> str:
        if self.op == IN:
            shown = ", ".join(self.values[:4]) + (f", … ({len(self.values)} values)" if len(self.values) > 4 else "")
            return f"{field_label} is {shown}"
        return f"{field_label} {self.op} {self.value:g}"

    def to_dict(self) -> dict:
        return {"field": self.field, "op": self.op, "value": self.value, "values": list(self.values)}

    @classmethod
    def from_dict(cls, d: dict) -> Condition:
        return cls(d["field"], d["op"], d["value"], tuple(d["values"]))


@dataclass(frozen=True)
class Filter:
    """A conjunction of conditions: a parcel matches only when it matches every term.

    One term covers the old single-condition case; several AND together (a numeric
    range is two terms on the same field, a pairing two terms on different fields).
    """

    terms: tuple[Condition, ...]

    def mask(self, parcels: np.ndarray, characteristic: Callable[[str], np.ndarray]) -> np.ndarray:
        """Which of ``parcels`` match every term. ``characteristic(key)`` returns a column
        for *all* parcels; each term reads its own field. No terms matches everything.

        Where ``characteristic`` is a method of something that also keeps its text columns as
        integer codes (``coded(key)``, as ``Dataset`` does), value-list terms are matched on
        the codes. Land tables are evaluated on every edit and for every preview, over every
        parcel of a neighborhood, and matching text there was most of the cost.
        """
        coded = getattr(getattr(characteristic, "__self__", None), "coded", None)
        result = np.ones(len(parcels), dtype=bool)
        for term in self.terms:
            codes = coded(term.field) if coded is not None and term.op == IN else None
            if codes is not None:
                result &= term.mask_coded(codes[0][parcels], codes[1])
            else:
                result &= term.mask(characteristic(term.field)[parcels])
        return result

    @property
    def fields(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(term.field for term in self.terms))  # unique, order kept

    def describe(self, label_for: Callable[[str], str]) -> str:
        return " and ".join(term.describe(label_for(term.field)) for term in self.terms)

    def to_dict(self) -> dict:
        return {"terms": [term.to_dict() for term in self.terms]}

    @classmethod
    def from_dict(cls, d: dict) -> Filter:
        if "terms" in d:
            return cls(tuple(Condition.from_dict(t) for t in d["terms"]))
        return cls((Condition.from_dict(d),))  # legacy: a single bare condition dict

    @classmethod
    def of(cls, condition: Condition | Filter) -> Filter:
        """Normalize a bare ``Condition`` (or an existing ``Filter``) to a ``Filter``."""
        return condition if isinstance(condition, cls) else cls((condition,))


def default_field_label(key: str) -> str:
    """A readable name for a field key when no dataset label is at hand:
    the column of a "path::column" characteristic, or the name of a "unit:<name>" unit."""
    if key.startswith(UNIT_PREFIX):
        return key[len(UNIT_PREFIX):]
    return key.split("::", 1)[-1]


def excess_quantity(values: np.ndarray, above: float) -> np.ndarray:
    """The quantity a per-unit addition counts: ``max(value − above, 0)``, missing as 0."""
    x = np.nan_to_num(np.asarray(values, dtype=float), nan=0.0)
    return np.maximum(x - above, 0.0)


@dataclass(frozen=True)
class Adjustment:
    condition: Filter  # a bare Condition is accepted and wrapped (see __post_init__)
    kind: str  # MULTIPLY or ADD
    amount: float
    name: str = ""
    # Additions only: when set, the addition is ``amount`` per unit of this numeric
    # field (a characteristic or "unit:<name>" key), counting only the quantity
    # above ``above``. None is a flat addition.
    per: str | None = None
    above: float = 0.0

    def __post_init__(self) -> None:
        if isinstance(self.condition, Condition):
            object.__setattr__(self, "condition", Filter((self.condition,)))
        if self.per is not None and self.kind != ADD:
            raise ValueError("Only an addition can be per unit")
        if self.per is None and self.above:
            raise ValueError("A threshold needs a per-unit field")

    def describe(self, label_for: Callable[[str], str] = default_field_label) -> str:
        if self.kind == MULTIPLY:
            return f"× {self.amount:g}"
        text = f"{'+' if self.amount >= 0 else '−'} ${abs(self.amount):,.2f}"
        if self.per is not None:
            text += f"/{label_for(self.per)}"
            if self.above:
                text += f" over {self.above:g}"
        return text

    def added(self, parcels: np.ndarray, field_data: Callable[[str], np.ndarray]) -> np.ndarray:
        """The amount this addition adds to each of ``parcels`` (ignoring the filter)."""
        if self.per is None:
            return np.full(len(parcels), self.amount)
        return self.amount * excess_quantity(field_data(self.per)[parcels], self.above)

    def to_dict(self) -> dict:
        d = {"condition": self.condition.to_dict(), "kind": self.kind, "amount": self.amount, "name": self.name}
        if self.per is not None:
            d |= {"per": self.per, "above": self.above}
        return d

    @classmethod
    def from_dict(cls, d: dict) -> Adjustment:
        # Filter.from_dict reads both the new {"terms": [...]} shape and the legacy
        # single-condition dict, so sessions saved before AND conditions still load.
        # Sessions saved before per-unit additions have no "per"/"above": flat.
        return cls(Filter.from_dict(d["condition"]), d["kind"], d["amount"], d.get("name", ""),
                   d.get("per"), d.get("above", 0.0))


# --- Rate models -------------------------------------------------------------------
# Only a flat rate for now. Log curves and breakpoint schedules will be further
# RateModel subclasses registered in RATE_MODELS.


class RateModel:
    type: ClassVar[str]

    def value(self, units: np.ndarray) -> np.ndarray:
        """Land value implied by the unit of measure, before adjustments."""
        raise NotImplementedError

    def to_dict(self) -> dict:
        raise NotImplementedError


@dataclass(frozen=True)
class FlatRate(RateModel):
    type: ClassVar[str] = "flat"
    rate: float = 0.0

    def value(self, units: np.ndarray) -> np.ndarray:
        return units * self.rate

    def to_dict(self) -> dict:
        return {"type": self.type, "rate": self.rate}

    def scaled(self, factor: float) -> FlatRate:
        return FlatRate(self.rate * factor)


@dataclass(frozen=True)
class MarginalRate(RateModel):
    """A marginal rate table: the size axis is cut at ``breakpoints`` and each stretch has its
    own rate, applied only to the units that fall in it.

    With breakpoints (10,000, 40,000) and rates (4.00, 1.50, 0.40), the first 10,000 units are
    worth $4.00 each, the next 30,000 $1.50 each, and every unit beyond 40,000 $0.40. So value
    rises continuously with size and never jumps at a breakpoint, and there is always one more
    rate than there are breakpoints. ``intercept`` is a value every parcel starts from (a site
    value), before any units are counted; like the rest of the base value it is scaled by the
    table's multipliers.

    No breakpoints is a flat rate (plus the intercept).
    """

    type: ClassVar[str] = "marginal"
    rates: tuple[float, ...] = (0.0,)
    breakpoints: tuple[float, ...] = ()
    intercept: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "rates", tuple(float(r) for r in self.rates))
        object.__setattr__(self, "breakpoints", tuple(float(b) for b in self.breakpoints))
        object.__setattr__(self, "intercept", float(self.intercept))
        if len(self.rates) != len(self.breakpoints) + 1:
            raise ValueError("A marginal rate table has one more rate than it has breakpoints")
        edges = (0.0, *self.breakpoints)
        if any(b <= a for a, b in zip(edges, edges[1:])):
            raise ValueError("Breakpoints must be above 0 and each larger than the one before")

    def _values_at_breakpoints(self) -> np.ndarray:
        """The value at 0 and at each breakpoint."""
        widths = np.diff((0.0, *self.breakpoints))
        return self.intercept + np.concatenate([[0.0], np.cumsum(np.array(self.rates[:-1]) * widths)])

    def value(self, units: np.ndarray) -> np.ndarray:
        edges = np.array((0.0, *self.breakpoints))
        units = np.asarray(units, dtype=float)
        stretch = np.searchsorted(edges[1:], units, side="right")  # which rate a parcel's last unit is on
        return self._values_at_breakpoints()[stretch] + np.array(self.rates)[stretch] * (units - edges[stretch])

    def points(self) -> list[tuple[float, float]]:
        """(size, value) at 0 and at each breakpoint: the corners of the curve, as an editor draws it."""
        return [(float(x), float(y)) for x, y in zip((0.0, *self.breakpoints), self._values_at_breakpoints())]

    @classmethod
    def from_points(cls, points: list[tuple[float, float]], last_rate: float) -> MarginalRate:
        """The table whose curve passes through ``points`` ((size, value), the first at size 0,
        giving the intercept) and continues beyond the last at ``last_rate``."""
        if not points or points[0][0] != 0:
            raise ValueError("The first point must be at size 0")
        rates = [(y1 - y0) / (x1 - x0) if x1 > x0 else 0.0 for (x0, y0), (x1, y1) in zip(points, points[1:])]
        return cls((*rates, last_rate), tuple(x for x, _ in points[1:]), points[0][1])

    def with_breakpoint(self, size: float) -> MarginalRate:
        """A breakpoint added at ``size``, on the curve as it stands: no value changes until the
        new corner is moved (the stretch it cuts keeps its rate on both sides)."""
        if size <= 0 or size in self.breakpoints:
            raise ValueError("A new breakpoint must be above 0 and not at an existing one")
        position = int(np.searchsorted(self.breakpoints, size))
        return MarginalRate((*self.rates[:position], self.rates[position], *self.rates[position:]),
                            (*self.breakpoints[:position], size, *self.breakpoints[position:]), self.intercept)

    def without_breakpoint(self, position: int) -> MarginalRate:
        """Breakpoint ``position`` removed. The other corners stay where they are, so the two
        stretches it joined become one straight line between its neighbours; removing the last
        breakpoint lets the last rate start from the corner before it."""
        points = self.points()
        del points[position + 1]  # points[0] is the intercept
        return MarginalRate.from_points(points, self.rates[-1])

    def scaled(self, factor: float) -> MarginalRate:
        """The same shape at another level: every rate and the intercept times ``factor``."""
        return MarginalRate(tuple(r * factor for r in self.rates), self.breakpoints, self.intercept * factor)

    def average_rate(self) -> float:
        """The one rate that runs from the curve's low point to its last corner: what a flat
        rate would be for a parcel as large as the last breakpoint (the intercept left out)."""
        if not self.breakpoints:
            return self.rates[0]
        return float(self._values_at_breakpoints()[-1] - self.intercept) / self.breakpoints[-1]

    def to_dict(self) -> dict:
        return {"type": self.type, "rates": list(self.rates), "breakpoints": list(self.breakpoints),
                "intercept": self.intercept}


RATE_MODELS: dict[str, Callable[[dict], RateModel]] = {
    FlatRate.type: lambda d: FlatRate(d["rate"]),
    MarginalRate.type: lambda d: MarginalRate(d["rates"], d["breakpoints"], d.get("intercept", 0.0)),
}


@dataclass(frozen=True)
class LandTable:
    unit: str  # LOT or the name of a mapped unit of measure
    rate: RateModel = field(default_factory=FlatRate)
    adjustments: tuple[Adjustment, ...] = ()

    def to_dict(self) -> dict:
        return {"unit": self.unit, "rate": self.rate.to_dict(), "adjustments": [a.to_dict() for a in self.adjustments]}

    @classmethod
    def from_dict(cls, d: dict | None) -> LandTable | None:
        if d is None:
            return None
        return cls(d["unit"], RATE_MODELS[d["rate"]["type"]](d["rate"]),
                   tuple(Adjustment.from_dict(a) for a in d["adjustments"]))


def components(table: LandTable, units: np.ndarray, field_data: Callable[[str], np.ndarray],
               parcels: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(base value, combined multiplier, combined addition) for ``parcels`` under ``table``.

    ``units`` is the quantity of the table's unit for each of ``parcels``;
    ``field_data(key)`` returns a characteristic for *all* parcels.
    """
    multiplier = np.ones(len(parcels))
    addition = np.zeros(len(parcels))
    for adjustment in table.adjustments:
        matched = adjustment.condition.mask(parcels, field_data)
        if adjustment.kind == MULTIPLY:
            multiplier[matched] *= adjustment.amount
        else:
            addition[matched] += adjustment.added(parcels[matched], field_data)
    return table.rate.value(units), multiplier, addition


def split_tables(table: LandTable, position: int) -> tuple[LandTable, LandTable]:
    """(parent table, child table) when adjustment ``position`` becomes its own child neighborhood.

    The child takes the parcels the adjustment matched, so both tables keep
    every land value unchanged:

    - the parent drops the adjustment (none of its remaining parcels match it);
    - a multiplier on a flat rate is folded into the child's rate, so the
      child's rate is the sub-market's actual rate;
    - otherwise (an addition, or a rate model a multiplier cannot fold into)
      the child keeps the adjustment, which now matches every parcel in it.

    The parent's other adjustments carry over to the child.
    """
    adjustment = table.adjustments[position]
    others = table.adjustments[:position] + table.adjustments[position + 1:]
    parent = LandTable(table.unit, table.rate, others)
    if adjustment.kind == MULTIPLY and isinstance(table.rate, FlatRate):
        child = LandTable(table.unit, FlatRate(table.rate.rate * adjustment.amount), others)
    else:
        child = table
    return parent, child


def evaluate(table: LandTable, units: np.ndarray, field_data: Callable[[str], np.ndarray],
             parcels: np.ndarray) -> np.ndarray:
    """Land values for ``parcels`` under ``table``; NaN where units are missing."""
    base, multiplier, addition = components(table, units, field_data, parcels)
    return base * multiplier + addition
