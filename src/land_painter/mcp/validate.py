"""Land table JSON → ``LandTable``, with readable errors.

The app's own controls can't build an invalid table; a model can (an unknown unit or field, an
operator that doesn't fit the field's kind, ``per`` on a multiplier). ``LandTable.from_dict``
checks none of that, so everything a model sends comes through here first. A table that passes
is one the human could have built, and can open and edit, in the land table panel.

Fields may be named by key or, when unambiguous, by label; they come out as keys.
"""

from __future__ import annotations

import math

from ..data.config import CONTINUOUS
from ..land_table import (
    ADD,
    IN,
    LOT,
    MULTIPLY,
    OPS,
    Adjustment,
    Condition,
    Filter,
    FlatRate,
    LandTable,
    MarginalRate,
)

OP_ALIASES = {"!=": "≠", "<>": "≠", "==": "="}
MAX_BREAKPOINTS = 12  # as many as the land table panel's editor offers
FLAT_FORM = "{\"type\": \"flat\", \"rate\": <dollars per unit>}"
MARGINAL_FORM = ("{\"type\": \"marginal\", \"rates\": [<one per stretch of size>], \"breakpoints\": [<sizes, "
                 "ascending>]}")
INFORMATIONAL = {"description", "matches"}  # added to tables we return; ignored when sent back


class TableError(ValueError):
    """What is wrong with a land table (or filter), one message per problem."""

    def __init__(self, messages: list[str]):
        super().__init__("; ".join(messages))
        self.messages = messages


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def resolve(text, options: list[tuple[str, str]], what: str, resolve_key=lambda key: key) -> str:
    """The key ``text`` names among ``options`` ((key, label) pairs): a key, or a label that
    exactly one option has (case-insensitive). Raises ValueError saying what the choices are."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"{what} must be a field key or label")
    keys = [key for key, _ in options]
    for candidate in (text, resolve_key(text)):
        if candidate in keys:
            return candidate
    matches = [key for key, label in options if label.lower() == text.strip().lower()]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise ValueError(f"{what} {text!r} is ambiguous: several fields have that label. Use the key, one of: "
                         + ", ".join(matches))
    shown = ", ".join(label for _, label in options[:30]) + (", …" if len(options) > 30 else "")
    raise ValueError(f"{what} {text!r} is not a known field. Available: {shown or '(none)'}. "
                     "Call list_fields for keys and kinds.")


class _Reader:
    def __init__(self, dataset):
        self.dataset = dataset
        self.errors: list[str] = []
        self.filter_fields = dataset.filter_fields()  # (key, label, kind)
        self.kinds = {key: kind for key, _, kind in self.filter_fields}
        self.numeric = dataset.numeric_fields()  # (key, label)
        self.has_rate = False  # the table read last gave a rate

    def fail(self, message: str) -> None:
        self.errors.append(message)

    def field(self, text, options, what: str) -> str | None:
        try:
            return resolve(text, options, what, self.dataset.config.resolve_field)
        except ValueError as exc:
            self.fail(str(exc))
            return None

    # --- Filters -----------------------------------------------------------------------------

    def term(self, d, where: str) -> Condition | None:
        if not isinstance(d, dict):
            self.fail(f"{where} must be an object with \"field\" and \"op\"")
            return None
        key = self.field(d.get("field"), [(k, label) for k, label, _ in self.filter_fields], f"{where}: field")
        if key is None:
            return None
        label = self.dataset.field_label(key)
        op = OP_ALIASES.get(d.get("op"), d.get("op"))
        if self.kinds[key] == CONTINUOUS:
            if op not in OPS:
                self.fail(f"{where}: {label} is a continuous field, so op must be one of {', '.join(OPS)} "
                          f"(got {d.get('op')!r})")
                return None
            if not _is_number(d.get("value")):
                self.fail(f"{where}: {label} {op} needs a numeric \"value\"")
                return None
            return Condition(key, op, float(d["value"]))
        if op != IN:
            self.fail(f"{where}: {label} is a {self.kinds[key]} field, so op must be \"in\" with a list of "
                      f"\"values\" (got {d.get('op')!r})")
            return None
        values = d.get("values")
        if not isinstance(values, list) or not values or not all(isinstance(v, str) for v in values):
            self.fail(f"{where}: {label} \"in\" needs \"values\": a non-empty list of strings "
                      "(call describe_field to see the field's values)")
            return None
        return Condition(key, IN, values=tuple(dict.fromkeys(values)))

    def filter(self, d, where: str) -> Filter | None:
        if not isinstance(d, dict):
            self.fail(f"{where} must be an object like {{\"terms\": [{{\"field\": …, \"op\": …}}]}}")
            return None
        terms = d.get("terms", [d])  # a single bare term is accepted
        if not isinstance(terms, list) or not terms:
            self.fail(f"{where} needs at least one term")
            return None
        read = [self.term(t, f"{where}, term {i + 1}" if len(terms) > 1 else where) for i, t in enumerate(terms)]
        return None if any(t is None for t in read) else Filter(tuple(read))

    # --- Tables ------------------------------------------------------------------------------

    def adjustment(self, d, where: str) -> Adjustment | None:
        if not isinstance(d, dict):
            self.fail(f"{where} must be an object")
            return None
        unknown = set(d) - {"name", "condition", "kind", "amount", "per", "above"} - INFORMATIONAL
        if unknown:
            self.fail(f"{where}: unknown key(s) {', '.join(sorted(unknown))}")
        before = len(self.errors)
        name = d.get("name") or ""
        if not isinstance(name, str):
            self.fail(f"{where}: name must be text")
        condition = self.filter(d.get("condition"), f"{where}: condition")
        kind = d.get("kind")
        if kind not in (MULTIPLY, ADD):
            self.fail(f"{where}: kind must be \"{MULTIPLY}\" or \"{ADD}\" (got {kind!r})")
        if not _is_number(d.get("amount")):
            self.fail(f"{where}: amount must be a number")
        per, above = d.get("per"), d.get("above") or 0
        if per is not None:
            if kind == MULTIPLY:
                self.fail(f"{where}: only an addition can be per unit; remove \"per\" or use kind \"{ADD}\"")
            per = self.field(per, self.numeric, f"{where}: per")
        if not _is_number(above) or above < 0:
            self.fail(f"{where}: above must be a number, 0 or more")
        elif above and d.get("per") is None:
            self.fail(f"{where}: \"above\" is a threshold for a per-unit addition, so it needs \"per\"")
        if len(self.errors) > before or condition is None:
            return None
        return Adjustment(condition, kind, float(d["amount"]), name.strip(), per, float(above) if per else 0.0)

    def rate(self, rate, unit: str | None) -> FlatRate | MarginalRate | None:
        """A flat rate (a bare number is accepted) or a marginal rate table."""
        if _is_number(rate):
            rate = {"type": FlatRate.type, "rate": rate}
        if not isinstance(rate, dict):
            self.fail(f"rate must be {FLAT_FORM} or {MARGINAL_FORM}")
            return None
        kind = rate.get("type", MarginalRate.type if "rates" in rate else FlatRate.type)
        if kind == FlatRate.type:
            if not _is_number(rate.get("rate")) or rate["rate"] < 0:
                self.fail("rate.rate must be a number, 0 or more (dollars per unit)")
                return None
            return FlatRate(float(rate["rate"]))
        if kind != MarginalRate.type:
            self.fail(f"rate.type must be \"flat\" or \"marginal\" (got {kind!r}): {FLAT_FORM} or {MARGINAL_FORM}")
            return None
        before = len(self.errors)
        unknown = set(rate) - {"type", "rates", "breakpoints", "intercept"}
        if unknown:
            self.fail(f"Unknown key(s) in a marginal rate: {', '.join(sorted(unknown))}")
        if unit == LOT:
            self.fail("A marginal rate needs a unit of measure with sizes: every parcel is 1 Lot, so use a flat "
                      "rate with Lot")
        rates, breakpoints, intercept = rate.get("rates"), rate.get("breakpoints", []), rate.get("intercept", 0)
        if not isinstance(rates, list) or not rates or not all(_is_number(r) and r >= 0 for r in rates):
            self.fail("rate.rates must be a list of numbers, 0 or more: the dollars per unit on each stretch of size")
            rates = None
        if not isinstance(breakpoints, list) or not all(_is_number(b) for b in breakpoints):
            self.fail("rate.breakpoints must be a list of sizes")
            breakpoints = None
        elif any(b <= a for a, b in zip([0, *breakpoints], breakpoints)):
            self.fail("rate.breakpoints must be above 0 and ascending")
        elif len(breakpoints) > MAX_BREAKPOINTS:
            self.fail(f"A marginal rate has at most {MAX_BREAKPOINTS} breakpoints (got {len(breakpoints)})")
        if rates is not None and breakpoints is not None and len(rates) != len(breakpoints) + 1:
            self.fail(f"rate.rates needs one more entry than rate.breakpoints: a rate up to each breakpoint and one "
                      f"beyond the last (got {len(rates)} rates for {len(breakpoints)} breakpoints)")
        if not _is_number(intercept) or intercept < 0:
            self.fail("rate.intercept must be a number, 0 or more: dollars every parcel starts from")
        if len(self.errors) > before:
            return None
        return MarginalRate(rates, breakpoints, intercept)

    def table(self, d, rate_optional: bool = False) -> LandTable | None:
        if not isinstance(d, dict):
            self.fail("A land table must be an object with \"unit\", \"rate\" and \"adjustments\" (or null for none)")
            return None
        unknown = set(d) - {"unit", "rate", "adjustments"}
        if unknown:
            self.fail(f"Unknown key(s) in the land table: {', '.join(sorted(unknown))}")
        units = self.dataset.unit_names()
        unit = next((u for u in units if isinstance(d.get("unit"), str) and u.lower() == d["unit"].strip().lower()),
                    None)
        if unit is None:
            self.fail(f"unit {d.get('unit')!r} is not one of this session's units: {', '.join(units)}")
        rate = d.get("rate")
        self.has_rate = rate is not None
        model = FlatRate(0.0) if rate is None and rate_optional else self.rate(rate, unit)
        adjustments = d.get("adjustments", [])
        if not isinstance(adjustments, list):
            self.fail("adjustments must be a list")
            adjustments = []
        read = [self.adjustment(a, f"Adjustment {i + 1}" + (f" ({a['name']})" if isinstance(a, dict)
                                                             and isinstance(a.get("name"), str) and a["name"]
                                                             else "")) for i, a in enumerate(adjustments)]
        if self.errors:
            return None
        return LandTable(unit, model, tuple(read))


def land_table(dataset, data) -> LandTable | None:
    """The ``LandTable`` that ``data`` describes; None for ``null`` (no land table).
    Raises TableError listing every problem."""
    if data is None:
        return None
    reader = _Reader(dataset)
    table = reader.table(data)
    if reader.errors:
        raise TableError(reader.errors)
    return table


def template(dataset, data) -> tuple[LandTable, bool]:
    """A land table whose rate may be left out, to be given per neighborhood (a batch edit) or
    solved for. Returns the table and whether it had a rate; without one its rate is 0.
    Raises TableError listing every problem."""
    reader = _Reader(dataset)
    table = reader.table(data, rate_optional=True)
    if reader.errors:
        raise TableError(reader.errors)
    return table, reader.has_rate


def parcel_filter(dataset, data, where: str = "filter") -> Filter:
    """A filter in the adjustments' grammar. Raises TableError."""
    reader = _Reader(dataset)
    result = reader.filter(data, where)
    if reader.errors:
        raise TableError(reader.errors)
    return result


def adjustment(dataset, data, where: str = "adjustment") -> Adjustment:
    reader = _Reader(dataset)
    result = reader.adjustment(data, where)
    if reader.errors:
        raise TableError(reader.errors)
    return result
