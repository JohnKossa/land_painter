"""The tools a model can call: one function per tool, ``(context, arguments) → dict``.

No Qt and no protocol code here. Each function reads the session through the same core
functions the UI uses, so the model sees what the human sees, and returns plain data
(``serialize.jsonable`` makes it JSON-safe). Each tool's input and output schema sits beside
it.

The Reading and Checking tools change nothing. The Editing tools, at the end, are refused
unless the human has set access to Full, and make their changes through the context's
``writer`` (the main window, in the app), so a model's edit takes the same journaled,
undoable path as the human's and the window refreshes.

Conventions (MCP.md, "Conventions"): neighborhoods are named by integer id, parcels by key,
sales by ``sale_id`` (row index), fields by key or unambiguous label. Row tools are paged with
``limit``/``offset`` and report the ``total``. Every result carries the session ``revision``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import polars as pl

from .. import compare as cmp
from ..actions import ApplyTableToChildren, SetLandTable
from ..allocation import amenity_allocation
from ..data.config import (
    CONTINUOUS,
    DEPRECIATED_COST,
    NEIGHBORHOOD,
    REPLACEMENT_COST,
    ROLL_BUILDING,
    ROLL_LAND,
    unit_field,
)
from ..land_table import ADD, LOT, MULTIPLY, LandTable, components, excess_quantity
from ..metrics import (
    CHD_MIN_PARCELS,
    KNOWN_GOOD_WEIGHT,
    MIN_SALES,
    PerUnitFit,
    compute,
    guess_addition,
    guess_multiplier,
    in_target,
    neighborhood_table,
    over_price_sales,
    per_unit_fit,
    preview,
    residual_signal,
)
from ..parcel_details import UP, parcel_details
from ..sales import DISQUALIFIED, KNOWN_GOOD, UNFLAGGED, sale_land_ratios, usable
from ..session import Session
from ..spatial import residual_autocorrelation
from ..split import APP, IMPORTED, LEAKAGE_FLAG, MEDIUM, effect_level, parcel_groups
from ..split import split_check as run_split_check
from . import serialize, validate
from .server import Tool, ToolError

READ_ONLY, FULL = "read_only", "full"
DEFAULT_LIMIT, MAX_LIMIT = 50, 500

INSTRUCTIONS = """\
Land Painter is a desktop app in which a property appraiser builds land valuation tables for mass \
appraisal. You are connected to the appraiser's live session: what you read is what they see.

How land is valued. Parcels are grouped into a tree of neighborhoods. A neighborhood may have a land \
table: a unit of measure, a rate, and adjustments that apply to the parcels matching a filter.
    land value = rate × units × (product of matching multipliers) + (sum of matching additions)
An addition is a flat amount, or an amount per unit of a numeric field above an optional threshold.

Scope. A neighborhood's parcels, sales and metrics are those DIRECTLY in it, not in its \
sub-neighborhoods, unless a tool argument says otherwise. Neighborhood 0 is "Everything", the root.

What good looks like. Land values are checked against vacant land sales (ratio = land value ÷ sale \
price). IAAO ranges: median ratio 0.90–1.10, COD ≤ 25, PRD 0.98–1.03, PRB −0.05 to 0.05. CHD (COD of \
land value per unit across all parcels) should be ≤ 15. Results list what is outside these ranges under \
"highlighted"; null means undefined, almost always for lack of sales. Few sales make every statistic \
unreliable: say so rather than tuning to them.

How to work. Start with get_session and list_neighborhood_metrics to find where to look, then \
get_neighborhood and get_metrics. To improve a land table, try candidates with preview_land_table \
(nothing is changed) and compare its metrics before proposing anything; rank_adjustment_candidates, \
suggest_adjustment_amount and check_adjustment_against_market help choose adjustments.

Access. get_session reports your access level, which the appraiser sets in the app and can change at any \
time. At read_only you cannot change the session: tell the appraiser what you would change and what the \
preview shows, and they make the edit. At full you may apply a land table with set_land_table. Preview it \
first, change only what you were asked to, and give a rationale: the appraiser sees it, and can undo any \
edit of yours with Ctrl+Z. An edit is refused, and can be retried later, while the appraiser has a dialog \
open or has unapplied edits of their own on that neighborhood.

Every result has a "revision" number that goes up whenever the session changes. If it has moved since \
your last call, the appraiser changed something: re-read before relying on earlier results.\
"""


class SessionWriter:
    """Makes the editing tools' changes straight on a session: what they do without a window
    (in tests). In the app the context's writer is the main window instead, with these methods."""

    def __init__(self, session: Session):
        self.session = session

    def apply_land_table(self, neighborhood: int, table: LandTable | None, origin: dict) -> bool:
        return self.session.set_land_table(neighborhood, table, origin)

    def apply_table_to_children(self, neighborhood: int, origin: dict) -> int:
        return self.session.apply_table_to_children(neighborhood, origin)

    def undo_table_edit(self, origin: dict):
        return self.session.undo()


@dataclass
class Context:
    """What a tool call works on. The app fills in the window state; tests need only a session."""
    session: Session
    revision_offset: int = 0  # see ``revision``
    access: str = READ_ONLY
    selected: int | None = None  # the neighborhood selected in the window
    unapplied: int | None = None  # the neighborhood whose land table the human is editing, unapplied
    busy: str | None = None  # why the app can't take an edit right now (e.g. a dialog is open)
    client: str = "AI model"  # who is calling, for attributing edits
    writer: object | None = None  # makes edits: the main window, or a SessionWriter when None

    @property
    def revision(self) -> int:
        """The session's change counter as the model sees it: offset so that it keeps rising
        when the session is replaced by another, whose own counter starts again."""
        return self.revision_offset + self.session.revision

    def __post_init__(self) -> None:
        if self.writer is None:
            self.writer = SessionWriter(self.session)


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    function: Callable[[Context, dict], dict]
    input_schema: dict
    output_schema: dict
    read_only: bool = True


SPECS: list[ToolSpec] = []


# --- Schemas ---------------------------------------------------------------------------------

STR, INT, NUM, BOOL = {"type": "string"}, {"type": "integer"}, {"type": "number"}, {"type": "boolean"}
N_STR, N_INT, N_NUM, N_BOOL = ({"type": [t, "null"]} for t in ("string", "integer", "number", "boolean"))
N_OBJ = {"type": ["object", "null"]}


def obj(properties: dict | None = None, required: list[str] | None = None, nullable: bool = False) -> dict:
    schema: dict = {"type": ["object", "null"] if nullable else "object", "properties": properties or {}}
    if required:
        schema["required"] = required
    return schema


def arr(items: dict) -> dict:
    return {"type": "array", "items": items}


def described(schema: dict, description: str) -> dict:
    return schema | {"description": description}


def page_arguments(default: int = DEFAULT_LIMIT) -> dict:
    return {"limit": described(INT, f"Rows to return (default {default}, at most {MAX_LIMIT})"),
            "offset": described(INT, "Rows to skip (default 0)")}


HOOD = described(INT, "Neighborhood id (from list_neighborhoods). 0 is the root, \"Everything\".")
HOOD_REF = obj({"id": INT, "name": STR}, ["id", "name"])
N_HOOD_REF = obj({"id": INT, "name": STR}, nullable=True)
FIELD = described(STR, "A field key from list_fields, or its label when that is unambiguous")
TERM_SCHEMA = obj({
    "field": FIELD,
    "op": described(STR, "For a continuous field one of >, >=, <, <=, =, ≠ (with \"value\"); for a categorical or "
                         "yes/no field \"in\" (with \"values\")"),
    "value": NUM,
    "values": arr(STR),
}, ["field", "op"])
FILTER_SCHEMA = described(obj({"terms": arr(TERM_SCHEMA)}, ["terms"]),
                          "A parcel matches when it matches every term. Missing values never match.")
ADJUSTMENT_SCHEMA = obj({
    "name": STR,
    "condition": FILTER_SCHEMA,
    "kind": described({"type": "string", "enum": [MULTIPLY, ADD]},
                      "multiply: scales the rate × units value. add: adds dollars after all multipliers."),
    "amount": described(NUM, "The multiplier, or the dollars added (per unit of \"per\" when that is set)"),
    "per": described(STR, "Additions only: a numeric field key (e.g. \"unit:Area\"); the addition is then "
                          "amount × that quantity"),
    "above": described(NUM, "With \"per\": count only the quantity above this threshold"),
}, ["condition", "kind", "amount"])
TABLE_SCHEMA = described(obj({
    "unit": described(STR, "\"Lot\" (every parcel is 1 lot) or a mapped unit of measure (see get_session)"),
    "rate": obj({"type": {"type": "string", "enum": ["flat"]}, "rate": described(NUM, "Dollars per unit")},
                ["rate"]),
    "adjustments": arr(ADJUSTMENT_SCHEMA),
}, ["unit", "rate"]), "A land table: land value = rate × units × Π(matching multipliers) + Σ(matching additions)")
N_TABLE_SCHEMA = TABLE_SCHEMA | {"type": ["object", "null"]}

RATIO = obj({"n": INT, "median": N_NUM, "cod": N_NUM, "prd": N_NUM, "prb": N_NUM,
             "highlighted": described(arr(STR), "Statistics outside their IAAO range")},
            ["n", "median", "cod", "prd", "prb", "highlighted"])
N_RATIO = RATIO | {"type": ["object", "null"]}
VALUE_SUMMARY = obj({"parcels": INT, "valued": INT, "without_value": INT, "negative": INT, "median": N_NUM,
                     "total": N_NUM, "minimum": N_NUM, "maximum": N_NUM}, ["parcels", "valued"])
METRICS = obj({
    "parcels": INT, "vacant_sales": INT, "improved_sales": INT, "has_land_table": BOOL,
    "ratio_study": obj({"land_tables": RATIO, "previous_roll": N_RATIO}, ["land_tables", "previous_roll"]),
    "chd": obj({"value": N_NUM, "unit": N_STR, "parcels": INT, "target": NUM, "highlighted": BOOL,
                "unreliable": BOOL}),
    "land_allocation": obj({"cost_mapped": BOOL, "from_land_table": N_NUM, "from_vacant_sales": N_NUM,
                            "from_improved_sales": N_NUM}),
    "land_value_over_price": obj({"count": INT, "checked": INT, "highlighted": BOOL}),
    "roll_change": N_OBJ,
    "evidence": obj({"best_unit": N_STR, "units": arr(obj()), "weights": obj()}),
}, ["parcels", "vacant_sales", "improved_sales", "ratio_study", "chd", "evidence"])
SALE_ROW = obj({
    "sale_id": INT, "key": STR, "date": N_STR, "price": N_NUM,
    "type": {"type": "string", "enum": ["vacant", "improved", "unknown"]},
    "flag": {"type": "string", "enum": ["unflagged", "known_good", "disqualified"]},
    "usable": described(BOOL, "Counted by metrics: not disqualified, with a price and a known type"),
    "neighborhood": HOOD_REF, "land_value": N_NUM,
    "ratio": described(N_NUM, "Land value ÷ sale price"),
    "land_ratio": described(N_NUM, "Land value ÷ market land value (the price for a vacant sale; price − "
                                   "depreciated cost for an improved one)"),
    "price_per_unit": described(obj(), "Vacant sales: price ÷ each mapped unit of measure"),
}, ["sale_id", "key", "price", "type", "flag", "neighborhood"])


# --- Registration ----------------------------------------------------------------------------


EXPECTED_REVISION = described(INT, "The revision you last saw. If the session has changed since, the edit is "
                                   "refused, so you never write over a change you haven't seen. Recommended.")


def tool(name: str, description: str, arguments: dict | None = None, required: list[str] | None = None,
         result: dict | None = None, read_only: bool = True):
    """Register a tool. ``arguments`` and ``result`` are the properties of its input and output.
    An editing tool (``read_only=False``) also takes ``expected_revision``."""
    def register(function):
        output = obj((result or {}) | {"revision": described(INT, "Goes up whenever the session changes")},
                     ["revision"])
        accepted = (arguments or {}) | ({} if read_only else {"expected_revision": EXPECTED_REVISION})
        SPECS.append(ToolSpec(name, description, function, obj(accepted, required), output, read_only))
        return function
    return register


READ_ONLY_REFUSAL = (
    "Nothing was changed: your access is read-only. The user can allow changes in Land Painter under Tools → AI "
    "Model Connections → Access. Until then, use preview_land_table and tell the user what you would change.")


def _check_may_edit(spec: ToolSpec, context: Context, arguments: dict) -> None:
    """The refusals every editing tool shares. Each says nothing was changed and what to do."""
    if context.access != FULL:
        raise ToolError(READ_ONLY_REFUSAL)
    if context.busy:
        raise ToolError(f"Nothing was changed: {context.busy}. Try again when the user has finished.")
    expected = arguments.get("expected_revision")
    if expected is not None and _integer(expected, "expected_revision") != context.revision:
        raise ToolError(f"Nothing was changed: the session has changed since revision {expected} (it is now "
                        f"{context.revision}). Re-read what you are about to change, then try again.")


def call(spec: ToolSpec, context: Context, arguments: dict) -> dict:
    """Run one tool: check the argument names, run it, stamp the revision, make it JSON-safe."""
    known = spec.input_schema["properties"]
    unknown = sorted(set(arguments) - set(known))
    if unknown:
        raise ToolError(f"{spec.name} has no argument {', '.join(unknown)}. Its arguments: "
                        f"{', '.join(known) or '(none)'}.")
    missing = [name for name in spec.input_schema.get("required", []) if name not in arguments]
    if missing:
        raise ToolError(f"{spec.name} needs {', '.join(missing)}.")
    if not spec.read_only:
        _check_may_edit(spec, context, arguments)
    try:
        result = spec.function(context, arguments)
    except validate.TableError as exc:
        raise ToolError("; ".join(exc.messages)) from None
    result["revision"] = context.revision  # read afterwards: an edit has moved it
    return serialize.jsonable(result)


def mcp_tools(context: Callable[[], Context]) -> list[Tool]:
    """The tools as the server takes them. ``context`` is called for each tool call (on whatever
    thread the server's ``run`` hook runs the handler: the UI thread, in the app)."""
    def handler(spec: ToolSpec):
        return lambda arguments: call(spec, context(), arguments)

    return [Tool(spec.name, spec.description, handler(spec), spec.input_schema, spec.output_schema, spec.read_only)
            for spec in SPECS]


# --- Arguments -------------------------------------------------------------------------------


def _integer(value, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        if isinstance(value, float) and value.is_integer():
            return int(value)
        raise ToolError(f"{what} must be a whole number (got {value!r})")
    return value


def _neighborhood(ctx: Context, value, what: str = "neighborhood") -> int:
    index = _integer(value, what)
    model = ctx.session.neighborhoods
    if not 0 <= index < len(model.neighborhoods) or model.neighborhoods[index].deleted:
        raise ToolError(f"There is no neighborhood {index}. Call list_neighborhoods for the ids.")
    return index


def _page(arguments: dict, default: int = DEFAULT_LIMIT) -> tuple[int, int]:
    limit = _integer(arguments.get("limit", default), "limit")
    offset = _integer(arguments.get("offset", 0), "offset")
    if limit < 1 or offset < 0:
        raise ToolError("limit must be at least 1 and offset at least 0")
    return min(limit, MAX_LIMIT), offset


def _choice(arguments: dict, name: str, options: tuple[str, ...], default: str) -> str:
    value = arguments.get(name, default)
    if value not in options:
        raise ToolError(f"{name} must be one of: {', '.join(options)} (got {value!r})")
    return value


def _field(ctx: Context, text, options: list[tuple[str, str]], what: str = "field") -> str:
    try:
        return validate.resolve(text, options, what, ctx.session.dataset.config.resolve_field)
    except ValueError as exc:
        raise ToolError(str(exc)) from None


def _ref(ctx: Context, index: int | None) -> dict | None:
    if index is None:
        return None
    model = ctx.session.neighborhoods
    if not 0 <= index < len(model.neighborhoods) or model.neighborhoods[index].deleted:
        return None
    return {"id": int(index), "name": model.neighborhoods[index].name}


def _members(ctx: Context, index: int, include_children: bool = False) -> np.ndarray:
    """Mask of the parcels directly in a neighborhood (or in it and its sub-neighborhoods)."""
    model = ctx.session.neighborhoods
    if include_children:
        return model.subtree_mask(index)[model.assignment]
    return model.assignment == index


def _numeric_options(dataset) -> list[tuple[str, str]]:
    return dataset.numeric_fields()


def _all_field_options(dataset) -> list[tuple[str, str]]:
    """Every field a tool can read: units of measure, then the characteristics the detail view shows."""
    units = [(unit_field(name), name) for name in dataset.unit_names() if name != LOT]
    return units + [(key, label) for key, label, _ in dataset.detail_fields()]


def _candidate_table(ctx: Context, arguments: dict, index: int, name: str = "table"):
    """The table argument when given, else the neighborhood's applied table."""
    if name in arguments:
        return validate.land_table(ctx.session.dataset, arguments[name])
    return ctx.session.neighborhoods.neighborhoods[index].table


# --- Session and fields ----------------------------------------------------------------------


@tool("get_session",
      "Overview of the open session: its size, units of measure, which optional data is mapped, data issues, "
      "your access level, and what the user is looking at. Call this first.",
      result={
          "session_file": described(N_STR, "null until the session has been saved"),
          "parcels": INT, "sales": INT, "vacant_sales": INT, "neighborhoods": INT,
          "units": described(arr(STR), "Units of measure a land table can use; \"Lot\" is always available"),
          "mapped": described(obj(), "Which optional data this session has"),
          "data_issues": arr(obj({"severity": STR, "message": STR})),
          "access": described({"type": "string", "enum": [READ_ONLY, FULL]},
                              "read_only: you can read and preview, not change. The user sets this in the app."),
          "undo": described(N_STR, "What Undo would undo"), "redo": N_STR,
          "ui": obj({"selected_neighborhood": N_HOOD_REF,
                     "unapplied_edits_in": described(N_HOOD_REF, "The neighborhood whose land table the user is "
                                                                 "editing and has not applied, if any")}),
          "targets": described(obj(), "The ranges outside which a statistic is highlighted"),
      })
def get_session(ctx: Context, arguments: dict) -> dict:
    session, dataset = ctx.session, ctx.session.dataset
    columns, sales = dataset.parcels.columns, dataset.sales
    has_dates = sales is not None and sales["date"].dtype.is_temporal() and sales["date"].null_count() < sales.height
    return {
        "session_file": str(session.path) if session.path else None,
        "parcels": session.layer.n_parcels,
        "sales": sales.height if sales is not None else 0,
        "vacant_sales": int(sales["vacant"].fill_null(False).sum()) if sales is not None else 0,
        "neighborhoods": len(session.neighborhoods.live()),
        "units": dataset.unit_names(),
        "mapped": {
            "sales": sales is not None, "sale_dates": bool(has_dates),
            "depreciated_cost": DEPRECIATED_COST in columns, "replacement_cost": REPLACEMENT_COST in columns,
            "roll_land_value": ROLL_LAND in columns, "roll_building_value": ROLL_BUILDING in columns,
            "imported_neighborhood_codes": NEIGHBORHOOD in columns,
        },
        "data_issues": [{"severity": i.severity, "message": i.message} for i in dataset.issues],
        "access": ctx.access,
        "undo": session.undo_label(), "redo": session.redo_label(),
        "ui": {"selected_neighborhood": _ref(ctx, ctx.selected), "unapplied_edits_in": _ref(ctx, ctx.unapplied)},
        "targets": serialize.targets(),
    }


@tool("list_fields",
      "The fields land table filters can use (and their kinds), and the numeric fields a per-unit addition can "
      "count. Use the keys in filters, tables and other tools.",
      result={
          "fields": arr(obj({
              "key": STR, "label": STR,
              "kind": described(STR, "continuous (compare with >, <, …), categorical or boolean (use \"in\")"),
              "per_unit": described(BOOL, "Can be the \"per\" of a per-unit addition")}, ["key", "label", "kind"])),
          "units": described(arr(obj({"name": STR, "key": N_STR}, ["name"])),
                             "Units of measure. name is what a land table's \"unit\" takes; key is the field key "
                             "for \"per\", query_parcels and describe_field (null for Lot)"),
      })
def list_fields(ctx: Context, arguments: dict) -> dict:
    dataset = ctx.session.dataset
    numeric = {key for key, _ in dataset.numeric_fields()}
    return {
        "fields": [{"key": key, "label": label, "kind": kind, "per_unit": key in numeric}
                   for key, label, kind in dataset.filter_fields()],
        "units": [{"name": name, "key": None if name == LOT else unit_field(name)} for name in dataset.unit_names()],
    }


QUANTILES = (1, 5, 10, 25, 50, 75, 90, 95, 99)


@tool("describe_field",
      "A field's distribution, county-wide or in one neighborhood: quantiles for a numeric field, value counts "
      "for a categorical one. Use it to choose a filter's threshold or values.",
      arguments={"field": FIELD, "neighborhood": described(INT, "Limit to the parcels directly in this "
                                                                "neighborhood (default: every parcel)"),
                 "limit": described(INT, "Categorical: how many values to list, most common first (default 50)")},
      required=["field"],
      result={
          "key": STR, "label": STR, "kind": STR, "scope": N_HOOD_REF, "parcels": INT, "missing": INT,
          "numeric": described(obj({"minimum": NUM, "maximum": NUM, "mean": NUM, "quantiles": obj()}, nullable=True),
                               "quantiles maps a percentile (\"25\") to its value"),
          "values": described({"type": ["array", "null"], "items": obj({"value": STR, "count": INT, "share": NUM})},
                              "Categorical: share is of the parcels that have a value"),
          "distinct": N_INT,
      })
def describe_field(ctx: Context, arguments: dict) -> dict:
    dataset = ctx.session.dataset
    kinds = {key: kind for key, _, kind in dataset.detail_fields()}
    key = _field(ctx, arguments["field"], _all_field_options(dataset))
    scope = _neighborhood(ctx, arguments["neighborhood"]) if arguments.get("neighborhood") is not None else None
    values = dataset.characteristic(key)
    if scope is not None:
        values = values[_members(ctx, scope)]
    result = {"key": key, "label": dataset.field_label(key), "kind": kinds.get(key, CONTINUOUS),
              "scope": _ref(ctx, scope), "parcels": len(values), "numeric": None, "values": None, "distinct": None}
    if values.dtype != object:
        present = values[np.isfinite(values.astype(float))].astype(float)
        result["missing"] = len(values) - len(present)
        if len(present):
            result["numeric"] = {
                "minimum": float(present.min()), "maximum": float(present.max()), "mean": float(present.mean()),
                "quantiles": {str(q): float(v) for q, v in zip(QUANTILES, np.percentile(present, QUANTILES))}}
        return result
    limit, _ = _page(arguments)
    present = np.array([v for v in values if v is not None], dtype=object)
    result["missing"] = len(values) - len(present)
    names, counts = np.unique(present.astype(str), return_counts=True) if len(present) else ([], [])
    order = np.argsort(-np.asarray(counts), kind="stable")[:limit]
    result["distinct"] = len(names)
    result["values"] = [{"value": str(names[i]), "count": int(counts[i]), "share": float(counts[i] / len(present))}
                        for i in order]
    return result


# --- Neighborhoods ---------------------------------------------------------------------------


def _tree_counts(ctx: Context) -> tuple[np.ndarray, np.ndarray]:
    """(parcels directly in each neighborhood, live children of each)."""
    model = ctx.session.neighborhoods
    parcels = np.bincount(model.assignment, minlength=len(model.neighborhoods))
    children = np.zeros(len(model.neighborhoods), dtype=np.int64)
    for n in model.neighborhoods:
        if n.parent is not None and not n.deleted:
            children[n.parent] += 1
    return parcels, children


def _tree_row(ctx: Context, index: int, parcels: np.ndarray, children: np.ndarray) -> dict:
    model = ctx.session.neighborhoods
    n = model.neighborhoods[index]
    table = n.table
    return {"id": index, "name": n.name, "path": model.path(index), "parent": n.parent,
            "parcels": int(parcels[index]), "children": int(children[index]),
            "unit": table.unit if table else None,
            "rate": getattr(table.rate, "rate", None) if table else None,
            "adjustments": len(table.adjustments) if table else 0}


TREE_ROW = obj({"id": INT, "name": STR, "path": described(STR, "Names from the root down"), "parent": N_INT,
                "parcels": described(INT, "Directly in it"), "children": INT,
                "unit": described(N_STR, "The land table's unit; null without a land table"),
                "rate": N_NUM, "adjustments": INT}, ["id", "name", "path", "parcels"])


@tool("list_neighborhoods",
      "The neighborhood tree, one row each: id, name, path, parent, parcel count, and the land table's unit, rate "
      "and adjustment count. Filter by parent or by name. A county can have thousands: page through, or use "
      "list_neighborhood_metrics to find the ones worth looking at.",
      arguments={"parent": described(INT, "Only the direct children of this neighborhood"),
                 "name_contains": described(STR, "Only names containing this text (case-insensitive)"),
                 **page_arguments()},
      result={"total": INT, "offset": INT, "neighborhoods": arr(TREE_ROW)})
def list_neighborhoods(ctx: Context, arguments: dict) -> dict:
    model = ctx.session.neighborhoods
    limit, offset = _page(arguments)
    indices = model.live()
    if arguments.get("parent") is not None:
        parent = _neighborhood(ctx, arguments["parent"], "parent")
        indices = [i for i in indices if model.neighborhoods[i].parent == parent]
    if arguments.get("name_contains"):
        text = str(arguments["name_contains"]).lower()
        indices = [i for i in indices if text in model.neighborhoods[i].name.lower()]
    parcels, children = _tree_counts(ctx)
    return {"total": len(indices), "offset": offset,
            "neighborhoods": [_tree_row(ctx, i, parcels, children) for i in indices[offset:offset + limit]]}


MAX_LISTED = 100


@tool("get_neighborhood",
      "One neighborhood in full: its land table (with a readable description of each adjustment and how many "
      "parcels it matches), a summary of its land values, its children and the neighborhoods next to it.",
      arguments={"neighborhood": HOOD}, required=["neighborhood"],
      result={
          "id": INT, "name": STR, "path": STR, "parent": N_HOOD_REF, "parcels": INT,
          "land_table": described(N_OBJ, "null when the neighborhood has none (its parcels then have no land value)"),
          "land_values": VALUE_SUMMARY,
          "children": arr(obj({"id": INT, "name": STR, "parcels": INT})), "children_total": INT,
          "adjacent": described(arr(HOOD_REF), "Neighborhoods with parcels next to this one's, closest ties first"),
          "user_has_unapplied_edits": described(BOOL, "The user is editing this land table and has not applied "
                                                      "the changes; what you see is the applied table"),
      })
def get_neighborhood(ctx: Context, arguments: dict) -> dict:
    session, model = ctx.session, ctx.session.neighborhoods
    index = _neighborhood(ctx, arguments["neighborhood"])
    n = model.neighborhoods[index]
    parcels = np.flatnonzero(model.assignment == index)
    counts = np.bincount(model.assignment, minlength=len(model.neighborhoods))
    children = model.children(index)
    return {
        "id": index, "name": n.name, "path": model.path(index), "parent": _ref(ctx, n.parent),
        "parcels": len(parcels),
        "land_table": serialize.land_table(session, n.table, parcels),
        "land_values": serialize.value_summary(session.land_values[parcels]),
        "children": [{"id": c, "name": model.neighborhoods[c].name, "parcels": int(counts[c])}
                     for c in children[:MAX_LISTED]],
        "children_total": len(children),
        "adjacent": [_ref(ctx, a) for a in session.adjacent_neighborhoods(index)[:20]],
        "user_has_unapplied_edits": ctx.unapplied == index,
    }


# --- Metrics ---------------------------------------------------------------------------------


@tool("get_metrics",
      "Everything the metrics panel shows for one neighborhood (the parcels directly in it): the land ratio study "
      "on its vacant sales (and the previous roll's on the same sales), CHD, the three land allocation ratios, "
      "sales whose land value exceeds the price, the change from the previous roll, and the per-unit evidence "
      "for every unit of measure with the best-fitting unit. With neighborhood null or omitted: the county-wide "
      "ratio study shown in the app's banner.",
      arguments={"neighborhood": described(N_INT, "Neighborhood id, or null for the county-wide ratio study")},
      result={"scope": N_HOOD_REF, "metrics": described(METRICS | {"type": ["object", "null"]},
                                                        "null for the county-wide scope"),
              "county_ratio_study": described(N_RATIO, "County-wide scope only: all usable vacant sales"),
              "notes": arr(STR)})
def get_metrics(ctx: Context, arguments: dict) -> dict:
    session, model = ctx.session, ctx.session.neighborhoods
    if arguments.get("neighborhood") is None:
        study = compute(session, np.ones(session.layer.n_parcels, dtype=bool)).ratio
        return {"scope": None, "metrics": None, "county_ratio_study": serialize.ratio_study(study), "notes": []}
    index = _neighborhood(ctx, arguments["neighborhood"])
    table = model.neighborhoods[index].table
    unit = table.unit if table else None
    m = compute(session, model.assignment == index, unit)
    notes = []
    if table is None:
        notes.append("No land table in this neighborhood, so its parcels have no land value.")
    if m.chd is not None and m.chd_n < CHD_MIN_PARCELS:
        notes.append(f"CHD is over fewer than {CHD_MIN_PARCELS} parcels, so unreliable.")
    if m.best_unit is None:
        notes.append(f"No best unit: it needs {MIN_SALES}+ vacant or improved sales.")
    return {"scope": _ref(ctx, index), "metrics": serialize.metrics(m, unit), "county_ratio_study": None,
            "notes": notes}


AUTOCORRELATION = obj({"n": INT, "rho": N_NUM, "null_mean": N_NUM, "p_value": N_NUM, "significant": BOOL})


@tool("get_spatial_clustering",
      "Do over- and under-assessed vacant sales cluster in one part of a neighborhood? Residual spatial "
      "autocorrelation of its sale ratios, with a permutation p-value. rho under ~0.1 is negligible, 0.1–0.3 worth "
      "a look, over ~0.3 strong; ignore rho when not significant. Clustering suggests a missing location "
      "adjustment or a neighborhood that should be split. If rho drops sharply in time_controlled, suspect sale "
      "timing instead. Needs 3+ vacant sales with a land value; little power under ~30. Can take a moment.",
      arguments={"neighborhood": HOOD}, required=["neighborhood"],
      result={"scope": HOOD_REF, "defined": BOOL, "sales": INT, "neighbors_per_sale": INT,
              "all_pairs": AUTOCORRELATION,
              "time_controlled": described(AUTOCORRELATION, "Neighbors sold within window_days of a sale excluded"),
              "window_days": INT, "significance": NUM,
              "highlighted": described(BOOL, "Clustering is significant, as the UI highlights it")})
def get_spatial_clustering(ctx: Context, arguments: dict) -> dict:
    index = _neighborhood(ctx, arguments["neighborhood"])
    test = residual_autocorrelation(ctx.session, _members(ctx, index))
    return {"scope": _ref(ctx, index)} | serialize.spatial(test)


SORT_KEYS = {
    "id": lambda r: r.index, "name": lambda r: r.name.lower(), "parcels": lambda r: r.n_parcels,
    "vacant_sales": lambda r: r.n_vacant, "median": lambda r: r.ratio.median, "cod": lambda r: r.ratio.cod,
    "prd": lambda r: r.ratio.prd, "prb": lambda r: r.ratio.prb, "chd": lambda r: r.chd,
    "over_price": lambda r: r.over_price, "roll_change": lambda r: r.roll_change,
    "median_error": lambda r: None if r.ratio.median is None else abs(r.ratio.median - 1),
}
METRICS_ROW = obj({
    "id": INT, "name": STR, "path": STR, "parcels": INT, "unit": N_STR, "rate": N_NUM, "adjustments": INT,
    "vacant_sales": described(INT, "Usable vacant sales; ratio_study.n is those with a land value"),
    "ratio_study": RATIO, "chd": N_NUM, "chd_parcels": INT, "chd_highlighted": BOOL, "chd_unreliable": BOOL,
    "over_price": described(INT, "Usable sales whose land value exceeds the sale price"), "over_price_checked": INT,
    "roll_change": described(N_NUM, "Median change from the previous roll (new ÷ roll − 1)"),
}, ["id", "name", "parcels", "ratio_study"])


@tool("list_neighborhood_metrics",
      "The headline metrics of every neighborhood in one table, to find where to look: ratio study (median, COD, "
      "PRD, PRB), CHD, sales over price and change from the previous roll, each for the parcels directly in that "
      "neighborhood. The same table as the app's Tools → Neighborhood Metrics. Sort by any column; nulls "
      "(undefined) always sort last. Spatial clustering and per-unit evidence are in get_spatial_clustering and "
      "get_metrics. Can take a few seconds on a large county.",
      arguments={
          "sort_by": described({"type": "string", "enum": list(SORT_KEYS)},
                               "Default id. median_error is |median − 1|"),
          "descending": BOOL,
          "min_sales": described(INT, "Only neighborhoods whose ratio study has at least this many sales"),
          "highlighted_only": described(BOOL, "Only neighborhoods with a ratio statistic or CHD outside its range"),
          **page_arguments()},
      result={"total": described(INT, "Rows after filtering"), "all_neighborhoods": INT, "offset": INT,
              "rows": arr(METRICS_ROW)})
def list_neighborhood_metrics(ctx: Context, arguments: dict) -> dict:
    limit, offset = _page(arguments)
    key = SORT_KEYS[_choice(arguments, "sort_by", tuple(SORT_KEYS), "id")]
    rows = neighborhood_table(ctx.session)
    everything = len(rows)
    if arguments.get("min_sales") is not None:
        rows = [r for r in rows if r.ratio.n >= _integer(arguments["min_sales"], "min_sales")]
    if arguments.get("highlighted_only"):
        rows = [r for r in rows if r.ratio.outside_targets() or in_target("chd", r.chd) is False]
    known = sorted((r for r in rows if key(r) is not None), key=key, reverse=bool(arguments.get("descending")))
    rows = known + [r for r in rows if key(r) is None]
    return {"total": len(rows), "all_neighborhoods": everything, "offset": offset, "rows": [{
        "id": r.index, "name": r.name, "path": r.path, "parcels": r.n_parcels, "unit": r.unit, "rate": r.rate,
        "adjustments": r.n_adjustments, "vacant_sales": r.n_vacant, "ratio_study": serialize.ratio_study(r.ratio),
        "chd": r.chd, "chd_parcels": r.chd_n, "chd_highlighted": in_target("chd", r.chd) is False,
        "chd_unreliable": r.chd is not None and r.chd_n < CHD_MIN_PARCELS,
        "over_price": r.over_price, "over_price_checked": r.over_price_checked, "roll_change": r.roll_change,
    } for r in rows[offset:offset + limit]]}


# --- Compare ---------------------------------------------------------------------------------

SCOPES = {"direct": cmp.neighborhood_selection, "subtree": cmp.subtree_selection,
          "rest_of_parent": cmp.rest_of_parent_selection}
MAX_GROUPS = 8


@tool("list_compare_attributes",
      "The attributes compare_neighborhoods can compare for this session: land values, sale ratios and prices, "
      "units of measure, costs and roll values, and every characteristic.",
      result={"attributes": arr(obj({
          "key": STR, "label": STR, "categorical": BOOL,
          "sale_level": described(BOOL, "Defined per sale only: use population \"sales\""),
          "format": STR, "group": STR}, ["key", "label"])),
          "populations": arr(STR)})
def list_compare_attributes(ctx: Context, arguments: dict) -> dict:
    return {"attributes": [{"key": a.key, "label": a.label, "categorical": a.categorical,
                            "sale_level": a.sale_level, "format": a.fmt, "group": a.group}
                           for a in cmp.attributes(ctx.session)],
            "populations": list(cmp.POPULATIONS)}


@tool("compare_neighborhoods",
      "Compare an attribute's distribution across groups of parcels (the app's Compare tab): a summary per group "
      "and an effect size for every pair. Effect sizes, not p-values: Cliff's delta for numeric attributes "
      "(signed: positive means group b runs higher than a), Cramér's V for categorical ones, each with a "
      "magnitude word. Use it to judge whether neighborhoods are alike, or whether the sales represent the "
      "parcels (population \"sales vs. parcels\").",
      arguments={
          "attribute": described(STR, "An attribute key or label from list_compare_attributes"),
          "groups": described(arr(obj({
              "neighborhood": HOOD,
              "scope": described({"type": "string", "enum": list(SCOPES)},
                                 "direct (default): the parcels directly in it. subtree: with its "
                                 "sub-neighborhoods. rest_of_parent: everything under its parent except it.")},
              ["neighborhood"])), f"1 to {MAX_GROUPS} groups"),
          "population": described({"type": "string", "enum": list(cmp.POPULATIONS)},
                                  "parcels (default), sales (usable sales; a parcel attribute is read off the "
                                  "sale's parcel), or both side by side"),
          "histogram": described(BOOL, "Numeric attributes: also return shared histogram bins (default false)"),
          "log": described(BOOL, "Histogram on a log scale")},
      required=["attribute", "groups"],
      result={
          "attribute": obj({"key": STR, "label": STR, "categorical": BOOL, "format": STR}),
          "population": STR,
          "groups": arr(obj({"label": STR, "population": STR, "n": INT, "missing": INT, "median": N_NUM,
                             "q25": N_NUM, "q75": N_NUM, "minimum": N_NUM, "maximum": N_NUM, "top": N_STR,
                             "top_share": N_NUM}, ["label", "n"])),
          "effects": arr(obj({"a": STR, "b": STR, "measure": STR, "size": N_NUM, "magnitude": N_STR, "ks": N_NUM,
                              "median_change": described(N_NUM, "b's median ÷ a's − 1")}, ["a", "b"])),
          "categories": described(obj({"names": arr(STR), "shares": arr(arr(NUM)), "counts": arr(arr(INT))},
                                      nullable=True), "Categorical: each group's mix, one row per group"),
          "histogram": described(obj({"edges": arr(NUM), "log": BOOL, "shares": arr(arr(NUM)),
                                      "counts": arr(arr(INT)), "below": arr(INT), "above": arr(INT)},
                                     nullable=True), "One row of shares/counts per group; below/above are values "
                                                     "outside the binned range"),
      })
def compare_neighborhoods(ctx: Context, arguments: dict) -> dict:
    session, model = ctx.session, ctx.session.neighborhoods
    available = cmp.attributes(session)
    key = _field(ctx, arguments["attribute"], [(a.key, a.label) for a in available], "attribute")
    attribute = next(a for a in available if a.key == key)
    population = _choice(arguments, "population", cmp.POPULATIONS, cmp.PARCELS)
    if attribute.sale_level and population == cmp.PARCELS:
        raise ToolError(f"{attribute.label} is defined per sale: use population \"{cmp.SALES}\".")
    if population != cmp.PARCELS and session.dataset.sales is None:
        raise ToolError("This session has no sales.")
    groups = arguments["groups"]
    if not isinstance(groups, list) or not 1 <= len(groups) <= MAX_GROUPS:
        raise ToolError(f"groups must list 1 to {MAX_GROUPS} neighborhoods")
    selections = []
    for g in groups:
        if not isinstance(g, dict) or "neighborhood" not in g:
            raise ToolError("Each group must be an object with a \"neighborhood\" id")
        index = _neighborhood(ctx, g["neighborhood"])
        selection = SCOPES[_choice(g, "scope", tuple(SCOPES), "direct")](model, index)
        if selection is None:
            raise ToolError("The root neighborhood has no parent, so there is no \"rest_of_parent\" for it.")
        selections.append(selection)

    result = cmp.compare(session, attribute, selections, population, bool(arguments.get("log")))
    labels = [g.label for g in result.groups]
    measure = "cramers_v" if attribute.categorical else "cliffs_delta"
    histogram = None
    if arguments.get("histogram") and result.histogram is not None:
        h = result.histogram
        histogram = {"edges": h.edges, "log": h.log, "shares": h.shares, "counts": h.counts,
                     "below": h.below, "above": h.above}
    categories = result.categories
    return {
        "attribute": {"key": attribute.key, "label": attribute.label, "categorical": attribute.categorical,
                      "format": attribute.fmt},
        "population": population,
        "groups": [{"label": g.label, "population": g.population, "n": s.n, "missing": s.missing,
                    "median": s.median, "q25": s.q25, "q75": s.q75, "minimum": s.minimum, "maximum": s.maximum,
                    "top": s.top, "top_share": s.top_share} for g, s in zip(result.groups, result.summaries)],
        "effects": [{"a": labels[e.a], "b": labels[e.b], "measure": measure, "size": e.size,
                     "magnitude": e.magnitude, "ks": e.ks, "median_change": e.median_change}
                    for e in result.effects],
        "categories": None if categories is None else {"names": categories.names, "shares": categories.shares,
                                                       "counts": categories.counts},
        "histogram": histogram,
    }


# --- Split check -----------------------------------------------------------------------------

VARIANCE = described(obj({"parcels": INT, "groups": INT, "eta2": NUM, "omega2": NUM, "icc": NUM, "effect": STR},
                         nullable=True), "How much of the variation neighborhood explains; effect is small, "
                                         "moderate or large by omega2 (0.06 / 0.14)")


def _variance(v) -> dict | None:
    if v is None:
        return None
    return {"parcels": v.n, "groups": v.k, "eta2": v.eta2, "omega2": v.omega2, "icc": v.icc,
            "effect": effect_level(v.omega2)}


@tool("split_check",
      "The land/building split check on the current roll: has location value been booked as building instead of "
      "land? It measures how much of the variation in (roll building value ÷ depreciated cost) neighborhood "
      "explains (a building's cost shouldn't depend on location), and compares that with land value per unit "
      "(leakage). Needs roll building value and depreciated cost mapped, and only means something if that cost "
      "is location-free. groups lists neighborhoods by building-to-cost ratio, highest first: where land is most "
      "likely under-booked.",
      arguments={
          "group_by": described({"type": "string", "enum": [IMPORTED, "session"]},
                                "imported: the roll's own neighborhood codes (default when mapped). session: the "
                                "neighborhoods drawn in this session"),
          "unit": described(STR, "Unit of measure for land per unit (default: the first mapped unit, else Lot)"),
          **page_arguments()},
      result={
          "problem": described(N_STR, "Why nothing could be measured"),
          "group_by": STR, "unit": STR, "improved_parcels": INT, "excluded_groups": INT, "excluded_parcels": INT,
          "median_building_to_cost": N_NUM,
          "building": VARIANCE, "roll_land": VARIANCE, "session_land": VARIANCE,
          "building_highlighted": described(BOOL, "More than a small effect: location value is likely in buildings"),
          "leakage": described(N_NUM, "Building omega2 ÷ roll land omega2"),
          "leakage_highlighted": BOOL,
          "groups_total": INT, "offset": INT,
          "groups": arr(obj({"name": STR, "improved_parcels": INT, "building_to_cost": NUM,
                             "roll_land_per_unit": N_NUM, "session_land_per_unit": N_NUM})),
      })
def split_check(ctx: Context, arguments: dict) -> dict:
    session, dataset = ctx.session, ctx.session.dataset
    limit, offset = _page(arguments)
    has_codes = dataset.neighborhood_codes() is not None
    group_by = _choice(arguments, "group_by", (IMPORTED, "session"), IMPORTED if has_codes else "session")
    if group_by == IMPORTED and not has_codes:
        raise ToolError("No imported neighborhood codes are mapped in this session; use group_by \"session\".")
    names = dataset.unit_names()
    default = next((n for n in names if n != LOT), LOT)
    unit = next((n for n in names if n.lower() == str(arguments.get("unit", default)).lower()), None)
    if unit is None:
        raise ToolError(f"unit must be one of: {', '.join(names)}")
    ids, group_names = parcel_groups(session, IMPORTED if group_by == IMPORTED else APP)
    r = run_split_check(dataset, session.land_values, ids, group_names, unit)
    return {
        "problem": r.problem, "group_by": group_by, "unit": r.unit, "improved_parcels": r.n_improved,
        "excluded_groups": r.excluded_groups, "excluded_parcels": r.excluded_parcels,
        "median_building_to_cost": r.median_ratio,
        "building": _variance(r.building), "roll_land": _variance(r.roll_land), "session_land": _variance(r.app_land),
        "building_highlighted": r.building is not None and r.building.omega2 >= MEDIUM,
        "leakage": r.leakage, "leakage_highlighted": r.leakage is not None and r.leakage >= LEAKAGE_FLAG,
        "groups_total": len(r.groups), "offset": offset,
        "groups": [{"name": g.name, "improved_parcels": g.n, "building_to_cost": g.building_ratio,
                    "roll_land_per_unit": g.roll_land_per_unit, "session_land_per_unit": g.app_land_per_unit}
                   for g in r.groups[offset:offset + limit]],
    }


# --- Parcels ---------------------------------------------------------------------------------

MAX_KEYS, MAX_FIELDS = 500, 20
PARCEL_COLUMNS = ((ROLL_LAND, "roll_land_value"), (ROLL_BUILDING, "roll_building_value"),
                  (DEPRECIATED_COST, "depreciated_cost"), (REPLACEMENT_COST, "replacement_cost"))


def _parcel_index(ctx: Context, key) -> int:
    found = np.flatnonzero(ctx.session.layer.keys == str(key))
    if not len(found):
        raise ToolError(f"There is no parcel with key {key!r}.")
    return int(found[0])


def _value_parts(ctx: Context, parcels: np.ndarray) -> dict[str, np.ndarray]:
    """Per parcel: the table's unit, the quantity, and the base value, multiplier and addition."""
    model, dataset = ctx.session.neighborhoods, ctx.session.dataset
    n = len(parcels)
    out = {name: np.full(n, np.nan) for name in ("units", "base_value", "multiplier", "addition")}
    out["unit"] = np.full(n, None, dtype=object)
    hoods = model.assignment[parcels]
    for hood in np.unique(hoods):
        table = model.neighborhoods[int(hood)].table
        if table is None:
            continue
        rows = np.flatnonzero(hoods == hood)
        units = dataset.unit_values(table.unit)[parcels[rows]]
        base, multiplier, addition = components(table, units, dataset.characteristic, parcels[rows])
        out["units"][rows], out["base_value"][rows] = units, base
        out["multiplier"][rows], out["addition"][rows] = multiplier, addition
        out["unit"][rows] = table.unit
    return out


@tool("query_parcels",
      "Parcel rows, by neighborhood, filter (the same grammar as land table adjustments) and/or parcel keys: each "
      "parcel's land value and how it is built up (units × rate = base, × multiplier, + addition), its roll values "
      "and cost when mapped, and any fields you ask for. total is always the full match count, so this also "
      "answers \"how many parcels match this filter?\" (use limit 1).",
      arguments={
          "neighborhood": HOOD,
          "include_children": described(BOOL, "Also the parcels in its sub-neighborhoods (default false)"),
          "filter": FILTER_SCHEMA,
          "keys": described(arr(STR), f"Parcel keys (at most {MAX_KEYS})"),
          "fields": described(arr(STR), f"Extra fields to return per parcel, by key or label (at most {MAX_FIELDS})"),
          **page_arguments()},
      result={
          "total": INT, "offset": INT,
          "keys_not_found": arr(STR),
          "parcels": arr(obj({
              "key": STR, "neighborhood": HOOD_REF, "land_value": N_NUM,
              "unit": described(N_STR, "The unit of its neighborhood's land table"), "units": N_NUM,
              "base_value": described(N_NUM, "rate × units"), "multiplier": N_NUM, "addition": N_NUM,
              "fields": described(obj(), "The requested fields, by label")}, ["key", "neighborhood", "land_value"])),
      })
def query_parcels(ctx: Context, arguments: dict) -> dict:
    session, model, dataset = ctx.session, ctx.session.neighborhoods, ctx.session.dataset
    limit, offset = _page(arguments)
    mask = np.ones(session.layer.n_parcels, dtype=bool)
    if arguments.get("neighborhood") is not None:
        mask &= _members(ctx, _neighborhood(ctx, arguments["neighborhood"]), bool(arguments.get("include_children")))
    not_found: list[str] = []
    if arguments.get("keys") is not None:
        keys = arguments["keys"]
        if not isinstance(keys, list) or len(keys) > MAX_KEYS:
            raise ToolError(f"keys must be a list of at most {MAX_KEYS} parcel keys")
        keys = [str(k) for k in keys]
        named = np.isin(session.layer.keys, keys)
        present = set(session.layer.keys[named].tolist())
        not_found = [k for k in keys if k not in present]
        mask &= named
    matched = np.flatnonzero(mask)
    if arguments.get("filter") is not None:
        chosen = validate.parcel_filter(dataset, arguments["filter"])
        matched = matched[chosen.mask(matched, dataset.characteristic)]
    wanted = arguments.get("fields") or []
    if not isinstance(wanted, list) or len(wanted) > MAX_FIELDS:
        raise ToolError(f"fields must be a list of at most {MAX_FIELDS} fields")
    options = _all_field_options(dataset)
    extra = [(dataset.field_label(key), dataset.characteristic(key))
             for key in (_field(ctx, f, options) for f in wanted)]
    columns = [(name, dataset.float_column(column)) for column, name in PARCEL_COLUMNS
               if column in dataset.parcels.columns]

    page = matched[offset:offset + limit]
    parts = _value_parts(ctx, page)
    rows = []
    for i, parcel in enumerate(page):
        row = {"key": str(session.layer.keys[parcel]), "neighborhood": _ref(ctx, int(model.assignment[parcel])),
               "land_value": session.land_values[parcel], "unit": parts["unit"][i]}
        row |= {name: parts[name][i] for name in ("units", "base_value", "multiplier", "addition")}
        row |= {name: values[parcel] for name, values in columns}
        row["fields"] = {label: values[parcel] for label, values in extra}
        rows.append(row)
    return {"total": len(matched), "offset": offset, "keys_not_found": not_found, "parcels": rows}


@tool("get_parcel",
      "One parcel in full (the app's parcel details panel): every attribute beside its neighborhood's norm, with "
      "the rows flagged as unusual; how its land value is built up and which adjustments matched; and its sales.",
      arguments={"key": described(STR, "Parcel key")}, required=["key"],
      result={
          "key": STR, "neighborhood": HOOD_REF,
          "neighborhood_parcels": described(INT, "Parcels directly in that neighborhood, the basis of the norms"),
          "sections": arr(obj({"title": STR, "rows": arr(obj({
              "label": STR, "value": STR,
              "neighborhood": described(STR, "The neighborhood's mean, or the share holding this value"),
              "unusual": BOOL, "direction": described(N_STR, "above or below the norm, on unusual rows")}))})),
          "valuation": described(obj({
              "land_value": N_NUM, "unit": STR, "units": N_NUM, "rate": N_NUM, "base_value": N_NUM,
              "multiplier": N_NUM, "addition": N_NUM,
              "adjustments": arr(obj({"description": STR, "matched": BOOL,
                                      "effect": described(N_NUM, "The multiplier, or the dollars added, when "
                                                                 "matched")}))}, nullable=True),
              "null when its neighborhood has no land table"),
          "sales": arr(SALE_ROW),
      })
def get_parcel(ctx: Context, arguments: dict) -> dict:
    session, model, dataset = ctx.session, ctx.session.neighborhoods, ctx.session.dataset
    parcel = _parcel_index(ctx, arguments["key"])
    details = parcel_details(dataset, session.land_values, model.assignment, parcel)
    table = model.neighborhoods[details.neighborhood].table
    valuation = None
    if table is not None:
        one = np.array([parcel])
        parts = _value_parts(ctx, one)
        adjustments = []
        for a in table.adjustments:
            matched = bool(a.condition.mask(one, dataset.characteristic)[0])
            effect = None
            if matched:
                effect = a.amount if a.kind == MULTIPLY else float(a.added(one, dataset.characteristic)[0])
            adjustments.append({"description": serialize.describe_adjustment(session, a), "matched": matched,
                                "effect": effect})
        valuation = {"land_value": session.land_values[parcel], "unit": table.unit,
                     "rate": getattr(table.rate, "rate", None), "adjustments": adjustments}
        valuation |= {name: parts[name][0] for name in ("units", "base_value", "multiplier", "addition")}
    sales = []
    if dataset.sales is not None:
        sales = _sale_rows(ctx, np.flatnonzero(dataset.sales["parcel"].to_numpy() == parcel))
    return {
        "key": details.key, "neighborhood": _ref(ctx, details.neighborhood),
        "neighborhood_parcels": details.n_members,
        "sections": [{"title": s.title, "rows": [
            {"label": r.label, "value": r.value, "neighborhood": r.comparison, "unusual": r.flagged,
             "direction": None if not r.flagged else "above" if r.direction == UP else "below"}
            for r in s.rows]} for s in details.sections],
        "valuation": valuation,
        "sales": sales,
    }


# --- Sales -----------------------------------------------------------------------------------

FLAG_NAMES = {UNFLAGGED: "unflagged", KNOWN_GOOD: "known_good", DISQUALIFIED: "disqualified"}
SALE_SORTS = ("sale_id", "date", "price", "ratio", "land_ratio")


def _sale_columns(ctx: Context) -> dict[str, np.ndarray]:
    """Per-sale arrays, as the sales pane shows them."""
    session, dataset = ctx.session, ctx.session.dataset
    sales = dataset.sales
    parcel = sales["parcel"].to_numpy()
    price = sales["price"].fill_null(np.nan).to_numpy().astype(float)
    vacant = sales["vacant"].fill_null(False).to_numpy()
    known = sales["vacant"].is_not_null().to_numpy()
    dates = sales["date"]
    text = (dates.dt.strftime("%Y-%m-%d") if dates.dtype.is_temporal() else dates.cast(pl.String)).to_list()
    cost = (dataset.float_column(DEPRECIATED_COST)[parcel] if DEPRECIATED_COST in dataset.parcels.columns
            else np.full(len(parcel), np.nan))
    land = session.land_values[parcel]
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = land / price
    return {"parcel": parcel, "price": price, "vacant": vacant, "known": known, "date": np.array(text, dtype=object),
            "land": land, "ratio": ratio, "usable": usable(session.sale_flags, sales),
            "land_ratio": sale_land_ratios(session.land_values, parcel, price, vacant, known, cost)}


def _sale_rows(ctx: Context, sale_ids: np.ndarray, columns: dict | None = None) -> list[dict]:
    session, dataset = ctx.session, ctx.session.dataset
    c = columns or _sale_columns(ctx)
    units = {name: dataset.unit_values(name) for name in dataset.unit_names() if name != LOT}
    rows = []
    for s in sale_ids:
        s = int(s)
        parcel = int(c["parcel"][s])
        per_unit = {}
        if c["vacant"][s]:
            for name, quantity in units.items():
                q = quantity[parcel]
                per_unit[name] = c["price"][s] / q if q > 0 else None
        rows.append({
            "sale_id": s, "key": str(session.layer.keys[parcel]), "date": c["date"][s], "price": c["price"][s],
            "type": "unknown" if not c["known"][s] else "vacant" if c["vacant"][s] else "improved",
            "flag": FLAG_NAMES[int(session.sale_flags[s])], "usable": bool(c["usable"][s]),
            "neighborhood": _ref(ctx, int(session.neighborhoods.assignment[parcel])),
            "land_value": c["land"][s], "ratio": c["ratio"][s], "land_ratio": c["land_ratio"][s],
            "price_per_unit": per_unit,
        })
    return rows


@tool("query_sales",
      "Sales rows (the app's sales pane): price, date, type, flag, land value and ratios, price per unit. Filter by "
      "neighborhood, type, flag, parcel, or to the usable sales whose land value exceeds the sale price. "
      "Disqualified sales are listed but are left out of every metric.",
      arguments={
          "neighborhood": HOOD,
          "include_children": described(BOOL, "Also sales in its sub-neighborhoods (default false, matching the "
                                              "neighborhood's metrics)"),
          "type": {"type": "string", "enum": ["all", "vacant", "improved"]},
          "flag": {"type": "string", "enum": ["any", *FLAG_NAMES.values()]},
          "over_price": described(BOOL, "Only usable sales whose land value exceeds the sale price"),
          "parcel": described(STR, "Only sales of this parcel key"),
          "sort_by": described({"type": "string", "enum": list(SALE_SORTS)}, "Default sale_id; missing values last"),
          "descending": BOOL,
          **page_arguments()},
      result={"total": INT, "offset": INT, "sales": arr(SALE_ROW)})
def query_sales(ctx: Context, arguments: dict) -> dict:
    session, dataset = ctx.session, ctx.session.dataset
    limit, offset = _page(arguments)
    kind = _choice(arguments, "type", ("all", "vacant", "improved"), "all")
    flag = _choice(arguments, "flag", ("any", *FLAG_NAMES.values()), "any")
    sort_by = _choice(arguments, "sort_by", SALE_SORTS, "sale_id")
    if dataset.sales is None:
        return {"total": 0, "offset": offset, "sales": []}
    c = _sale_columns(ctx)
    scope = np.ones(session.layer.n_parcels, dtype=bool)
    if arguments.get("neighborhood") is not None:
        scope = _members(ctx, _neighborhood(ctx, arguments["neighborhood"]), bool(arguments.get("include_children")))
    if arguments.get("parcel") is not None:
        only = np.zeros(session.layer.n_parcels, dtype=bool)
        only[_parcel_index(ctx, arguments["parcel"])] = True
        scope = scope & only
    keep = scope[c["parcel"]]
    if kind != "all":
        keep &= c["known"] & (c["vacant"] == (kind == "vacant"))
    if flag != "any":
        keep &= session.sale_flags == next(k for k, name in FLAG_NAMES.items() if name == flag)
    if arguments.get("over_price"):
        over = np.zeros(len(keep), dtype=bool)
        over[over_price_sales(session, scope)] = True
        keep &= over
    chosen = np.flatnonzero(keep)
    if sort_by != "sale_id":
        values = c[sort_by][chosen]
        missing = np.array([v is None for v in values]) if values.dtype == object else ~np.isfinite(values)
        order = np.argsort(values[~missing], kind="stable")
        if arguments.get("descending"):
            order = order[::-1]
        chosen = np.concatenate([chosen[~missing][order], chosen[missing]])
    elif arguments.get("descending"):
        chosen = chosen[::-1]
    return {"total": len(chosen), "offset": offset, "sales": _sale_rows(ctx, chosen[offset:offset + limit], c)}


# --- Checking a land table (what-ifs) --------------------------------------------------------


@tool("preview_land_table",
      "Try a candidate land table on a neighborhood WITHOUT changing anything: validation errors if it is not a "
      "valid table, otherwise how many parcels each adjustment matches, the resulting land values, and the full "
      "metrics under the candidate next to the metrics under the applied table. This is how to iterate before "
      "proposing a change. Pass table null to preview removing the land table.",
      arguments={"neighborhood": HOOD, "table": N_TABLE_SCHEMA}, required=["neighborhood", "table"],
      result={
          "scope": HOOD_REF,
          "valid": BOOL, "errors": described(arr(STR), "What is wrong with the table, when not valid"),
          "same_as_applied": described(N_BOOL, "The candidate is identical to the applied table"),
          "table": described(N_OBJ, "The candidate as understood, each adjustment with its description and matches"),
          "land_values": described(VALUE_SUMMARY | {"type": ["object", "null"]}, "Under the candidate"),
          "applied_land_values": VALUE_SUMMARY | {"type": ["object", "null"]},
          "metrics": described(METRICS | {"type": ["object", "null"]}, "Under the candidate"),
          "applied_metrics": described(METRICS | {"type": ["object", "null"]}, "Under the applied table"),
      })
def preview_land_table(ctx: Context, arguments: dict) -> dict:
    session, model = ctx.session, ctx.session.neighborhoods
    index = _neighborhood(ctx, arguments["neighborhood"])
    blank = dict.fromkeys(("same_as_applied", "table", "land_values", "applied_land_values", "metrics",
                           "applied_metrics"))
    try:
        table = validate.land_table(session.dataset, arguments["table"])
    except validate.TableError as exc:
        return {"scope": _ref(ctx, index), "valid": False, "errors": exc.messages} | blank
    applied = model.neighborhoods[index].table
    candidate = preview(session, index, table)
    current = compute(session, model.assignment == index, applied.unit if applied else None)
    return {
        "scope": _ref(ctx, index), "valid": True, "errors": [],
        "same_as_applied": table == applied,
        "table": serialize.land_table(session, table, candidate.parcels),
        "land_values": serialize.value_summary(candidate.values),
        "applied_land_values": serialize.value_summary(session.land_values[candidate.parcels]),
        "metrics": serialize.metrics(candidate.metrics, table.unit if table else None),
        "applied_metrics": serialize.metrics(current, applied.unit if applied else None),
    }


@tool("rank_adjustment_candidates",
      "Which adjustment next? Ranks every field by how strongly it tracks where a land table over- or "
      "under-values against the neighborhood's sales (the residual, ln(table land ÷ market land)). A screening "
      "hint only: the association is marginal (fields overlap) and only as reliable as the sale count. For "
      "continuous fields strength is |Spearman rho| and direction says whether the table over-values (+1) or "
      "under-values (−1) as the field rises; for categorical fields strength is epsilon-squared.",
      arguments={"neighborhood": HOOD,
                 "table": TABLE_SCHEMA | {"description": "The table to measure residuals of (default: the applied "
                                                         "table)"},
                 "limit": described(INT, "Fields to return, strongest first (default 20)")},
      required=["neighborhood"],
      result={"scope": HOOD_REF, "note": N_STR, "total": INT,
              "candidates": arr(obj({"field": STR, "label": STR, "kind": STR, "measure": STR, "strength": NUM,
                                     "direction": INT, "sales": INT}))})
def rank_adjustment_candidates(ctx: Context, arguments: dict) -> dict:
    session = ctx.session
    index = _neighborhood(ctx, arguments["neighborhood"])
    limit, _ = _page(arguments, 20)
    table = _candidate_table(ctx, arguments, index)
    signals = residual_signal(session, np.flatnonzero(_members(ctx, index)), table)
    note = None
    if table is None:
        note = "This neighborhood has no land table, so there are no residuals to rank against."
    elif not signals:
        note = "Nothing to rank: it needs enough of the neighborhood's sales (with prices) to measure residuals."
    return {"scope": _ref(ctx, index), "note": note, "total": len(signals), "candidates": [{
        "field": s.field, "label": s.label, "kind": s.kind,
        "measure": "spearman_rho_abs" if s.kind == CONTINUOUS else "epsilon_squared",
        "strength": s.strength, "direction": s.direction, "sales": s.n} for s in signals[:limit]]}


@tool("suggest_adjustment_amount",
      "The app's own guess for an adjustment's amount (the adjustment dialog's Guess button), from the data. "
      "multiply: calibrates the matched parcels' per-unit table value to their sales' per-unit market value. "
      "add: a flat shift aligning the matched parcels' median land value with the rest of the neighborhood. "
      f"add with per: the best-fit slope of the table's dollar residual on the counted quantity (known-good sales "
      f"weigh {KNOWN_GOOD_WEIGHT:g}x). base_table is the land table WITHOUT the adjustment being sized. A starting "
      "point, not an answer: check it with preview_land_table.",
      arguments={
          "neighborhood": HOOD,
          "condition": FILTER_SCHEMA | {"description": "The parcels the adjustment would apply to"},
          "kind": {"type": "string", "enum": [MULTIPLY, ADD]},
          "per": described(STR, "For a per-unit addition: the numeric field to count"),
          "above": described(NUM, "With per: count only the quantity above this threshold"),
          "base_table": TABLE_SCHEMA | {"description": "The table without this adjustment (default: the applied "
                                                       "table)"}},
      required=["neighborhood", "condition", "kind"],
      result={"scope": HOOD_REF, "matched_parcels": INT,
              "amount": described(N_NUM, "null when there is nothing to base a guess on (see reason)"),
              "reason": N_STR, "basis": N_STR,
              "details": described(obj(), "The numbers behind the guess")})
def suggest_adjustment_amount(ctx: Context, arguments: dict) -> dict:
    session, dataset = ctx.session, ctx.session.dataset
    index = _neighborhood(ctx, arguments["neighborhood"])
    kind = _choice(arguments, "kind", (MULTIPLY, ADD), MULTIPLY)
    condition = validate.parcel_filter(dataset, arguments["condition"], "condition")
    base = _candidate_table(ctx, arguments, index, "base_table")
    if base is None:
        raise ToolError("This neighborhood has no land table to base a guess on. Pass base_table (unit and rate).")
    parcels = np.flatnonzero(_members(ctx, index))
    matched = condition.mask(parcels, dataset.characteristic)
    result = {"scope": _ref(ctx, index), "matched_parcels": int(matched.sum()), "amount": None, "reason": None,
              "basis": None, "details": {}}
    per = arguments.get("per")
    if per is not None:
        if kind != ADD:
            raise ToolError(f"Only an addition can be per unit: use kind \"{ADD}\" with per.")
        key = _field(ctx, per, _numeric_options(dataset), "per")
        above = arguments.get("above") or 0.0
        if not isinstance(above, (int, float)) or isinstance(above, bool) or above < 0:
            raise ToolError("above must be a number, 0 or more")
        guess = per_unit_fit(session, parcels[matched], base, key, float(above))
        if not isinstance(guess, PerUnitFit):
            return result | {"reason": guess}
        name = dataset.field_label(key).lower()
        return result | {
            "amount": guess.slope,
            "basis": f"Best-fit slope of the table's residual on {name}: {guess.n} sales, R² {guess.r2:.2f}",
            "details": {"per": key, "above": above, "sales": guess.n, "known_good_sales": guess.n_known_good,
                        "r2": guess.r2, "intercept": guess.intercept, "typical_market_land": guess.typical_land,
                        "large_intercept": guess.large_intercept,
                        "note": (f"The matched parcels also run about ${abs(guess.intercept):,.0f} "
                                 f"{'low' if guess.intercept > 0 else 'high'} overall, apart from {name}: "
                                 "consider a flat adjustment too.") if guess.large_intercept else None}}
    if kind == MULTIPLY:
        guess = guess_multiplier(session, parcels, base, matched)
        if isinstance(guess, str):
            return result | {"reason": guess}
        return result | {
            "amount": guess.amount,
            "basis": f"Calibrates to market: table ${guess.table_per_unit:,.2f}/unit → market "
                     f"${guess.market_per_unit:,.2f}/unit ({guess.n} sale observations)",
            "details": {"table_per_unit": guess.table_per_unit, "market_per_unit": guess.market_per_unit,
                        "sale_observations": guess.n}}
    guess = guess_addition(session, parcels, base, matched)
    if isinstance(guess, str):
        return result | {"reason": guess}
    return result | {
        "amount": guess.amount,
        "basis": f"Aligns medians: matched ${guess.matched_median:,.0f} → rest ${guess.rest_median:,.0f} "
                 f"({guess.n_matched} vs {guess.n_rest} valued parcels)",
        "details": {"matched_median": guess.matched_median, "rest_median": guess.rest_median,
                    "matched_valued_parcels": guess.n_matched, "rest_valued_parcels": guess.n_rest}}


PREMIUM = obj({"percent": NUM, "low": described(N_NUM, "95% range"), "high": N_NUM,
               "dollars": described(NUM, "At the median sale"), "dollars_per_unit": N_NUM, "median_value": NUM,
               "t": N_NUM}, nullable=True)


@tool("check_adjustment_against_market",
      "Check an amenity (an adjustment's filter) against the market: is its premium booked as land or as "
      "building, and does the assessed premium match what buyers pay? Fits ln(sale price), ln(land value) and "
      "ln(depreciated cost) on the same improved sales, with structural controls and neighborhood fixed effects. "
      "A building share well above 0 means the cost side carries location value the land table should hold; a "
      "market range spanning 0 (market_distinguishable false) means the sales can't pin the premium down, so "
      "don't tune to it. Name the amenity by adjustment (its position in the table) or by condition. With table, "
      "that candidate's land values are used for this neighborhood. Can take a moment.",
      arguments={
          "neighborhood": HOOD,
          "adjustment": described(INT, "Position (0-based) of the adjustment in the table, or give condition"),
          "condition": FILTER_SCHEMA | {"description": "The amenity, when not naming an adjustment"},
          "table": TABLE_SCHEMA | {"description": "A candidate table for this neighborhood (default: the applied "
                                                  "table)"},
          "scope": described({"type": "string", "enum": ["all", "neighborhood"]},
                             "all (default): every neighborhood's sales, with neighborhood fixed effects (more "
                             "sales). neighborhood: this neighborhood's sales only"),
          "controls": described(arr(STR), "Numeric fields to control for, e.g. living area, age, lot size "
                                          "(default: the table's unit of measure)"),
          "per": described(N_STR, "Also express premiums per unit of this numeric field (default: what a per-unit "
                                  "adjustment counts, else the table's unit); null for none")},
      required=["neighborhood"],
      result={
          "scope": HOOD_REF, "amenity": STR, "sales_scope": STR,
          "problem": described(N_STR, "Why nothing could be estimated"),
          "sales": described(INT, "Improved sales in the regressions"), "sales_with_amenity": INT,
          "neighborhoods": INT, "controls": arr(STR),
          "market": PREMIUM, "land": PREMIUM, "building": PREMIUM,
          "assessed_dollars": described(N_NUM, "Land + building premium"), "assessed_dollars_per_unit": N_NUM,
          "per": N_STR, "mean_quantity": N_NUM,
          "building_share": described(N_NUM, "Building $ ÷ (land $ + building $)"),
          "building_share_highlighted": described(BOOL, "Above 50%: location value is likely booked as building"),
          "opposite_signs": BOOL, "market_distinguishable": N_BOOL,
          "assessed_over_market": N_NUM,
          "assessed_highlighted": described(N_BOOL, "The assessed premium is not within 75–125% of the market's"),
      })
def check_adjustment_against_market(ctx: Context, arguments: dict) -> dict:
    session, dataset = ctx.session, ctx.session.dataset
    index = _neighborhood(ctx, arguments["neighborhood"])
    table = _candidate_table(ctx, arguments, index)
    chosen = None
    if arguments.get("adjustment") is not None:
        position = _integer(arguments["adjustment"], "adjustment")
        if table is None or not 0 <= position < len(table.adjustments):
            raise ToolError(f"There is no adjustment {position} in this land table "
                            f"({len(table.adjustments) if table else 0} adjustments, counted from 0).")
        chosen = table.adjustments[position]
        condition = chosen.condition
    elif arguments.get("condition") is not None:
        condition = validate.parcel_filter(dataset, arguments["condition"], "condition")
    else:
        raise ToolError("Name the amenity: give adjustment (its position in the table) or condition (a filter).")

    numeric = _numeric_options(dataset)
    table_unit = unit_field(table.unit) if table is not None and table.unit != LOT else None
    if "controls" in arguments:
        if not isinstance(arguments["controls"], list):
            raise ToolError("controls must be a list of numeric fields")
        control_keys = [_field(ctx, c, numeric, "control") for c in arguments["controls"]]
    else:
        control_keys = [table_unit] if table_unit else []
    controls = {dataset.field_label(key): np.asarray(dataset.characteristic(key), dtype=float)
                for key in control_keys}
    per = arguments.get("per", chosen.per if chosen is not None and chosen.per else table_unit)
    quantity = None
    if per is not None:
        per = _field(ctx, per, numeric, "per")
        # The adjustment's own threshold applies when viewing the field it counts.
        above = chosen.above if chosen is not None and per == chosen.per else 0.0
        quantity = excess_quantity(dataset.characteristic(per), above)

    sales_scope = _choice(arguments, "scope", ("all", "neighborhood"), "all")
    mask = np.ones(session.layer.n_parcels, dtype=bool) if sales_scope == "all" else _members(ctx, index)
    land = preview(session, index, table).land if "table" in arguments else session.land_values
    check = amenity_allocation(session, condition, mask, controls, land, quantity)
    return {"scope": _ref(ctx, index), "amenity": session.describe_condition(condition), "sales_scope": sales_scope,
            "per": per} | serialize.amenity(check)


# --- Editing (Full access only) --------------------------------------------------------------
# Always listed, because without streaming the server can't tell a client the list changed;
# at Read-only each call is refused (see ``_check_may_edit``). Every edit is one journaled
# action carrying its origin, so it is undoable, replays on open, and is labelled in the
# Undo menu with who made it.

MAX_RATIONALE = 500
RATIONALE = described(STR, "Why, in a sentence or two. Shown to the user when the edit lands and kept with it "
                           f"in the session's history (at most {MAX_RATIONALE} characters)")


def _origin(ctx: Context, arguments: dict) -> dict:
    rationale = arguments.get("rationale")
    if not isinstance(rationale, str) or not rationale.strip():
        raise ToolError("Nothing was changed: rationale is required. Say why, in a sentence or two.")
    return {"actor": "model", "client": ctx.client, "rationale": " ".join(rationale.split())[:MAX_RATIONALE]}


def _refuse_if_user_is_editing(ctx: Context, neighborhoods: list[int]) -> None:
    if ctx.unapplied is not None and ctx.unapplied in neighborhoods:
        name = ctx.session.neighborhoods.neighborhoods[ctx.unapplied].name
        raise ToolError(f"Nothing was changed: the user is editing the land table of {name} (neighborhood "
                        f"{ctx.unapplied}) and has not applied their changes. Try again when they have, or tell "
                        "them what you would change.")


@tool("set_land_table",
      "Apply a land table to a neighborhood (or remove it, with table null), as one undoable action. Needs Full "
      "access. Check the candidate with preview_land_table first; an invalid table is refused with the reasons. "
      "It replaces the whole table, so send every adjustment you want kept. Only this neighborhood changes: its "
      "sub-neighborhoods keep their own tables (see apply_land_table_to_children). The user sees the edit on "
      "the map at once, with your rationale, and can undo it.",
      arguments={"neighborhood": HOOD, "table": N_TABLE_SCHEMA, "rationale": RATIONALE},
      required=["neighborhood", "table", "rationale"], read_only=False,
      result={
          "scope": HOOD_REF,
          "changed": described(BOOL, "false when the neighborhood already had exactly this table (nothing recorded)"),
          "land_table": described(N_OBJ, "The table now applied, each adjustment with its description and matches"),
          "land_values": VALUE_SUMMARY,
          "metrics": described(METRICS, "The neighborhood's metrics now"),
          "undo": described(N_STR, "What Undo would now undo"),
      })
def set_land_table(ctx: Context, arguments: dict) -> dict:
    session, model = ctx.session, ctx.session.neighborhoods
    index = _neighborhood(ctx, arguments["neighborhood"])
    origin = _origin(ctx, arguments)
    table = validate.land_table(session.dataset, arguments["table"])
    _refuse_if_user_is_editing(ctx, [index])
    changed = ctx.writer.apply_land_table(index, table, origin)
    parcels = np.flatnonzero(model.assignment == index)
    unit = table.unit if table else None
    return {
        "scope": _ref(ctx, index), "changed": bool(changed),
        "land_table": serialize.land_table(session, table, parcels),
        "land_values": serialize.value_summary(session.land_values[parcels]),
        "metrics": serialize.metrics(compute(session, model.assignment == index, unit), unit),
        "undo": session.undo_label(),
    }


@tool("apply_land_table_to_children",
      "Copy a neighborhood's applied land table to each of its direct child neighborhoods, replacing theirs, as "
      "one undoable action (the app's \"Apply this land table to all child neighborhoods\"). Needs Full access. "
      "This overwrites every child's own table and adjustments: use it only when the user asked for the "
      "children to match the parent.",
      arguments={"neighborhood": HOOD, "rationale": RATIONALE}, required=["neighborhood", "rationale"],
      read_only=False,
      result={"scope": HOOD_REF, "children": described(INT, "Direct child neighborhoods"),
              "changed": described(arr(HOOD_REF), "The children whose table changed (the rest already had it)"),
              "undo": N_STR})
def apply_land_table_to_children(ctx: Context, arguments: dict) -> dict:
    session, model = ctx.session, ctx.session.neighborhoods
    index = _neighborhood(ctx, arguments["neighborhood"])
    origin = _origin(ctx, arguments)
    children = model.children(index)
    if not children:
        raise ToolError(f"Nothing was changed: neighborhood {index} has no child neighborhoods.")
    table = model.neighborhoods[index].table
    differing = [c for c in children if model.neighborhoods[c].table != table]
    _refuse_if_user_is_editing(ctx, [index, *differing])  # their draft of the parent would be what they expect copied
    ctx.writer.apply_table_to_children(index, origin)
    return {"scope": _ref(ctx, index), "children": len(children), "changed": [_ref(ctx, c) for c in differing],
            "undo": session.undo_label()}


@tool("undo_own_action",
      "Undo the latest action, but only if you (a connected model) made it: use it to take back your last edit. "
      "Needs Full access. It never undoes the user's work: if the user has done anything since your edit, it is "
      "refused, and the way to put things back is a new set_land_table. Call it again to step back through "
      "consecutive edits of yours.",
      read_only=False,
      result={"undone": described(STR, "The action that was undone"),
              "rationale": described(N_STR, "The rationale it was made with"),
              "neighborhoods": described(arr(HOOD_REF), "Whose land tables were put back"),
              "undo": described(N_STR, "What Undo would now undo")})
def undo_own_action(ctx: Context, arguments: dict) -> dict:
    session = ctx.session
    action = session.last_action()
    if action is None:
        raise ToolError("Nothing was changed: there is nothing to undo.")
    if (action.origin or {}).get("actor") != "model":
        raise ToolError(f"Nothing was changed: the latest action ({action.label}) is the user's, not yours, and "
                        "this never undoes the user's work. To put a land table back, use set_land_table.")
    if isinstance(action, SetLandTable):
        touched = [action.neighborhood]
    elif isinstance(action, ApplyTableToChildren):
        touched = list(action.children)
    else:  # a model can only have made land table edits; anything else is left to the user
        raise ToolError(f"Nothing was changed: {action.label} can only be undone by the user.")
    _refuse_if_user_is_editing(ctx, touched)
    origin = {"actor": "model", "client": ctx.client}
    ctx.writer.undo_table_edit(origin)
    return {"undone": action.described(), "rationale": action.origin.get("rationale"),
            "neighborhoods": [_ref(ctx, n) for n in touched], "undo": session.undo_label()}


def spec(name: str) -> ToolSpec:
    return next(s for s in SPECS if s.name == name)
