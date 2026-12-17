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
``limit``/``offset``, report the ``total``, and are held to a size budget. Every result carries
the ``session`` id and the session ``revision``.
"""

from __future__ import annotations

import datetime
import json
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import polars as pl

from .. import compare as cmp
from .. import groupby
from ..actions import ApplyTableToChildren, SetLandTable, SetLandTables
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
from ..land_table import ADD, LOT, MULTIPLY, FlatRate, LandTable, components, excess_quantity
from ..metrics import (
    CHD_MIN_PARCELS,
    KNOWN_GOOD_WEIGHT,
    MIN_SALES,
    PerUnitFit,
    RateSolution,
    compute,
    guess_addition,
    guess_multiplier,
    improved_land_ratios,
    in_target,
    neighborhood_table,
    over_price_sales,
    per_unit_fit,
    preview,
    ratio_by_neighborhood,
    ratio_studies,
    ratio_study,
    residual_signal,
    roll_land_values,
)
from ..metrics import solve_rate as run_solve_rate
from ..parcel_details import UP, parcel_details
from ..sales import DISQUALIFIED, KNOWN_GOOD, UNFLAGGED, sale_land_ratios, sales_in_scope, usable
from ..session import Session
from ..spatial import residual_autocorrelation
from ..split import APP, IMPORTED, LEAKAGE_FLAG, MEDIUM, effect_level, parcel_groups
from ..split import split_check as run_split_check
from . import serialize, validate
from .server import Tool, ToolError

READ_ONLY, FULL = "read_only", "full"
DEFAULT_LIMIT, MAX_LIMIT = 50, 500
MAX_ROWS_CHARS = 40_000  # the most a result's rows may take as JSON (about 10,000 tokens)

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

Ask first. The app knows the data only by its column names, so before working across many neighborhoods \
settle the context with the appraiser instead of guessing: which places and property types are in scope, \
and which neighborhoods are alike; what the sale price is (get_data_mappings names the column: ask whether \
it is time-adjusted); which fields describe the land and not the building; and which land tables are the \
way they are on purpose (a rate of $0 can be deliberate).

How to work. Start with get_session, then list_neighborhood_metrics to find where to look (it can be \
limited to a subtree, a name, or the neighborhoods whose parcels match a filter, such as a city or tract \
field), then get_neighborhood and get_metrics. To improve a land table, try candidates with \
preview_land_table (nothing is changed) and compare before proposing anything. solve_rate, \
rank_adjustment_candidates, suggest_adjustment_amount and check_adjustment_against_market help choose a \
rate and adjustments. pooled_ratio_study, summarize_sales and summarize_parcels do the arithmetic across \
neighborhoods, categories and sale periods, so you need not page through rows to add them up.

Two markets. Vacant and improved sales often disagree, and neither is right by default: unbuilt land in a \
built-up area can be the marginal land. Where a tool gives a figure for each, say which you relied on and \
why, or ask.

Access. get_session reports your access level, which the appraiser sets in the app and can change at any \
time. At read_only you cannot change the session: tell the appraiser what you would change and what the \
preview shows, and they make the edit. At full you may apply a land table with set_land_table, or many in \
one undoable step with set_land_tables. Preview first, change only what you were asked to, and give a \
rationale: the appraiser sees it, and can undo any edit of yours with Ctrl+Z. You state every rate \
yourself: a neighborhood with no sales, or unrepresentative ones, needs judgment and not a formula. An \
edit is refused, and can be retried later, while the appraiser has a dialog open or has unapplied edits of \
their own on that neighborhood.

One writer. The app applies edits one at a time, in the order they arrive, into a single undo history. \
Prefer one set_land_tables call to parallel workers. If you do split the work, give each worker its own \
neighborhoods, have them leave out expected_revision (it is one counter for the whole session), and expect \
their edits to interleave in the history, where undo_own_action takes back only the latest. If two workers \
edit the same neighborhood the app guarantees nothing about which table is left applied.

Session and revision. Every result has "session" and "revision". "session" identifies the open session: \
if it differs from your earlier results, a different session is open (or this one was reopened), and what \
you learned, neighborhood ids included, belongs to the other one: start again from get_session. Editing \
tools require it. "revision" goes up whenever the session changes: if it has moved since your last call, \
the appraiser or another worker changed something, so re-read before relying on earlier results.\
"""


class SessionWriter:
    """Makes the editing tools' changes straight on a session: what they do without a window
    (in tests). In the app the context's writer is the main window instead, with these methods."""

    def __init__(self, session: Session):
        self.session = session

    def apply_land_table(self, neighborhood: int, table: LandTable | None, origin: dict) -> bool:
        return self.session.set_land_table(neighborhood, table, origin)

    def apply_land_tables(self, edits: list[tuple[int, LandTable | None]], origin: dict) -> list[int]:
        return self.session.set_land_tables(edits, origin)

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
    session_id: int = 1  # which session this is, among those the app has had open (see MCP.md)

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
    rows: str | None = None  # the result's list of rows, which is held to MAX_ROWS_CHARS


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


def brief(schema: dict, description: str) -> dict:
    """A schema's shape without its descriptions. The land table and filter grammars are each
    spelled out once, in the tool a model meets them in first; every other tool that takes
    one carries this, so the tool list (which a client puts in the model's context whole)
    doesn't repeat the same explanations a dozen times."""
    def strip(node):
        if isinstance(node, dict):
            return {key: strip(value) for key, value in node.items()
                    if not (key == "description" and isinstance(value, str))}
        return [strip(value) for value in node] if isinstance(node, list) else node

    return strip(schema) | {"description": description}


TABLE_FORMAT = "In the land table format that preview_land_table's table spells out"
FILTER_FORMAT = ("A filter in the land table grammar that query_parcels spells out: {\"terms\": [{\"field\", "
                 "\"op\", \"value\" or \"values\"}]}")
A_FILTER = brief(FILTER_SCHEMA, FILTER_FORMAT)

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
                                   "refused, so you never write over a change you haven't seen. Leave it out "
                                   "when other workers are editing too: it counts every change in the session.")
EDITED_SESSION = described(INT, "The \"session\" number from your latest results: the session you mean to edit. "
                                "The edit is refused if the app now has a different one open.")
STAMPS = {
    "session": described(INT, "Identifies the open session. If it differs from your earlier results, a different "
                              "session is open: what you learned before does not apply, so re-read"),
    "revision": described(INT, "Goes up whenever the session changes"),
}
TRUNCATED = described(N_STR, "Set when not all the rows asked for fit in one result; says how to get the rest")


def tool(name: str, description: str, arguments: dict | None = None, required: list[str] | None = None,
         result: dict | None = None, read_only: bool = True, rows: str | None = None):
    """Register a tool. ``arguments`` and ``result`` are the properties of its input and output.
    An editing tool (``read_only=False``) also takes ``session`` (required) and
    ``expected_revision``. ``rows`` names the result's list of rows, for the size budget."""
    def register(function):
        output = obj((result or {}) | STAMPS | ({"truncated": TRUNCATED} if rows else {}), list(STAMPS))
        accepted, needed = arguments or {}, list(required or [])
        if not read_only:
            accepted = accepted | {"session": EDITED_SESSION, "expected_revision": EXPECTED_REVISION}
            needed.append("session")
        SPECS.append(ToolSpec(name, description, function, obj(accepted, needed), output, read_only, rows))
        return function
    return register


def _check_may_edit(context: Context, arguments: dict) -> None:
    """The refusals every editing tool shares, once access is known to be Full. Each says
    nothing was changed and what to do."""
    if context.busy:
        raise ToolError(f"Nothing was changed: {context.busy}. Try again when the user has finished.")
    given = _integer(arguments["session"], "session")
    if given != context.session_id:
        raise ToolError(f"Nothing was changed: you gave session {given}, but the open session is "
                        f"{context.session_id}. Land Painter has a different session open from the one you "
                        "read (or it was reopened), and neighborhood ids do not carry over. Call get_session, "
                        "re-read what you meant to change, and use the session number from those results.")
    expected = arguments.get("expected_revision")
    if expected is not None and _integer(expected, "expected_revision") != context.revision:
        raise ToolError(f"Nothing was changed: the session has changed since revision {expected} (it is now "
                        f"{context.revision}). Re-read what you are about to change, then try again.")


def _fit_rows(result: dict, key: str) -> None:
    """Hold a result's rows to the size budget: keep the rows that fit (at least one) and say
    under ``truncated`` how to get the rest."""
    rows = result.get(key)
    result["truncated"] = None
    if not isinstance(rows, list):
        return
    size = kept = 0
    for row in rows:
        size += len(json.dumps(row, ensure_ascii=False)) + 2
        if size > MAX_ROWS_CHARS and kept:
            break
        kept += 1
    if kept == len(rows):
        return
    result[key] = rows[:kept]
    text = f"Showing {kept} of the {len(rows)} rows asked for: the rest did not fit in one result."
    if isinstance(result.get("offset"), int):
        text += (f" Continue with offset {result['offset'] + kept}, or narrow the query or ask for less per row.")
    result["truncated"] = text


def call(spec: ToolSpec, context: Context, arguments: dict) -> dict:
    """Run one tool: check the arguments, run it, stamp the session and revision, make it
    JSON-safe and hold its rows to the size budget."""
    known = spec.input_schema["properties"]
    unknown = sorted(set(arguments) - set(known))
    if unknown:
        raise ToolError(f"{spec.name} has no argument {', '.join(unknown)}. Its arguments: "
                        f"{', '.join(known) or '(none)'}.")
    if not spec.read_only and context.access != FULL:
        raise ToolError(READ_ONLY_REFUSAL)  # before anything else: it is what the model most needs to know
    missing = [name for name in spec.input_schema.get("required", []) if name not in arguments]
    if missing:
        raise ToolError(f"{spec.name} needs {', '.join(missing)}.")
    if not spec.read_only:
        _check_may_edit(context, arguments)
    try:
        result = spec.function(context, arguments)
    except validate.TableError as exc:
        raise ToolError("; ".join(exc.messages)) from None
    result["session"] = context.session_id
    result["revision"] = context.revision  # read afterwards: an edit has moved it
    result = serialize.jsonable(result)
    if spec.rows:
        _fit_rows(result, spec.rows)
    return result


def mcp_tools(context: Callable[[], Context]) -> list[Tool]:
    """The tools as the server takes them. ``context`` is called for each tool call (on whatever
    thread the server's ``run`` hook runs the handler: the UI thread, in the app)."""
    def handler(spec: ToolSpec):
        return lambda arguments: call(spec, context(), arguments)

    return [Tool(spec.name, spec.description, handler(spec), spec.input_schema, spec.output_schema, spec.read_only)
            for spec in SPECS]


READ_ONLY_REFUSAL = (
    "Nothing was changed: your access is read-only. The user can allow changes in Land Painter under Tools → AI "
    "Model Connections → Access. Until then, use preview_land_table and tell the user what you would change.")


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
          "mapped": described(obj(), "Which optional data this session has (get_data_mappings says which "
                                     "column each comes from)"),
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


COLUMN = obj({"file": STR, "column": STR}, ["file", "column"])


def _file_names(config) -> dict[str, str]:
    """A short name for each input file: its file name, or the whole path when two share one."""
    names = {f.path: f.path.replace("\\", "/").rsplit("/", 1)[-1] for f in config.files}
    return {path: name if list(names.values()).count(name) == 1 else path for path, name in names.items()}


@tool("get_data_mappings",
      "Where the session's data comes from: the input files, and the column behind each thing the app reads "
      "(parcel key, sale price, date and vacant flag, units of measure, costs, previous roll values, imported "
      "neighborhood codes), with any cleaning applied. Land Painter knows a column only by its name: whether a "
      "sale price is time-adjusted, or what a code means, is not recorded, so read the names and ask the user "
      "when it matters. Values from several columns are summed.",
      result={
          "files": arr(obj({"file": described(STR, "The short name used in this result"), "path": STR,
                            "roles": arr(STR), "key_column": N_STR}, ["file", "path", "roles"])),
          "parcel_key": COLUMN,
          "sales": described(obj({
              "file": STR, "parcel_key": STR, "price": STR, "date": STR, "date_format": N_STR, "vacant": STR,
              "vacant_values": described(arr(STR), "Values of the vacant column that mean a vacant sale"),
              "dates_readable": described(BOOL, "The dates were read as dates, so sales can be filtered and "
                                                "grouped by date"),
              "first_date": N_STR, "last_date": N_STR}, nullable=True), "null when no sales file is mapped"),
          "units": arr(obj({"unit": STR, "file": STR, "column": STR}, ["unit", "file", "column"])),
          "depreciated_cost": arr(COLUMN), "replacement_cost": arr(COLUMN),
          "roll_land_value": arr(COLUMN), "roll_building_value": arr(COLUMN),
          "neighborhood_codes": COLUMN | {"type": ["object", "null"]},
          "cleaning": described(arr(obj({"field": STR, "treated_as_missing": arr(STR), "fill": STR,
                                         "fill_value": N_NUM}, ["field"])),
                                "Mapped fields whose values were cleaned on import"),
      })
def get_data_mappings(ctx: Context, arguments: dict) -> dict:
    dataset = ctx.session.dataset
    config = dataset.config
    names = _file_names(config)

    def column(ref) -> dict | None:
        return None if ref is None else {"file": names.get(ref.file, ref.file), "column": ref.column}

    sales = None
    if config.sales is not None and config.sales_file is not None:
        m = config.sales
        dates = dataset.sales["date"] if dataset.sales is not None else None
        readable = dates is not None and dates.dtype.is_temporal() and dates.null_count() < len(dates)
        sales = {"file": names[config.sales_file], "parcel_key": m.key, "price": m.price, "date": m.date,
                 "date_format": m.date_format, "vacant": m.vacant, "vacant_values": list(m.vacant_values),
                 "dates_readable": bool(readable),
                 "first_date": dates.min().strftime("%Y-%m-%d") if readable else None,
                 "last_date": dates.max().strftime("%Y-%m-%d") if readable else None}
    keys = {config.parcel_file: config.parcel_key} | config.attribute_keys
    return {
        "files": [{"file": names[f.path], "path": f.path, "roles": list(f.roles), "key_column": keys.get(f.path)}
                  for f in config.files],
        "parcel_key": {"file": names[config.parcel_file], "column": config.parcel_key},
        "sales": sales,
        "units": [{"unit": unit} | column(ref) for unit, ref in config.units.items()],
        "depreciated_cost": [column(r) for r in config.depreciated_cost],
        "replacement_cost": [column(r) for r in config.replacement_cost],
        "roll_land_value": [column(r) for r in config.roll_land_value],
        "roll_building_value": [column(r) for r in config.roll_building_value],
        "neighborhood_codes": column(config.neighborhood),
        "cleaning": [{"field": field, "treated_as_missing": list(c.missing), "fill": c.fill, "fill_value": c.value}
                     for field, c in config.cleaning.items() if c.missing or c.fill != "none"],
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


MATCHING = described(INT, "With parcel_filter: how many of its parcels match")
TREE_ROW = obj({"id": INT, "name": STR, "path": described(STR, "Names from the root down"), "parent": N_INT,
                "parcels": described(INT, "Directly in it"), "children": INT,
                "unit": described(N_STR, "The land table's unit; null without a land table"),
                "rate": N_NUM, "adjustments": INT, "matching_parcels": MATCHING}, ["id", "name", "path", "parcels"])


NEIGHBORHOOD_FILTERS = {
    "within": described(INT, "Only this neighborhood and everything under it"),
    "name_contains": described(STR, "Only names containing this text (case-insensitive)"),
    "has_table": described(BOOL, "true: only neighborhoods with a land table; false: only those without"),
    "parcel_filter": brief(
        FILTER_SCHEMA, "Only neighborhoods with parcels directly in them that match this filter. This is how to "
                       "ask for a place: filter on whatever field says so in this county's data, such as a city "
                       f"or tract. Each row then has matching_parcels. {FILTER_FORMAT}"),
}
def _filter_neighborhoods(ctx: Context, arguments: dict) -> tuple[list[int], np.ndarray | None]:
    """(the live neighborhoods the NEIGHBORHOOD_FILTERS arguments keep, matching parcels per
    neighborhood when there is a parcel filter)."""
    session, model = ctx.session, ctx.session.neighborhoods
    indices = model.live()
    if arguments.get("within") is not None:
        inside = model.subtree_mask(_neighborhood(ctx, arguments["within"], "within"))
        indices = [i for i in indices if inside[i]]
    if arguments.get("name_contains"):
        text = str(arguments["name_contains"]).lower()
        indices = [i for i in indices if text in model.neighborhoods[i].name.lower()]
    if arguments.get("has_table") is not None:
        if not isinstance(arguments["has_table"], bool):
            raise ToolError("has_table must be true or false")
        indices = [i for i in indices if (model.neighborhoods[i].table is not None) == arguments["has_table"]]
    matching = None
    if arguments.get("parcel_filter") is not None:
        chosen = validate.parcel_filter(session.dataset, arguments["parcel_filter"], "parcel_filter")
        hit = chosen.mask(np.arange(session.layer.n_parcels), session.dataset.characteristic)
        matching = np.bincount(model.assignment[hit], minlength=len(model.neighborhoods))
        indices = [i for i in indices if matching[i]]
    return indices, matching


@tool("list_neighborhoods",
      "The neighborhood tree, one row each: id, name, path, parent, parcel count, and the land table's unit, rate "
      "and adjustment count. Filter by parent, subtree, name, whether it has a land table, or by a parcel filter "
      "(to find the neighborhoods of a place). A county can have thousands: filter, page through, or use "
      "list_neighborhood_metrics to find the ones worth looking at.",
      arguments={"parent": described(INT, "Only the direct children of this neighborhood"),
                 **NEIGHBORHOOD_FILTERS, **page_arguments()},
      result={"total": INT, "offset": INT, "neighborhoods": arr(TREE_ROW)}, rows="neighborhoods")
def list_neighborhoods(ctx: Context, arguments: dict) -> dict:
    model = ctx.session.neighborhoods
    limit, offset = _page(arguments)
    indices, matching = _filter_neighborhoods(ctx, arguments)
    if arguments.get("parent") is not None:
        parent = _neighborhood(ctx, arguments["parent"], "parent")
        indices = [i for i in indices if model.neighborhoods[i].parent == parent]
    parcels, children = _tree_counts(ctx)
    rows = [_tree_row(ctx, i, parcels, children) | ({} if matching is None else {"matching_parcels": matching[i]})
            for i in indices[offset:offset + limit]]
    return {"total": len(indices), "offset": offset, "neighborhoods": rows}


MAX_LISTED = 100


@tool("get_neighborhood",
      "One neighborhood in full: its land table (with a readable description of each adjustment and how many "
      "parcels it matches), a summary of its land values, its children and the neighborhoods next to it.",
      arguments={"neighborhood": HOOD}, required=["neighborhood"],
      result={
          "id": INT, "name": STR, "path": STR, "parent": N_HOOD_REF, "parcels": INT,
          "land_table": described(N_OBJ, "null when the neighborhood has none (its parcels then have no land value)"),
          "table_hash": described(N_STR, "A short fingerprint of the land table: the editing tools return the "
                                         "same one, so you can tell what is applied without re-reading it"),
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
        "table_hash": serialize.table_hash(n.table),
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


def _roll(r, name: str) -> float | None:
    return getattr(r.roll_ratio, name) if r.roll_ratio is not None else None


def _versus_roll(r) -> float | None:
    cod, roll_cod = r.ratio.cod, _roll(r, "cod")
    return None if cod is None or roll_cod is None else cod - roll_cod


def _error(median: float | None) -> float | None:
    return None if median is None else abs(median - 1)


SORT_KEYS = {
    "id": lambda r: r.index, "name": lambda r: r.name.lower(), "parcels": lambda r: r.n_parcels,
    "vacant_sales": lambda r: r.n_vacant, "median": lambda r: r.ratio.median, "cod": lambda r: r.ratio.cod,
    "prd": lambda r: r.ratio.prd, "prb": lambda r: r.ratio.prb, "chd": lambda r: r.chd,
    "over_price": lambda r: r.over_price, "roll_change": lambda r: r.roll_change,
    "median_error": lambda r: _error(r.ratio.median),
    "roll_cod": lambda r: _roll(r, "cod"), "roll_median_error": lambda r: _error(_roll(r, "median")),
    "cod_vs_roll": _versus_roll,
}
# One short ratio study: the numbers rounded as the app shows them, and which are out of range.
HEADLINE = {
    "sales": described(INT, "Vacant sales in the ratio study: usable, on a parcel with a value"),
    "median": N_NUM, "cod": N_NUM, "prd": N_NUM, "prb": N_NUM,
    "flags": described(arr(STR), "Which of these (and, on a neighborhood's row, chd) are outside their range"),
}
N_HEADLINE = obj(HEADLINE, nullable=True)
METRICS_ROW = obj({
    "id": INT, "name": STR, "parcels": INT, "unit": N_STR, "rate": N_NUM, "adjustments": INT,
    "vacant_sales": described(INT, "Usable vacant sales, with or without a land value"),
    **HEADLINE, "chd": N_NUM,
    "over_price": described(INT, "Usable sales whose land value exceeds the sale price"),
    "roll_change": described(N_NUM, "Median change from the previous roll (new ÷ roll − 1)"),
    "matching_parcels": MATCHING,
    "roll": described(N_HEADLINE, "With include_roll: the previous roll's ratio study on the same sales"),
}, ["id", "name", "parcels", "sales", "median", "cod", "flags"])


@tool("list_neighborhood_metrics",
      "The headline metrics of every neighborhood in one table, to find where to look: ratio study (median, COD, "
      "PRD, PRB), CHD, sales over price and change from the previous roll, each for the parcels directly in that "
      "neighborhood. The same table as the app's Tools → Neighborhood Metrics, with the numbers rounded as it "
      "shows them (get_metrics has them in full). flags lists what is outside its range; chd_few_parcels marks a "
      "CHD too thin to trust. Filter to a subtree, a name, or the neighborhoods of a place (parcel_filter); "
      "include_roll adds the previous roll's ratio study, and sort_by cod_vs_roll with descending finds where "
      "the land tables are worse than the roll. Nulls (undefined) always sort last. Can take a few seconds on a "
      "large county.",
      arguments={
          "sort_by": described({"type": "string", "enum": list(SORT_KEYS)},
                               "Default id. median_error is |median − 1|; cod_vs_roll is COD minus the roll's COD"),
          "descending": BOOL,
          "min_sales": described(INT, "Only neighborhoods whose ratio study has at least this many sales"),
          "highlighted_only": described(BOOL, "Only neighborhoods with a ratio statistic or CHD outside its range"),
          "include_roll": described(BOOL, "Also the previous roll's ratio study on the same sales (default false)"),
          **NEIGHBORHOOD_FILTERS, **page_arguments()},
      result={"total": described(INT, "Rows after filtering"), "all_neighborhoods": INT, "offset": INT,
              "rows": arr(METRICS_ROW)}, rows="rows")
def list_neighborhood_metrics(ctx: Context, arguments: dict) -> dict:
    limit, offset = _page(arguments)
    key = SORT_KEYS[_choice(arguments, "sort_by", tuple(SORT_KEYS), "id")]
    kept, matching = _filter_neighborhoods(ctx, arguments)
    kept = set(kept)
    rows = neighborhood_table(ctx.session)
    everything = len(rows)
    rows = [r for r in rows if r.index in kept]
    if arguments.get("min_sales") is not None:
        rows = [r for r in rows if r.ratio.n >= _integer(arguments["min_sales"], "min_sales")]
    if arguments.get("highlighted_only"):
        rows = [r for r in rows if r.ratio.outside_targets() or in_target("chd", r.chd) is False]
    known = sorted((r for r in rows if key(r) is not None), key=key, reverse=bool(arguments.get("descending")))
    rows = known + [r for r in rows if key(r) is None]
    with_roll = bool(arguments.get("include_roll"))
    out = []
    for r in rows[offset:offset + limit]:
        row = {"id": r.index, "name": r.name, "parcels": r.n_parcels, "unit": r.unit, "rate": r.rate,
               "adjustments": r.n_adjustments, "vacant_sales": r.n_vacant} | serialize.headline(r.ratio)
        if in_target("chd", r.chd) is False:
            row["flags"] = [*row["flags"], "chd"]
        if r.chd is not None and r.chd_n < CHD_MIN_PARCELS:
            row["flags"] = [*row["flags"], "chd_few_parcels"]
        row |= {"chd": serialize.rounded(r.chd, 2), "over_price": r.over_price,
                "roll_change": serialize.rounded(r.roll_change, 4)}
        if matching is not None:
            row["matching_parcels"] = matching[r.index]
        if with_roll:
            row["roll"] = serialize.headline(r.roll_ratio) if r.roll_ratio is not None else None
        out.append(row)
    return {"total": len(rows), "all_neighborhoods": everything, "offset": offset, "rows": out}


# --- Arithmetic across neighborhoods -----------------------------------------------------------
# So that a model need not page through rows to add them up: a ratio study over any set of
# neighborhoods, and counts and medians by the groups of a field (or of sale dates).


def _neighborhood_set(ctx: Context, arguments: dict) -> list[int]:
    """The neighborhoods named by ``neighborhoods`` (with ``include_children``), or those the
    NEIGHBORHOOD_FILTERS arguments keep."""
    model = ctx.session.neighborhoods
    if arguments.get("neighborhoods") is None:
        return _filter_neighborhoods(ctx, arguments)[0]
    named = arguments["neighborhoods"]
    if not isinstance(named, list) or not named:
        raise ToolError("neighborhoods must be a list of neighborhood ids")
    chosen = np.zeros(len(model.neighborhoods), dtype=bool)
    for value in named:
        index = _neighborhood(ctx, value)
        if arguments.get("include_children"):
            chosen |= model.subtree_mask(index)
        else:
            chosen[index] = True
    return [i for i in model.live() if chosen[i]]


def _improved(ratios: np.ndarray) -> dict:
    return {"sales": len(ratios),
            "median_land_ratio": serialize.rounded(np.median(ratios), 4) if len(ratios) else None}


IMPROVED = obj({"sales": INT, "median_land_ratio": described(N_NUM, "Median of land value ÷ (price − depreciated "
                                                                    "cost)")})


@tool("pooled_ratio_study",
      "One ratio study over any set of neighborhoods taken together (the parcels directly in each): the land "
      "tables' on their usable vacant sales, the previous roll's on the same sales, and the improved sales' "
      "median land ratio beside them. Name the set with neighborhoods, or describe it with the filters; with "
      "neither it is every neighborhood. Use it to judge a group you have been working on as a whole, or a "
      "place (parcel_filter picks the neighborhoods that have matching parcels, and pools all of each).",
      arguments={"neighborhoods": described(arr(INT), "Neighborhood ids to pool"),
                 "include_children": described(BOOL, "With neighborhoods: also everything under each (default "
                                                     "false)"),
                 **NEIGHBORHOOD_FILTERS},
      result={"neighborhoods": described(INT, "How many are pooled"),
              "without_land_table": described(INT, "Of those, how many have no land table (their sales are not "
                                                   "in the land tables' study)"),
              "parcels": INT, "vacant_sales": described(INT, "Usable vacant sales in the pool"),
              "ratio_study": obj({"land_tables": RATIO, "previous_roll": N_RATIO}, ["land_tables", "previous_roll"]),
              "improved": IMPROVED})
def pooled_ratio_study(ctx: Context, arguments: dict) -> dict:
    session, model = ctx.session, ctx.session.neighborhoods
    indices = _neighborhood_set(ctx, arguments)
    mask = np.isin(model.assignment, indices)
    study, roll = ratio_studies(session, mask)
    vacant = 0
    if session.dataset.sales is not None:
        vacant = len(sales_in_scope(session.sale_flags, session.dataset.sales, mask).vacant_sales)
    return {"neighborhoods": len(indices),
            "without_land_table": sum(model.neighborhoods[i].table is None for i in indices),
            "parcels": int(mask.sum()), "vacant_sales": vacant,
            "ratio_study": {"land_tables": serialize.ratio_study(study),
                            "previous_roll": serialize.ratio_study(roll) if roll is not None else None},
            "improved": _improved(improved_land_ratios(session, mask))}


GROUP_SORTS = ("size", "group", "median")
BINS = described(INT, "When group_by is a numeric field: how many groups of about equal size to cut it into "
                      "(2 to 10, default 4)")
SCOPE_ARGUMENTS = {
    "neighborhood": HOOD,
    "include_children": described(BOOL, "Also its sub-neighborhoods (default false)"),
    "filter": A_FILTER,
}


def _scope(ctx: Context, arguments: dict) -> np.ndarray:
    """Mask of the parcels the SCOPE_ARGUMENTS select (every parcel, with none given)."""
    session = ctx.session
    mask = np.ones(session.layer.n_parcels, dtype=bool)
    if arguments.get("neighborhood") is not None:
        mask &= _members(ctx, _neighborhood(ctx, arguments["neighborhood"]), bool(arguments.get("include_children")))
    if arguments.get("filter") is not None:
        chosen = validate.parcel_filter(session.dataset, arguments["filter"])
        inside = np.flatnonzero(mask)
        mask = np.zeros_like(mask)
        mask[inside[chosen.mask(inside, session.dataset.characteristic)]] = True
    return mask


def _bins(arguments: dict) -> int:
    bins = _integer(arguments.get("bins", 4), "bins")
    if not 2 <= bins <= 10:
        raise ToolError("bins must be from 2 to 10")
    return bins


def _group_items(ctx: Context, group_by, parcel_of_item: np.ndarray, bins: int,
                 special: dict[str, Callable[[], groupby.Groups]]) -> tuple[str, groupby.Groups, list | None]:
    """(what the grouping is called, the groups, each group's neighborhood when grouping by
    neighborhood). ``group_by`` is one of ``special``'s words, "neighborhood", or a field."""
    session, dataset = ctx.session, ctx.session.dataset
    if group_by in special:
        return group_by, special[group_by](), None
    if group_by == "neighborhood":
        found, codes = np.unique(session.neighborhoods.assignment[parcel_of_item], return_inverse=True)
        names = [session.neighborhoods.neighborhoods[int(n)].name for n in found]
        return "neighborhood", groupby.Groups(codes, names, False), [_ref(ctx, int(n)) for n in found]
    key = _field(ctx, group_by, _all_field_options(dataset), "group_by")
    values = dataset.characteristic(key)[parcel_of_item]
    groups = groupby.by_category(values) if values.dtype == object else groupby.by_quantile(values, bins)
    return dataset.field_label(key), groups, None


def _order_groups(arguments: dict, groups: groupby.Groups, medians: list) -> list[int]:
    """Group positions in the order asked for: by default largest first, or in their natural
    order when they have one (bins, periods). Groups with no median sort last by median."""
    sort_by = _choice(arguments, "sort_by", GROUP_SORTS, "group" if groups.ordered else "size")
    descending = bool(arguments.get("descending", sort_by == "size"))
    positions = list(range(len(groups.labels)))
    if sort_by == "group":
        return positions[::-1] if descending else positions
    if sort_by == "size":
        sizes = groups.sizes()
        return sorted(positions, key=lambda g: sizes[g], reverse=descending)
    known = sorted((g for g in positions if medians[g] is not None), key=lambda g: medians[g], reverse=descending)
    return known + [g for g in positions if medians[g] is None]


PARCEL_VALUES = ("land_value", "roll_land_value", "roll_building_value", "depreciated_cost", "replacement_cost",
                 "roll_change")


def _parcel_value(ctx: Context, text) -> tuple[str, np.ndarray]:
    """(label, value per parcel) for a summarize_parcels ``value``: a built-in or a numeric field."""
    session, dataset = ctx.session, ctx.session.dataset
    columns = {name: column for column, name in PARCEL_COLUMNS if column in dataset.parcels.columns}
    if text == "land_value":
        return text, session.land_values
    if text == "roll_change":
        roll = roll_land_values(dataset)
        if roll is None:
            raise ToolError("No previous roll land value is mapped in this session.")
        with np.errstate(invalid="ignore", divide="ignore"):
            return text, np.where(roll > 0, session.land_values / roll - 1, np.nan)
    if text in PARCEL_VALUES:
        if text not in columns:
            raise ToolError(f"{text} is not mapped in this session (see get_session).")
        return text, dataset.float_column(columns[text])
    key = _field(ctx, text, _numeric_options(dataset), "value")
    return dataset.field_label(key), np.asarray(dataset.characteristic(key), dtype=float)


SUMMARY = obj({"n": described(INT, "Parcels with a value"), "median": NUM, "q25": NUM, "q75": NUM, "mean": NUM,
               "total": NUM}, nullable=True)


@tool("summarize_parcels",
      "Counts, and optionally the median of a value, by group: the parcels in scope grouped by a field's values "
      "(a numeric field is cut into groups of about equal size), or by neighborhood. For example how land value "
      "runs by land use across a subtree, or how many parcels of each zoning a neighborhood has. value is a "
      "numeric field or one of: " + ", ".join(PARCEL_VALUES) + " (roll_change is new land value ÷ roll − 1).",
      arguments={
          "group_by": described(STR, "A field key or label, or \"neighborhood\""),
          "value": described(STR, "What to summarize in each group (default: counts only)"),
          **SCOPE_ARGUMENTS, "bins": BINS,
          "sort_by": described({"type": "string", "enum": list(GROUP_SORTS)},
                               "size (default, largest first), group (the groups' own order: the default for "
                               "numeric bins), or median"),
          "descending": BOOL, **page_arguments()},
      required=["group_by"],
      result={"group_by": STR, "value": N_STR, "parcels": described(INT, "In scope"),
              "ungrouped": described(INT, "Of those, parcels with no value for group_by (in no group)"),
              "total": described(INT, "Groups"), "offset": INT,
              "groups": arr(obj({"group": STR, "neighborhood": N_HOOD_REF, "parcels": INT,
                                 "share": described(NUM, "Of the grouped parcels"), "value": SUMMARY},
                                ["group", "parcels"]))},
      rows="groups")
def summarize_parcels(ctx: Context, arguments: dict) -> dict:
    limit, offset = _page(arguments)
    parcels = np.flatnonzero(_scope(ctx, arguments))
    name, groups, hoods = _group_items(ctx, arguments["group_by"], parcels, _bins(arguments), {})
    label, values = (None, None)
    if arguments.get("value") is not None:
        label, values = _parcel_value(ctx, arguments["value"])
    members = groupby.members(groups)
    summaries = [groupby.summarize(values[parcels[m]]) if values is not None else None for m in members]
    order = _order_groups(arguments, groups, [s.median if s is not None else None for s in summaries])
    grouped = int((groups.codes != groupby.MISSING).sum())
    rows = []
    for g in order[offset:offset + limit]:
        s = summaries[g]
        row = {"group": groups.labels[g], "parcels": len(members[g]),
               "share": round(len(members[g]) / grouped, 4) if grouped else 0.0,
               "value": None if s is None else {"n": s.n} | {
                   name: serialize.rounded(getattr(s, name), 4) for name in ("median", "q25", "q75", "mean", "total")}}
        if hoods is not None:
            row["neighborhood"] = hoods[g]
        rows.append(row)
    return {"group_by": name, "value": label, "parcels": len(parcels), "ungrouped": len(parcels) - grouped,
            "total": len(groups.labels), "offset": offset, "groups": rows}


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
      }, rows="groups")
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
      }, rows="parcels")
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


DATE_ARGUMENTS = {
    "date_from": described(STR, "Only sales on or after this date (YYYY-MM-DD)"),
    "date_to": described(STR, "Only sales on or before this date (YYYY-MM-DD)"),
}


def _date_window(ctx: Context, arguments: dict) -> np.ndarray | None:
    """Mask of the sales inside ``date_from``..``date_to``; None when neither is given."""
    bounds = {}
    for name in DATE_ARGUMENTS:
        if arguments.get(name) is not None:
            try:
                bounds[name] = datetime.date.fromisoformat(str(arguments[name])).isoformat()
            except ValueError:
                raise ToolError(f"{name} must be a date like 2024-03-31 (got {arguments[name]!r})") from None
    if not bounds:
        return None
    dates = ctx.session.dataset.sales["date"]
    if not dates.dtype.is_temporal():
        raise ToolError("The sale dates in this session were not read as dates (see get_data_mappings), so sales "
                        "can't be filtered by date.")
    text = np.array(dates.dt.strftime("%Y-%m-%d").fill_null("").to_list(), dtype=object)
    keep = text != ""  # a sale without a date is in no date range
    if "date_from" in bounds:
        keep &= text >= bounds["date_from"]
    if "date_to" in bounds:
        keep &= text <= bounds["date_to"]
    return keep.astype(bool)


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
      "neighborhood, type, flag, parcel, date range, or to the usable sales whose land value exceeds the sale "
      "price; sort by date to see how ratios run over time (summarize_sales does that by period in one call). "
      "Disqualified sales are listed but are left out of every metric.",
      arguments={
          "neighborhood": HOOD,
          "include_children": described(BOOL, "Also sales in its sub-neighborhoods (default false, matching the "
                                              "neighborhood's metrics)"),
          "type": {"type": "string", "enum": ["all", "vacant", "improved"]},
          "flag": {"type": "string", "enum": ["any", *FLAG_NAMES.values()]},
          "over_price": described(BOOL, "Only usable sales whose land value exceeds the sale price"),
          "parcel": described(STR, "Only sales of this parcel key"),
          **DATE_ARGUMENTS,
          "sort_by": described({"type": "string", "enum": list(SALE_SORTS)}, "Default sale_id; missing values last"),
          "descending": BOOL,
          **page_arguments()},
      result={"total": INT, "offset": INT, "sales": arr(SALE_ROW)}, rows="sales")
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
    window = _date_window(ctx, arguments)
    if window is not None:
        keep &= window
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


SALE_GROUPS = (*groupby.PERIODS, "type")


@tool("summarize_sales",
      "The usable sales in scope, grouped and summarized in one call: by sale period (year, quarter or month, "
      "to see whether ratios drift with sale date), by sale type, by neighborhood, or by a field of the sold "
      "parcel (a numeric field is cut into groups of about equal size). Each group has the vacant sales' ratio "
      "study (land value ÷ price), the improved sales' median land ratio (land value ÷ (price − depreciated "
      "cost)), the previous roll's median ratio on the same vacant sales, and the median price. Disqualified "
      "sales are left out, as they are from every metric.",
      arguments={
          "group_by": described(STR, "year, quarter, month, type, neighborhood, or a field key or label"),
          **SCOPE_ARGUMENTS, **DATE_ARGUMENTS, "bins": BINS,
          "sort_by": described({"type": "string", "enum": list(GROUP_SORTS)},
                               "size (default, largest first), group (the groups' own order: the default for "
                               "periods and numeric bins), or median (the vacant sales' median ratio)"),
          "descending": BOOL, **page_arguments()},
      required=["group_by"],
      result={"group_by": STR, "sales": described(INT, "Usable sales in scope"),
              "ungrouped": described(INT, "Of those, sales with no value for group_by (in no group)"),
              "total": described(INT, "Groups"), "offset": INT,
              "groups": arr(obj({"group": STR, "neighborhood": N_HOOD_REF, "sales": INT,
                                 "vacant": obj(HEADLINE), "improved": IMPROVED,
                                 "previous_roll_median": described(N_NUM, "The roll's median ratio on the group's "
                                                                          "vacant sales; null when not mapped"),
                                 "median_price": N_NUM}, ["group", "sales", "vacant", "improved"]))},
      rows="groups")
def summarize_sales(ctx: Context, arguments: dict) -> dict:
    session, dataset = ctx.session, ctx.session.dataset
    limit, offset = _page(arguments)
    group_by = arguments["group_by"]
    if dataset.sales is None:
        return {"group_by": str(group_by), "sales": 0, "ungrouped": 0, "total": 0, "offset": offset, "groups": []}
    scope = sales_in_scope(session.sale_flags, dataset.sales, _scope(ctx, arguments))
    keep = scope.ok.copy()
    window = _date_window(ctx, arguments)
    if window is not None:
        keep &= window
    items = np.flatnonzero(keep)
    parcel, price, vacant = scope.parcel[items], scope.price[items], scope.vacant[items]

    def by_period(period: str):
        def make() -> groupby.Groups:
            try:
                return groupby.by_period(dataset.sales["date"][items], period)
            except ValueError:
                raise ToolError("The sale dates in this session were not read as dates (see get_data_mappings), "
                                "so sales can't be grouped by period.") from None
        return make

    special = {period: by_period(period) for period in groupby.PERIODS}
    special["type"] = lambda: groupby.Groups(np.where(vacant, 0, 1), ["vacant", "improved"], True)
    name, groups, hoods = _group_items(ctx, group_by, parcel, _bins(arguments), special)

    land = session.land_values[parcel]
    roll = roll_land_values(dataset)
    cost = (dataset.float_column(DEPRECIATED_COST)[parcel] if DEPRECIATED_COST in dataset.parcels.columns
            else np.full(len(parcel), np.nan))
    with np.errstate(invalid="ignore", divide="ignore"):
        residual = price - cost
        land_ratio = np.where(~vacant & (residual > 0), land / residual, np.nan)
    members = groupby.members(groups)
    studies, improved, roll_medians = [], [], []
    for m in members:
        v = m[vacant[m] & ~np.isnan(land[m])]
        studies.append(ratio_study(land[v], price[v]))
        ratios = land_ratio[m]
        improved.append(_improved(ratios[np.isfinite(ratios)]))
        previous = None
        if roll is not None:
            v_all = m[vacant[m]]
            v_roll = roll[parcel[v_all]]
            with np.errstate(invalid="ignore"):
                priced = v_roll > 0
            previous = ratio_study(v_roll[priced], price[v_all][priced]).median
        roll_medians.append(previous)
    order = _order_groups(arguments, groups, [s.median for s in studies])
    rows = []
    for g in order[offset:offset + limit]:
        row = {"group": groups.labels[g], "sales": len(members[g]), "vacant": serialize.headline(studies[g]),
               "improved": improved[g], "previous_roll_median": serialize.rounded(roll_medians[g], 4),
               "median_price": serialize.rounded(np.median(price[members[g]]), 2) if len(members[g]) else None}
        if hoods is not None:
            row["neighborhood"] = hoods[g]
        rows.append(row)
    return {"group_by": name, "sales": len(items), "ungrouped": int((groups.codes == groupby.MISSING).sum()),
            "total": len(groups.labels), "offset": offset, "groups": rows}


# --- Checking a land table (what-ifs) --------------------------------------------------------


PREVIEW_METRICS = obj({name: schema for name, schema in METRICS["properties"].items() if name != "evidence"},
                      [name for name in METRICS["required"] if name != "evidence"], nullable=True)


@tool("preview_land_table",
      "Try a candidate land table on a neighborhood WITHOUT changing anything: validation errors if it is not a "
      "valid table, otherwise how many parcels each adjustment matches, the resulting land values, and the "
      "metrics under the candidate next to the metrics under the applied table. This is how to iterate before "
      "proposing a change. Pass table null to preview removing the land table. The per-unit evidence is not "
      "repeated here: it describes the sales, so it is the same under any table (see get_metrics). To try "
      "tables on many neighborhoods at once, use preview_land_tables.",
      arguments={"neighborhood": HOOD, "table": N_TABLE_SCHEMA}, required=["neighborhood", "table"],
      result={
          "scope": HOOD_REF,
          "valid": BOOL, "errors": described(arr(STR), "What is wrong with the table, when not valid"),
          "same_as_applied": described(N_BOOL, "The candidate is identical to the applied table"),
          "table": described(N_OBJ, "The candidate as understood, each adjustment with its description and matches"),
          "land_values": described(VALUE_SUMMARY | {"type": ["object", "null"]}, "Under the candidate"),
          "applied_land_values": VALUE_SUMMARY | {"type": ["object", "null"]},
          "metrics": described(PREVIEW_METRICS, "Under the candidate"),
          "applied_metrics": described(PREVIEW_METRICS, "Under the applied table"),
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
        "metrics": serialize.metrics(candidate.metrics, table.unit if table else None, evidence=False),
        "applied_metrics": serialize.metrics(current, applied.unit if applied else None, evidence=False),
    }


TEMPLATE_SCHEMA = described(obj({
    "unit": TABLE_SCHEMA["properties"]["unit"],
    "rate": TABLE_SCHEMA["properties"]["rate"],
    "adjustments": arr(ADJUSTMENT_SCHEMA),
}, ["unit"]), "A land table whose rate may be left out")
TEMPLATE_FORMAT = "A land table whose rate may be left out, in the format preview_land_tables' tables spell out"
SOLVED = obj({
    "rate": described(N_NUM, "The rate that puts this market's median ratio on the target; null when none does "
                             "(see problem)"),
    "sales": described(INT, "Sales it was solved on"),
    "few_sales": described(BOOL, f"Fewer than {MIN_SALES} sales: too few to rely on"),
    "problem": N_STR,
    "at_this_rate": described(obj({"vacant": obj(HEADLINE), "improved": IMPROVED}, nullable=True),
                              "Both markets with this rate applied"),
}, ["rate", "sales", "few_sales", "problem", "at_this_rate"])


@tool("solve_rate",
      "The rate that would put a neighborhood's median ratio on target, for a unit and a set of adjustments. "
      "Changes nothing. It is solved twice, because vacant and improved sales are often different markets: on "
      "the vacant sales (land value ÷ price) and on the improved sales (land value ÷ (price − depreciated "
      "cost)). Each answer shows both markets at that rate. These are evidence, not an instruction: with few "
      "sales, or sales that don't represent the neighborhood, neither may be right, and which market to follow "
      "is a judgment to make with the appraiser. You state the rate you apply. table is the unit and adjustments "
      "to solve for (any rate in it is ignored); the default is the applied table.",
      arguments={"neighborhood": HOOD,
                 "table": brief(TEMPLATE_SCHEMA, "The unit and adjustments to solve the rate for (default: the "
                                                 f"applied table's). {TEMPLATE_FORMAT}"),
                 "target": described(NUM, "The median ratio to aim for (default 1.0)")},
      required=["neighborhood"],
      result={"scope": HOOD_REF, "unit": STR, "adjustments": INT, "target": NUM,
              "current_rate": described(N_NUM, "The applied table's rate, when it has the same unit"),
              "vacant": SOLVED, "improved": SOLVED, "notes": arr(STR)})
def solve_rate(ctx: Context, arguments: dict) -> dict:
    session, model = ctx.session, ctx.session.neighborhoods
    index = _neighborhood(ctx, arguments["neighborhood"])
    applied = model.neighborhoods[index].table
    table = validate.template(session.dataset, arguments["table"])[0] if "table" in arguments else applied
    if table is None:
        raise ToolError("This neighborhood has no land table. Pass table with the unit (and any adjustments) to "
                        "solve the rate for.")
    target = arguments.get("target", 1.0)
    if isinstance(target, bool) or not isinstance(target, (int, float)) or not target > 0:
        raise ToolError("target must be a number above 0")
    mask = model.assignment == index
    parcels = np.flatnonzero(mask)

    def market(solution: RateSolution) -> dict:
        at_rate = None
        if solution.rate is not None:
            candidate = LandTable(table.unit, FlatRate(solution.rate), table.adjustments)
            land = session.land_values.copy()
            land[parcels] = session.values_for(index, candidate)[1]
            at_rate = {"vacant": serialize.headline(ratio_studies(session, mask, land)[0]),
                       "improved": _improved(improved_land_ratios(session, mask, land))}
        return {"rate": solution.rate, "sales": solution.n, "few_sales": solution.n < MIN_SALES,
                "problem": solution.problem, "at_this_rate": at_rate}

    on_vacant, on_improved = run_solve_rate(session, index, table, float(target))
    notes = []
    for name, solution in (("vacant", on_vacant), ("improved", on_improved)):
        if solution.rate is not None and solution.n < MIN_SALES:
            notes.append(f"Only {solution.n} {name} sale{'s' if solution.n != 1 else ''}: too few to rely on.")
    if on_vacant.rate and on_improved.rate:
        low, high = sorted((on_vacant.rate, on_improved.rate))
        if high > 1.25 * low:
            notes.append(f"The two markets disagree: {on_vacant.rate:,.4g} per unit on vacant sales, "
                         f"{on_improved.rate:,.4g} on improved sales. Which represents this neighborhood is a "
                         "judgment for the appraiser; don't average them without a reason.")
    return {"scope": _ref(ctx, index), "unit": table.unit, "adjustments": len(table.adjustments),
            "target": float(target),
            "current_rate": getattr(applied.rate, "rate", None) if applied and applied.unit == table.unit else None,
            "vacant": market(on_vacant), "improved": market(on_improved), "notes": notes}


# Many neighborhoods at once. Tables are named once and then assigned, each neighborhood with
# its own rate: as small as a template when neighborhoods share adjustments, as plain as a list
# when they don't. The same arguments preview a batch (below) and apply it (under Editing).

MAX_BATCH = 500
BATCH_ARGUMENTS = {
    "tables": described({"type": "object", "additionalProperties": TEMPLATE_SCHEMA},
                        "Land tables by a name of your choosing, each written once. A table's rate may be left "
                        "out when every edit that uses it gives its own"),
    "edits": described(arr(obj({
        "neighborhood": HOOD,
        "table": described(N_STR, "The name of one of tables, or null to remove this neighborhood's land table"),
        "rate": described(NUM, "This neighborhood's rate, in dollars per unit (default: the named table's own)"),
    }, ["neighborhood", "table"])), f"One per neighborhood, at most {MAX_BATCH}"),
}
BATCH_ROW = obj({"id": INT, "name": STR, "changed": described(BOOL, "false when it already had exactly this "
                                                                    "table"),
                 "parcels": INT, "table_hash": N_STR,
                 "median_before": described(N_NUM, "Its median ratio under the table it had"),
                 **HEADLINE}, ["id", "name", "changed"])
BATCH_RESULT = {
    "edits": INT, "changed": described(INT, "Neighborhoods whose table differs from what they had"),
    "pooled": described(obj({"before": RATIO, "after": RATIO}, nullable=True),
                        "One ratio study over all the batch's neighborhoods, before and after"),
    "neighborhoods": arr(BATCH_ROW),
}


def _read_batch(ctx: Context, arguments: dict) -> tuple[list[tuple[int, LandTable | None]], list[str]]:
    """(the batch as (neighborhood, table) pairs, everything wrong with it). The pairs are
    complete only when nothing is wrong."""
    session, model = ctx.session, ctx.session.neighborhoods
    errors: list[str] = []
    templates: dict[str, tuple[LandTable, bool]] = {}
    named = arguments.get("tables") or {}
    if not isinstance(named, dict):
        return [], ["tables must be an object of land tables by name"]
    for name, data in named.items():
        try:
            templates[name] = validate.template(session.dataset, data)
        except validate.TableError as exc:
            errors += [f"Table \"{name}\": {message}" for message in exc.messages]
    listed = arguments.get("edits")
    if not isinstance(listed, list) or not listed:
        return [], [*errors, "edits must list at least one {\"neighborhood\", \"table\"}"]
    if len(listed) > MAX_BATCH:
        return [], [*errors, f"A batch holds at most {MAX_BATCH} edits (got {len(listed)}): split it into several"]
    edits: list[tuple[int, LandTable | None]] = []
    seen: set[int] = set()
    for position, entry in enumerate(listed, 1):
        where = f"Edit {position}"
        if not isinstance(entry, dict) or "neighborhood" not in entry or "table" not in entry:
            errors.append(f"{where} must be an object with \"neighborhood\" and \"table\"")
            continue
        unknown = sorted(set(entry) - {"neighborhood", "table", "rate"})
        if unknown:
            errors.append(f"{where}: unknown key(s) {', '.join(unknown)}")
        try:
            index = _neighborhood(ctx, entry["neighborhood"])
        except ToolError as exc:
            errors.append(f"{where}: {exc}")
            continue
        where = f"{where} (neighborhood {index}, {model.neighborhoods[index].name})"
        if index in seen:
            errors.append(f"{where}: this neighborhood is in the batch more than once")
            continue
        seen.add(index)
        name, rate = entry["table"], entry.get("rate")
        if name is None:
            if rate is not None:
                errors.append(f"{where}: a rate needs a table (table is null, which removes the land table)")
            edits.append((index, None))
            continue
        if not isinstance(name, str) or name not in named:
            errors.append(f"{where}: table must be the name of one of tables ({', '.join(named) or 'none given'}) "
                          f"or null, not {name!r}")
            continue
        if name not in templates:
            continue  # that table's own problems are already listed
        template, has_rate = templates[name]
        if rate is None:
            if not has_rate:
                errors.append(f"{where}: no rate. Table \"{name}\" has none, so give this edit one")
                continue
            edits.append((index, template))
        elif isinstance(rate, bool) or not isinstance(rate, (int, float)) or not np.isfinite(rate) or rate < 0:
            errors.append(f"{where}: rate must be a number, 0 or more (dollars per unit)")
        else:
            edits.append((index, LandTable(template.unit, FlatRate(float(rate)), template.adjustments)))
    return edits, errors


def _batch_report(ctx: Context, edits: list[tuple[int, LandTable | None]], before: np.ndarray, after: np.ndarray,
                  changed: set[int]) -> dict:
    """What a batch does to its neighborhoods: a line for each and one pooled ratio study,
    under the land values ``before`` and ``after``."""
    session, model = ctx.session, ctx.session.neighborhoods
    indices = [index for index, _ in edits]
    was, now = ratio_by_neighborhood(session, indices, before), ratio_by_neighborhood(session, indices, after)
    counts = np.bincount(model.assignment, minlength=len(model.neighborhoods))
    mask = np.isin(model.assignment, indices)
    rows = [{"id": index, "name": model.neighborhoods[index].name, "changed": index in changed,
             "parcels": int(counts[index]), "table_hash": serialize.table_hash(table),
             "median_before": serialize.rounded(was[index].median, 4)} | serialize.headline(now[index])
            for index, table in edits]
    return {"edits": len(edits), "changed": len(changed),
            "pooled": {"before": serialize.ratio_study(ratio_studies(session, mask, before)[0]),
                       "after": serialize.ratio_study(ratio_studies(session, mask, after)[0])},
            "neighborhoods": rows}


@tool("preview_land_tables",
      "Try land tables on many neighborhoods at once WITHOUT changing anything: the batch form of "
      "preview_land_table, taking the same tables and edits as set_land_tables. Name each table once under "
      "tables, then list the neighborhoods under edits, each with the table's name and its own rate. Returns a "
      "line per neighborhood (its ratio study under the candidate, and its median before) and one ratio study "
      "pooled over all of them, before and after. If anything in the batch is invalid, valid is false and errors "
      "lists every problem.",
      arguments=BATCH_ARGUMENTS, required=["edits"],
      result={"valid": BOOL, "errors": arr(STR), **BATCH_RESULT}, rows="neighborhoods")
def preview_land_tables(ctx: Context, arguments: dict) -> dict:
    session, model = ctx.session, ctx.session.neighborhoods
    edits, errors = _read_batch(ctx, arguments)
    if errors:
        return {"valid": False, "errors": errors, "edits": 0, "changed": 0, "pooled": None, "neighborhoods": []}
    after = session.land_values.copy()
    for index, table in edits:
        parcels, values = session.values_for(index, table)
        after[parcels] = values
    changed = {index for index, table in edits if model.neighborhoods[index].table != table}
    return {"valid": True, "errors": []} | _batch_report(ctx, edits, session.land_values, after, changed)


@tool("rank_adjustment_candidates",
      "Which adjustment next? Ranks every field by how strongly it tracks where a land table over- or "
      "under-values against the neighborhood's sales (the residual, ln(table land ÷ market land)). A screening "
      "hint only: the association is marginal (fields overlap) and only as reliable as the sale count. For "
      "continuous fields strength is |Spearman rho| and direction says whether the table over-values (+1) or "
      "under-values (−1) as the field rises; for categorical fields strength is epsilon-squared.",
      arguments={"neighborhood": HOOD,
                 "table": brief(TABLE_SCHEMA, "The table to measure residuals of (default: the applied table). "
                                              + TABLE_FORMAT),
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
          "condition": brief(FILTER_SCHEMA, f"The parcels the adjustment would apply to. {FILTER_FORMAT}"),
          "kind": {"type": "string", "enum": [MULTIPLY, ADD]},
          "per": described(STR, "For a per-unit addition: the numeric field to count"),
          "above": described(NUM, "With per: count only the quantity above this threshold"),
          "base_table": brief(TABLE_SCHEMA, "The table without this adjustment (default: the applied table). "
                                            + TABLE_FORMAT)},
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
          "condition": brief(FILTER_SCHEMA, f"The amenity, when not naming an adjustment. {FILTER_FORMAT}"),
          "table": brief(TABLE_SCHEMA, "A candidate table for this neighborhood (default: the applied table). "
                                       + TABLE_FORMAT),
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


def _summary(ctx: Context, index: int) -> dict:
    """A neighborhood as it now stands, in one line: what an edit returns in place of the
    whole table and every metric (get_neighborhood and get_metrics have those)."""
    session = ctx.session
    mask = session.neighborhoods.assignment == index
    values = session.land_values[mask]
    valued = values[~np.isnan(values)]
    return {"parcels": len(values), "valued": len(valued),
            "total_land_value": serialize.rounded(valued.sum(), 0) if len(valued) else None,
            } | serialize.headline(ratio_studies(session, mask)[0])


SUMMARY_LINE = obj({"parcels": INT, "valued": described(INT, "Parcels with a land value"),
                    "total_land_value": N_NUM, **HEADLINE})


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
      "the map at once, with your rationale, and can undo it. The result is a one-line summary, not the table "
      "and metrics over again: get_neighborhood and get_metrics have those. For many neighborhoods, use "
      "set_land_tables.",
      arguments={"neighborhood": HOOD,
                 "table": brief(N_TABLE_SCHEMA, f"The whole table to apply, or null for none. {TABLE_FORMAT}"),
                 "rationale": RATIONALE},
      required=["neighborhood", "table", "rationale"], read_only=False,
      result={
          "scope": HOOD_REF,
          "changed": described(BOOL, "false when the neighborhood already had exactly this table (nothing recorded)"),
          "table_hash": described(N_STR, "A fingerprint of the table now applied (null: no land table). "
                                         "get_neighborhood reports the same one"),
          "summary": described(SUMMARY_LINE, "The neighborhood as it now stands"),
          "undo": described(N_STR, "What Undo would now undo"),
      })
def set_land_table(ctx: Context, arguments: dict) -> dict:
    session = ctx.session
    index = _neighborhood(ctx, arguments["neighborhood"])
    origin = _origin(ctx, arguments)
    table = validate.land_table(session.dataset, arguments["table"])
    _refuse_if_user_is_editing(ctx, [index])
    changed = ctx.writer.apply_land_table(index, table, origin)
    return {"scope": _ref(ctx, index), "changed": bool(changed), "table_hash": serialize.table_hash(table),
            "summary": _summary(ctx, index), "undo": session.undo_label()}


@tool("set_land_tables",
      "Apply land tables to many neighborhoods as ONE undoable action: a single Undo, yours or the user's, takes "
      "the whole batch back. Needs Full access. Name each table once under tables, then list the neighborhoods "
      "under edits, each with the table's name and its own rate (table null removes a land table). You state "
      "every rate: nothing is solved for you. It is all or nothing: if any table is invalid, a neighborhood is "
      "unknown or listed twice, or the user has unapplied edits on one of them, nothing is changed and every "
      "problem is reported. Check the batch with preview_land_tables first (same arguments). Each table "
      "replaces the neighborhood's whole table. Returns a line per neighborhood and one ratio study pooled over "
      f"the batch, before and after. At most {MAX_BATCH} edits per call.",
      arguments={"tables": brief(BATCH_ARGUMENTS["tables"], f"Land tables by a name of your choosing. "
                                                           f"{TEMPLATE_FORMAT}"),
                 "edits": BATCH_ARGUMENTS["edits"], "rationale": RATIONALE},
      required=["edits", "rationale"], read_only=False,
      result={**BATCH_RESULT, "undo": described(N_STR, "What Undo would now undo")}, rows="neighborhoods")
def set_land_tables(ctx: Context, arguments: dict) -> dict:
    session = ctx.session
    origin = _origin(ctx, arguments)
    edits, errors = _read_batch(ctx, arguments)
    if errors:
        raise ToolError("Nothing was changed: " + "; ".join(errors))
    _refuse_if_user_is_editing(ctx, [index for index, _ in edits])
    before = session.land_values.copy()
    changed = ctx.writer.apply_land_tables(edits, origin)
    return _batch_report(ctx, edits, before, session.land_values, set(changed)) | {"undo": session.undo_label()}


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
      "consecutive edits of yours. A batch (set_land_tables) is one action: this takes all of it back.",
      read_only=False,
      result={"undone": described(STR, "The action that was undone"),
              "rationale": described(N_STR, "The rationale it was made with"),
              "neighborhoods_total": described(INT, "How many neighborhoods' land tables were put back"),
              "neighborhoods": described(arr(HOOD_REF), f"Which (the first {MAX_LISTED})"),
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
    elif isinstance(action, SetLandTables):
        touched = list(action.neighborhoods)
    elif isinstance(action, ApplyTableToChildren):
        touched = list(action.children)
    else:  # a model can only have made land table edits; anything else is left to the user
        raise ToolError(f"Nothing was changed: {action.label} can only be undone by the user.")
    _refuse_if_user_is_editing(ctx, touched)
    origin = {"actor": "model", "client": ctx.client}
    ctx.writer.undo_table_edit(origin)
    return {"undone": action.described(), "rationale": action.origin.get("rationale"),
            "neighborhoods_total": len(touched), "neighborhoods": [_ref(ctx, n) for n in touched[:MAX_LISTED]],
            "undo": session.undo_label()}


def spec(name: str) -> ToolSpec:
    return next(s for s in SPECS if s.name == name)
