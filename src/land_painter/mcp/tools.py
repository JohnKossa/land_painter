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
from .. import groupby, levels, size_fit
from ..actions import ApplyTableToChildren, SetLandTable, SetLandTables, SetSaleFlags
from ..allocation import amenity_allocation
from ..data.config import (
    BUILDING,
    CONTINUOUS,
    DEPRECIATED_COST,
    FIELD_CATEGORIES,
    NEIGHBORHOOD,
    OTHER,
    REPLACEMENT_COST,
    ROLL_BUILDING,
    ROLL_LAND,
    unit_field,
)
from ..land_table import ADD, LOT, MULTIPLY, FlatRate, LandTable, MarginalRate, components, excess_quantity
from ..metrics import (
    CHD_MIN_PARCELS,
    KNOWN_GOOD_WEIGHT,
    MIN_SALES,
    MIN_UNIT_COVERAGE,
    PerUnitFit,
    RateSolution,
    compute,
    describe_where,
    guess_addition,
    guess_multiplier,
    improved_land_ratios,
    in_target,
    neighborhood_table,
    over_price_sales,
    per_unit_fit,
    pooled_residual_signal,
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
MAX_SPATIAL_SALES = 5_000  # the clustering test compares every sale with every other
WHERE_LISTED = 5  # sales at each end of a significant clustering, to say where it is
MAX_ROWS_CHARS = 40_000  # the most a result's rows may take as JSON (about 10,000 tokens)

INSTRUCTIONS = """\
Land Painter is a desktop app in which a property appraiser builds land valuation tables for mass \
appraisal. You are connected to the appraiser's live session: what you read is what they see.

How land is valued. Parcels are grouped into a tree of neighborhoods. A neighborhood may have a land \
table: a unit of measure, a rate, and adjustments that apply to the parcels matching a filter.
    land value = base value × (product of matching multipliers) + (sum of matching additions)
The base value is rate × units for a flat rate. A marginal rate table makes value fall off with size \
without bands: the size axis is cut at breakpoints and each stretch has its own rate, applied only to the \
units in it (rates [4, 1.5, 0.4] with breakpoints [10000, 40000]: the first 10,000 units at 4, the next \
30,000 at 1.5, the rest at 0.4). Prefer one to a ladder of size adjustments. A region usually shares a \
shape, with a level per neighborhood: in a batch, name the curve once and give each neighborhood a scale.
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
it is time-adjusted); which fields describe the land and not the building (list_fields has each field's \
category where the appraiser has set one, and unknown where they haven't); and which land tables are the \
way they are on purpose (a rate of $0 can be deliberate).

How to work. Start with get_session, then list_neighborhood_metrics to find where to look (it can be \
limited to a subtree, a name, or the neighborhoods whose parcels match a filter, such as a city or tract \
field), then get_neighborhood and get_metrics. To improve a land table, try candidates with \
preview_land_table (nothing is changed) and compare before proposing anything. fit_size_curve, solve_rate, \
rank_adjustment_candidates and suggest_adjustment_amount help choose a \
rate and adjustments; check_land_building_allocation asks a different question, whether a premium is \
booked as land or as building. pooled_ratio_study, summarize_sales and summarize_parcels do the arithmetic across \
neighborhoods, categories and sale periods, so you need not page through rows to add them up.

A regional job, step by step. (1) Find the neighborhoods: list_neighborhood_metrics with within or \
parcel_filter. Use the ids it returns; never work an id out from a name or a position. (2) See where they \
stand against the previous roll: pooled_ratio_study. (3) Before treating neighborhoods alike, or borrowing \
one's figures for another, check that they are alike: compare_neighborhoods. (4) Choose a structure (unit \
and adjustments) and the rates, and say what each rate rests on: replicate_roll says what unit and curve \
the roll itself used; fit_size_curve gives the shape the sales and the roll trace out over the whole set; \
propose_levels gives each neighborhood a level that leans on the roll where its own sales are few, with a \
leave-one-out check of how far to lean. (5) preview_land_tables, and compare its pooled result with the roll's. (6) \
set_land_tables, then read the neighborhoods its result lists: they are the flagged ones.

Two markets. Vacant and improved sales often disagree, and neither is right by default: unbuilt land in a \
built-up area can be the marginal land. Where a tool gives a figure for each, say which you relied on and \
why, or ask.

Access. get_session reports your access level, which the appraiser sets in the app and can change at any \
time. At read_only you cannot change the session: tell the appraiser what you would change and what the \
preview shows, and they make the edit. At full you may apply a land table with set_land_table, or many in \
one undoable step with set_land_tables, and disqualify sales (or clear a flag) with flag_sales. Preview \
first, change only what you were asked to, and give a rationale: the appraiser sees it, and can undo any \
edit of yours with Ctrl+Z. Sales are left out of the metrics by disqualifying them, not by filtering: there \
is no date filter on the metrics, because the appraiser's window has none. You state every rate \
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

    def flag_sales(self, sales: np.ndarray, flag: int, origin: dict) -> bool:
        return self.session.set_sale_flags(sales, flag, origin)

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
    "rate": described(obj({
        "type": {"type": "string", "enum": [FlatRate.type, MarginalRate.type]},
        "rate": described(NUM, "flat: dollars per unit"),
        "rates": described(arr(NUM), "marginal: dollars per unit on each stretch of size, one more than "
                                     "breakpoints; the last applies beyond the last breakpoint"),
        "breakpoints": described(arr(NUM), "marginal: the sizes at which the rate changes, ascending"),
        "intercept": described(NUM, "marginal: dollars every parcel starts from, before any units (default 0)"),
    }), "A flat rate, {\"type\": \"flat\", \"rate\": 2.5}, or a marginal rate table, {\"type\": \"marginal\", "
        "\"rates\": [4, 1.5, 0.4], \"breakpoints\": [10000, 40000]}: the first 10,000 units at 4, the next 30,000 at "
        "1.5, the rest at 0.4, so value rises with size without a jump. Not marginal with the Lot unit"),
    "adjustments": arr(ADJUSTMENT_SCHEMA),
}, ["unit", "rate"]), "A land table: land value = base value (from the rate) × Π(matching multipliers) + "
                      "Σ(matching additions)")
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


def a_filter(description: str) -> dict:
    """A filter argument after the first: named as an object and described, its grammar left
    to the one place that spells it out and to the validation errors, which say what is wrong."""
    return {"type": "object", "description": description}


A_FILTER = a_filter(FILTER_FORMAT)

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
    "roll_land_value": described(N_NUM, "The previous roll's land value of the parcel, when mapped"),
    "fields": described(obj(), "The parcel fields asked for, by label"),
}, ["sale_id", "key", "price", "type", "flag", "neighborhood"])


# --- Registration ----------------------------------------------------------------------------


EXPECTED_REVISION = described(INT, "Optional: the revision you last saw. Refused if the session has changed "
                                   "since. Leave out when other workers are editing too")
EDITED_SESSION = described(INT, "The \"session\" number from your latest results. Refused if another session is "
                                "now open")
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


NAME_CHECK = described(STR, "Optional check: this neighborhood's name. Refused if the id is another's")


def _check_name(ctx: Context, index: int, name) -> str | None:
    """Why ``name`` is not neighborhood ``index``'s name; None when it is (or no name is given)."""
    if name is None:
        return None
    actual = ctx.session.neighborhoods.neighborhoods[index].name
    if isinstance(name, str) and name.strip().lower() == actual.strip().lower():
        return None
    return (f"neighborhood {index} is named \"{actual}\", not {name!r}. Look the id up with list_neighborhoods "
            "(name_contains) instead of working it out")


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


def _table_warnings(ctx: Context, table: LandTable | None) -> list[str]:
    """What to think twice about in a table that is valid: an adjustment that rests on a field
    categorised as describing the building, or nothing about the parcel. A warning and not a
    refusal, because the appraiser knows their data better than a category does."""
    dataset = ctx.session.dataset
    warnings = []
    for position, adjustment in enumerate(table.adjustments if table is not None else (), 1):
        fields = [*adjustment.condition.fields, *([adjustment.per] if adjustment.per else [])]
        for key in dict.fromkeys(fields):
            category = dataset.field_category(key)
            if category in (BUILDING, OTHER):
                what = "describing the building" if category == BUILDING else "not a parcel attribute"
                name = f" ({adjustment.name})" if adjustment.name else ""
                warnings.append(f"Adjustment {position}{name} uses {dataset.field_label(key)}, which is categorised "
                                f"as {what}. A land table adjusts for the land: check with the appraiser that "
                                "this is meant.")
    return warnings


WARNINGS = described(arr(STR), "Things to check in a table that is valid, such as an adjustment on a field "
                               "categorised as describing the building. Raise them with the appraiser")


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
              "per_unit": described(BOOL, "Can be the \"per\" of a per-unit addition"),
              "category": described({"type": "string", "enum": list(FIELD_CATEGORIES)},
                                    "What it describes. building and other fields are not reasons to adjust "
                                    "land; unknown means nobody has said, so ask before leaning on it")},
              ["key", "label", "kind"])),
          "units": described(arr(obj({"name": STR, "key": N_STR}, ["name"])),
                             "Units of measure. name is what a land table's \"unit\" takes; key is the field key "
                             "for \"per\", query_parcels and describe_field (null for Lot)"),
      })
def list_fields(ctx: Context, arguments: dict) -> dict:
    dataset = ctx.session.dataset
    numeric = {key for key, _ in dataset.numeric_fields()}
    return {
        "fields": [{"key": key, "label": label, "kind": kind, "per_unit": key in numeric,
                    "category": dataset.field_category(key)} for key, label, kind in dataset.filter_fields()],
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


def _not_flat(table: LandTable | None) -> dict:
    """Why a row's rate is null although it has a table: nothing for a flat rate."""
    return {} if table is None or isinstance(table.rate, FlatRate) else {"rate_model": table.rate.type}


def _tree_row(ctx: Context, index: int, parcels: np.ndarray, children: np.ndarray) -> dict:
    model = ctx.session.neighborhoods
    n = model.neighborhoods[index]
    table = n.table
    return {"id": index, "name": n.name, "path": model.path(index), "parent": n.parent,
            "parcels": int(parcels[index]), "children": int(children[index]),
            "unit": table.unit if table else None,
            "rate": getattr(table.rate, "rate", None) if table else None,
            "adjustments": len(table.adjustments) if table else 0} | _not_flat(table)


MATCHING = described(INT, "With parcel_filter: how many of its parcels match")
TREE_ROW = obj({"id": INT, "name": STR, "path": described(STR, "Names from the root down"), "parent": N_INT,
                "parcels": described(INT, "Directly in it"), "children": INT,
                "unit": described(N_STR, "The land table's unit; null without a land table"),
                "rate": described(N_NUM, "Its flat rate; null without a table or with a marginal rate table"),
                "rate_model": described(STR, "Present, as \"marginal\", when the table has a marginal rate "
                                             "table (see get_neighborhood for it)"),
                "adjustments": INT, "matching_parcels": MATCHING}, ["id", "name", "path", "parcels"])


NEIGHBORHOOD_FILTERS = {
    "within": described(INT, "Only this neighborhood and those under it"),
    "name_contains": described(STR, "Only names containing this text"),
    "has_table": described(BOOL, "Only neighborhoods with (true) or without (false) a land table"),
    "parcel_filter": a_filter("Only neighborhoods with parcels directly in them matching this: how to ask for a "
                              "place, e.g. by a city or tract field. Rows then have matching_parcels. "
                              + FILTER_FORMAT),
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
        notes.append(f"No best unit: it needs {MIN_SALES}+ vacant or improved sales, under a unit on at least "
                     f"{MIN_UNIT_COVERAGE:.0%} of the parcels.")
    if thin := [e.unit for e in m.evidence if not e.covers]:
        notes.append(f"Not eligible as the best unit (on under {MIN_UNIT_COVERAGE:.0%} of the parcels, so a table "
                     f"on them would leave the rest without land value): {', '.join(thin)}.")
    return {"scope": _ref(ctx, index), "metrics": serialize.metrics(m, unit), "county_ratio_study": None,
            "notes": notes}


AUTOCORRELATION = obj({"n": INT, "rho": N_NUM, "null_mean": N_NUM, "p_value": N_NUM, "significant": BOOL})


A_SET = {
    "neighborhoods": described(arr(INT), "In place of neighborhood: several neighborhoods taken together, each "
                                         "under its own applied land table, with each one's level taken out"),
    "include_children": described(BOOL, "With neighborhoods: also everything under each"),
}


def _one_or_several(ctx: Context, arguments: dict) -> tuple[int | None, list[int]]:
    """(the one neighborhood, or None; the neighborhoods to work on) for a tool that takes
    either ``neighborhood`` or ``neighborhoods``."""
    if arguments.get("neighborhoods") is not None:
        if arguments.get("neighborhood") is not None:
            raise ToolError("Give neighborhood or neighborhoods, not both.")
        return None, _neighborhood_set(ctx, {name: arguments.get(name) for name in A_SET})
    if arguments.get("neighborhood") is None:
        raise ToolError("Give neighborhood (one id) or neighborhoods (a list of ids).")
    index = _neighborhood(ctx, arguments["neighborhood"])
    return index, [index]


@tool("get_spatial_clustering",
      "Do over- and under-assessed vacant sales cluster in one part of a neighborhood, or of a region? Residual "
      "spatial autocorrelation of the sale ratios, with a permutation p-value. rho under ~0.1 is negligible, "
      "0.1–0.3 worth a look, over ~0.3 strong; ignore rho when not significant. Read rho against null_mean, not "
      "against zero: with few sales a sale's neighbors are most of the other sales, whose residuals lean the "
      "opposite way to its own, so with no clustering at all rho sits below zero. Clustering suggests a missing "
      "location adjustment or a neighborhood that should be split. If rho drops sharply in time_controlled, "
      "suspect sale timing instead. With neighborhoods, each one's level is taken out first, so neighborhoods "
      "at different levels don't count: what is left is a pattern in space their boundaries and tables don't "
      "explain. When clustering is significant, where lists the sales whose surroundings run highest and "
      "lowest, with their parcels, to say which part of the map to look at. Needs 3+ vacant sales with a land "
      "value; little power under ~30. Can take a moment.",
      arguments={"neighborhood": HOOD, **A_SET},
      result={"scope": described(N_HOOD_REF, "null for a set of neighborhoods"),
              "neighborhoods": described(INT, "How many were tested together"),
              "defined": BOOL, "sales": INT, "neighbors_per_sale": INT,
              "all_pairs": AUTOCORRELATION,
              "time_controlled": described(AUTOCORRELATION, "Neighbors sold within window_days of a sale excluded"),
              "window_days": INT, "significance": NUM,
              "highlighted": described(BOOL, "Clustering is significant, as the UI highlights it"),
              "where": described(arr(obj({
                  "sale_id": INT, "key": STR, "neighborhood": HOOD_REF,
                  "ratio": described(NUM, "This sale's ratio against its neighborhood's median (1 = at the median)"),
                  "nearby_ratio": described(NUM, "The same for the sales around it, averaged: above 1 means its "
                                                 "surroundings are over-valued against the neighborhood")})),
                  f"Only when highlighted: the {WHERE_LISTED} sales whose surroundings run highest, then the "
                  f"{WHERE_LISTED} lowest")})
def get_spatial_clustering(ctx: Context, arguments: dict) -> dict:
    session, model = ctx.session, ctx.session.neighborhoods
    index, indices = _one_or_several(ctx, arguments)
    mask = np.isin(model.assignment, indices)
    if index is None and session.dataset.sales is not None:
        vacant = len(sales_in_scope(session.sale_flags, session.dataset.sales, mask).vacant_sales)
        if vacant > MAX_SPATIAL_SALES:
            raise ToolError(f"These neighborhoods have {vacant:,} vacant sales, and the test compares every sale "
                            f"with every other: it takes at most {MAX_SPATIAL_SALES:,}. Name fewer neighborhoods.")
    test = residual_autocorrelation(session, mask, by_neighborhood=index is None)
    result = {"scope": _ref(ctx, index), "neighborhoods": len(indices)} | serialize.spatial(test)
    where = []
    if result["highlighted"]:
        ranked = [i for i in np.argsort(-test.lag) if np.isfinite(test.lag[i])]
        ends = ranked[:WHERE_LISTED] + [i for i in ranked[::-1][:WHERE_LISTED] if i not in ranked[:WHERE_LISTED]]
        parcel = session.dataset.sales["parcel"].to_numpy()
        for i in ends:
            sold = int(parcel[test.sale[i]])
            where.append({"sale_id": int(test.sale[i]), "key": str(session.layer.keys[sold]),
                          "neighborhood": _ref(ctx, int(model.assignment[sold])),
                          "ratio": round(float(np.exp(test.residual[i])), 4),
                          "nearby_ratio": round(float(np.exp(test.lag[i])), 4)})
    return result | {"where": where}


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
    "id": INT, "name": STR, "parcels": INT, "unit": N_STR, "rate": N_NUM,
    "rate_model": described(STR, "Present, as \"marginal\", when the table has a marginal rate table"),
    "adjustments": INT,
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
        row |= _not_flat(ctx.session.neighborhoods.neighborhoods[r.index].table)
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
          "vacant_only": described(BOOL, "Count only vacant sales where sales are counted (default false: all "
                                         "usable sales)"),
          "pairs": described({"type": "string", "enum": ["all", "within_group"]},
                             "Which pairs to give an effect size for. within_group (the default when comparing "
                             "sales with parcels): each group's sales against its own parcels only. all: every "
                             "pair"),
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

    vacant_only = bool(arguments.get("vacant_only"))
    if vacant_only and population == cmp.PARCELS:
        raise ToolError(f"vacant_only applies to sales: use population \"{cmp.SALES}\" or \"{cmp.BOTH}\".")
    pairs = _choice(arguments, "pairs", ("all", "within_group"), "within_group" if population == cmp.BOTH else "all")
    if pairs == "within_group" and population != cmp.BOTH:
        raise ToolError(f"pairs \"within_group\" compares a group's sales with its parcels: it needs population "
                        f"\"{cmp.BOTH}\".")
    result = cmp.compare(session, attribute, selections, population, bool(arguments.get("log")), vacant_only)
    if pairs == "within_group":
        result.effects = [e for e in result.effects if result.groups[e.a].key == result.groups[e.b].key]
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

IMPLAUSIBLE_RATIO = 10.0  # a group whose roll building value is this many times its cost (or its inverse)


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
      "(leakage). The filters choose which groups are listed (with group_by session), each with its rank in the "
      "county; the statistics are always county-wide. Needs roll building value and depreciated cost mapped, "
      "and only means something if that cost is location-free. groups lists neighborhoods by building-to-cost "
      "ratio, highest first: where land is most "
      "likely under-booked.",
      arguments={
          "group_by": described({"type": "string", "enum": [IMPORTED, "session"]},
                                "imported: the roll's own neighborhood codes (default when mapped). session: the "
                                "neighborhoods drawn in this session"),
          "unit": described(STR, "Unit of measure for land per unit (default: the first mapped unit, else Lot)"),
          **NEIGHBORHOOD_FILTERS, **page_arguments()},
      result={
          "problem": described(N_STR, "Why nothing could be measured"),
          "group_by": STR, "unit": STR, "improved_parcels": INT, "excluded_groups": INT, "excluded_parcels": INT,
          "median_building_to_cost": N_NUM,
          "building": VARIANCE, "roll_land": VARIANCE, "session_land": VARIANCE,
          "building_highlighted": described(BOOL, "More than a small effect: location value is likely in buildings"),
          "leakage": described(N_NUM, "Building omega2 ÷ roll land omega2"),
          "leakage_highlighted": BOOL,
          "groups_in_county": described(INT, "Groups measured; the statistics above are over all of them"),
          "groups_total": described(INT, "Groups after the filters"), "offset": INT,
          "groups": arr(obj({"name": STR, "neighborhood": described(N_INT, "Its id, when group_by is session"),
                             "rank": described(INT, "Its place in the county, 1 = highest building-to-cost"),
                             "improved_parcels": INT, "building_to_cost": NUM,
                             "suspect": described(BOOL, f"Building value at {IMPLAUSIBLE_RATIO:g} times cost or "
                                                        f"more, or a {IMPLAUSIBLE_RATIO:g}th or less: more likely "
                                                        "a data problem than a market finding. Check before "
                                                        "drawing conclusions from it"),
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
    rank = {id(g): position for position, g in enumerate(r.groups, 1)}
    listed = r.groups
    filtering = [name for name in NEIGHBORHOOD_FILTERS if arguments.get(name) is not None]
    if filtering and group_by == IMPORTED:
        if filtering != ["name_contains"]:
            raise ToolError("within, has_table and parcel_filter choose among the session's neighborhoods: use "
                            "group_by \"session\" with them. The imported codes can be filtered with "
                            "name_contains.")
        text = str(arguments["name_contains"]).lower()
        listed = [g for g in listed if text in g.name.lower()]
    elif filtering:
        kept = set(_filter_neighborhoods(ctx, arguments)[0])
        listed = [g for g in listed if g.key in kept]
    return {
        "problem": r.problem, "group_by": group_by, "unit": r.unit, "improved_parcels": r.n_improved,
        "excluded_groups": r.excluded_groups, "excluded_parcels": r.excluded_parcels,
        "median_building_to_cost": r.median_ratio,
        "building": _variance(r.building), "roll_land": _variance(r.roll_land), "session_land": _variance(r.app_land),
        "building_highlighted": r.building is not None and r.building.omega2 >= MEDIUM,
        "leakage": r.leakage, "leakage_highlighted": r.leakage is not None and r.leakage >= LEAKAGE_FLAG,
        "groups_in_county": len(r.groups), "groups_total": len(listed), "offset": offset,
        "groups": [{"name": g.name, "neighborhood": g.key if group_by != IMPORTED else None, "rank": rank[id(g)],
                    "improved_parcels": g.n, "building_to_cost": g.building_ratio,
                    "suspect": not 1 / IMPLAUSIBLE_RATIO < g.building_ratio < IMPLAUSIBLE_RATIO,
                    "roll_land_per_unit": g.roll_land_per_unit, "session_land_per_unit": g.app_land_per_unit}
                   for g in listed[offset:offset + limit]],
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


def _extra_fields(ctx: Context, wanted) -> list[tuple[str, np.ndarray]]:
    """(label, value per parcel) for the fields a row tool was asked to add."""
    dataset = ctx.session.dataset
    wanted = wanted or []
    if not isinstance(wanted, list) or len(wanted) > MAX_FIELDS:
        raise ToolError(f"fields must be a list of at most {MAX_FIELDS} fields")
    options = _all_field_options(dataset)
    keys = [_field(ctx, f, options) for f in wanted]
    return [(dataset.field_label(key), dataset.characteristic(key)) for key in keys]


def _sale_rows(ctx: Context, sale_ids: np.ndarray, columns: dict | None = None,
               extra: list[tuple[str, np.ndarray]] | None = None) -> list[dict]:
    session, dataset = ctx.session, ctx.session.dataset
    c = columns or _sale_columns(ctx)
    roll = roll_land_values(dataset)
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
        if roll is not None:
            rows[-1]["roll_land_value"] = roll[parcel]
        if extra:
            rows[-1]["fields"] = {label: values[parcel] for label, values in extra}
    return rows


def _select_sales(ctx: Context, arguments: dict, c: dict, flag_argument: str = "flag") -> np.ndarray:
    """Mask of the sales that the selection arguments keep: neighborhood, parcel, filter, type,
    current flag, over_price and date range. Shared by query_sales and flag_sales."""
    session, dataset = ctx.session, ctx.session.dataset
    kind = _choice(arguments, "type", ("all", "vacant", "improved"), "all")
    flag = _choice(arguments, flag_argument, ("any", *FLAG_NAMES.values()), "any")
    scope = np.ones(session.layer.n_parcels, dtype=bool)
    if arguments.get("neighborhood") is not None:
        scope = _members(ctx, _neighborhood(ctx, arguments["neighborhood"]), bool(arguments.get("include_children")))
    if arguments.get("parcel") is not None:
        only = np.zeros(session.layer.n_parcels, dtype=bool)
        only[_parcel_index(ctx, arguments["parcel"])] = True
        scope = scope & only
    if arguments.get("filter") is not None:
        chosen = validate.parcel_filter(dataset, arguments["filter"])
        inside = np.flatnonzero(scope)
        scope = np.zeros_like(scope)
        scope[inside[chosen.mask(inside, dataset.characteristic)]] = True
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
    return keep


@tool("query_sales",
      "Sales rows (the app's sales pane): price, date, type, flag, land value and ratios, price per unit, the "
      "roll's land value, and any fields of the sold parcel you ask for. Filter by neighborhood, a parcel filter "
      "(the sales of a place), type, flag, parcel, date range, or to the usable sales whose land value exceeds "
      "the sale price; sort by date to see how ratios run over time (summarize_sales does that by period in one "
      "call). sale_id is what flag_sales takes. "
      "Disqualified sales are listed but are left out of every metric.",
      arguments={
          "neighborhood": HOOD,
          "include_children": described(BOOL, "Also sales in its sub-neighborhoods (default false, matching the "
                                              "neighborhood's metrics)"),
          "type": {"type": "string", "enum": ["all", "vacant", "improved"]},
          "flag": {"type": "string", "enum": ["any", *FLAG_NAMES.values()]},
          "over_price": described(BOOL, "Only usable sales whose land value exceeds the sale price"),
          "parcel": described(STR, "Only sales of this parcel key"),
          "filter": a_filter(f"Only sales of parcels matching this. {FILTER_FORMAT}"),
          **DATE_ARGUMENTS,
          "fields": described(arr(STR), f"Fields of the sold parcel to add to each row, by key or label (at most "
                                        f"{MAX_FIELDS})"),
          "sort_by": described({"type": "string", "enum": list(SALE_SORTS)}, "Default sale_id; missing values last"),
          "descending": BOOL,
          **page_arguments()},
      result={"total": INT, "offset": INT, "sales": arr(SALE_ROW)}, rows="sales")
def query_sales(ctx: Context, arguments: dict) -> dict:
    dataset = ctx.session.dataset
    limit, offset = _page(arguments)
    sort_by = _choice(arguments, "sort_by", SALE_SORTS, "sale_id")
    extra = _extra_fields(ctx, arguments.get("fields"))
    if dataset.sales is None:
        return {"total": 0, "offset": offset, "sales": []}
    c = _sale_columns(ctx)
    chosen = np.flatnonzero(_select_sales(ctx, arguments, c))
    if sort_by != "sale_id":
        values = c[sort_by][chosen]
        missing = np.array([v is None for v in values]) if values.dtype == object else ~np.isfinite(values)
        order = np.argsort(values[~missing], kind="stable")
        if arguments.get("descending"):
            order = order[::-1]
        chosen = np.concatenate([chosen[~missing][order], chosen[missing]])
    elif arguments.get("descending"):
        chosen = chosen[::-1]
    return {"total": len(chosen), "offset": offset,
            "sales": _sale_rows(ctx, chosen[offset:offset + limit], c, extra)}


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
                                 "previous_roll": described(N_HEADLINE, "The previous roll's ratio study on the "
                                                                        "group's vacant sales; null when not "
                                                                        "mapped"),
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
            previous = serialize.headline(ratio_study(v_roll[priced], price[v_all][priced]))
        roll_medians.append(previous)
    order = _order_groups(arguments, groups, [s.median for s in studies])
    rows = []
    for g in order[offset:offset + limit]:
        row = {"group": groups.labels[g], "sales": len(members[g]), "vacant": serialize.headline(studies[g]),
               "improved": improved[g], "previous_roll": roll_medians[g],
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
          "warnings": WARNINGS,
      })
def preview_land_table(ctx: Context, arguments: dict) -> dict:
    session, model = ctx.session, ctx.session.neighborhoods
    index = _neighborhood(ctx, arguments["neighborhood"])
    blank = dict.fromkeys(("same_as_applied", "table", "land_values", "applied_land_values", "metrics",
                           "applied_metrics")) | {"warnings": []}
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
        "warnings": _table_warnings(ctx, table),
    }


TEMPLATE_SCHEMA = described(obj({
    "unit": TABLE_SCHEMA["properties"]["unit"],
    "rate": TABLE_SCHEMA["properties"]["rate"],
    "adjustments": arr(ADJUSTMENT_SCHEMA),
}, ["unit"]), "A land table whose rate may be left out")
TEMPLATE_FORMAT = "A land table whose rate may be left out, in the format preview_land_tables' tables spell out"
SOLVED = obj({
    "rate": described(N_NUM, "Flat rate: the rate that puts this market's median ratio on the target; null when "
                             "none does (see problem)"),
    "scale": described(N_NUM, "Marginal rate table: the factor on the curve that does the same (send it as an "
                              "edit's scale)"),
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
      "to solve for; the default is the applied table. A flat rate in it is ignored and the rate solved. A "
      "marginal rate table in it keeps its shape, and what is solved is its level: the scale to multiply every "
      "rate and the intercept by.",
      arguments={"neighborhood": HOOD,
                 "table": brief(TEMPLATE_SCHEMA, "The unit and adjustments to solve the rate for (default: the "
                                                 f"applied table's). {TEMPLATE_FORMAT}"),
                 "target": described(NUM, "The median ratio to aim for (default 1.0)")},
      required=["neighborhood"],
      result={"scope": HOOD_REF, "unit": STR, "adjustments": INT, "target": NUM,
              "solves": described({"type": "string", "enum": ["rate", "scale"]},
                                  "rate for a flat rate; scale for a marginal rate table"),
              "current_rate": described(N_NUM, "The applied table's flat rate, when it has the same unit"),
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

    marginal = isinstance(table.rate, MarginalRate)

    def market(solution: RateSolution) -> dict:
        at_rate = None
        if solution.rate is not None:
            rate = table.rate.scaled(solution.rate) if marginal else FlatRate(solution.rate)
            candidate = LandTable(table.unit, rate, table.adjustments)
            land = session.land_values.copy()
            land[parcels] = session.values_for(index, candidate)[1]
            at_rate = {"vacant": serialize.headline(ratio_studies(session, mask, land)[0]),
                       "improved": _improved(improved_land_ratios(session, mask, land))}
        return {"rate": None if marginal else solution.rate, "scale": solution.rate if marginal else None,
                "sales": solution.n, "few_sales": solution.n < MIN_SALES, "problem": solution.problem,
                "at_this_rate": at_rate}

    on_vacant, on_improved = run_solve_rate(session, index, table, float(target))
    notes = []
    for name, solution in (("vacant", on_vacant), ("improved", on_improved)):
        if solution.rate is not None and solution.n < MIN_SALES:
            notes.append(f"Only {solution.n} {name} sale{'s' if solution.n != 1 else ''}: this rate is not "
                         "supported by them alone. Look at the level of the wider area (pooled_ratio_study or "
                         "solve_rate on similar neighborhoods, list_neighborhood_metrics for their rates) and "
                         "say what the rate you choose rests on.")
    if on_vacant.rate and on_improved.rate:
        low, high = sorted((on_vacant.rate, on_improved.rate))
        if high > 1.25 * low:
            what = "times the curve" if marginal else "per unit"
            notes.append(f"The two markets disagree: {on_vacant.rate:,.4g} {what} on vacant sales, "
                         f"{on_improved.rate:,.4g} on improved sales. Which represents this neighborhood is a "
                         "judgment for the appraiser; don't average them without a reason.")
    return {"scope": _ref(ctx, index), "unit": table.unit, "adjustments": len(table.adjustments),
            "target": float(target), "solves": "scale" if marginal else "rate",
            "current_rate": getattr(applied.rate, "rate", None) if applied and applied.unit == table.unit else None,
            "vacant": market(on_vacant), "improved": market(on_improved), "notes": notes}


FIT = obj({
    "problem": described(N_STR, "Why there is no fit"),
    "points": described(INT, "Sales (or, for the roll, parcels) the fit rests on"),
    "left_out": described(INT, "Points trimmed as outliers"),
    "rate": described(N_OBJ, "The fitted marginal rate table, ready to be a land table's rate"),
    "cod": described(N_NUM, "How tightly the points follow the curve: the COD of curve ÷ evidence"),
    "flat_rate": described(N_NUM, "The one rate fitted to the same points"),
    "flat_cod": described(N_NUM, "The same COD under that one rate. Near cod: a curve buys nothing here"),
    "levels_total": INT,
    "levels": described(arr(obj({"id": INT, "points": INT, "scale": NUM})),
                        f"With several neighborhoods: each one's level against the shared curve, as the scale an "
                        f"edit takes (the first {MAX_LISTED}, most points first)"),
}, ["problem", "points"])


@tool("fit_size_curve",
      "The size curve the evidence traces out: a marginal rate table fitted to one neighborhood or to a set "
      "sharing one shape, separately for each market (vacant sales, improved sales' price less depreciated "
      "cost, and the previous roll's land values). Changes nothing. Each neighborhood's own adjustments are "
      "taken out of its points first. Rates in a fitted curve never rise with size, breakpoints sit at round "
      "sizes, and outliers are trimmed once. With several neighborhoods the result has a scale for each: its "
      "median level against the shared curve, so a batch can name the curve once and give each edit its scale. "
      "Those scales are plain medians with no pooling: on a handful of sales a scale is noise, so look at points "
      "and lean on the region. Compare cod with flat_cod to see whether a curve is worth having, compare the "
      "three markets with each other, and check any curve you use with preview_land_tables. Name the set with "
      "neighborhoods or the filters, as for pooled_ratio_study.",
      arguments={"neighborhoods": described(arr(INT), "Neighborhood ids"),
                 "include_children": described(BOOL, "With neighborhoods: also everything under each"),
                 **NEIGHBORHOOD_FILTERS,
                 "unit": described(STR, "The unit of measure to size parcels in (default: the one most of their "
                                        "land tables use). Not Lot"),
                 "breakpoints": described(INT, f"How many breakpoints to fit, 0 to {size_fit.MAX_BREAKPOINTS} "
                                               "(default 2)"),
                 "intercept": described(BOOL, "Also fit a value every parcel starts from (default false)"),
                 "market": described({"type": "string", "enum": list(size_fit.MARKETS)},
                                     "Fit only this market (default: all three)")},
      result={"neighborhoods": INT, "unit": STR, "breakpoints": INT,
              "vacant": FIT | {"type": ["object", "null"]}, "improved": FIT | {"type": ["object", "null"]},
              "roll": FIT | {"type": ["object", "null"]}, "notes": arr(STR)})
def fit_size_curve(ctx: Context, arguments: dict) -> dict:
    session, model = ctx.session, ctx.session.neighborhoods
    indices = _neighborhood_set(ctx, arguments)
    if not indices:
        raise ToolError("No neighborhoods match, so there is nothing to fit.")
    names = session.dataset.unit_names()
    if arguments.get("unit") is not None:
        unit = next((n for n in names if n.lower() == str(arguments["unit"]).strip().lower()), None)
        if unit is None:
            raise ToolError(f"unit must be one of: {', '.join(n for n in names if n != LOT)}")
    else:
        used = [model.neighborhoods[i].table.unit for i in indices if model.neighborhoods[i].table is not None]
        used = [u for u in used if u != LOT]
        unit = max(set(used), key=used.count) if used else next((n for n in names if n != LOT), None)
    if unit is None or unit == LOT:
        raise ToolError("A size curve needs a unit of measure with sizes: every parcel is 1 Lot. Give unit, one "
                        f"of: {', '.join(n for n in names if n != LOT) or '(none is mapped in this session)'}.")
    breakpoints = _integer(arguments.get("breakpoints", 2), "breakpoints")
    if not 0 <= breakpoints <= size_fit.MAX_BREAKPOINTS:
        raise ToolError(f"breakpoints must be from 0 to {size_fit.MAX_BREAKPOINTS}")
    markets = [_choice(arguments, "market", size_fit.MARKETS, "")] if arguments.get("market") else size_fit.MARKETS

    def report(market: str) -> dict:
        fit = size_fit.fit_market(session, indices, unit, market, breakpoints, bool(arguments.get("intercept")))
        if isinstance(fit, str):
            return {"problem": fit, "points": 0, "left_out": 0, "rate": None, "cod": None, "flat_rate": None,
                    "flat_cod": None, "levels_total": 0, "levels": []}
        levels = sorted(fit.levels, key=lambda g: fit.counts[g], reverse=True) if len(indices) > 1 else []
        return {"problem": None, "points": fit.n, "left_out": fit.left_out, "rate": fit.rate.to_dict(),
                "cod": serialize.rounded(fit.cod, 2), "flat_rate": fit.flat_rate,
                "flat_cod": serialize.rounded(fit.flat_cod, 2), "levels_total": len(levels),
                "levels": [{"id": g, "points": fit.counts[g], "scale": round(fit.levels[g], 4)}
                           for g in levels[:MAX_LISTED]]}

    result = {market: report(market) if market in markets else None for market in size_fit.MARKETS}
    notes = []
    thin = {market: sum(level["points"] < MIN_SALES for level in fit["levels"])
            for market, fit in result.items() if fit and fit["levels"]}
    for market, count in thin.items():
        if count:
            notes.append(f"{market}: {count} of the listed neighborhoods have fewer than {MIN_SALES} points. "
                         "Their scales are not supported by their own evidence: use the region's level for them, "
                         "or say what you rest theirs on.")
    return {"neighborhoods": len(indices), "unit": unit, "breakpoints": breakpoints} | result | {"notes": notes}


def _k(value: float) -> float | None:
    """A k for a result: None for "the anchor only" (infinity, which JSON can't hold)."""
    return None if value != value or value == float("inf") else value


MARKET_LEVEL = obj({
    "sales": INT, "own": described(N_NUM, "The level its own sales give; null without sales"),
    "anchor": described(NUM, "What it leans on"), "weight": described(NUM, "On its own sales, 0 to 1"),
    "level": described(NUM, "The proposal: a rate when solves is rate, a scale when it is scale"),
    "margin": described(N_NUM, "Roughly how far off the level could be, as a fraction of it (0.06: within about "
                               "6%). Narrower with more sales, with sales that agree, and with sales that are a "
                               "large share of the neighborhood's parcels in this market. Approximate"),
}, nullable=True)
LEVEL_SUMMARY = obj({
    "problem": described(N_STR, "Why nothing is proposed for this market"),
    "sales": INT,
    "anchor": described(N_STR, "roll: where the roll had each neighborhood, moved by shift. region: the set's "
                               "own level, where no roll land value is mapped"),
    "shift": described(N_NUM, "With the roll as anchor: the market's level ÷ the roll's, across the set"),
    "anchor_margin": described(N_NUM, "The margin of a neighborhood with only its anchor to go on"),
    "k": described(N_NUM, "The sales at which a neighborhood's own sales weigh as much as its anchor. null: "
                          "the anchor only"),
    "k_chosen_by": described(N_STR, "leave_one_out, or given"),
    "k_table": described(arr(obj({
        "k": described(N_NUM, "0: sales only. null: the anchor only"),
        "leave_one_out_cod": N_NUM, "leave_one_out_median": N_NUM,
        "in_sample_cod": N_NUM, "in_sample_median": N_NUM})),
        "Each candidate k scored by predicting every sale from a level worked out without it. in_sample "
        "flatters, because each sale helped set its own level; judge by leave_one_out"),
}, ["problem", "sales"])


@tool("propose_levels",
      "A level for each of a set of neighborhoods that share a structure: the regional step between a shape "
      "and a batch of tables. Changes nothing, and proposes; you state the rates you apply. A neighborhood's "
      "level blends two estimates: its own sales, and an anchor, which is where the previous roll had it, "
      "moved by how far the market has shifted from the roll across the set. The weight on its own sales is "
      "n ÷ (n + k) for its n sales. k is not a guess: each candidate is scored by leave-one-out (every sale "
      "predicted from a level worked out without it) and the best is used; k_table shows them all, so you can "
      "see whether leaning on the anchor helps here and pass another k. Vacant and improved sales get separate "
      "proposals and are never blended: which to follow, or what lies between, is a call to make with the "
      "appraiser for the place in question. With table, every neighborhood is levelled under that structure; "
      "without, each under its own applied table. A flat rate is proposed as a rate; a marginal rate table "
      "keeps its shape and is proposed as a scale. Feed the levels to preview_land_tables as each edit's rate "
      "or scale. Each level has a margin: judge how far to trust one by that, not by a count of sales. "
      "Where the roll booked land low (see split_check), the roll is a poor anchor: say so.",
      arguments={"neighborhoods": described(arr(INT), "Neighborhood ids"),
                 "include_children": described(BOOL, "With neighborhoods: also everything under each"),
                 **NEIGHBORHOOD_FILTERS,
                 "table": brief(TEMPLATE_SCHEMA, "The structure to level every neighborhood under (default: each "
                                                 f"one's own applied table). A flat rate in it is ignored. "
                                                 f"{TEMPLATE_FORMAT}"),
                 "k": described(NUM, "Fix k in place of letting leave-one-out choose: 0 for sales only, a very "
                                     "large number for the anchor only"),
                 "anchor": described({"type": "string", "enum": [levels.ROLL, levels.REGION]},
                                     "What thin neighborhoods lean on (default roll, where roll land is mapped)"),
                 **page_arguments()},
      result={"vacant": LEVEL_SUMMARY, "improved": LEVEL_SUMMARY,
              "not_levelled": described(INT, "Neighborhoods left out for having no land table to level"),
              "total": INT, "offset": INT,
              "neighborhoods": arr(obj({
                  "id": INT, "name": STR, "solves": described(STR, "rate or scale"),
                  "current": described(N_NUM, "Its applied flat rate (or 1, its curve as it stands)"),
                  "roll": described(N_NUM, "The level the roll had it at, in the same terms"),
                  "vacant": MARKET_LEVEL, "improved": MARKET_LEVEL}, ["id", "name", "solves"])),
              "notes": arr(STR)},
      rows="neighborhoods")
def propose_levels(ctx: Context, arguments: dict) -> dict:
    session, model = ctx.session, ctx.session.neighborhoods
    limit, offset = _page(arguments)
    indices = _neighborhood_set(ctx, arguments)
    if not indices:
        raise ToolError("No neighborhoods match, so there is nothing to level.")
    given = validate.template(session.dataset, arguments["table"])[0] if "table" in arguments else None
    k = arguments.get("k")
    if k is not None and (isinstance(k, bool) or not isinstance(k, (int, float)) or not k >= 0):
        raise ToolError("k must be a number, 0 or more")
    anchor = _choice(arguments, "anchor", (levels.ROLL, levels.REGION), levels.ROLL)

    def structure(neighborhood: int) -> LandTable | None:
        """The table at level 1: a flat rate becomes 1, so its level is the rate; a curve stays as it is."""
        table = given if given is not None else model.neighborhoods[neighborhood].table
        return None if table is None else levels.at_level_one(table)

    found = {market: levels.propose_levels(session, indices, market, structure, k, anchor)
             for market in (levels.VACANT, levels.IMPROVED)}

    def summary(p: levels.LevelProposal) -> dict:
        return {"problem": p.problem, "sales": p.n, "anchor": p.anchor if p.problem is None else None,
                "shift": serialize.rounded(p.shift, 4), "anchor_margin": serialize.rounded(p.anchor_margin, 3),
                "k": _k(p.k) if p.problem is None else None,
                "k_chosen_by": None if p.problem else "given" if p.k_given else "leave_one_out",
                "k_table": [{"k": _k(s.k), "leave_one_out_cod": serialize.rounded(s.loo_cod, 2),
                             "leave_one_out_median": serialize.rounded(s.loo_median, 4),
                             "in_sample_cod": serialize.rounded(s.cod, 2),
                             "in_sample_median": serialize.rounded(s.median, 4)} for s in p.scores]}

    by_market = {market: {level.neighborhood: level for level in p.levels} for market, p in found.items()}
    levelled = [n for n in indices if structure(n) is not None]
    rows = []
    for n in levelled[offset:offset + limit]:
        applied = model.neighborhoods[n].table
        marginal = isinstance(structure(n).rate, MarginalRate)
        row = {"id": n, "name": model.neighborhoods[n].name, "solves": "scale" if marginal else "rate",
               "current": 1.0 if marginal and given is None else getattr(applied.rate, "rate", None)
               if applied is not None and given is None else None, "roll": None}
        for market in (levels.VACANT, levels.IMPROVED):
            level = by_market[market].get(n)
            row[market] = None if level is None else {
                "sales": level.n, "own": serialize.rounded(level.own, 4), "anchor": round(level.anchor, 4),
                "weight": round(level.weight, 3), "level": round(level.level, 4),
                "margin": serialize.rounded(level.margin, 3)}
            if level is not None and level.roll is not None:
                row["roll"] = round(level.roll, 4)
        rows.append(row)
    notes = []
    for market, p in found.items():
        chosen = p.score()
        if p.problem is None and chosen is not None and chosen.loo_cod is not None and chosen.cod is not None \
                and chosen.loo_cod > 1.5 * chosen.cod + 2:
            notes.append(f"{market}: predicting held-out sales scatters much more than the in-sample figure "
                         f"(COD {chosen.loo_cod:.1f} against {chosen.cod:.1f}). The levels are tuned to few sales: "
                         "treat them as weaker than they look.")
    if all(p.problem is None for p in found.values()):
        notes.append("Two markets, two sets of levels. Neither is the answer by default: choose with the "
                     "appraiser, place by place.")
    return {"vacant": summary(found[levels.VACANT]), "improved": summary(found[levels.IMPROVED]),
            "not_levelled": len(indices) - len(levelled), "total": len(levelled), "offset": offset,
            "neighborhoods": rows, "notes": notes}


@tool("replicate_roll",
      "What the previous roll did, as far as a unit and a size curve can say: for each unit of measure, the "
      "one rate and the marginal rate table that come closest to the roll's land values over one neighborhood "
      "or a set sharing a shape, best first. Changes nothing. Use it for the roll's benchmark before changing "
      "anything: which unit it valued by, how its value fell off with size, and how tightly (cod) it followed "
      "that. It takes out no adjustments and looks for none, because any field tied to location would pass for "
      "one; the scatter left over is where the roll's own adjustments and judgments live. A curve that "
      "reproduces the roll is a description of the roll, not a recommendation.",
      arguments={"neighborhoods": described(arr(INT), "Neighborhood ids"),
                 "include_children": described(BOOL, "With neighborhoods: also everything under each"),
                 **NEIGHBORHOOD_FILTERS,
                 "breakpoints": described(INT, f"Breakpoints to fit in each unit's curve, 0 to "
                                               f"{size_fit.MAX_BREAKPOINTS} (default 2)")},
      result={"neighborhoods": INT,
              "problem": described(N_STR, "Why there is nothing to say"),
              "best_unit": described(N_STR, "The unit that reproduces the roll most closely, among units on "
                                            f"at least {MIN_UNIT_COVERAGE:.0%} of the parcels (units on fewer "
                                            "are listed last)"),
              "units": arr(obj({
                  "unit": STR, "parcels": INT, "problem": N_STR,
                  "parcel_coverage": described(N_NUM, "Share of the neighborhoods' parcels with a value above "
                                                      "zero in this unit"),
                  "cod": described(N_NUM, "How closely this unit reproduces the roll: the better of its curve "
                                          "and its one rate"),
                  "flat_rate": N_NUM, "flat_cod": N_NUM,
                  "rate": described(N_OBJ, "The marginal rate table nearest the roll, ready to be a table's "
                                           "rate; null for Lot"),
                  "curve_cod": N_NUM, "left_out": INT}, ["unit", "parcels"]))})
def replicate_roll(ctx: Context, arguments: dict) -> dict:
    session = ctx.session
    indices = _neighborhood_set(ctx, arguments)
    if not indices:
        raise ToolError("No neighborhoods match, so there is nothing to describe.")
    breakpoints = _integer(arguments.get("breakpoints", 2), "breakpoints")
    if not 0 <= breakpoints <= size_fit.MAX_BREAKPOINTS:
        raise ToolError(f"breakpoints must be from 0 to {size_fit.MAX_BREAKPOINTS}")
    found = size_fit.replicate_roll(session, indices, breakpoints)
    if not found:
        return {"neighborhoods": len(indices), "best_unit": None, "units": [],
                "problem": "No previous roll land value is mapped in this session."}
    best = found[0] if found[0].cod is not None else None
    return {"neighborhoods": len(indices), "problem": None, "best_unit": best.unit if best else None, "units": [{
        "unit": r.unit, "parcels": r.n, "parcel_coverage": serialize.rounded(r.coverage, 3),
        "problem": r.problem if r.fit is None and r.flat_cod is None else None,
        "cod": serialize.rounded(r.cod, 2), "flat_rate": r.flat_rate, "flat_cod": serialize.rounded(r.flat_cod, 2),
        "rate": r.fit.rate.to_dict() if r.fit is not None else None,
        "curve_cod": serialize.rounded(r.fit.cod, 2) if r.fit is not None else None,
        "left_out": r.fit.left_out if r.fit is not None else 0} for r in found]}


# Many neighborhoods at once. Tables are named once and then assigned, each neighborhood with
# its own rate: as small as a template when neighborhoods share adjustments, as plain as a list
# when they don't. The same arguments preview a batch (below) and apply it (under Editing).

MAX_BATCH = 500
MOST_MOVED, MAX_NOTABLE = 10, 50
BATCH_ARGUMENTS = {
    "tables": described({"type": "object", "additionalProperties": TEMPLATE_SCHEMA},
                        "Land tables by a name of your choosing, each written once. A table's rate may be left "
                        "out when every edit that uses it gives its own"),
    "edits": described(arr(obj({
        "neighborhood": HOOD,
        "name": NAME_CHECK,
        "table": described(N_STR, "The name of one of tables, or null to remove this neighborhood's land table. "
                                  "Leave table out altogether to keep the table the neighborhood has and change "
                                  "only its rate"),
        "rate": described(NUM, "This neighborhood's flat rate, in dollars per unit (default: the named table's "
                               "own)"),
        "scale": described(NUM, "In place of rate: a factor on the table's rate. This is how a neighborhood gets "
                                "its level under a marginal rate table: every rate and the intercept times scale"),
    }, ["neighborhood"])), f"One per neighborhood, at most {MAX_BATCH}"),
    "show": described({"type": "string", "enum": ["notable", "all"]},
                      f"Which neighborhoods the result lists. notable (default): those with a statistic out of "
                      f"range and the {MOST_MOVED} whose median moved most, worst first, at most {MAX_NOTABLE}. "
                      "all: every one, in the order sent"),
}
BATCH_ROW = obj({"id": INT, "name": STR, "changed": described(BOOL, "false when it already had exactly this "
                                                                    "table"),
                 "parcels": INT, "table_hash": N_STR,
                 "median_before": described(N_NUM, "Its median ratio under the table it had"),
                 **HEADLINE}, ["id", "name", "changed"])
BATCH_RESULT = {
    "edits": INT, "changed": described(INT, "Neighborhoods whose table differs from what they had"),
    "without_sales": described(INT, "Neighborhoods in the batch with no vacant sale to judge their table by"),
    "listed": described(STR, "notable or all: which neighborhoods are listed below"),
    "not_listed": described(INT, "Neighborhoods in the batch left out of the list (nothing out of range)"),
    "pooled": described(obj({"before": RATIO, "after": RATIO}, nullable=True),
                        "One ratio study over all the batch's neighborhoods, before and after"),
    "warnings": WARNINGS,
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
        return [], [*errors, "edits must list at least one {\"neighborhood\", \"table\" or \"rate\"}"]
    if len(listed) > MAX_BATCH:
        return [], [*errors, f"A batch holds at most {MAX_BATCH} edits (got {len(listed)}): split it into several"]
    edits: list[tuple[int, LandTable | None]] = []
    seen: set[int] = set()
    for position, entry in enumerate(listed, 1):
        where = f"Edit {position}"
        if not isinstance(entry, dict) or "neighborhood" not in entry:
            errors.append(f"{where} must be an object with \"neighborhood\" and \"table\" or \"rate\"")
            continue
        unknown = sorted(set(entry) - {"neighborhood", "name", "table", "rate", "scale"})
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
        problem = _check_name(ctx, index, entry.get("name"))
        if problem:
            errors.append(f"{where}: {problem}")
            continue
        rate, scale = entry.get("rate"), entry.get("scale")
        if rate is not None and (isinstance(rate, bool) or not isinstance(rate, (int, float))
                                 or not np.isfinite(rate) or rate < 0):
            errors.append(f"{where}: rate must be a number, 0 or more (dollars per unit)")
            continue
        if scale is not None and (isinstance(scale, bool) or not isinstance(scale, (int, float))
                                  or not np.isfinite(scale) or scale <= 0):
            errors.append(f"{where}: scale must be a number above 0 (1 leaves the rate as it is)")
            continue
        if rate is not None and scale is not None:
            errors.append(f"{where}: give rate or scale, not both")
            continue
        if "table" not in entry:  # keep its table, change its rate
            current = model.neighborhoods[index].table
            if rate is None and scale is None:
                errors.append(f"{where}: nothing to change. Give table (a name, or null), or a rate or scale to "
                              "keep its table with")
            elif current is None:
                errors.append(f"{where}: it has no land table to keep, so a rate alone is not enough. Name one of "
                              "tables")
            elif scale is not None:
                edits.append((index, LandTable(current.unit, current.rate.scaled(scale), current.adjustments)))
            elif not isinstance(current.rate, FlatRate):
                errors.append(f"{where}: its land table has a {current.rate.type} rate, which a single rate would "
                              "replace. Give scale to move its level and keep its shape, or name a table")
            else:
                edits.append((index, LandTable(current.unit, FlatRate(float(rate)), current.adjustments)))
            continue
        table_name = entry["table"]
        if table_name is None:
            if rate is not None or scale is not None:
                errors.append(f"{where}: a rate needs a table (table is null, which removes the land table)")
            edits.append((index, None))
            continue
        if not isinstance(table_name, str) or table_name not in named:
            errors.append(f"{where}: table must be the name of one of tables ({', '.join(named) or 'none given'}) "
                          f"or null, not {table_name!r}")
            continue
        if table_name not in templates:
            continue  # that table's own problems are already listed
        template, has_rate = templates[table_name]
        if rate is None and not has_rate:
            errors.append(f"{where}: no rate. Table \"{table_name}\" has none, so give this edit one"
                          + (" (a scale needs a rate to multiply)" if scale is not None else ""))
        elif scale is not None:
            edits.append((index, LandTable(template.unit, template.rate.scaled(scale), template.adjustments)))
        elif rate is None:
            edits.append((index, template))
        elif has_rate and not isinstance(template.rate, FlatRate):
            errors.append(f"{where}: table \"{table_name}\" has a {template.rate.type} rate, which a single rate "
                          "would replace. Give scale to set this neighborhood's level")
        else:
            edits.append((index, LandTable(template.unit, FlatRate(float(rate)), template.adjustments)))
    return edits, errors


def _batch_report(ctx: Context, edits: list[tuple[int, LandTable | None]], before: np.ndarray, after: np.ndarray,
                  changed: set[int], show: str) -> dict:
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
    listed = rows
    if show == "notable":
        def moved(row: dict) -> float:
            return -1.0 if None in (row["median"], row["median_before"]) else abs(row["median"] - row["median_before"])

        most = {row["id"] for row in sorted(rows, key=moved, reverse=True)[:MOST_MOVED] if moved(row) > 0}
        listed = [row for row in rows if row["flags"] or row["id"] in most]
        listed.sort(key=lambda row: (row["median"] is None, -abs((row["median"] or 1.0) - 1.0)))
        listed = listed[:MAX_NOTABLE]
    return {"edits": len(edits), "changed": len(changed),
            "without_sales": sum(now[index].n == 0 for index in indices),
            "listed": show, "not_listed": len(rows) - len(listed),
            "pooled": {"before": serialize.ratio_study(ratio_studies(session, mask, before)[0]),
                       "after": serialize.ratio_study(ratio_studies(session, mask, after)[0])},
            "warnings": list(dict.fromkeys(w for table in {id(t): t for _, t in edits}.values()
                                           for w in _table_warnings(ctx, table))),
            "neighborhoods": listed}


@tool("preview_land_tables",
      "Try land tables on many neighborhoods at once WITHOUT changing anything: the batch form of "
      "preview_land_table, taking the same tables and edits as set_land_tables. Name each table once under "
      "tables, then list the neighborhoods under edits, each with the table's name and its own rate. An edit "
      "with a rate (or a scale) and no table keeps the neighborhood's own table and changes only its rate: "
      "that is how to re-level a region. Returns one ratio study pooled over the batch, before and after, and "
      "a line for each "
      "neighborhood worth a look (its ratio study under the candidate, and its median before); show all lists "
      "every one. If anything in the batch is invalid, valid is false and errors lists every problem.",
      arguments=BATCH_ARGUMENTS, required=["edits"],
      result={"valid": BOOL, "errors": arr(STR), **BATCH_RESULT}, rows="neighborhoods")
def preview_land_tables(ctx: Context, arguments: dict) -> dict:
    session, model = ctx.session, ctx.session.neighborhoods
    show = _choice(arguments, "show", ("notable", "all"), "notable")
    edits, errors = _read_batch(ctx, arguments)
    if errors:
        return {"valid": False, "errors": errors, "edits": 0, "changed": 0, "without_sales": 0, "listed": show,
                "not_listed": 0, "pooled": None, "warnings": [], "neighborhoods": []}
    after = session.land_values.copy()
    for index, table in edits:
        parcels, values = session.values_for(index, table)
        after[parcels] = values
    changed = {index for index, table in edits if model.neighborhoods[index].table != table}
    return {"valid": True, "errors": []} | _batch_report(ctx, edits, session.land_values, after, changed, show)


def _market_signal(found) -> dict | None:
    return None if found is None else {"strength": round(found.strength, 3), "direction": found.direction,
                                       "sales": found.n}


MARKET_SIGNAL = obj({"strength": NUM, "direction": INT, "sales": INT}, nullable=True)


@tool("rank_adjustment_candidates",
      "Which adjustment next? Ranks fields by how strongly each tracks where a land table over- or under-values "
      "against the neighborhood's sales (the residual, ln(table land ÷ market land)). Vacant and improved sales "
      "are measured apart and each field has a strength in each: pooled, any building attribute would rank "
      "first just for telling the two kinds of sale apart. The list is sorted by the vacant strength, or the "
      "improved one where there are too few vacant sales (basis says which). A screening hint only: the "
      "association is marginal (fields overlap) and only as reliable as the sale count. For continuous fields "
      "strength is |Spearman rho| and direction says whether the table over-values (+1) or under-values (−1) as "
      "the field rises; for categorical fields strength is epsilon-squared over the categories with 3 or more "
      "sales. where says which category, or which side of a cut, the effect is in. Numeric fields that track "
      "each other almost exactly are one row (also names the others). With neighborhoods, a region is ranked "
      "as one, each neighborhood under its own applied table and with its own level taken out first, so what "
      "ranks is what explains the differences inside neighborhoods and not their being at different levels.",
      arguments={"neighborhood": HOOD, **A_SET,
                 "table": brief(TABLE_SCHEMA, "The table to measure residuals of (default: the applied table). "
                                              + TABLE_FORMAT),
                 "limit": described(INT, "Fields to return, strongest first (default 10)"),
                 "every_field": described(BOOL, "Also rank the fields categorised as building or other, which "
                                                "are left out by default (default false)")},
      result={"scope": described(N_HOOD_REF, "null for a set of neighborhoods"),
              "neighborhoods": described(INT, "How many were ranked together"), "note": N_STR, "total": INT,
              "left_out": described(INT, "Fields not ranked because they are categorised as describing the "
                                         "building, or as not a parcel attribute (see list_fields)"),
              "basis": described(N_STR, "The market the list is sorted by: vacant, or improved (price less "
                                        "depreciated cost) where vacant sales are too few"),
              "candidates": arr(obj({
                  "field": STR, "label": STR, "kind": STR, "measure": STR,
                  "strength": described(NUM, "In the basis market"), "direction": INT, "sales": INT,
                  "vacant": MARKET_SIGNAL, "improved": MARKET_SIGNAL,
                  "where": described(N_STR, "Where the effect is largest, in the basis market"),
                  "also": described(arr(STR), "Near-identical fields folded into this row")}))})
def rank_adjustment_candidates(ctx: Context, arguments: dict) -> dict:
    session = ctx.session
    index, indices = _one_or_several(ctx, arguments)
    limit, _ = _page(arguments, 10)
    left_out = frozenset() if arguments.get("every_field") else session.dataset.not_land_fields()
    if index is None:
        if "table" in arguments:
            raise ToolError("table is for one neighborhood. A set is ranked under each neighborhood's applied "
                            "table.")
        table = True  # each neighborhood's own
        signals = pooled_residual_signal(session, indices, left_out)
    else:
        table = _candidate_table(ctx, arguments, index)
        signals = residual_signal(session, np.flatnonzero(_members(ctx, index)), table, left_out)
    note = None
    if table is None:
        note = "This neighborhood has no land table, so there are no residuals to rank against."
    elif not signals:
        note = "Nothing to rank: it needs enough of the neighborhood's sales (with prices) to measure residuals."
    elif signals[0].basis != "vacant":
        note = ("Too few vacant sales here to rank on, so this is sorted by the improved sales (price less "
                "depreciated cost). Their residuals carry the cost side's errors: a field that describes the "
                "building may rank for that reason and not for the land.")
    return {"scope": _ref(ctx, index), "neighborhoods": len(indices), "note": note, "total": len(signals),
            "left_out": len(left_out), "basis": signals[0].basis if signals else None, "candidates": [{
                "field": s.field, "label": s.label, "kind": s.kind,
                "measure": "spearman_rho_abs" if s.kind == CONTINUOUS else "epsilon_squared",
                "strength": s.strength, "direction": s.direction, "sales": s.n,
                "vacant": _market_signal(s.vacant), "improved": _market_signal(s.improved),
                "where": describe_where(s) or None, "also": s.also} for s in signals[:limit]]}


@tool("suggest_adjustment_amount",
      "The app's own guess for an adjustment's amount (the adjustment dialog's Guess button), from the data. "
      "multiply: calibrates the matched parcels' per-unit table value to their sales' per-unit market value. "
      "add: a flat shift aligning the matched parcels' median land value with the rest of the neighborhood. "
      f"add with per: the best-fit slope of the table's dollar residual on the counted quantity (known-good sales "
      f"weigh {KNOWN_GOOD_WEIGHT:g}x). multiply and add with per rest on sales, so they answer twice, under vacant "
      "and under improved (price less depreciated cost): the two are often different markets, they are never "
      "blended, and amount is left null for you to choose between them with the appraiser. A multiply answer "
      "gives the matched sales' median ratio before and after. base_table is the land table WITHOUT the "
      "adjustment being sized. A starting point, not an answer: check it with preview_land_table.",
      arguments={
          "neighborhood": HOOD,
          "condition": a_filter(f"The parcels the adjustment would apply to. {FILTER_FORMAT}"),
          "kind": {"type": "string", "enum": [MULTIPLY, ADD]},
          "per": described(STR, "For a per-unit addition: the numeric field to count"),
          "above": described(NUM, "With per: count only the quantity above this threshold"),
          "base_table": brief(TABLE_SCHEMA, "The table without this adjustment (default: the applied table). "
                                            + TABLE_FORMAT)},
      required=["neighborhood", "condition", "kind"],
      result={"scope": HOOD_REF, "matched_parcels": INT,
              "amount": described(N_NUM, "The flat addition's guess. null for multiply and add with per, which "
                                         "answer under vacant and improved, and when there is nothing to base a "
                                         "guess on (see reason)"),
              "reason": N_STR, "basis": N_STR,
              "vacant": described(N_OBJ, "The answer the vacant sales support: amount, sales, and what it rests on"),
              "improved": described(N_OBJ, "The answer the improved sales support"),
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
              "basis": None, "vacant": None, "improved": None, "details": {}}
    choose = "Two markets, two answers: see vacant and improved, and choose with the appraiser."
    per = arguments.get("per")
    if per is not None:
        if kind != ADD:
            raise ToolError(f"Only an addition can be per unit: use kind \"{ADD}\" with per.")
        key = _field(ctx, per, _numeric_options(dataset), "per")
        above = arguments.get("above") or 0.0
        if not isinstance(above, (int, float)) or isinstance(above, bool) or above < 0:
            raise ToolError("above must be a number, 0 or more")
        name = dataset.field_label(key).lower()

        def slope(market: str) -> dict:
            fit = per_unit_fit(session, parcels[matched], base, key, float(above), market)
            if not isinstance(fit, PerUnitFit):
                return {"amount": None, "sales": 0, "problem": fit}
            return {"amount": fit.slope, "sales": fit.n, "problem": None, "known_good_sales": fit.n_known_good,
                    "r2": fit.r2, "intercept": fit.intercept, "typical_market_land": fit.typical_land,
                    "note": (f"The matched parcels also run about ${abs(fit.intercept):,.0f} "
                             f"{'low' if fit.intercept > 0 else 'high'} overall, apart from {name}: consider a "
                             "flat adjustment too.") if fit.large_intercept else None}

        return result | {
            "reason": choose, "basis": f"Best-fit slope of the table's dollar residual on {name}, in each market",
            "vacant": slope("vacant"), "improved": slope("improved"), "details": {"per": key, "above": above}}
    if kind == MULTIPLY:
        guess = guess_multiplier(session, parcels, base, matched)
        if isinstance(guess, str):
            return result | {"reason": guess}

        def calibrated(found) -> dict:
            return {"amount": found.amount, "sales": found.n, "problem": found.problem,
                    "market_per_unit": found.market_per_unit,
                    "median_ratio_before": serialize.rounded(found.ratio_before, 4),
                    "median_ratio_after": serialize.rounded(found.ratio_after, 4)}

        return result | {
            "reason": choose,
            "basis": f"Calibrates the matched parcels' table value of ${guess.table_per_unit:,.2f}/unit to each "
                     "market's value per unit",
            "vacant": calibrated(guess.vacant), "improved": calibrated(guess.improved),
            "details": {"table_per_unit": guess.table_per_unit}}
    guess = guess_addition(session, parcels, base, matched)
    if isinstance(guess, str):
        return result | {"reason": guess}
    return result | {
        "amount": guess.amount,
        "basis": f"Aligns medians: matched ${guess.matched_median:,.0f} → rest ${guess.rest_median:,.0f} "
                 f"({guess.n_matched} vs {guess.n_rest} valued parcels)",
        "details": {"matched_median": guess.matched_median, "rest_median": guess.rest_median,
                    "matched_valued_parcels": guess.n_matched, "rest_valued_parcels": guess.n_rest}}


SALES_SCOPES = ("all", "parent", "neighborhood")
PREMIUM = obj({"percent": NUM, "low": described(N_NUM, "95% range"), "high": N_NUM,
               "dollars": described(NUM, "At the median sale"), "dollars_per_unit": N_NUM, "median_value": NUM,
               "t": N_NUM}, nullable=True)


@tool("check_land_building_allocation",
      "Is an amenity's premium booked as land or as building, and does what is booked match what buyers pay? "
      "(The app's \"Check against market\" on an adjustment.) It is not a check of whether an adjustment is the "
      "right size for the land: it uses improved sales only, because only they have a building to hold value "
      "that belongs to the land. Read verdict first. Fits ln(sale price), ln(land value) and "
      "ln(depreciated cost) on the same improved sales, with structural controls and neighborhood fixed effects. "
      "A building share well above 0 means the cost side carries location value the land table should hold; a "
      "market range spanning 0 (market_distinguishable false) means the sales can't pin the premium down, so "
      "don't tune to it. Name the amenity by adjustment (its position in the table) or by condition. With table, "
      "that candidate's land values are used for this neighborhood. Can take a moment.",
      arguments={
          "neighborhood": HOOD,
          "adjustment": described(INT, "Position (0-based) of the adjustment in the table, or give condition"),
          "condition": a_filter(f"The amenity, when not naming an adjustment. {FILTER_FORMAT}"),
          "table": brief(TABLE_SCHEMA, "A candidate table for this neighborhood (default: the applied table). "
                                       + TABLE_FORMAT),
          "scope": described({"type": "string", "enum": list(SALES_SCOPES)},
                             "Whose sales to use. all (default): every neighborhood's, with neighborhood fixed "
                             "effects (more sales, but mostly whatever the county mostly is). parent: this "
                             "neighborhood's parent and everything under it. neighborhood: this one's only"),
          "neighborhoods": described(arr(INT), "In place of scope: the neighborhoods whose sales to use, with "
                                               "fixed effects. Name the ones that are alike (the other "
                                               "commercial neighborhoods, say); the app can't tell which are"),
          "controls": described(arr(STR), "Numeric fields to control for, e.g. living area, age, lot size "
                                          "(default: the table's unit of measure)"),
          "per": described(N_STR, "Also express premiums per unit of this numeric field (default: what a per-unit "
                                  "adjustment counts, else the table's unit); null for none")},
      required=["neighborhood"],
      result={
          "verdict": described(STR, "What to take from this, in a sentence. Read it before any of the numbers"),
          "scope": HOOD_REF, "amenity": STR, "sales_scope": STR,
          "problem": described(N_STR, "Why nothing could be estimated"),
          "sales": described(INT, "Improved sales in the regressions"), "sales_with_amenity": INT,
          "neighborhoods": described(INT, "Neighborhoods those sales are in (the fixed effects). A sale needs a "
                                          "land value to be used, so only neighborhoods with a land table count"),
          "controls": arr(STR),
          "market": PREMIUM, "land": PREMIUM, "building": PREMIUM,
          "assessed_dollars": described(N_NUM, "Land + building premium"), "assessed_dollars_per_unit": N_NUM,
          "per": N_STR, "mean_quantity": N_NUM,
          "building_share": described(N_NUM, "Building $ ÷ (land $ + building $)"),
          "building_share_highlighted": described(BOOL, "Above 50%: location value is likely booked as building"),
          "opposite_signs": BOOL, "market_distinguishable": N_BOOL,
          "assessed_over_market": described(N_NUM, "null when the market premium can't be told from zero"),
          "assessed_highlighted": described(N_BOOL, "The assessed premium is not within 75–125% of the market's"),
      })
def check_land_building_allocation(ctx: Context, arguments: dict) -> dict:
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

    sales_scope = _choice(arguments, "scope", SALES_SCOPES, "all")
    model = session.neighborhoods
    if arguments.get("neighborhoods") is not None:
        if "scope" in arguments:
            raise ToolError("Give scope or neighborhoods, not both.")
        named = arguments["neighborhoods"]
        if not isinstance(named, list) or not named:
            raise ToolError("neighborhoods must be a list of neighborhood ids")
        sales_scope = "neighborhoods"
        mask = np.isin(model.assignment, [_neighborhood(ctx, value) for value in named])
    elif sales_scope == "all":
        mask = np.ones(session.layer.n_parcels, dtype=bool)
    elif sales_scope == "parent":
        parent = model.neighborhoods[index].parent
        if parent is None:
            raise ToolError("The root neighborhood has no parent: use scope \"all\" or name neighborhoods.")
        mask = model.subtree_mask(parent)[model.assignment]
    else:
        mask = _members(ctx, index)
    land = preview(session, index, table).land if "table" in arguments else session.land_values
    check = amenity_allocation(session, condition, mask, controls, land, quantity)
    return serialize.amenity(check) | {"scope": _ref(ctx, index), "amenity": session.describe_condition(condition),
                                       "sales_scope": sales_scope, "per": per}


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


def _refuse_unless_named(ctx: Context, index: int, arguments: dict) -> None:
    problem = _check_name(ctx, index, arguments.get("name"))
    if problem:
        raise ToolError(f"Nothing was changed: {problem}.")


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
                 "name": NAME_CHECK,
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
    _refuse_unless_named(ctx, index, arguments)
    _refuse_if_user_is_editing(ctx, [index])
    changed = ctx.writer.apply_land_table(index, table, origin)
    return {"scope": _ref(ctx, index), "changed": bool(changed), "table_hash": serialize.table_hash(table),
            "summary": _summary(ctx, index), "undo": session.undo_label()}


@tool("set_land_tables",
      "Apply land tables to many neighborhoods as ONE undoable action: a single Undo, yours or the user's, takes "
      "the whole batch back. Needs Full access. Name each table once under tables, then list the neighborhoods "
      "under edits, each with the table's name and its own rate or scale (table null removes a land table; an "
      "edit with a rate or scale and no table keeps the neighborhood's own table and changes only its rate). "
      "You state every rate: nothing is solved for you. It is all or nothing: if any table is invalid, a "
      "neighborhood is "
      "unknown or listed twice, or the user has unapplied edits on one of them, nothing is changed and every "
      "problem is reported. Check the batch with preview_land_tables first (same arguments). Each table "
      "replaces the neighborhood's whole table. Returns one ratio study pooled over the batch, before and "
      "after, and a line for each neighborhood worth a look (those out of range, and those that moved most); "
      f"show all lists every one. At most {MAX_BATCH} edits per call.",
      arguments={"tables": brief(BATCH_ARGUMENTS["tables"], f"Land tables by a name of your choosing. "
                                                           f"{TEMPLATE_FORMAT}"),
                 "edits": BATCH_ARGUMENTS["edits"], "show": BATCH_ARGUMENTS["show"], "rationale": RATIONALE},
      required=["edits", "rationale"], read_only=False,
      result={**BATCH_RESULT, "undo": described(N_STR, "What Undo would now undo")}, rows="neighborhoods")
def set_land_tables(ctx: Context, arguments: dict) -> dict:
    session = ctx.session
    origin = _origin(ctx, arguments)
    show = _choice(arguments, "show", ("notable", "all"), "notable")
    edits, errors = _read_batch(ctx, arguments)
    if errors:
        raise ToolError("Nothing was changed: " + "; ".join(errors))
    _refuse_if_user_is_editing(ctx, [index for index, _ in edits])
    before = session.land_values.copy()
    changed = ctx.writer.apply_land_tables(edits, origin)
    return _batch_report(ctx, edits, before, session.land_values, set(changed), show) | {
        "undo": session.undo_label()}


SALE_FLAGS = {name: code for code, name in FLAG_NAMES.items()}
SALE_SELECTION = ("neighborhood", "parcel", "filter", "type", "current_flag", "date_from", "date_to")
FLAGGED = {DISQUALIFIED: "disqualified", KNOWN_GOOD: "marked as known good", UNFLAGGED: "cleared the flag of"}


@tool("flag_sales",
      "Flag sales as one undoable action: disqualified (left out of every metric and all evidence), known_good, "
      "or unflagged to clear a flag. Needs Full access. This is how sales are left out, for example those after "
      "an event: the metrics have no date filter. Name the sales by sale_id (from query_sales), or select them "
      "the way query_sales does (neighborhood, filter, type, date range, current flag), or both to narrow a "
      "list; with neither nothing is flagged. Look at what you are about to flag first (query_sales with the "
      "same selection), and say why in the rationale: disqualifying a sale changes every ratio study it was in. "
      "The user sees it at once and can undo it.",
      arguments={
          "flag": {"type": "string", "enum": list(SALE_FLAGS)},
          "sales": described(arr(INT), "sale_id values"),
          "neighborhood": HOOD,
          "include_children": described(BOOL, "Also sales in its sub-neighborhoods (default false)"),
          "filter": a_filter(f"Only sales of parcels matching this. {FILTER_FORMAT}"),
          "type": {"type": "string", "enum": ["all", "vacant", "improved"]},
          "current_flag": described({"type": "string", "enum": ["any", *SALE_FLAGS]}, "Only sales now flagged so"),
          "parcel": described(STR, "Only sales of this parcel key"),
          **DATE_ARGUMENTS, "rationale": RATIONALE},
      required=["flag", "rationale"], read_only=False,
      result={"flag": STR, "matched": described(INT, "Sales named or selected"),
              "changed": described(INT, "Of those, sales whose flag changed (the rest had it already)"),
              "usable_sales": described(INT, "Sales the metrics now use, in the whole session"),
              "undo": described(N_STR, "What Undo would now undo")})
def flag_sales(ctx: Context, arguments: dict) -> dict:
    session, dataset = ctx.session, ctx.session.dataset
    origin = _origin(ctx, arguments)
    flag = SALE_FLAGS[_choice(arguments, "flag", tuple(SALE_FLAGS), "")]
    if dataset.sales is None:
        raise ToolError("Nothing was changed: this session has no sales.")
    n = dataset.sales.height
    keep = np.ones(n, dtype=bool)
    named = arguments.get("sales")
    if named is not None:
        if not isinstance(named, list) or not named:
            raise ToolError("Nothing was changed: sales must be a list of sale_id values.")
        ids = np.array([_integer(value, "sale_id") for value in named], dtype=np.int64)
        missing = ids[(ids < 0) | (ids >= n)]
        if len(missing):
            raise ToolError(f"Nothing was changed: there is no sale {int(missing[0])} (sale_id runs from 0 to "
                            f"{n - 1}; see query_sales).")
        keep = np.zeros(n, dtype=bool)
        keep[ids] = True
    selecting = [name for name in SALE_SELECTION if arguments.get(name) is not None]
    if named is None and not selecting:
        raise ToolError("Nothing was changed: say which sales. Give sales (sale_id values), or a selection: "
                        + ", ".join(SALE_SELECTION) + ".")
    if selecting:
        keep &= _select_sales(ctx, arguments, _sale_columns(ctx), "current_flag")
    chosen = np.flatnonzero(keep)
    changing = int((session.sale_flags[chosen] != flag).sum())
    if len(chosen):
        ctx.writer.flag_sales(chosen, flag, origin)
    return {"flag": FLAG_NAMES[flag], "matched": len(chosen), "changed": changing,
            "usable_sales": int(usable(session.sale_flags, dataset.sales).sum()), "undo": session.undo_label()}


@tool("apply_land_table_to_children",
      "Copy a neighborhood's applied land table to each of its direct child neighborhoods, replacing theirs, as "
      "one undoable action (the app's \"Apply this land table to all child neighborhoods\"). Needs Full access. "
      "This overwrites every child's own table and adjustments: use it only when the user asked for the "
      "children to match the parent.",
      arguments={"neighborhood": HOOD, "name": NAME_CHECK, "rationale": RATIONALE},
      required=["neighborhood", "rationale"], read_only=False,
      result={"scope": HOOD_REF, "children": described(INT, "Direct child neighborhoods"),
              "changed": described(arr(HOOD_REF), "The children whose table changed (the rest already had it)"),
              "undo": N_STR})
def apply_land_table_to_children(ctx: Context, arguments: dict) -> dict:
    session, model = ctx.session, ctx.session.neighborhoods
    index = _neighborhood(ctx, arguments["neighborhood"])
    origin = _origin(ctx, arguments)
    _refuse_unless_named(ctx, index, arguments)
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
      "consecutive edits of yours. A batch (set_land_tables) is one action: this takes all of it back. It also "
      "takes back a flag_sales of yours.",
      read_only=False,
      result={"undone": described(STR, "The action that was undone"),
              "rationale": described(N_STR, "The rationale it was made with"),
              "sales": described(INT, "Sales whose flag was put back (a flag_sales undone)"),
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
    elif isinstance(action, SetSaleFlags):
        touched = []
    else:  # a model can only have made land table edits and flagged sales; the rest is left to the user
        raise ToolError(f"Nothing was changed: {action.label} can only be undone by the user.")
    _refuse_if_user_is_editing(ctx, touched)
    origin = {"actor": "model", "client": ctx.client}
    ctx.writer.undo_table_edit(origin)
    return {"undone": action.described(), "rationale": action.origin.get("rationale"),
            "sales": len(action.sales) if isinstance(action, SetSaleFlags) else 0,
            "neighborhoods_total": len(touched), "neighborhoods": [_ref(ctx, n) for n in touched[:MAX_LISTED]],
            "undo": session.undo_label()}


def spec(name: str) -> ToolSpec:
    return next(s for s in SPECS if s.name == name)
