# MCP Server — Design

Status: **phases 0 to 3 are built, steps A and B from the second run, marginal rate tables in the app and the tools, the size fit, step E (both markets, field categories, Check against market), and step F in the tools (rate proposer, roll replication)** (the spike; read-only access: the server in the app, every Reading and Checking tool, and the Neighborhood Metrics view; Full access: the editing tools, the access switch, attribution and the mid-edit refusals; then the changes from the first county-scale run: a session id, smaller results, the arithmetic tools and batch edits). The changes that run asked of the app itself (both markets in Guess and the ranking, field categories) are planned, not built. Packaging, Copilot and everything after are design only. Where the build departed from the design, the text below has been brought in line and the difference is listed under [As built](#as-built-phase-1). Decisions marked **Proposed** are recommendations; the ones that need your call are collected under [Open questions](#open-questions).

# Purpose

Let an AI model work alongside the appraiser in a **running** Land Painter window. Through the Model Context Protocol (MCP), a model can:

1. **Read what a human can read**: the neighborhood tree, land tables, metrics, evidence, sales, parcel details, comparisons.
2. **Check any land table against every metric the app offers**, including tables that have not been applied (what-if previews).
3. **Edit land tables**, when the human has allowed it. Read-only is the default.

The longer-term aim is a **copilot**: the model ghosts its suggestions into the app's own fields, or fills them in when the human clicks a button. That is sketched under [Copilot](#copilot-future), not designed yet. The two access levels designed here are Read-only and Full.

The model works on the live session, not on a copy. What it reads is what the human sees, and what it changes shows up on the map immediately and can be undone.

## Non-goals (for now)

* A headless server that opens `.lpsession` files without the app. The tool layer is written so this could be added later, but the target is the running instance.
* Remote access. The server listens on this machine only.
* **Neighborhood edits.** Land tables are the primary target. Suggesting boundaries needs spatial reasoning the tools here don't support: a model would have to judge shape, contiguity and what lies between parcels, which in practice means a high-end vision model looking at the map. Wanted eventually; see [Later candidates](#later-candidates).
* Data upload and reconciliation. The human sets up the session.
* The landslam solver and the kriging layer. Separate workstreams.

# How it fits the app

```
 MCP client (Claude Code, Claude Desktop, …)
        │  Streamable HTTP, 127.0.0.1 only, bearer token
        ▼
 ┌─ server thread ──────────────┐      ┌─ Qt UI thread ───────────────────────┐
 │ protocol, auth, JSON schemas │ ───► │ tools.py  (pure: Session → dict)     │
 │ waits on a Future            │ ◄─── │ MainWindow façade (writes + refresh) │
 └──────────────────────────────┘      └──────────────────────────────────────┘
```

Facts about the current code that shape the design:

* **All state lives on the UI thread.** `Session`, the NumPy arrays and the SQLite journal are not thread-safe. So the server thread never touches them: every tool call is posted to the UI thread (queued signal) and the server waits for the result.
* **Every change is a journaled `Action`** (`Session.do`). Model edits use the same actions, so they are undoable and replay on open with no new machinery.
* **The UI refreshes through `MainWindow`**, not `Session` (`_values_changed`, `_assignment_changed`). Model writes must go through the window, or the map and panels go stale.
* **What-if already exists.** `Session.values_for(neighborhood, table)` plus `metrics.compute(..., land=...)` is how the land table panel previews a draft. The model's preview tool is the same call.
* **A session can be replaced mid-run** (New, Open, Data Sources all build a new `Session` and a new window). The server belongs to the application, not a window, and resolves the current window on each call.

## Proposed package layout

```
src/land_painter/mcp/
    server.py      transport, auth, tool registration, lifecycle (start/stop)
    bridge.py      run a callable on the Qt thread and return its result
    tools.py       one function per tool: (context, args) → dict, with its schemas. No Qt, no protocol code.
    serialize.py   dataclasses → JSON (NaN → null, numpy scalars, highlight flags)
    validate.py    land table JSON → LandTable, with readable errors
    ui.py          the Tools submenu, the server's lifecycle, connection details, activity log
```

A tool's `context` is the `Session` plus the little window state a tool may report (the selected neighborhood, whether the human has unapplied edits, the access level, the revision). It has no Qt in it, so `tools.py` is tested with plain sessions and no event loop.

## Refactors this needed first

Logic the model needs that lived inside widgets:

| Was | Now | Why |
|---|---|---|
| IAAO target ranges (`ui/metrics_panel.py` `TARGETS`, `SIGNIFICANCE`) | `metrics.TARGETS` / `in_target`; `spatial.SIGNIFICANCE` | The model gets the same "highlighted" flags the human sees |
| Draft preview (`LandTablePanel._update_state`) | `metrics.preview(session, neighborhood, table)` | Shared by the panel and the preview tool |
| Amount guesses (`AdjustmentDialog._guess_addition`, `_guess_multiplier`) | `metrics.guess_addition` / `guess_multiplier`, beside `per_unit_fit` | Shared by the dialog and the suggest-amount tool |
| Split check grouping and leakage threshold (`SplitCheckDialog`) | `split.parcel_groups`, `split.LEAKAGE_FLAG` | Shared by the dialog and the `split_check` tool |
| No validation in `LandTable.from_dict` | `mcp/validate.py` | The UI can't build an invalid table; a model can (unknown unit, unknown field, operator that doesn't fit the field kind, `per` on a multiplier) |
| `MainWindow._apply_land_table` and friends are private | `MainWindow.apply_land_table`, `apply_table_to_children`, `undo_table_edit` (and `select_neighborhood`) | One entry point for human and model writes |

## New UI view: Neighborhood Metrics

The model needs one table of metrics across every neighborhood to know where to look. The human has no such view today, and the model shouldn't read something the human can't, so the view is added to the app itself.

* **Where:** Tools → Neighborhood Metrics…, opening a pop-up on demand, like the Land/Building Split Check.
* **Rows:** one per live neighborhood, covering the parcels directly in it, as everywhere else.
* **Columns:** neighborhood and path, parcels, unit and rate (or "no land table"), usable vacant sales, median ratio, COD, PRD, PRB, CHD, land value over sale price, and the median change from the previous roll when roll land value is mapped.
* **Behavior:** sortable by any column; the same highlighting as the metrics panel (IAAO ranges, CHD above 15); "Undefined" where there are too few sales. Double-clicking a row selects that neighborhood on the map. Computed when opened, with a progress indicator on large counties, and not updated live.
* **Left out:** spatial clustering (too slow to run for every neighborhood) and the per-unit evidence ranges (too wide for one row). Both stay in the neighborhood's own panel.
* **In both builds.** It is an ordinary app feature under `ui/`, not part of `land_painter/mcp/`.

One core function, `metrics.neighborhood_table(session)`, feeds both the pop-up and the `list_neighborhood_metrics` tool, so they can't disagree. It computes only the columns above, grouped by neighborhood in one pass, instead of running the full `compute` (with its evidence for every unit) thousands of times.

# Availability: an opt-in, use-at-your-own-risk feature

> **Shelved for now.** The feature is being proven locally, run from source, before any build or distribution work and before IT is involved. Everything in this section up to "The user switch" is the current intent for packaging, to be revisited then. The one part that applies during local development is the rule that makes it possible later: everything the feature adds stays under `land_painter/mcp/`, touched by the rest of the app at a single point.

There are **two builds**, and the standard one does not contain the feature at all.

| Build | Contains the MCP server | For |
|---|---|---|
| **Standard** (`land-painter`) | No: no server code, none of its dependencies, no menu item | Everyone by default |
| **MCP** (`land-painter-mcp`) | Yes | People who ask for it, knowing the terms below |

Why two builds and not one build with a switch: an off switch inside a single build is only as strong as the place it is stored. Anything a user can reach (a launch flag, an environment variable, per-user settings) can be flipped back, and a machine-level setting such as a registry policy only holds against people who aren't local administrators, which some interested parties are. Leaving the code out is the one "off" that can't be undone without arbitrary code execution, and it needs no machine configuration.

## How the builds differ

* **Dependencies.** None either way: the server uses only the standard library, so the builds differ only in whether the `land_painter.mcp` package is included.
* **The spec.** `land_painter.spec` reads one build-time switch (e.g. `LAND_PAINTER_MCP=1`). Without it, `land_painter.mcp` is listed in PyInstaller's `excludes`, so they stay out even though the app refers to them. With it, they are collected and the output folder and executable are named `land-painter-mcp`.
* **One package to leave out.** Everything the feature adds, UI included, lives under `land_painter/mcp/`. The rest of the app touches it at exactly one point: at startup it checks whether the package exists and, if so, lets it add its Tools submenu. No package, no menu, no other difference.
* **Telling them apart.** The MCP build says so in its window title and About text, so a screenshot or a support call shows which one is running.
* **Signing.** Both are signed with `scripts/sign_bundle.ps1`.

**A limit worth knowing.** ThreatLocker trusts the signing certificate, so a signed MCP build will run on any office machine that gets a copy. The two builds control what people are *given*, not what their machine will *run*. If IT needs the MCP build blocked on particular machines, that is a ThreatLocker rule on that executable, or a second certificate for it.

## The user switch (per run)

In the MCP build, the server is still off until the user turns it on from the Tools menu, each time the app runs (see [Transport and connection](#transport-and-connection)). Nothing else starts it: no launch flag, no environment variable, no saved setting.

## Terms of use

**Use at your own risk.** The app makes no promise about what a connected model does with the data or how good its suggestions are. The enable dialog says this once, plainly, along with the data note under [Security](#security).

**Any model, any provider.** The server speaks standard MCP and doesn't know or care what is on the other end. An in-house model is the recommended setup, since session data then stays on the office's own systems, but nothing stops a user from connecting a cloud model if they decide they need it. That choice, and its consequences, are the user's.

# Transport and connection

**Proposed:** the app hosts a **Streamable HTTP** MCP endpoint at `http://127.0.0.1:<port>/mcp`, on a background thread inside the app process.

* **Off by default.** Everything is in one submenu, Tools → AI Model Connections:
  * **Allow connections** (checkable): starts and stops the server. The first time, it shows the use-at-your-own-risk notice.
  * **Access: Read-only / Full**: see [Access levels](#access-levels).
  * **Connection details…**: the URL, the token, and a copy-paste client config.
  * **Activity…**: the log of tool calls.

  A status-bar indicator shows when the server is on, the access level, and whether a client is connected.
* **Fixed port and a stable token**, stored in `%LOCALAPPDATA%\LandPainter\mcp.json`, so a client is configured once. If the port is taken (a second instance), the next free port is used and shown.
* **Tools only.** No MCP resources or prompts in the first version: tools are what every client supports well. A short domain primer goes in the server's `instructions` (the value formula, "metrics use the parcels directly in a neighborhood", the IAAO ranges, "preview before you propose").

Example client setup (Claude Code):

```
claude mcp add --transport http land-painter http://127.0.0.1:<port>/mcp --header "Authorization: Bearer <token>"
```

Clients that only speak stdio would need a small bridge executable (stdio ↔ the HTTP endpoint, reading `mcp.json`). Deferred until a client needs it; it would be one more binary to sign.

## Implementation: hand-rolled, no streaming

**Decided:** the protocol layer is written in-house on Python's standard library (`http.server.ThreadingHTTPServer` and `json`). No new dependencies: nothing extra to freeze, sign, or get past ThreatLocker. The official SDK was the alternative; it would have handled protocol upkeep for us at the cost of a sizeable dependency tree.

What `server.py` implements:

* `POST /mcp` carrying one JSON-RPC message, answered with a plain `application/json` response.
* The methods a tools-only server needs: `initialize`, `notifications/initialized`, `ping`, `tools/list`, `tools/call`. Anything else gets a standard "method not found" error.
* Version negotiation: a short list of protocol versions we support (`2025-06-18` and `2025-03-26`); reply with the client's version if it is on the list, else our newest.
* Token and `Origin` checks, a request size limit, and a per-request timeout.
* Tool schemas written by hand beside each tool in `tools.py`, with a test that every tool has one and that its results validate against it.

**No streaming.** The server never opens a server-to-client stream; `GET /mcp` returns 405, which the spec allows. What that costs:

| Streaming would give | Without it |
|---|---|
| Telling the client the tool list changed | The tool list never changes (see [Editing](#editing)): every tool is always listed, and the access level is enforced on each call |
| Progress updates during slow tools | None. The slow tools (spatial test, amenity check, all-neighborhood metrics) just take seconds to answer |
| Telling the client the session changed | The model finds out on its next call, from `session` and `revision` |
| Server-initiated requests (sampling) | Not available. This is one of the two routes to copilot's model-backed buttons, so copilot may bring streaming back |

If any of these turns out to matter in use, streaming can be added to `server.py` without touching the tools.

**What we take on:** keeping up with the protocol. The spec is revised periodically; when clients stop accepting the versions we speak, `server.py` needs updating. To catch this early, the official SDK's client is used as a **test-only** dependency (never bundled) to run a conformance test against our server.

This is already a live concern. The spike found that the protocol has a newer revision, `2026-07-28`, that drops the `initialize` handshake for a stateless design: a client first asks `server/discover`, and each request carries its own version. Our server speaks the older handshake style. Today's SDK client (2.3.0) tries `server/discover`, gets "method not found", and falls back to `initialize`, so it works. That fallback is what we depend on, and it won't last forever. Supporting the new style is a contained change to `server.py` (it suits a stateless server like ours well), but it needs the spec read properly first. Not needed to proceed; worth doing before the feature is handed to anyone else.

## Security

* Bind to `127.0.0.1` only. Never `0.0.0.0`.
* Require the bearer token on every request. Any local process can reach a loopback port, so the token is the only gate.
* Validate the `Origin` header, so a web page can't reach the server through the browser (DNS rebinding).
* The access level is set by the human in the app. No tool can change it.
* Every tool call is written to an activity log the human can see.
* **The app stays offline; the model may not be.** Whatever a tool returns goes wherever the client sends it: nowhere beyond the office with an in-house model, to the provider with a cloud one. This is the first feature that can move session data off the machine, so the enable dialog says so plainly. Field keys include full input file paths (`C:\…\file.csv::column`), which go along too. The app doesn't restrict the destination (see [Availability](#availability-an-opt-in-use-at-your-own-risk-feature)).

# Conventions

## Identifiers

| Thing | Identifier | Notes |
|---|---|---|
| Neighborhood | integer `id` (its index) | Stable: indices are never reused and deleted neighborhoods keep theirs. Names are renamable and may repeat, so they are returned but not accepted as identifiers. `0` is "Everything". |
| Parcel | parcel key (string) | Internal parcel indices are never exposed |
| Sale | `sale_id` (row index) | Stable for a session: the sales fingerprint guarantees the rows |
| Field | key (`path::column` or `unit:<name>`) | Tools also accept a label when it is unambiguous. Output carries both. |

## Land table JSON

The journal's own format (`LandTable.to_dict`), so there is one representation everywhere:

```json
{
  "unit": "Acres",
  "rate": {"type": "flat", "rate": 42000},
  "adjustments": [
    {"name": "Waterfront",
     "condition": {"terms": [{"field": "…::view", "op": "in", "values": ["LAKE", "CANAL"]}]},
     "kind": "multiply", "amount": 1.35},
    {"name": "Excess land",
     "condition": {"terms": [{"field": "…::zoning", "op": "in", "values": ["AG", "RR"]}]},
     "kind": "add", "amount": 5000, "per": "unit:Acres", "above": 1}
  ]
}
```

`land value = rate(units) × Π(multipliers) + Σ(additions)`. The rate is flat, as above, or a marginal rate table: `{"type": "marginal", "rates": [4, 1.5, 0.4], "breakpoints": [10000, 40000], "intercept": 0}` values the first 10,000 units at 4, the next 30,000 at 1.5 and the rest at 0.4 (see [the design](#the-design)). Every table returned to the model also carries a readable `description` of each adjustment and how many parcels it `matches`; those two keys are ignored when a table is sent back, so a returned table can be edited and returned.

A table a model sends is held to what the land table panel can build, so the human can always open and edit it: a known unit, a flat rate of 0 or more or a marginal rate table the editor could draw, at least one filter term per adjustment, filter fields from the characteristics (a unit of measure can be the `per` of an addition, but not a filter field, because the panel's filter editor doesn't offer units), comparison operators on continuous fields and `in` on the others. Every problem is reported at once.

## Results

* **Structured JSON** with an output schema per tool. Missing and undefined values are `null`. A statistic the UI shows as "Undefined" is `null` beside its `n`.
* **Highlight flags.** Wherever the UI highlights a value (ratio statistics outside IAAO ranges, CHD above 15, clustering at p < 0.05, building share above 50%), the result has a matching flag. The model sees the same warnings as the human.
* **Scope matches the UI.** A neighborhood's metrics cover the parcels directly in it. Tools that can roll up a subtree say so explicitly (`include_children`).
* **Bounded.** Sessions hold hundreds of thousands of parcels. Row tools take `limit` (default 50, capped) and `offset`, and always return the total count. Nothing returns the whole parcel table. A result's rows are also held to a size budget (about 40,000 characters): when a page would exceed it, fewer rows come back and `truncated` says so and gives the offset to continue from.
* **Session.** Every result carries `session`, a small integer naming the open session. A different number means a different session is open (or this one was reopened), and nothing learned before applies. Editing tools require it and are refused when it isn't the current one.
* **Revision.** Every result carries `revision`, a counter that goes up on every change, undo, redo or session replacement. Write tools accept `expected_revision` and refuse if the session has moved on. It is one counter for the whole session, so it is no use to a worker while others are editing.
* **Compact where there are many.** A result that carries a ratio study per row (the neighborhood metrics list, summaries, batch results) gives it as one short line rounded as the app displays it, with `flags` naming what is outside its range. `get_metrics` has every figure in full.

# Tools

## Reading

| Tool | Returns | Backed by |
|---|---|---|
| `get_session` | Session file, parcel/sale/neighborhood counts, units of measure, which optional data is mapped (cost, roll values, sale dates), data issues, access level, undo/redo labels, and UI state: the selected neighborhood and whether the human has unapplied edits open | `Session`, `Dataset` |
| `get_data_mappings` | The input files and the column behind each thing the app reads: parcel key, sale price, date and vacant flag, units, costs, roll values, neighborhood codes, with any cleaning. The app knows a column only by name | `ImportConfig` |
| `list_fields` | Each filterable field: key, label, kind (continuous / categorical / flag), and whether it can be a per-unit quantity | `Dataset.filter_fields`, `numeric_fields` |
| `describe_field` | A field's distribution, county-wide or in one neighborhood: quantiles for continuous, value counts for categorical | `Dataset.characteristic` |
| `list_neighborhoods` | Tree rows: id, name, path, parent, parcel count, unit, rate, adjustment count. Filter by parent, subtree, name, has-table, or a parcel filter (the neighborhoods of a place); paged (a county can have thousands) | `NeighborhoodModel` |
| `get_neighborhood` | One neighborhood: land table (JSON + readable) and its short hash, per-adjustment match counts, children, adjacent neighborhoods, land value summary | `Session`, `adjacent_neighborhoods` |
| `get_metrics` | Everything in the metrics panel: ratio study (and the previous roll's, side by side), CHD, the three allocation ratios, land value over sale price, roll change and big movers, evidence per unit with the best unit. `neighborhood: null` gives the county-wide banner | `metrics.compute` |
| `get_spatial_clustering` | Residual spatial autocorrelation for one neighborhood. Separate because it is the one expensive metric | `spatial.residual_autocorrelation` |
| `list_neighborhood_metrics` | The ratio study and CHD for every neighborhood in one table, sortable, to find where to look. The same table as the new Tools → Neighborhood Metrics view, one short row each. Same filters as `list_neighborhoods`; `include_roll` adds the previous roll's ratio study, and sorting by `cod_vs_roll` finds where the tables are worse than the roll | `metrics.neighborhood_table` (new) |
| `pooled_ratio_study` | One ratio study over any set of neighborhoods taken together, with the previous roll's on the same sales and the improved sales' median land ratio | `metrics.ratio_studies` |
| `summarize_parcels` | Counts, and the median of a value, by the groups of a field (a numeric one cut into equal-sized groups) or by neighborhood | `groupby` |
| `summarize_sales` | The usable sales grouped by sale period, type, neighborhood or a field: each group's vacant ratio study, improved median land ratio, the roll's median and the median price | `groupby`, `metrics.ratio_study` |
| `compare_neighborhoods` | The Compare tab: per-group summary, effect-size matrix (Cliff's δ / Cramér's V with magnitude words), optional histogram bins. Groups are neighborhoods, subtrees, or "rest of parent" | `compare.compare` |
| `list_compare_attributes` | The attributes Compare offers for this session | `compare.attributes` |
| `split_check` | The land/building split check on the current roll | `split.split_check` |
| `query_parcels` | Parcel rows by neighborhood, filter (same grammar as adjustments) or keys: units, land value and its components (base, multiplier, addition), roll values, cost, chosen fields. Always returns the match count, so it also answers "how many parcels match this filter?" | `Dataset`, `land_table.components` |
| `get_parcel` | The parcel details panel: every attribute beside its neighborhood norm with the "unusual" flags, the value breakdown with which adjustments matched, and the parcel's sales | `parcel_details` |
| `query_sales` | The sales pane: price, date, type, flag, land ratio, price per unit, neighborhood, roll land value, and chosen fields of the sold parcel. Filter by neighborhood, a parcel filter, type, flag, date range, or "land value over price" | `sales`, `metrics.over_price_sales` |

## Checking a land table (read-only what-ifs)

These change nothing, and are available at both access levels. They are how a model iterates before recommending or applying anything.

| Tool | Returns | Backed by |
|---|---|---|
| `preview_land_table` | For a candidate table on a neighborhood: validation errors, per-adjustment match counts, the land value summary, the **metrics under the candidate**, and the same metrics under the applied table for comparison. Not the per-unit evidence, which is about the sales and so the same under any table | `Session.values_for`, `metrics.compute(land=…)` |
| `preview_land_tables` | The same for a batch: named tables assigned to many neighborhoods, each with its rate. A line per neighborhood and one pooled ratio study, before and after | `metrics.ratio_by_neighborhood` |
| `solve_rate` | The rate that would put a neighborhood's median ratio on target for a unit and adjustments, solved separately on vacant and on improved sales, each shown against both markets. Evidence only: the model states the rate | `metrics.solve_rate` |
| `rank_adjustment_candidates` | Fields ranked by how strongly they track the table's residuals on sales (the "which adjustment next?" hint), with direction and sample size | `metrics.residual_signal` |
| `suggest_adjustment_amount` | The app's own guess for an adjustment's amount, for a multiplier, flat addition or per-unit addition, with the basis and sample size the dialog shows | `per_unit_fit`, `per_unit_land_evidence` |
| `check_adjustment_against_market` | The amenity allocation check: market, land and building premiums with ranges, building share, assessed vs. market | `allocation.amenity_allocation` |

## Editing

Full access only. They are always in the tool list, because without streaming the server can't tell a client the list has changed. At Read-only each call is refused with a message saying access is read-only and that the user can change it under Tools → AI Model Connections. `get_session` reports the current level, so a model can check before trying.

| Tool | Effect |
|---|---|
| `set_land_table` | Apply a table to a neighborhood (or remove it with `null`) as one journaled, undoable action. Rationale required. Returns a one-line summary of the neighborhood after the edit and the table's hash, not the table and metrics over again |
| `set_land_tables` | Apply tables to many neighborhoods as one action, so one undo takes back the whole batch. Named tables, then an edit per neighborhood with its own rate; an edit with only a rate keeps the neighborhood's table. All or nothing. Rationale required |
| `flag_sales` | Disqualify sales, mark them known good, or clear a flag, as one action. By sale id or by a selection (neighborhood, filter, type, date range). Rationale required |
| `apply_land_table_to_children` | The existing "apply to all children" action. Rationale required |
| `undo_own_action` | Undo the latest action, only if a model made it. Never undoes the human's work: once the human has done anything since, it is refused |

Each requires `session`, the id of the session the model means to edit, and is refused if a different one is open. Each takes an optional `expected_revision` and is refused if the session has moved on. Every refusal says that nothing was changed and what to do about it.

# Access levels

Set by the human under Tools → AI Model Connections, beside the switch that enables the server. Shown in the status bar while the server is on.

| Level | The model can | Default |
|---|---|---|
| **Read-only** | Read everything and run what-if previews. Changes nothing | ✔ |
| **Full** | Also apply land tables itself | |

**The level is never saved.** Every fresh session starts at Read-only: each launch of the app, and each time a session is created or opened (which also covers reloading after a Data Sources change). Full is something the user turns on for the session in front of them, deliberately, each time. It is two clicks, and it means a model can never find itself with write access to a session nobody granted it for, which matters where office policy limits what a model may do.

Switching the level takes effect on the next tool call.

Read-only is not a lesser mode for suggestions. A model can preview a candidate table, then tell the user in chat what it would change and what the metrics would become; the user makes the edit. What Read-only lacks is a way for a suggestion to arrive *inside the app*, which is the copilot's job.

## Full access

* Edits go through the same `Session.do` path as the human's, so they are journaled, replayed on open, and undoable with Ctrl+Z.
* **Attribution.** The journal record gains an `origin` (actor, client name, rationale). The Undo menu reads "Undo Edit Land Table (Claude Code)", using the name the client gives when it connects ("AI model" if it gives none), and a status-bar message announces each model edit as it lands, with its rationale. `origin` is stored inside the action's existing JSON params, which older builds ignore, so there is no session schema bump.
* **Refused while the human is mid-edit**, with a retryable error, when:
  * a modal dialog is open (queued calls still run inside a modal's event loop, and the adjustment dialog holds a base table that must not change underneath it), or
  * the human has unapplied edits on the same neighborhood (for apply-to-children: on the parent, or on a child whose table would change; for undo: on a neighborhood the undo would put back).

  An edit to any other neighborhood goes through and leaves the human's unapplied draft as it is.

## Concurrency

* One tool call at a time, on the UI thread. Most are fast. The spatial test, the amenity check and the all-neighborhood metrics can take seconds on a large county and would freeze the UI for that long, as they do today when the human triggers them. Acceptable for a first version; moving them to a worker is a later improvement.
* The human can change anything between two model calls. `revision` is how the model notices.

## Copilot (future)

Not designed yet. Recorded here so the first two levels don't close it off.

The idea: a level between Read-only and Full, where the model's suggestions appear in the app's own controls and nothing is applied until the human accepts.

* **Ghosting.** A suggested rate or adjustment amount shows as ghost text in its field in the land table panel, accepted or dismissed in place.
* **Button-driven.** Buttons like the adjustment dialog's existing "guess" ask the connected model to fill in a value, a filter, or a whole adjustment.

What is already settled for it:

* The land table panel's **draft** is the natural landing place. A suggestion loaded as a draft gets the existing preview, tweaking, Check against market, Apply and Revert for free, and stays unapplied until the human clicks Apply.
* Suggestions are held **in memory only**: never written to the `.lpsession` file, gone when the session closes or is replaced. Only an accepted suggestion leaves a trace, as the ordinary journaled edit it becomes.
* A suggestion records the table it was based on, so it can be marked stale if the applied table changes underneath it.

What is open:

* **Who starts it.** MCP is client-driven: the model calls the app, and the app can't call the model. A model can push a suggestion into a field whenever it likes, but a button that *asks* the model needs either a client that is listening for requests (MCP sampling, which few clients support) or the app calling a model API itself, which is a different feature with its own configuration.
* How ghost values look and behave next to the human's own unapplied edits.
* Whether suggestions reach past land tables to neighborhood edits (see Later candidates).

# Phasing

| Phase | Delivers | Human-visible change |
|---|---|---|
| **0. Spike** (built) | A stub server with one tool, run from source: `python -m land_painter.mcp`. Confirm the clients we care about connect to a JSON-only server with a static bearer token. Confirmed with the official SDK's client and with Claude Code | None |
| **1. Read-only** (built) | The Neighborhood Metrics view. Server, bridge, the core refactors, validation, all Reading and Checking tools | Tools → Neighborhood Metrics; Tools → AI Model Connections; activity log |
| **2. Full** (built) | `set_land_table` and the other editing tools, attribution in the journal, mid-edit refusals, undo guard, access level switch | Access level setting; attributed undo labels |
| **3. County scale** (built) | Session id in every result, editing tools that don't echo, data mappings tool, sale date range and summaries, rate solver, pooled ratio study, group-by, neighborhood filters, roll columns, smaller results, batch apply and preview. See [Planned (phase 3)](#planned-phase-3-from-the-first-county-scale-run) and [As built (phase 3)](#as-built-phase-3) | None, beyond a batch reading "Undo Edit 362 Land Tables (client)" |
| **4. Both markets, field categories** (planned) | In the app itself: a vacant and an improved figure wherever one blended figure is given now (Guess, the ranking), and fields categorised land, building or unknown at import. Needs design. See [The adjustment helpers, tried on real data](#the-adjustment-helpers-tried-on-real-data) | Guess offers two figures; a field category step at import |
| **Packaging** (shelved) | The two builds from one spec, signing, a loopback listener on a managed machine, distribution. After the feature has proven itself locally; order relative to Copilot is open | The `land-painter-mcp` build |
| **Copilot** | Needs its own design first | Ghosted suggestions, model-backed buttons |
| **Later** | See below | |

Phase 1 is useful on its own: a model can already audit a session, find the worst neighborhoods, and say in chat what table it would try and what the preview shows.

## As built (phase 1)

**Using it.** Run the app from source, open a session, then Tools → AI Model Connections → Allow connections (the notice is shown the first time). Connection details… has the URL, the token and a copy-paste `claude mcp add` command. The port (47800 unless taken) and the token are kept in `%LOCALAPPDATA%\LandPainter\mcp.json` along with the fact that the notice has been read; nothing there turns the server on. The spike's stub (`python -m land_painter.mcp`) also defaults to port 47800 and has its own token: stop it first, or the app moves to the next port and a client set up for the stub keeps talking to the stub.

**Where the build differs from the design above** (the sections above already say what was built):

* Tools take a small `Context` (session plus window state), not a bare `Session`.
* `SIGNIFICANCE` went to `spatial.py`, beside the other spatial constants, not `metrics.py`.
* A filter term can't use a unit of measure as its field (see [Land table JSON](#land-table-json)).
* The Neighborhood Metrics pop-up is not modal, unlike the split check, so a double-clicked row can be looked at on the map with the table still open. It has a Refresh button.
* The server takes exclusive use of its port. On Windows the standard library's default lets a second process bind a port that is already listening, which would have let a second instance silently share the first one's.
* The access level shows in the menu as a disabled "Access: Read-only" item until phase 2 gives it a second value.
* "Whether a client is connected" isn't knowable without sessions or streaming. The status bar shows the time of the last tool call instead.
* Output schemas describe each result's top-level shape and the common nested pieces (ratio studies, metrics, sale rows) and leave deeper one-off structures open. The official SDK's client checks every result against them.

## As built (phase 2)

**Using it.** With connections allowed, Tools → AI Model Connections → Access → Full. The status-bar indicator turns bold amber while access is Full. It goes back to Read-only whenever a session is created, opened or reloaded, and on every launch; nothing about it is saved. A client connected before the switch needs nothing done: the next call it makes is allowed.

**Where the build differs from the design above:**

* The model's name in the Undo menu is whatever the client calls itself in `initialize` (Claude Code sends "claude-code" or a title), since the server can't know which model is behind a client. The server keeps no sessions, so with two clients connected at once an edit is attributed to the one that connected most recently.
* `undo_own_action` undoes any model's latest edit, not only the calling client's, for the same reason.
* A model's edits are land table edits only, so its undo refreshes land values and does not go through the window's full history refresh. The human's Ctrl+Z on a model edit takes the ordinary path.
* `set_land_table` with the table the neighborhood already has records nothing and answers `changed: false`.

**Tested.** `tests/test_mcp_tools.py` (each tool against the core function the UI uses, every result against its output schema, validation errors), `tests/test_mcp_app.py` (offscreen: bridge, menu, settings, a real HTTP client reading a live window, the Neighborhood Metrics view, the app starting without the package) and `tests/test_mcp_server.py`. The SDK conformance test is skipped unless the SDK is installed: `uv run --no-sync --with mcp python -m pytest tests/test_mcp_app.py -k conformance`. Phase 2 adds tests of each editing tool and each refusal, attribution surviving save and reopen, and (offscreen) a model's edit landing in a live window, the user's draft surviving it, and access resetting for a new session. Not yet tried by hand: Full access in the real window from a real client.

## Planned (phase 3): from the first county-scale run

The ten items under Agreed are built (see [As built (phase 3)](#as-built-phase-3)); the rest of this section is not. It comes from the first real use at scale: a model set 362 land tables in a Lee County session at Full access, using six parallel workers, and was then asked what worked and what didn't (`tmp/Claude_mcp_feedback.txt`). The tools were designed around one neighborhood at a time with the human watching. That run was a whole-county job, and most of what follows is the difference.

### Agreed

**1. The model can tell the working session has changed.** Today `revision` is counted by the running app, so it starts again at 0 when the app is restarted. A model that reconnects to a different session (192 neighborhoods became 2,761 in the run) sees a small revision and nothing else to say its context is stale. Neighborhood ids overlap between sessions, so a stale model at Full access could edit the wrong neighborhoods.

* Every result carries a `session` id beside `revision`. The id is made when a session is created or opened in the app, held in memory, and never saved, so reopening the same file also gives a new id. A different id means: everything you know is about another session, read it again.
* The id is a small increasing integer: the app is local to one computer, so there is no reason to spend tokens on more. The counter must not start again when the app is restarted, which is exactly when the run went wrong, so the last id given out is kept in `mcp.json` beside the port and token.
* Editing tools require the `session` id the model believes it is editing, and are refused when it isn't the current one. Reading tools never take it.
* The server instructions say what the id is for.
* Requiring the id is a stopgap for a server that can't push. The real fix is a version with a continuous connection, so the app can tell the client the session changed when it happens.

**2. Editing tools don't echo.** `set_land_table` returns full metrics and the table as understood, which is where most of the run's 1.8M tokens went. Instead it returns `changed`, a one-line summary (parcels, usable sales, median ratio, COD, PRD, PRB, total land value, with the highlight flags) and a short hash of the table as stored. `get_metrics` and `get_neighborhood` have the rest for a model that wants it. The same goes for `apply_land_table_to_children`.

**3. A tool for the data mappings.** `get_session` says sales are "mapped" but not from what. The model only learned that the sale price was the time-adjusted column by failing to reproduce a ratio study. A new `get_data_mappings` returns, for each thing the app reads (parcel key, sale price, sale date, vacant flag, costs, roll values, imported neighborhood code, each unit of measure), the source file and the column it comes from. The app knows only the column's name, not that a price is time-adjusted, so the name is what tells the model.

**4. Sale dates the model can work with.** `query_sales` already returns each sale's date and sorts by it; the model in the run didn't find that, and couldn't do much with it if it had. To add: a date range on `query_sales`, the sale date column named in `get_data_mappings`, and sales summarised by period (see the group-by tool below), so "are ratios drifting with sale date?" is one call.

**5. Arithmetic in the server.** The model did most of its analysis offline, in code, from the parquet files. A model that is less at home writing code, or has a small context, can't. Each of these is a core function first, as in phase 1, so the app could show the same numbers:

| Tool | Returns |
|---|---|
| Rate solver | For a neighborhood, a unit and a list of adjustments: the rate that puts the median ratio at 1.00, and the ratio study at that rate |
| Pooled ratio study | The ratio study over any set of neighborhoods taken together, with the previous roll's figures on the same sales |
| Group-by | Counts and medians of a field, or of the ratio, by the categories of another field or by sale period, within or across neighborhoods |

**6. Previous-roll columns in `list_neighborhood_metrics`,** behind an argument that is off by default, so "where am I worse than the roll?" is one call instead of one `get_metrics` per neighborhood.

**7. Smaller results from the reading tools,** fixed where they are too big, not with a general "compact" mode. A summary-by-default would hide the highlight flags and evidence that a model won't think to ask for, and would give every tool two shapes to describe and test.

* `preview_land_table` drops the per-unit evidence from both sides. Evidence is about the sales, not the table, so the two copies were identical; it stays in `get_metrics`. The candidate and applied ratio studies stay side by side.
* `list_neighborhood_metrics` gets a slimmer row (about 350 characters each today, 175k for a 500-row page): flat numbers, plus a short list naming the statistics outside their ranges. Measure before choosing the shape.
* `get_metrics` leaves out evidence for units whose figures are all null.
* Row tools get a size budget as well as a row limit. A page that would exceed it returns fewer rows, with the total and the next offset, and says so.

**8. The model is told the app has one writer.** `expected_revision` stays one counter for the whole session, because the session has one linear history and one undo. The server instructions say so plainly: edits are applied one at a time in the order they arrive; parallel workers' edits interleave in the undo history; `undo_own_action` takes back only the latest; a worker can't use `expected_revision` while others are editing; and if two workers touch the same neighborhood the app guarantees nothing about which table ends up applied. A model that wants to fan out should give each worker its own neighborhoods, and should expect undoing to be harder. Counters per worker or per neighborhood are not planned: the app isn't built for concurrent editing, and they would suggest a guarantee it can't give.

**9. Filters on `list_neighborhood_metrics`,** all optional, beside the `min_sales` and `highlighted_only` it has: `within` (a neighborhood's whole subtree), `name_contains`, `has_table`, and `parcel_filter`, a filter in the land table grammar that keeps the neighborhoods with parcels matching it and says how many match. The last is how to ask for a place: "Cape Coral" is whatever field in the county's data says so (a city, a tract), and the app assumes nothing about which. If no field does, that is a data source to add. `list_neighborhoods` takes the same filters. No bounding box: it would need the model to know coordinates.

**10. Batch apply and batch preview.** Applying 362 tables one call at a time took six workers, and left 362 undo steps. `set_land_tables` applies many tables as one action, and one undo takes back the whole batch. Tables are named once and then assigned, which is as small as a template when neighborhoods share adjustments and as readable as a plain list when they don't:

```json
{"session": 12, "rationale": "Cape Coral canal recalibration",
 "tables": {
   "canal": {"unit": "Area", "adjustments": [{"name": "Gulf access", "condition": {"terms": [...]}, "kind": "multiply", "amount": 1.4}]},
   "dry":   {"unit": "Area", "adjustments": []}
 },
 "edits": [
   {"neighborhood": 71, "table": "canal", "rate": 4.1},
   {"neighborhood": 72, "table": "dry",   "rate": 3.6},
   {"neighborhood": 90, "table": null}
 ]}
```

* **The model states every rate.** There is no "solve the rate for me" in a batch. A neighborhood may have no sales, or sales that plainly aren't representative, and the app can't tell; the model does its analysis and declares the number. The rate solver (item 5) stays a reading tool whose answer the model can take or leave.
* **All or nothing.** If any table is invalid, any neighborhood is unknown or listed twice, or the user has unapplied edits on any neighborhood in the batch, nothing is applied and every problem is reported at once. Otherwise "one undo removes the batch" would have no clear meaning.
* **`preview_land_tables`** takes the same arguments (without `session` and `rationale`) and changes nothing. A separate tool, not a flag, so clients see it as read-only and it works at Read-only access.
* **Returns** one line per neighborhood (parcels, usable sales, median ratio, COD, PRD, whether it changed) and one pooled ratio study for the whole batch, before and after. Neighborhoods whose table is already what was sent are reported as unchanged and are not part of the action.
* One rationale for the batch. The Undo menu reads "Undo Edit 362 Land Tables (client name)", and `undo_own_action` takes back the whole batch.
* A cap on how many edits one call may hold, with a message on how to split. Start at a few hundred.
* A new kind of journal action. A session that contains one won't open in a build that predates it, which is acceptable before deployment.

Still to settle when it is built: the cap, and whether the table name in `edits` may also be a whole table written in place.

### Decided against, for now

* **Short field keys** in results (the label in place of `path::column`). The file path repeated in every key is a real cost: it was most of a 15k ranking result. But a second name for each field is one more thing the model has to keep straight, and the full key is what every tool accepts back unchanged. Limits on how many rows come back (the ranking's 45 fields, for one) get much of the saving without it.

### The adjustment helpers, tried on real data

After the run the model was asked to try the three tools it hadn't used, on a large commercial neighborhood (121 vacant and 38 improved sales) and a canal neighborhood. Its findings were checked against the code and hold. **These tools are thin wrappers over the app's own functions, so what follows is true of the adjustment dialog's Guess and ranking for the human as well.** The fixes belong in the core, and how the analysis should work is an appraisal decision, so nothing here is agreed yet.

The common cause: all three lean on improved sales' land residual (price minus depreciated cost), pooled with or in place of vacant sale prices, and say nothing when the two disagree.

| Tool | What went wrong | Why (in the code) |
|---|---|---|
| `suggest_adjustment_amount` (multiply) | Suggested ×3.72 for primary road frontage. On the 16 vacant sales alone that gives a median ratio of 1.94; about ×1.9 would be right | `guess_multiplier` takes one median over vacant price per unit and improved residual per unit together. Here those were about $8 and $28 per sq ft. The result gives one count (31) and not how it splits |
| `rank_adjustment_candidates` | The top 13 fields were building attributes, all at about 0.65. The useful ones (road frontage, land area) were at 16 and 31 | `residual_signal` ranks on vacant and improved residuals together, so any field that is zero on vacant land separates the two sale types and scores high |
| | Roll values, id fields and road names ranked high; near-identical fields (area, GIS area, log area) each took a row | Every filterable field is a candidate. A categorical with many values and a sale or two in each scores high on ε² by construction |
| | A categorical says it matters but not which value is over- or under-valued; a continuous field gives no place to cut | Only strength and a direction for continuous fields are computed |
| `check_adjustment_against_market` | With every neighborhood in scope it measured the premium on 26,230 improved sales, nearly all houses, and said nothing useful about commercial land. With one neighborhood there were 34 sales and a range of −22% to +76% | Scope is one neighborhood or all of them, with nothing between |
| | `assessed_over_market` came back as −4.37 when the market premium was about zero | A ratio with a denominator that isn't distinguishable from zero |
| | "neighborhoods: 337" is unexplained | It is the number of neighborhoods among the sales used (the fixed effects), and a sale needs a land value to be used |

One finding is a misreading the tool invites. The amenity check uses improved sales only on purpose: its question is whether a premium is booked as land or as building, which a vacant sale can't answer. The name `check_adjustment_against_market` makes it sound like "is this adjustment the right size?", and for that the vacant sales are the best evidence.

Decided:

* **Show both markets; the app doesn't choose between them.** A land table is meant to bridge vacant and improved sales with one set of rules, but they are often simply different markets. Improved sales can't be set aside: in a built-up area the only unbuilt land is marginal land, and it may not represent the rest. So wherever the app now blends the two into one figure, it gives the vacant figure and the improved figure side by side, each with its count, and the assessor or the model chooses. This applies to the adjustment dialog as much as to the tools.
* **Fields get a category at import: land, building or unknown.** Today every field is in one bucket, which is why building attributes are offered as land table adjustments. The categorising has to cost the user almost nothing, so they can get to the land table work quickly. Not designed yet; see below.
* **No assumptions about land use in code.** What a property type or land use is, and which neighborhoods are alike, is in the county's data, and the app is limited in what it may assume about data it is given. That is context for the model and the assessor to settle between them before the model starts.

What follows from those, proposed:

* **Multiplier guess:** two suggestions, one from vacant sales and one from improved sales, each with its count and per-unit figure, and a note when they diverge. No blended figure: the blend depends on how many of each kind happened to sell. Each comes with the matched group's median ratio before and after, so it can be judged without a preview. The dialog's Guess shows both to pick from.
* **Ranking:** a field's strength is computed within each sale type and shown as two columns, which removes the "improved versus vacant" artefact. Building fields are left out by category. The fields the app already knows by their mapping (roll values, costs, the parcel key) are left out without asking. Also: a minimum number of sales per category, the worst category or a place to cut with each row, and the top few rows by default.
* **Field categories at import, with little friction.** Ideas to choose among: everything starts as unknown and nothing has to be answered before working; the app pre-fills a guess from the data, not from names (a field that is empty or zero on nearly every vacant parcel is probably a building field), for the user to accept on one screen; unknown fields are still offered, after the land ones. A session file change. A model could suggest categories too, in chat at Read-only. A category can be changed at any time after the session has started, since a field will sometimes be put in the wrong one; rebuilding the session, as adding a data source does, is acceptable if it comes to that. It may not: a category changes what is offered and ranked, not any land value, and an adjustment that already uses a field should keep working whatever the field is later called.
* **Amenity check scope:** the caller names the set of neighborhoods, as the pooled ratio study does, so "the other commercial neighborhoods" is the model's and the assessor's choice and the app assumes nothing. Also: null for `assessed_over_market` when the market premium isn't distinguishable; say what the neighborhood count is; say in the description what the check is for and isn't.
* **Ask first.** The server instructions tell a model to settle some things with the assessor before it works across a county: which property types and places are in scope and which neighborhoods are alike, whether the sale price is time-adjusted, which fields describe land, and which tables are the way they are on purpose (a $0 rate for condos).

### Not yet decided

* **A note on a land table** ("condos, deliberately $0"). An app feature with a session file change, not only an MCP one.

## As built (phase 3)

Items 1 to 10 under Agreed, above. 28 tools: 24 that read or check, 4 that edit.

**Using it.** Nothing new in the app's menus. A client that was already set up must reconnect to see the new tools, and its editing calls now need `session`. A session with a batch edit in it does not open in a build from before this phase.

**What it did to sizes** (on the test fixture; a county's rows are longer by the length of its names):

| | Before | Now |
|---|---|---|
| A `list_neighborhood_metrics` row | 370 to 470 characters | 230 to 250 (about 360 with the roll's study) |
| `preview_land_table` | 5,460 | 2,920 |
| `set_land_table` result | 2,945 | 312 |
| The tool list a client puts in the model's context (names, descriptions, input schemas) | 29,000 for 21 tools | 44,700 for 28 tools |

The last row went the wrong way: seven more tools and the new arguments cost about 16,000 characters in every conversation, before a single call. It would have been 50,600; the land table and filter grammars are now spelled out once each (in `preview_land_table`, `preview_land_tables` and `query_parcels`) and every other tool that takes one carries only its shape and a pointer. Worth watching for small-context models: the next saving would be fewer, broader tools, not shorter descriptions.

**Where the build differs from the plan above:**

* **The session id** is given out the first time a model sees a session, not when the session is opened, so sessions no model ever reads don't use up numbers. The counter is `last_session` in `mcp.json`; it is read again before each new id in case a second Land Painter has counted on. The `revision` offset from phase 1 is still there, though the id now does its job.
* **Read-only is still the first refusal.** An editing call without `session` at Read-only is told access is read-only, not that an argument is missing.
* **Neighborhood rows are flat objects with short names, not columns and an array of arrays.** That would have been about a third of the size again, but leaves a model counting positions. Numbers in these rows are rounded as the app shows them (ratios to 4 places, COD and CHD to 2); `flags` is judged before rounding.
* **`solve_rate` answers twice**, once per market, each answer shown against both markets, with a note when the two rates are more than 25% apart or when either rests on fewer than 5 sales. This is the "show both markets" decision applied to a tool that didn't exist when it was made. It solves for the median ratio only.
* **`pooled_ratio_study` takes the neighborhood filters as well as a list of ids**, so "the neighborhoods with parcels in this tract" is one call. With a parcel filter it pools the whole of each such neighborhood, not only the matching parcels.
* **Group-by is two tools**, `summarize_parcels` and `summarize_sales`, because what is worth summarising differs: a value's median for parcels, both markets' ratios for sales. A numeric field to group by is cut into 2 to 10 groups of about equal size.
* **Batches name their tables; a table can't be written inside an edit.** The cap is 500 edits. A neighborhood that already has the table it is sent is reported as unchanged and is not part of the action, so a batch that changes one neighborhood reads "Edit Land Table" in the Undo menu, and one that changes none records nothing.
* **`set_land_table`'s result has a `table_hash`** (the first 8 hex digits of a hash of the table as stored), and `get_neighborhood` reports the same one, so a model can check what is applied without reading the table back.
* **`undo_own_action` lists at most 100 neighborhoods** of a batch it undoes, with the total.
* **The size budget also covers** `query_parcels`, `split_check` and the batch results. A batch result cut short says so; the edits were all applied regardless.
* **Nothing from the adjustment helpers section was built.** A caller-named scope for the amenity check, `assessed_over_market` going null, and the ranking's row limit are MCP-only and small, but they belong with the rest of that section's decisions.

**New in the core** (no MCP imports, usable by the UI): `metrics.ratio_studies`, `ratio_by_neighborhood`, `improved_land_ratios`, `solve_rate`, a `roll_ratio` on each `neighborhood_table` row; `groupby.py`; the `SetLandTables` action and `Session.set_land_tables`; `MainWindow.apply_land_tables`.

**Tested.** As before, plus: each new tool against the core function behind it; the solver putting the median on target, with and without additions, and saying why when it can't; a batch as one action that undoes whole, replays from a saved file, and is refused whole for any one problem; the session id rising across replaced sessions and across a restart, and a stale one refused over the wire; rows held to the size budget without skipping any. The SDK conformance test calls every tool, the editing ones included.

**Not yet tried:** any of this in the real window from a real client, or on a real county. The timings of the new tools on a large session are unmeasured.

## The second run: what it showed

Nothing in this section is built. What was decided from it is marked, and [the plan](#the-plan-from-here) is at the end. After phase 3 a long-context model ran a regional job on the Lee County session (the barrier islands; 185 tables applied in batches) and was asked the same questions (`tmp/Claude_mcp_feedback_2.txt`). It was then asked to try the five tools it hadn't used.

**The headline:** the write side now carries the work and the analysis side still doesn't. The model again did its modelling offline, in Python, from the parquet files, and used the tools to find things, preview, apply and verify. A model without a sandbox would have stalled, or tuned every rate to two or three sales with `solve_rate`.

**What worked:** batch preview and apply in the named-tables shape, with one undo and the pooled before and after; figures that matched its offline arithmetic to the decimal; `pooled_ratio_study` with the roll on the same sales; `parcel_filter` to find a place with no neighborhood named for it (a census tract found Sanibel); and the server instructions, three of which ("two markets", "few sales, say so", "a $0 rate can be deliberate") it says changed what it did.

**One thing it got wrong:** that only `summarize_sales` takes a date range. `query_sales` does too.

### The biggest finding: size curves

The model built each land table as about fifteen size bands, generated and pasted by hand, because a land table has only a flat rate. It asks for "built-in size curves, so a table is three numbers and not fifteen bands".

**Decided: land tables get a marginal rate table.** Many jurisdictions value land this way, and assessors would want it as much as a model does. It is a feature of the app, which the tools then expose; it is not an MCP feature.

* **What it is.** The rate is no longer one number. The size axis is cut at breakpoints, and each stretch has its own marginal rate (its slope): the first 10,000 sq ft at $4.00, the next 30,000 at $1.50, everything above at $0.40. A parcel's base value is the sum over the stretches it reaches, so value rises continuously with size and never jumps at a breakpoint. The same thing can be written as points (size, dollars) joined by straight lines. A flat rate is the case with no breakpoints.
* **Where it sits.** A second rate model beside `flat` in `land_table.RATE_MODELS`. Adjustments apply as now: base value × multipliers + additions.
* **For a model,** a table becomes a handful of numbers, and a batch across a region is small enough to send once.

#### The design

**What is stored.** Rates and breakpoints, applied marginally, with an intercept:

```json
{"type": "marginal", "rates": [4.00, 1.50, 0.40], "breakpoints": [10000, 40000], "intercept": 0}
```

* There is always one more rate than there are breakpoints: the last rate runs on beyond the last breakpoint.
* **The intercept** is a value every parcel starts from before any units are counted (a site value). It defaults to $0, which is the usual case. Like the rest of the base value, it is scaled by the table's multipliers.
* No breakpoints is a flat rate.
* **Each neighborhood holds its own whole curve,** as it holds its own table today. A region-wide shape with a level per neighborhood is the same curve scaled: every rate and the intercept times a factor.
* **Not offered for the Lot unit,** where every parcel is 1 and a curve means nothing.
* CHD will rise under a curve, because value per unit falls with size by design. Understood and expected; its target isn't changed.

**The editor.** In the land table panel:

* "Rate model" becomes a dropdown: Flat rate, Marginal rate. Marginal rate is disabled when the unit is Lot.
* Choosing Marginal rate puts a figure directly underneath: the neighborhood's sales, size against price, with the curve drawn over them. Switching from a flat rate starts as one stretch at that rate, so no value changes until something is edited.
* A numeric entry sets the number of breakpoints. A breakpoint that is added lands on the curve as it stands, so adding one changes nothing until it is moved.
* A breakpoint is dragged in both directions: across for its size, up and down for its dollar value.
* Touching a point puts its size and dollar value into two boxes below the figure, so a clean number can be typed instead of dragged to.
* Switching back to Flat rate turns the curve into one rate: the rate from its low point to its last corner. (Its first rate was the other candidate; it overstates every parcel but a small one.)

Also agreed for the editor:

* **A dragged point moves alone.** The points after it keep their dollar values, so the two rates either side of it change and nothing else does.
* **A handle for the last rate** at the right edge of the figure, moving only up and down, since the stretch beyond the last breakpoint has no point of its own.
* **Limits:** a breakpoint can't cross its neighbours, and a point can't drop below the one before it (a negative rate). A rate that rises with size is allowed, and flagged.
* **A third box, the stretch's rate,** beside size and dollars, because a clean dollar value rarely gives a clean rate.
* **Sales are plotted with the table's adjustments taken out,** so they can be compared with the curve, which is the base value. Otherwise every lake sale sits 30% above the line and looks like a bad fit.
* **Vacant prices and improved residuals in different colours,** each able to be hidden (the both-markets decision).
* **A log option on the size axis,** and a strip showing where the neighborhood's parcels fall, since sizes are heavily skewed.
* **A "scale all rates" control,** which is how a level is set.

**What else has to learn about it** (none of it done):

* Wherever one rate is shown or assumed: the neighborhood tree and the metrics list's rate column, the export (`export.py` reads `rate.rate`), the land table panel's load and save, the multiplier Guess.
* `solve_rate` solves for a flat rate. For a curve it should solve the scale.
* The tools: the table JSON and its validation, a `scale` on batch edits in place of `rate`, and the size fit (step D).

#### As built so far

**The rate model:** `land_table.MarginalRate`, registered in `RATE_MODELS`, so a table with one evaluates, journals, saves, reopens and undoes like any other, and every metric runs on it. It gives its corners as points and is rebuilt from them (what the editor drags), takes a new breakpoint on the curve as it stands, drops one leaving the other corners in place, is scaled, and gives the one rate from its low point to its last corner.

**The editor,** in the land table panel, as designed above:

* The figure is `ui/rate_curve.py`, drawn with `QPainter` like the histogram slider, so there is no plotting dependency. Vacant sales are filled green dots and improved sales open blue circles; the curve and its handles are in the draft's amber; the last-rate handle is a diamond.
* What it plots comes from `metrics.base_value_evidence`: each usable sale directly in the neighborhood as (units, the base value it implies), which is its market land value less the table's additions, divided by its multipliers.
* The chart runs to the 98th percentile of sizes and values. Sales beyond that are counted in a corner ("2 sales off the chart"), not drawn. The range is not refitted while a handle is being dragged, so the axes don't move under the cursor.
* Dragging updates the draft at once and runs the costly preview after a pause, as typing an adjustment's amount does.
* Under the figure, the table in words ("$1,500 to start, then $2.60 to 7,000 · $1.60 to 11,000 · $0.90 beyond"), with a line in amber where a rate rises with size.
* **Switching back to a flat rate** takes the rate from the curve's low point to its last corner, not its first rate.
* **Adding a breakpoint** with the numeric entry puts it at a round number in the middle of the widest stretch in view. **Removing** takes out the selected breakpoint, or the last when none is selected. At most 12.
* Choosing Marginal rate takes the Lot unit off offer, and the Lot unit takes Marginal rate off offer.
* A typed value takes effect when it is finished (Enter or leaving the box), not per keystroke.

**Two things about the intercept** that follow from where it sits and could be otherwise: it is scaled by the table's multipliers (a $15,000 intercept under a ×1.3 lake adjustment is $19,500), and a parcel with zero units is worth the intercept.

**In the tools:**

* **The table JSON** takes a marginal rate where it takes a flat one: `{"type": "marginal", "rates": [4, 1.5, 0.4], "breakpoints": [10000, 40000], "intercept": 0}`. What a tool returns can be sent straight back. It is held to what the editor can build: rates and intercept of 0 or more, breakpoints above 0 and ascending, one more rate than breakpoints, at most 12 breakpoints, and not with the Lot unit. Every problem is reported at once.
* **`scale` on a batch edit,** in place of `rate`: a factor on the table's rate. Name the curve once under `tables` and give each neighborhood its level with `scale`; or leave `table` out and give only `scale`, which keeps the neighborhood's own table, curve and all, and moves its level. It works on a flat rate too. A single `rate` against a marginal table is refused, since it would replace the curve, and the refusal says to use `scale`.
* **`solve_rate`** solves a marginal table's level: the scale that puts the median ratio on target, with the shape kept. `solves` says which was solved, `rate` or `scale`, and the answer is in the field of that name. A flat rate is solved as before.
* **Rows that show a rate** (`list_neighborhoods`, `list_neighborhood_metrics`) show null for a marginal table and add `"rate_model": "marginal"`, on those rows only, so a null rate isn't read as no table.
* **The instructions** describe a marginal rate table, say to prefer one to a ladder of size adjustments, and say that a region usually shares a shape with a level per neighborhood.
* **The export** writes a marginal table's rates, breakpoints and intercept as JSON in a `rate_table` column of the land tables file. The per-parcel `rate` column is empty under a curve, where no one rate applies; `base_value` has the curve's value.

**Not done:**

* The multiplier Guess, and the app's own Check against market, are unchanged: both work from land values, so they run on a marginal table, but neither has been looked at with one.
* The editor has been driven by tests and looked at as an offscreen rendering, not used by hand. The tools have not been tried from a real client.
* The tool list is 50,700 characters with the marginal rate in the table schema (47,700 before).

A session with a marginal table in it won't open in a build from before this.

### Small fixes (agreed)

| Where | Change | Why |
|---|---|---|
| `query_sales` | Take `filter` and `fields`, as `query_parcels` does | "I couldn't get sale rows with parcel attributes for a place." The gap that sent it to the files |
| Batch results | By default the pooled line and only the neighborhoods that are flagged or changed most; every row on request | 185 edits returned about 40,000 characters, which is the size budget, one line per neighborhood |
| New `set_rates` | Change the rate of many neighborhoods and leave their adjustments alone | Re-levelling a region meant sending every adjustment again to change only rates |
| Roll figures | The roll's full ratio study wherever only its median is given (`summarize_sales`) | Its post-hurricane roll figures were its own, not the app's |
| `split_check` | The neighborhood filters the lists have | It could only page the county list from the top, and found its neighborhoods by luck |
| `split_check` | Mark a row that looks like a data problem | The top row was at 20 times cost with nothing to say so |
| `check_adjustment_against_market` | Refuse below a minimum number of sales with the amenity; lead with a one-line verdict | It returned an upper bound of +12,600% from 2 sales of 24. A small model would quote the point estimate |
| `compare_neighborhoods` | Sales against parcels within each group only, when that is what is asked; a vacant-only choice | Three neighborhoods returned all 15 pairings |
| `get_spatial_clustering` | Say why the null mean isn't near zero | −0.34 against a null of −0.19 is hard to read |
| Server instructions | A worked recipe (find the place, check the roll's benchmark, pick a structure, propose rates, preview, compare to the roll, apply), and "compare neighborhoods before borrowing one's numbers for another" | It borrowed Sanibel's relationship for Captiva and found afterwards that they differ |
| Refusals and notes | Say what to do next: "3 sales: this rate is not supported; use the regional level" | For a model that would otherwise take the number |

### Decided

1. **An edit may name its neighborhood as well as number it.** The model inferred ids from the sorted order of names instead of looking them up, which holds for imported neighborhoods and breaks after any split. An edit can carry the neighborhood's `name` beside its id and is refused when they don't match. Names alone are not accepted, since two neighborhoods can share one.
2. **Sale flagging from the MCP:** at Full access only, with a rationale, journaled and undoable like a table edit, attributed in the Undo menu the same way. Moved here from Later candidates.
3. **No date filters on the metric tools.** The app has no date filter, so those would be figures the user can't see in the window. The app's way to leave sales out is to disqualify them, which item 2 lets a model do. `summarize_sales` by period stays, as a way of looking.
4. **Modelling goes into the app, not out to files.** The preference is for a model to show its work by pointing at the application, not to do everything out of band. So the tools a model lacked are built as things the app computes and can show, which a model then calls:
   * a fit of the size curve (the marginal rate table's breakpoints and slopes) for a neighborhood or a set of them, from vacant sales, from improved sales, and from the roll, each separately;
   * a rate proposer: given a structure and a set of neighborhoods, levels from the roll's level and the sales evidence, shrunk towards the region where a neighborhood has few sales, with leave-one-out statistics beside the in-sample ones;
   * roll replication: the unit and structure that best reproduce the previous roll in a neighborhood, with the roll's typical level and class discounts.

   The size fit comes first, with the marginal rate table, since the editor's scatterplot is where it would be shown. The other two need the method settled by the appraiser before anything is built.
5. **Not now:**
   * *A sales export to a file.* It makes out-of-band work safe, which is the opposite of what is wanted. It stays under Later candidates.
   * *A preview token.* `set_rates` and the marginal rate table remove most of the payload that was being sent twice. Look again if they don't.
   * *Pooled versions of the single-neighborhood tools.* With phase 4, since the ranking is being reworked there anyway.

### Still undecided

* **Field keys with the file path.** Decided against in phase 3, and this is the second model to name it the main source of bulk, three times in one round. Still not settled: a shorter key is one more name for a model to keep straight.

### The plan from here

| Step | What | Touches |
|---|---|---|
| **A. Small fixes** (built) | The table of small fixes above; `name` beside id on edits; rate-only edits | MCP only |
| **B. Sale flags** (built) | A tool to flag sales (disqualify, known good, clear) with a rationale, at Full access; the window refreshes as it does for the user's flagging | MCP, a little of the window |
| **C. Marginal rate tables** (built) | The rate model, its evaluation and storage; the editor with the sales scatterplot and draggable breakpoints; then the table JSON, validation, a `scale` on batch edits and `solve_rate` for it. See [the design](#the-design) | The app, the session file, then MCP |
| **D. Size fit** (built) | The curve fitted from each market and from the roll, shown in the editor and returned by a tool | Core, the editor, MCP |
| **E. Both markets and field categories** (built) | Phase 4 as already recorded: two figures in Guess and the ranking, field categories at import, the amenity check's scope and verdict | The app, the session file, MCP |
| **F. Rate proposer, roll replication** (built: core, tools, and the Propose Levels view) | After the method is settled | Core, a view in the app, MCP |

A and B are built (below). C is the one that changes what a land table is, and D, and much of F, wait on it.

### Step E: what was decided, and what is built

Step E is three pieces, all built: both markets in Guess and in the ranking, field categories, and Check against market. None has been used by hand or on a county yet.

#### Decided

Items the appraiser answered are marked. The rest are the recommendations put to them, which they did not object to; they should be checked when each piece is used.

**Guess**

1. Two lines in the adjustment dialog, one for vacant sales and one for improved, each with a Use button. No figure is filled in until one is chosen.
2. A market with too few sales is still shown, greyed, with its count. Use is off below 3 sales.
3. The multiplier and the per-unit addition both rest on sales, so both are split. The flat addition compares land values inside the neighborhood and uses no sales, so it stays one figure.
4. Each multiplier figure shows the matched sales' median ratio now and with it.

**Ranking**

5. *(Answered.)* A strength in each market, in two columns, sorted by the vacant one, or by the improved one where the neighborhood has too few vacant sales, saying which. The other candidate was one strength weighted by each market's share of its population that sold (vacant sales ÷ vacant parcels against improved sales ÷ improved parcels). The simpler rule was chosen as cleaner, with the note that it will have edge cases; both columns are always shown so those can be seen.
6. A category needs 3 sales to count in a categorical field's ranking.
7. Each row says where the effect is: the category that stands furthest from the rest, or the cut across which the residuals differ most.
8. Numeric fields that track each other almost exactly are one row, naming the others.

**Field categories**

9. *(Answered.)* Land, building, unknown, and a fourth for accounting variables that aren't parcel attributes at all (ids, roll values a user has typed as characteristics): "other".
10. *(Answered.)* The pre-filled guess: a field that is empty or zero on nearly every vacant parcel is probably a building field. A vacant parcel is one with a depreciated cost of zero where cost is mapped, and one with a vacant sale otherwise; "nearly every" is 95%. It is a guess for the user to correct, not a ruling.
11. A category column in the import review screen's field table, pre-filled, with nothing required.
12. Building and other fields are left out of the ranking, and listed last (not hidden) where a filter's field is chosen.
13. *(Answered.)* A model that puts a building field in a land table is warned in the preview, not refused. The assessor knows their data better than the app does.
14. A category can be changed later in the Data Sources dialog, without a rebuild, since it changes what is offered and no value.
15. A session from before categories gets the guess when it is opened, and unknown for the rest.

**Check against market**

16. A third scope in the app's dialog beside "this neighborhood" and "all": this neighborhood's parent and everything under it. The tool takes a list of neighborhoods.
17. The app's dialog gets the verdict line and the 5-sale minimum the tool has, so the two agree.
18. The tool is renamed `check_land_building_allocation`, which is what it answers. The dialog's button keeps its name.

#### As built: both markets (items 1 to 8)

In the core, so the app and the tools give the same answers:

* **`metrics.guess_multiplier`** returns a figure for each market in place of one blended figure: the multiplier, the market's value per unit, the sales it rests on, and the matched sales' median ratio before and after. A market with nothing to say gives its reason.
* **`metrics.per_unit_fit`** takes a market, and the dialog and the tool call it once for each.
* **`metrics.residual_signal`** measures each field on the vacant sales and on the improved sales separately. A building attribute that is zero on all vacant land is constant there, so it has no vacant strength and drops out, where pooled it ranked first. Rows carry both strengths, where the effect is, and the twins folded in. It takes a set of fields to leave out, which the categories will use.

In the app: the adjustment dialog's Guess shows the two lines with their Use buttons, and the ranking dialog has Vacant and Improved columns and a "Where the effect is" column.

In the tools: `suggest_adjustment_amount` answers under `vacant` and `improved` for multiply and for add with per, and leaves `amount` null for those; `rank_adjustment_candidates` gives both strengths, `basis`, `where` and `also`, and returns 10 rows by default (20 before).

**Differences from the decisions:** the per-unit figures don't show a median ratio before and after (item 4 is done for the multiplier only). A field is left out of the ranking only when it can't be measured on the basis market; until categories exist, a building field still ranks among the improved sales when the ranking falls back to them, and the tool's note says so.

#### As built: Check against market (items 16 to 18)

* **One reading, in one place.** `allocation.verdict` writes the sentence to read first, and the app's dialog and the tool both show it, in the same words. The dialog leads with it in bold.
* **The 5-sale minimum is in the core** (`amenity_allocation`): with fewer than 5 improved sales on either side of the amenity there is no estimate, and the reason is given. Before, the tool applied it and the dialog didn't.
* **An assessed-to-market share is not given** against a market premium that can't be told from zero, in either place.
* **The middle scope.** The dialog has a third choice, the neighborhood's parent and everything under it, named for the parent ("Cape Coral and everything under it"), disabled for the root. The tool's `scope` takes `parent` too, and `neighborhoods` takes a list in its place, for a set the model and the appraiser have agreed are alike.
* **The tool is `check_land_building_allocation`.** Its description says first what it answers and that it is not a check of an adjustment's size. `check_adjustment_against_market` is gone; a client must reconnect.
* The tool's `neighborhoods` count is explained: the neighborhoods the sales are in, and only those with a land table count.

#### As built: field categories (items 9 to 15)

* **Stored** in the import configuration, with the session: `field_categories`, a category for each characteristic key; a field not listed is unknown. A session from before this has none, which is told apart from "all unknown".
* **The guess** (`review.guess_field_categories`). From the mappings: a column also mapped as a unit of measure is land, as a cost is building, as a roll value or the neighborhood code is other. From the data: a field that is empty or zero on at least 95% of vacant parcels and filled in on at least half of built ones is building. A vacant parcel has a depreciated cost of zero, or, with no cost mapped, a vacant sale. It needs 20 vacant and 20 built parcels before it says anything from the data. Beyond the mapped units it never says land.
* **At import,** the review screen's characteristics table has a "Describes" column, pre-filled from the guess. Nothing is required, and a choice the user has made is never overwritten by a later guess.
* **Later,** File → Data Sources → Field categories… lists every characteristic with its category, a filter box, and "Guess the unknown ones". OK stores the choices at once: no rebuild, no recalculation, and not an undoable action, because nothing of value changes.
* **An old session** gets the guess the first time it is opened, and that is saved, so a correction made afterwards stands.
* **What a category changes.** Building and other fields are left out of the ranking of candidate fields, in the dialog and in `rank_adjustment_candidates` (which reports how many, and takes `every_field` to rank them anyway). Where a filter's field is chosen, land fields come first, then unknown, then building and other, marked "(building)" or "(other)" and not hidden.
* **For a model:** `list_fields` gives each field's category. A previewed table with an adjustment on a building or other field comes back valid with a `warnings` entry naming the adjustment and the field and saying to check with the appraiser. It is not refused, and `set_land_table` applies it.

**Differences from the decisions, and things found on the way:**

* A file added later through Data Sources gets the "Describes" column too, but no guess: its fields start unknown.
* Driving the real import wizard showed a wrong guess: the wizard suggests any column with "area" in its name as the Area unit, so a building's floor area was mapped as a unit and so called land. The data now outranks the unit mapping: a measure of land is not zero on vacant land.
* The guess reads every characteristic column of every parcel-level file once. On a large county that is a noticeable pause on the review screen and on first opening an old session; it has not been timed on one.

**Tested** as the other steps are, and the import wizard was driven offscreen through to the review screen with the new column. **Not yet tried** by hand or on a county.

### Step F: the rate proposer and roll replication

Built in the core and as tools. No view in the app yet: that is the part still to design. Run on test data only.

#### Decided

1. **What a thin neighborhood leans on:** where the previous roll had it, moved by how far the market has shifted from the roll across the set. Without roll land values, the set's own level.
2. **How strongly:** the weight on a neighborhood's own sales is n ÷ (n + k) for its n sales, so k is the number of sales at which its sales are trusted as much as its anchor. **k is chosen by leave-one-out, from a table that is shown.** Each candidate (0, 1, 2, 5, 10, 20, 50, and the anchor only) is scored by predicting every sale from a level worked out without that sale; the one whose predictions scatter least is used. The table is returned whole, so it can be seen whether leaning on the anchor helps in this region at all, and another k can be given. No number has to be supplied up front. The cost, accepted: k can differ between regions, so the same number of sales can count for more in one place than another.
3. **Both markets, kept apart.** Vacant and improved sales get separate proposals, never blended. Picking one, or a point between them, is a one-off judgment about a place.
4. **Leave-one-out beside in-sample,** for every candidate k. In-sample flatters, because each sale helped set its own neighborhood's level.
5. **It proposes; it applies nothing.** The model, or the assessor, states the rates.
6. **Roll replication goes as far as the unit and the size curve,** and no further. No adjustments are taken out or looked for: any field tied to location would pass for one.

#### As built

**`levels.propose_levels`, and the tool of the same name.** For a set of neighborhoods and one market:

* Each sale says what its neighborhood's level is: the base value it implies (its market land value with the adjustments taken out) ÷ the structure's value for that parcel at level 1. A neighborhood's own level is the median of those.
* The roll's level for a neighborhood is the same thing from its parcels' roll land values. The shift is the median, over the set's sales, of a sale's level ÷ its neighborhood's roll level. The anchor is the roll's level times the shift.
* The proposal blends the two in logs, with the weight above. A neighborhood with no sales takes its anchor. One the roll says nothing about leans on the set's own level.
* With a `table`, every neighborhood is levelled under that structure; without, each under its own applied table, and those with none are counted as not levelled. A flat rate is proposed as a rate (any rate in the structure is ignored); a marginal rate table keeps its shape and is proposed as a scale. A row says which.
* The result is one row per neighborhood with both markets side by side (sales, own level, anchor, weight, proposal), paged and held to the size budget; and for each market the anchor used, the shift, k, who chose it, and the table of candidates with leave-one-out and in-sample COD and median.
* It notes when held-out sales scatter much more than the in-sample figure says, and that two markets mean two sets of levels.
* The levels go straight into `preview_land_tables` as each edit's `rate` or `scale`.

**`size_fit.replicate_roll`, and the tool of the same name.** For each unit of measure, the one rate and the marginal rate table nearest the roll's land values over the set (one shape, a level per neighborhood), best first, with the COD of each against the roll. For the Lot unit there is only one value per neighborhood to fit. Nothing is taken out of the roll's values first.

**On test data:** with 20 clean sales in each of 12 neighborhoods and a roll that was a poor guide, leave-one-out chose to lean on the sales (k of 2 or less) and the levels came within 5% of the true rates. With 3 noisy sales each and a good roll it chose to lean on the roll (k of 10 or more), and the blended levels were nearer the truth than the raw ones. Levels fed to a batch preview put the region's median ratio within 3% of 1.

**Choices made that could be otherwise:**

* k is picked by the lowest leave-one-out COD. COD measures scatter about the median, not distance from 1; the median is shown beside it.
* The shift is worked out from all the sales and is not recomputed with each sale left out. With hundreds of sales the difference is nothing; in a set of a dozen sales it slightly flatters the anchor.
* A level is a median, as in the size fit, so one wild sale doesn't move it.
* One k for the whole set and market, not one per neighborhood.
* The roll is a poor anchor where it booked land low (the split check finds this). The tool's description says so; nothing detects it.

#### The margin on a level

**Decided:** no line is drawn at a number of sales. The right count depends on the neighborhood, so every proposed level carries a margin instead: roughly how far off it could be, as a percent of it.

**As built** (`levels.standard_errors`; each tool row's `margin`, and `anchor_margin` for the market):

* **A neighborhood's own level** is a median of its n sales. Its error is the sales' scatter ÷ √n, times √(1 − n ÷ parcels), where parcels is the neighborhood's parcels in that market. So it narrows with more sales, widens when they disagree, and narrows again when the sales are a large share of the neighborhood: four sales out of 8 parcels is nearly a census.
* **Parcels in a market:** those with no depreciated cost are the vacant ones. Where no cost is mapped every parcel counts.
* **The scatter** is the neighborhood's own, with the set's typical scatter counted as one more sale. One or two sales can't say how much they disagree, and this has no cut-off either.
* **The anchor's error** is how far neighborhoods' own levels sit from their anchors across the set, less the part the sales' own errors account for. Without that subtraction, a region of thin noisy neighborhoods would make a good anchor look bad. A neighborhood with no sales has this as its margin.
* **The proposal's error** combines the two by the blend's weight.
* **The margin** is two standard errors, as a percent. It is approximate and is not called a confidence interval.

**Choices made that could be otherwise:**

* The set's scatter counts as one sale when blended into a neighborhood's own. (The first idea was the n ÷ (n + k) weight, but with k of 0 two sales that happen to agree would get a margin of nothing.)
* Resales count as sales, so a neighborhood can show every parcel sold and a margin of 0 on its own level.
* Size matters directly only when sales are a large share of the parcels. A large neighborhood's margin is wider mostly because its sales disagree more.

#### The view in the app

The decision was that a model should show its work in the application. Built as **Tools → "Propose Levels…"** (`ui/propose_levels.py`). Run on test data only.

**Decided:**

1. Nothing is chosen for anyone. Every row's "Use" starts empty; buttons fill the selected rows, or every row when none is selected.
2. "Use" offers Vacant, Improved and Midpoint, and a level can be typed.
3. "This table for all" stays, off by default, with a warning that it replaces each neighborhood's unit, curve and adjustments.
4. Roll replication is one line at the top, with a button to see the curve.
5. The dialog first. A model opening it with its choices filled in waits.

**As built:**

* **Not modal,** like Neighborhood Metrics. It opens on the selected neighborhood and everything under it; the neighborhoods above it can be picked instead. Double-clicking a name selects that neighborhood on the map.
* **Structure:** each neighborhood's own table (those without one are left out, and counted), or one table for all, taken from any neighborhood above or under the scope.
* **What thin neighborhoods lean on:** the roll moved by the market, or the region's own level. The roll choice is off where no roll land value is mapped.
* **The leave-one-out table,** both markets side by side, held-out COD beside in-sample, the row in use marked. Clicking a row in a market's columns uses it for that market; a button goes back to what leave-one-out chose. Beside it, for each market: its sales, what it leans on, who chose k, and the margin of a neighborhood with no sales.
* **One row per neighborhood:** current, roll, and for each market the sales, own level, proposal and margin. A proposal's text fades as its margin widens, with no step, and the margin is a column to sort by.
* **"Improved vs vacant"** is the gap between the two proposals, highlighted where their ranges don't overlap.
* **Midpoint** is halfway in proportion (the geometric mean): as far above one proposal as below the other.
* **A line under the table** gives the pooled vacant ratio study and the improved median, now and under the choices made.
* **Apply** writes the chosen rows as one action, the same one a model's `set_land_tables` makes, so it reads "Undo Edit 7 Land Tables". The proposals are then worked out again against the new tables.
* **A change of k keeps the choices,** and a market's choice follows that market's new proposal. A change of scope, structure or anchor clears them.
* **If the session changes under the dialog** it says so and will not apply until refreshed.
* **An unapplied draft in the land table panel is kept.** If the draft is on one of the chosen neighborhoods, nothing is applied and a message says to apply or discard it first.

**Not done:**

* **A model opening this view** with its choices filled in for the assessor to accept.
* `solve_rate` still takes one neighborhood; for a set this is what to use.
* The tool list is now 61,400 characters for 32 tools.

### As built: a region at once (the single-neighborhood tools)

The second run's work was regional, and `rank_adjustment_candidates` and `get_spatial_clustering` took one neighborhood. Both now take `neighborhoods` (a list, with `include_children`) in place of `neighborhood`. No new tools.

* **Each neighborhood's level is taken out first.** A residual is measured from its own neighborhood's median, in each market. Otherwise anything that differs between neighborhoods would rank, or cluster, simply because the neighborhoods sit at different levels, which is a question about rates and not about adjustments or location inside them.
* **Ranking a region** (`metrics.pooled_residual_signal`): each neighborhood under its own applied table, both markets apart as for one neighborhood, the same exclusions, twins and "where". A neighborhood with one sale in a market has nothing left once its level is removed and is left out of that market. A candidate `table` is for one neighborhood only.
* **Clustering over a region** (`spatial.residual_autocorrelation` with `by_neighborhood`): a sale's neighbors can lie across a boundary, so what is found is a pattern in space that the boundaries and tables don't explain. At most 5,000 vacant sales, because every sale is compared with every other.
* **Where a cluster is.** When clustering is significant, for one neighborhood or a region, the result lists the five sales whose surroundings run highest and the five lowest, each with its parcel key, neighborhood, its own ratio against its neighborhood's median and its neighbors'. This is the part of the map to look at. It is given only for a significant result.

**Not done:** `solve_rate` still takes one neighborhood. For a set, `fit_size_curve` already gives a level for each (with `breakpoints: 0` that is a flat rate and a scale per neighborhood), and levels that lean on the region where sales are thin are step F.

The app's own metrics panel still tests the selected neighborhood only; the regional forms are in the tools and the core, with no view in the app.

### As built (step D: the size fit)

A marginal rate table fitted to the evidence, for one neighborhood or for a set sharing a shape, separately for each market. In the core (`size_fit.py`), in the editor, and as the tool `fit_size_curve`. 30 tools now. Driven by tests and synthetic data only: it has not been run on a county's sales.

**The method.** These are choices, made so there was something to try; each could be otherwise, and they are the kind of thing an appraiser should have a view on.

* **Evidence** is each point's base value, with its neighborhood's own adjustments taken out, against its size: a vacant sale's price, an improved sale's price less depreciated cost, or a parcel's previous roll land value. Each market is fitted on its own.
* **Relative error.** The fit minimises the squared error of curve ÷ evidence − 1, so a small lot and a large tract count alike, as in a ratio study.
* **Rates never rise with size.** A fitted curve's rates are 0 or more and fall or hold from each stretch to the next. That is a constraint, not a finding: it keeps noise from bending the curve, and it means a market where value per unit truly rises with size comes back as one rate. The editor can still draw a rising rate by hand.
* **Breakpoints** at round sizes (two significant digits), chosen among the deciles of the evidence's sizes by trying every combination, then nudged among finer candidates. At most 4, because every combination is tried.
* **No breakpoint that changes nothing.** Where the rates either side of a breakpoint come out equal it is dropped, so a fit can return fewer than were asked for.
* **One round of trimming:** points more than 3 robust standard deviations from the curve, and more than 25% off it, are left out and the curve refitted.
* **A set of neighborhoods shares the shape; each has a level.** The fit alternates between the shared curve and a level per neighborhood (the median of evidence ÷ curve there), with the levels scaled so their middle is 1. The levels are plain medians with no shrinkage: a neighborhood with two sales gets a level from two sales. Shrinking them towards the region is step F.
* **The intercept** is fitted only when asked for.

**What it reports:** the curve as a marginal rate ready to be a table's rate; how many points it rests on and how many were left out; the COD of curve ÷ evidence, and the same under the one rate fitted to the same points, so whether a curve buys anything can be seen; and, for a set, each neighborhood's scale and point count (the first 100, most points first), with a note when some rest on fewer than 5.

**In the editor,** a "Fit curve to…" button beside "Scale all rates", with three choices: vacant sales, improved sales, the previous roll. It uses the number in the breakpoints entry (4 at most), takes the draft's adjustments out of the evidence as the figure does, replaces the draft's curve, and says underneath what it fitted to and the two CODs. Nothing is applied. When there is too little to fit, it says so and leaves the curve alone.

**Timing:** under a second for 20,000 points in 300 groups with 4 breakpoints, on synthetic data.

**Not done:** the figure doesn't draw the roll's points, or the three fits beside each other; a fitted curve replaces the draft's and the others can only be seen one at a time. The tool list is now 53,100 characters.

### As built (steps A and B)

29 tools: 24 that read or check, 5 that edit. Not yet tried in the real window or on a county.

**Step A, as in the table of small fixes, with these differences:**

* **There is no `set_rates` tool.** An edit in a batch may leave `table` out and give only a `rate`: the neighborhood keeps the table it has and gets the new rate. So re-levelling a region is `set_land_tables` with `{"neighborhood", "rate"}` edits, it can be previewed like any batch, and the tool list is one tool shorter. A neighborhood with no table to keep is an error for the whole batch.
* **Batch results list the notable neighborhoods by default:** those with a statistic out of range, plus the 10 whose median moved most, worst first, at most 50. `show: "all"` lists every one. Either way the result says how many were left out and how many neighborhoods in the batch have no vacant sale to judge their table by.
* **`name` is a check, not a way to address a neighborhood.** `set_land_table`, `apply_land_table_to_children` and each batch edit take it; a name that isn't the id's (ignoring case) refuses the edit and says to look the id up. The instructions now say never to work an id out from a name or a position.
* **`query_sales`** takes `filter` and `fields`, and gives each sale's roll land value when one is mapped.
* **`summarize_sales`** gives the previous roll's whole ratio study per group, as `previous_roll`, in place of its median.
* **`split_check`** takes the neighborhood filters when grouped by the session's neighborhoods (only `name_contains` for the imported codes). They choose which groups are listed, each with its rank in the county; the statistics stay county-wide. A group whose building value is 10 times its cost or more, or a tenth or less, is marked `suspect`. That threshold is a guess, and the app's own split check doesn't mark anything.
* **`check_adjustment_against_market`** leads with `verdict`, a sentence. With fewer than 5 sales on either side of the amenity it gives no estimate and says why. When the market premium can't be told from zero, `assessed_over_market` is null. These are in the tool only: the app's Check against market dialog still shows whatever the regression returns.
* **`compare_neighborhoods`:** with sales against parcels, effect sizes are given only within each group unless `pairs: "all"`; `vacant_only` counts only vacant sales.
* **`get_spatial_clustering`** says in its description to read rho against the null mean, and why that isn't zero.
* **Instructions:** a six-step recipe for a regional job, including comparing neighborhoods before borrowing one's figures for another, and that sales are left out by disqualifying them, since the metrics have no date filter.
* **Not done:** "refusals and notes that say what to do next" was done for `solve_rate`'s few-sales note and the new refusals only, not as a pass over every message.

**Step B.** `flag_sales` sets disqualified, known_good or unflagged on sales named by `sale_id`, or selected as `query_sales` selects them (neighborhood, filter, type, date range, current flag), or both. With neither, nothing is flagged. It is one journaled action with the model's rationale, reads "Undo Flag Sales (client)" in the menu, is announced in the status bar, and `undo_own_action` takes it back. The window refreshes exactly as it does for the user's own flagging, which now goes through the same function.

**The tool list** is 47,700 characters for 29 tools (44,700 for 28 before these steps). It reached 52,200 before the repeated arguments were cut down: a filter after the first is an object with a one-line description, and `session`, `expected_revision` and `name` are described briefly.

### Confirmed from the first run

`rank_adjustment_candidates` is still mostly noise, for the reason already recorded: improved sales are pooled in, and building and id fields are offered. `check_adjustment_against_market` is still the hardest to read. Both wait on phase 4.

### What the tools found about the tables applied

Recorded because they bear on work already in the session, not on the tools:

* **Boca Grande.** `split_check` puts seven of its neighborhoods among the county's twelve highest for roll building value against depreciated cost (3.5 to 5 times; the county median is 1.11). Location value is sitting in the building figure there. The model's +20% follows ten vacant sales; the improved market points higher.
* **Captiva.** Its level was set by borrowing Sanibel's vacant-to-improved relationship. `compare_neighborhoods` then showed Captiva's main gulf-front neighborhood is 43% small multi-family, against 2% for Sanibel's. The model calls its +14% shakier than it presented.

## Later candidates

* **Pointing at the map:** select a neighborhood, highlight a set of parcels, zoom to them (the Compare tab already drives the map this way).
* **Suggesting neighborhood edits.** Wanted, but it comes in two parts with very different needs:
  * *Attribute-driven* edits need no spatial reasoning and could come first: split by filter, convert an adjustment to a child, merge two neighborhoods the Compare statistics show to be alike. They would arrive as copilot suggestions.
  * *Boundary* edits (where to draw a line, which parcels to move between siblings) need spatial inference. That takes new tooling before it is worth offering: map screenshots for vision models, and spatial summaries a text-only model can use (adjacency, contiguity, where ratios cluster within a neighborhood). Even then, expect it to work well only with a high-end vision model.
* **Seeing the map:** return a screenshot of the map as an image. Mostly valuable as groundwork for boundary suggestions.
* **Export** to a path the human approves.
* **stdio bridge** for clients without HTTP support.

# Testing

* `tools.py`: plain pytest against the existing synthetic sessions. For each metric tool, assert the result equals what the core function returns, so the model and the UI can't drift apart.
* `validate.py`: each invalid table shape gives a specific, readable error.
* Protocol: the official SDK's client (a test-only dependency) connects, lists tools and calls each once. Plus direct tests of the token check, the `Origin` check, bad JSON, unknown methods and oversized requests.
* Bridge and writes: offscreen Qt tests, as in `tests/test_app.py`: a model write refreshes the window, is undoable, is refused while a modal is open, and is refused at Read-only.
* Access level: a new or reopened session is at Read-only, whatever the previous one was set to.
* Separation: with `land_painter.mcp` made unimportable, the app starts normally with no menu item. (When packaging is taken up: a check that the standard bundle contains no `land_painter/mcp` modules.)

# Open questions

* The undecided items under [Planned (phase 3)](#planned-phase-3-from-the-first-county-scale-run).
* Field keys with the file path, still.
* Whether a model can open the Propose Levels view with its choices filled in.

## Shelved

* **Builds and distribution.** Two builds is the current intent, but nothing is decided or built until the feature works locally. Still to settle then: who gets the MCP build and how, and whether IT wants a ThreatLocker rule keeping it off coworkers' machines.

## Decided

* Land tables are the primary target. Neighborhood edit suggestions are wanted later, once there is tooling for spatial inference.
* Prove the feature locally, from source, before any packaging work or IT involvement. No registry or other machine-level switch.
* Two access levels for now: Read-only (default) and Full, switched from the same Tools submenu that enables the server. The level is never saved: every fresh session starts at Read-only.
* The all-neighborhoods metrics table gets a UI view: Tools → Neighborhood Metrics, a pop-up like the split check, in both builds.
* The server is hand-rolled on the standard library, with no streaming unless use shows it is needed.
* Copilot (ghosted and button-driven suggestions) is the eventual goal, not yet designed. Its suggestions will be kept in memory only.
* Use at your own risk. In-house models are recommended; cloud models are not blocked.
