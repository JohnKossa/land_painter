# MCP Server — Design

Status: **phases 0 to 3 are built** (the spike; read-only access: the server in the app, every Reading and Checking tool, and the Neighborhood Metrics view; Full access: the editing tools, the access switch, attribution and the mid-edit refusals; then the changes from the first county-scale run: a session id, smaller results, the arithmetic tools and batch edits). The changes that run asked of the app itself (both markets in Guess and the ranking, field categories) are planned, not built. Packaging, Copilot and everything after are design only. Where the build departed from the design, the text below has been brought in line and the difference is listed under [As built](#as-built-phase-1). Decisions marked **Proposed** are recommendations; the ones that need your call are collected under [Open questions](#open-questions).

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

`land value = rate(units) × Π(multipliers) + Σ(additions)`. Every table returned to the model also carries a readable `description` of each adjustment and how many parcels it `matches`; those two keys are ignored when a table is sent back, so a returned table can be edited and returned.

A table a model sends is held to what the land table panel can build, so the human can always open and edit it: a known unit, a flat rate of 0 or more, at least one filter term per adjustment, filter fields from the characteristics (a unit of measure can be the `per` of an addition, but not a filter field, because the panel's filter editor doesn't offer units), comparison operators on continuous fields and `in` on the others. Every problem is reported at once.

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
| `query_sales` | The sales pane: price, date, type, flag, land ratio, price per unit, neighborhood. Filter by neighborhood, type, flag, date range, or "land value over price" | `sales`, `metrics.over_price_sales` |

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
| `set_land_tables` | Apply tables to many neighborhoods as one action, so one undo takes back the whole batch. Named tables, then an edit per neighborhood with its own rate. All or nothing. Rationale required |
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

## Later candidates

* **Pointing at the map:** select a neighborhood, highlight a set of parcels, zoom to them (the Compare tab already drives the map this way).
* **Suggesting neighborhood edits.** Wanted, but it comes in two parts with very different needs:
  * *Attribute-driven* edits need no spatial reasoning and could come first: split by filter, convert an adjustment to a child, merge two neighborhoods the Compare statistics show to be alike. They would arrive as copilot suggestions.
  * *Boundary* edits (where to draw a line, which parcels to move between siblings) need spatial inference. That takes new tooling before it is worth offering: map screenshots for vision models, and spatial summaries a text-only model can use (adjacency, contiguity, where ratios cluster within a neighborhood). Even then, expect it to work well only with a high-end vision model.
* **Seeing the map:** return a screenshot of the map as an image. Mostly valuable as groundwork for boundary suggestions.
* **Sale flags:** suggest disqualifications with a reason.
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
