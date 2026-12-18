"""The MCP server inside the app (offscreen): the bridge to the UI thread, the Tools submenu,
the connection settings, and a real client call answered from a live window."""

import json
import os
import sys
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest
from mcp_fixtures import lake_table, rich_session

from land_painter.land_table import FlatRate, LandTable
from land_painter.mcp.server import McpServer, ToolError

A, B = 1, 2


@pytest.fixture(scope="module")
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


@pytest.fixture
def session(tmp_path):
    return rich_session(tmp_path)


@pytest.fixture
def state(qapp, tmp_path):
    from land_painter.mcp.ui import Connections

    state = Connections(tmp_path / "settings" / "mcp.json")
    yield state
    state.stop()


@pytest.fixture
def window(qapp, session, monkeypatch):
    from land_painter import app

    monkeypatch.setattr(app, "_windows", [])
    window = app.MainWindow(session)
    app._windows.append(window)
    return window


def in_thread(qapp, work):
    """Run ``work`` on another thread while this one keeps the Qt event loop turning."""
    outcome = {}

    def target():
        try:
            outcome["result"] = work()
        except BaseException as exc:  # noqa: BLE001 - handed back to the test
            outcome["error"] = exc

    thread = threading.Thread(target=target)
    thread.start()
    while thread.is_alive():
        qapp.processEvents()
        thread.join(0.005)
    if "error" in outcome:
        raise outcome["error"]
    return outcome["result"]


def rpc(state, method, params=None, token=None):
    body = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}}
    request = urllib.request.Request(state.url, data=json.dumps(body).encode(), method="POST")
    request.add_header("Content-Type", "application/json")
    request.add_header("Authorization", f"Bearer {token or state.settings.token}")
    with urllib.request.urlopen(request, timeout=20) as response:
        return json.loads(response.read())


EDITING = ("set_land_table", "set_land_tables", "flag_sales", "apply_land_table_to_children", "undo_own_action")


def call_tool(qapp, state, name, **arguments):
    if name in EDITING:  # an editing tool must say which session it means: the open one, unless the test says
        arguments.setdefault("session", state.context().session_id)
    answer = in_thread(qapp, lambda: rpc(state, "tools/call", {"name": name, "arguments": arguments}))
    return answer["result"]


# --- Bridge ------------------------------------------------------------------------------------


def test_bridge_runs_work_on_the_ui_thread(qapp):
    from land_painter.mcp.bridge import Bridge

    bridge = Bridge()
    ui_thread = threading.get_ident()
    assert in_thread(qapp, lambda: bridge.call(threading.get_ident)) == ui_thread
    assert bridge.call(lambda: 5) == 5  # already on the UI thread: run directly

    def fail():
        raise KeyError("boom")

    with pytest.raises(KeyError, match="boom"):
        in_thread(qapp, lambda: bridge.call(fail))


def test_bridge_gives_up_when_the_ui_is_busy(qapp):
    from land_painter.mcp.bridge import Bridge

    bridge = Bridge(timeout=0.05)
    ran, outcome = [], {}

    def target():
        try:
            bridge.call(lambda: ran.append(1))
        except ToolError as exc:
            outcome["error"] = str(exc)

    thread = threading.Thread(target=target)
    thread.start()
    thread.join()  # the event loop never turns, as when the UI thread is busy
    assert "did not answer" in outcome["error"]
    qapp.processEvents()
    assert ran == []  # a call nobody is waiting for any more is dropped, not run late


# --- Settings ----------------------------------------------------------------------------------


def test_settings_keep_the_port_and_token_and_nothing_about_being_on(qapp, tmp_path):
    from land_painter.mcp.ui import DEFAULT_PORT, Connections

    path = tmp_path / "deep" / "mcp.json"
    first = Connections(path)
    assert not path.exists()  # nothing is read or written until the feature is used
    token = first.settings.token
    assert len(token) >= 32 and first.settings.port == DEFAULT_PORT and first.settings.notice_read is False
    assert set(json.loads(path.read_text())) == {"port", "token", "notice_read", "last_session"}

    again = Connections(path)
    assert again.settings.token == token  # a client is configured once
    assert not again.running and again.access == "read_only"  # never started by a saved setting

    path.write_text("{not json")
    assert len(Connections(path).settings.token) >= 32  # a damaged file is replaced, not fatal
    path.write_text(json.dumps({"port": 80, "token": "short"}))
    repaired = Connections(path).settings
    assert repaired.port == DEFAULT_PORT and len(repaired.token) >= 32


# --- The server in the app ---------------------------------------------------------------------


def test_a_client_reads_the_live_session(qapp, state, window, session):
    state.settings.port = 0  # any free port
    state.start()
    assert state.running and state.url.startswith("http://127.0.0.1:")

    listed = in_thread(qapp, lambda: rpc(state, "tools/list"))["result"]["tools"]
    assert len(listed) == 32 and sum(t["annotations"]["readOnlyHint"] for t in listed) == 27
    hello = in_thread(qapp, lambda: rpc(state, "initialize", {"protocolVersion": "2025-06-18"}))["result"]
    assert hello["serverInfo"]["name"] == "land-painter" and "read_only" in hello["instructions"]

    window._select(A)
    result = call_tool(qapp, state, "get_session")
    assert result["isError"] is False
    content = result["structuredContent"]
    assert content["parcels"] == 120 and content["access"] == "read_only"
    assert content["ui"] == {"selected_neighborhood": {"id": A, "name": "A"}, "unapplied_edits_in": None}
    assert json.loads(result["content"][0]["text"]) == content

    # What the model reads follows what the human does, and the revision shows it moved.
    before = call_tool(qapp, state, "get_neighborhood", neighborhood=A)["structuredContent"]
    window._apply_land_table(A, LandTable("Area", FlatRate(3.0)))
    after = call_tool(qapp, state, "get_neighborhood", neighborhood=A)["structuredContent"]
    assert (before["land_table"]["rate"]["rate"], after["land_table"]["rate"]["rate"]) == (2.0, 3.0)
    assert after["revision"] == before["revision"] + 1

    # The human's unapplied draft is reported, and the applied table is what tools read.
    window.land_panel.draft = lake_table(session, 9.0)
    assert window.land_panel.dirty
    content = call_tool(qapp, state, "get_session")["structuredContent"]
    assert content["ui"]["unapplied_edits_in"] == {"id": A, "name": "A"}
    assert call_tool(qapp, state, "get_neighborhood", neighborhood=A)["structuredContent"]["land_table"]["rate"] == {
        "type": "flat", "rate": 3.0}

    # A refused call is a tool result the model can read, and everything is in the activity log.
    refused = call_tool(qapp, state, "get_neighborhood", neighborhood=77)
    assert refused["isError"] is True and "no neighborhood 77" in refused["content"][0]["text"]
    qapp.processEvents()
    assert [c.tool for c in state.activity][-2:] == ["get_neighborhood", "get_neighborhood"]
    assert state.activity[-1].error and state.activity[-2].error is None
    assert state.activity[-1].arguments == {"neighborhood": 77}

    with pytest.raises(urllib.error.HTTPError) as caught:
        in_thread(qapp, lambda: rpc(state, "tools/list", token="wrong"))
    assert caught.value.code == 401

    url = state.url
    state.stop()
    assert not state.running and state.url is None and state.status() == ""
    with pytest.raises(urllib.error.URLError):  # nothing is listening any more
        urllib.request.urlopen(urllib.request.Request(url, data=b"{}", method="POST"), timeout=5)


def test_official_sdk_client_conformance(qapp, state, window):
    """The official MCP SDK's client connects, lists the tools and calls some. It checks every
    structured result against the tool's output schema, and it is how we find out early that
    clients have moved past the protocol versions we speak. The SDK is a test-only dependency
    and is never bundled: without it this test is skipped (``uv run --no-sync --with mcp pytest``)."""
    pytest.importorskip("mcp")
    import asyncio

    from mcp import ClientSession
    from mcp.client.streamable_http import create_mcp_http_client, streamable_http_client

    state.settings.port = 0
    state.start()
    lake = {"terms": [{"field": "view", "op": "in", "values": ["LAKE"]}]}
    calls = {
        "get_session": {}, "list_neighborhood_metrics": {"sort_by": "cod"}, "get_metrics": {"neighborhood": A},
        "get_neighborhood": {"neighborhood": A}, "query_parcels": {"filter": lake, "limit": 2},
        "query_sales": {"limit": 2}, "get_parcel": {"key": "P0"},
        "preview_land_table": {"neighborhood": B, "table": {"unit": "Lot", "rate": {"type": "flat", "rate": 9}}},
        "check_land_building_allocation": {"neighborhood": A, "adjustment": 0},
        "get_data_mappings": {}, "pooled_ratio_study": {"neighborhoods": [A, B]},
        "summarize_parcels": {"group_by": "view", "value": "land_value"},
        "summarize_sales": {"group_by": "quarter"}, "solve_rate": {"neighborhood": A},
        "fit_size_curve": {"neighborhoods": [A, B]},
        "propose_levels": {"neighborhoods": [A, B]}, "replicate_roll": {"neighborhoods": [A]},
        "list_neighborhoods": {"parcel_filter": lake},
        "preview_land_tables": {"tables": {"lot": {"unit": "Lot"}},
                                "edits": [{"neighborhood": B, "table": "lot", "rate": 9}]},
        # The first session a model sees through a fresh settings file is session 1.
        "set_land_table": {"neighborhood": B, "rationale": "Conformance", "session": 1,
                           "table": {"unit": "Lot", "rate": {"type": "flat", "rate": 9}}},
        "set_land_tables": {"rationale": "Conformance", "session": 1, "tables": {"lot": {"unit": "Lot"}},
                            "edits": [{"neighborhood": B, "table": "lot", "rate": 11},
                                      {"neighborhood": A, "table": None}]},
        "flag_sales": {"flag": "disqualified", "sales": [0, 1], "rationale": "Conformance", "session": 1},
        "apply_land_table_to_children": {"neighborhood": 0, "rationale": "Conformance", "session": 1},
        "undo_own_action": {"session": 1},
    }
    state.set_access("full")

    async def client():
        http = create_mcp_http_client(headers={"Authorization": f"Bearer {state.settings.token}"})
        async with (streamable_http_client(state.url, http_client=http) as streams,
                    ClientSession(streams[0], streams[1]) as session):
            hello = await session.initialize()
            names = [tool.name for tool in (await session.list_tools()).tools]
            results = {name: await session.call_tool(name, arguments) for name, arguments in calls.items()}
            refused = await session.call_tool("get_neighborhood", {"neighborhood": 99})
            return hello, names, results, refused

    hello, names, results, refused = in_thread(qapp, lambda: asyncio.run(client()))
    assert hello.server_info.name == "land-painter" and len(names) == 32
    for name, result in results.items():
        assert not result.is_error and "revision" in result.structured_content, name
        assert result.structured_content["session"] == 1, name
    assert refused.is_error and "no neighborhood 99" in refused.content[0].text


def test_revision_keeps_rising_when_the_session_is_replaced(qapp, state, window, session, tmp_path):
    from land_painter import app

    session.set_land_table(B, LandTable("Lot", FlatRate(1.0)))
    first = state.context().revision
    assert first == session.revision == state.context().revision  # reading does not move it

    other = tmp_path / "other"
    other.mkdir()
    replacement = rich_session(other)  # a fresh session counts from its own start
    assert replacement.revision < session.revision
    new_window = app.MainWindow(replacement)
    app._windows.append(new_window)  # the newest window is the current one
    context = state.context()
    second = context.revision
    assert context.session is replacement and second > first + 1  # past an edit the last call may have made
    replacement.set_land_table(B, LandTable("Lot", FlatRate(2.0)))
    assert state.context().revision == second + 1


def test_no_session_is_reported_not_crashed(qapp, state, monkeypatch):
    from land_painter import app

    monkeypatch.setattr(app, "_windows", [])
    with pytest.raises(ToolError, match="no session open"):
        state.context()


def test_a_taken_port_moves_to_the_next_one(qapp, state):
    blocker = McpServer([], "x" * 16)
    port = blocker.start()
    try:
        state.settings.port = port
        state.start()
        assert state.running and port < state.server.port < port + 20
    finally:
        blocker.stop()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows lets a second listener share a port unless told not to")
def test_two_servers_cannot_share_a_port():
    first, second = McpServer([], "x" * 16), McpServer([], "y" * 16)
    port = first.start()
    try:
        with pytest.raises(OSError):
            second.start(port)
        assert second.port is None
    finally:
        first.stop()
        second.stop()


# --- Menu --------------------------------------------------------------------------------------


def tools_menu(window):
    return next(a.menu() for a in window.menuBar().actions() if a.text() == "&Tools")


def submenu(window):
    return next((a.menu() for a in tools_menu(window).actions() if a.text() == "&AI Model Connections"), None)


def test_the_menu_is_there_and_starts_nothing(qapp, window):
    from land_painter.mcp import ui

    menu = submenu(window)
    assert [a.text() for a in menu.actions() if not a.isSeparator()] == [
        "&Allow connections", "A&ccess: Read-only", "&Connection details…", "Ac&tivity…"]
    allow, access, details, _ = [a for a in menu.actions() if not a.isSeparator()]
    assert allow.isCheckable() and not allow.isChecked() and not details.isEnabled()
    assert [a.text() for a in access.menu().actions()] == [
        "&Read-only: the model can read and preview", "&Full: the model can also apply land tables"]
    assert not ui.connections().running  # opening a window never starts the server


def test_allowing_connections_shows_the_notice_once(qapp, state, window, monkeypatch):
    from PySide6.QtWidgets import QMenu, QMessageBox

    from land_painter.mcp import ui

    menu = ui.install(window, QMenu(window), state)
    allow, _, details, _ = [a for a in menu.actions() if not a.isSeparator()]
    state.settings.port = 0
    answers, shown = [QMessageBox.StandardButton.Cancel, QMessageBox.StandardButton.Ok], []

    def answer(box):
        shown.append(box.text())
        return answers.pop(0)

    monkeypatch.setattr(QMessageBox, "exec", answer)
    allow.trigger()  # declined
    assert not state.running and not allow.isChecked() and not state.settings.notice_read
    allow.trigger()  # accepted
    assert state.running and allow.isChecked() and state.settings.notice_read
    assert len(shown) == 2 and "Use at your own risk" in shown[0] and "wherever your AI client sends it" in shown[0]
    assert json.loads(state.path.read_text())["notice_read"] is True
    menu.aboutToShow.emit()
    assert details.isEnabled()
    indicator = window.statusBar().findChildren(ui._Indicator)[-1]
    assert "AI connections on · Read-only access · port" in indicator.text()

    allow.trigger()  # off again
    assert not state.running and indicator.text() == ""
    allow.trigger()  # the notice is not shown a second time
    assert state.running and len(shown) == 2


def test_connection_details_and_activity(qapp, state, window):
    from land_painter.mcp import ui

    state.settings.port = 0
    state.start()
    details = ui.ConnectionDetails(state, window)
    assert state.url in details.command.text() and f"Bearer {state.settings.token}" in details.command.text()
    assert details.command.text().startswith("claude mcp add --transport http land-painter http://127.0.0.1:")
    config = json.loads(details.config.toPlainText())["mcpServers"]["land-painter"]
    assert config == {"type": "http", "url": state.url,
                      "headers": {"Authorization": f"Bearer {state.settings.token}"}}

    activity = ui.ActivityDialog(state, window)
    assert activity.table.rowCount() == 0
    call_tool(qapp, state, "get_metrics", neighborhood=A)
    call_tool(qapp, state, "get_parcel", key="missing")
    qapp.processEvents()
    assert activity.table.rowCount() == 2  # newest first
    assert [activity.table.item(0, c).text() for c in (1, 2)] == ["get_parcel", '{"key": "missing"}']
    assert "no parcel" in activity.table.item(0, 3).text() and activity.table.item(1, 3).text() == "OK"
    assert "2 tool calls this run, 1 refused or failed" in activity.summary.text()
    activity._clear()
    assert activity.table.rowCount() == 0


def test_the_app_starts_without_the_package(qapp, session, monkeypatch):
    """A build that leaves ``land_painter.mcp`` out has no menu item and no other difference."""
    from land_painter import app

    monkeypatch.setitem(sys.modules, "land_painter.mcp", None)  # as if the package were not there
    window = app.MainWindow(session)
    assert submenu(window) is None
    assert "&Neighborhood Metrics…" in [a.text() for a in tools_menu(window).actions()]


def test_nothing_outside_the_package_imports_it():
    """One point of contact: ``app.py`` asks whether the package exists. Nothing else names it."""
    from pathlib import Path

    import land_painter

    root = Path(land_painter.__file__).parent
    users = [str(p.relative_to(root)) for p in root.rglob("*.py")
             if "mcp" not in p.relative_to(root).parts and "mcp" in p.read_text(encoding="utf-8")]
    assert users == ["app.py"]


# --- Neighborhood Metrics view -----------------------------------------------------------------


def test_neighborhood_metrics_view(qapp, window, session):
    from PySide6.QtCore import Qt

    from land_painter.metrics import compute
    from land_painter.ui.neighborhood_metrics import HEADERS, ROLL_COLUMN

    window._neighborhood_metrics()  # Tools → Neighborhood Metrics…
    dialog = window._metrics_dialog
    table = dialog.table
    assert table.rowCount() == 3 and table.columnCount() == len(HEADERS)
    rows = {table.item(r, 0).text(): r for r in range(3)}
    expected = compute(session, session.neighborhoods.assignment == A, "Area")
    a = rows["A"]
    column = HEADERS.index
    assert table.item(a, column("Path")).text() == "Everything / A"
    assert table.item(a, column("Parcels")).text() == "80" and table.item(a, column("Unit")).text() == "Area"
    assert table.item(a, column("Rate")).text() == "$2.00  (+1 adj.)"
    assert table.item(a, column("Median")).text() == f"{expected.ratio.median:,.3f}"
    assert table.item(a, column("COD")).text() == f"{expected.ratio.cod:,.1f}"
    assert table.item(a, column("CHD")).text() == f"{expected.chd:,.1f}"
    assert table.item(a, column("Change from roll")).text() == f"{expected.roll.median_change * 100:+.1f}%"
    assert not table.isColumnHidden(ROLL_COLUMN)
    b = rows["B"]
    assert table.item(b, column("Unit")).text() == "no land table"
    assert table.item(b, column("Median")).text() == "Undefined"

    # Sorting is numeric, with undefined values together at one end.
    table.sortItems(column("Median"), Qt.SortOrder.DescendingOrder)
    assert table.item(0, 0).text() == "A"
    table.sortItems(column("Parcels"), Qt.SortOrder.AscendingOrder)
    assert [table.item(r, 0).text() for r in range(3)] == ["Everything", "B", "A"]

    # Double-clicking a row selects that neighborhood on the map.
    row_b = next(r for r in range(3) if table.item(r, 0).text() == "B")
    table.cellDoubleClicked.emit(row_b, 3)
    assert window.selected == B

    # Not live: it shows what was computed until refreshed.
    window._apply_land_table(B, LandTable("Lot", FlatRate(20_000.0)))
    assert table.item(row_b, column("Unit")).text() == "no land table"
    dialog.refresh()
    row_b = next(r for r in range(3) if table.item(r, 0).text() == "B")
    assert table.item(row_b, column("Unit")).text() == "Lot"
    dialog.close()


def test_a_row_for_a_neighborhood_that_is_gone_does_nothing(qapp, window, session):
    window._neighborhood_metrics()
    dialog = window._metrics_dialog
    row_b = next(r for r in range(3) if dialog.table.item(r, 0).text() == "B")
    session.delete_neighborhood(B, A)
    window._assignment_changed()
    chosen = []
    dialog.neighborhoodChosen.connect(chosen.append)
    dialog.table.cellDoubleClicked.emit(row_b, 0)
    assert chosen == []
    dialog.close()


def test_land_panel_draft_preview_still_works(qapp, window, session):
    """The panel's draft preview now goes through the shared ``metrics.preview``."""
    from land_painter.metrics import preview

    window._select(A)
    panel = window.land_panel
    panel.draft = lake_table(session, 2.6)
    panel._update_state()
    expected = preview(session, A, panel.draft).metrics.ratio
    assert f"{expected.median:,.3f}" in panel.draft_summary.text()
    assert np.isfinite(expected.median)


# --- Full access ---------------------------------------------------------------------------------


def full_access(state):
    from land_painter.mcp.tools import FULL

    state.settings.port = 0
    state.start()
    state.set_access(FULL)


def test_access_is_read_only_for_every_fresh_session(qapp, state, window, session, tmp_path):
    from PySide6.QtWidgets import QMenu

    from land_painter import app
    from land_painter.mcp import ui
    from land_painter.mcp.tools import FULL, READ_ONLY

    menu = ui.install(window, QMenu(window), state)
    access = next(a.menu() for a in menu.actions() if a.menu() is not None)
    read_only, full = access.actions()
    menu.aboutToShow.emit()
    assert access.title() == "A&ccess: Read-only" and read_only.isChecked() and not full.isChecked()

    full.trigger()  # two clicks: the submenu, then Full
    assert state.access == FULL and "can now apply land tables" in window.statusBar().currentMessage()
    menu.aboutToShow.emit()
    assert access.title() == "A&ccess: Full" and full.isChecked() and not read_only.isChecked()
    assert state.context().access == FULL
    state.settings.port = 0
    state.start()
    indicator = window.statusBar().findChildren(ui._Indicator)[-1]
    assert "Full access" in indicator.text() and "font-weight: bold" in indicator.styleSheet()
    read_only.trigger()
    assert state.access == READ_ONLY and "cannot change it" in window.statusBar().currentMessage()
    assert "Read-only access" in indicator.text() and indicator.styleSheet() == ""

    # A session created or opened (a new window) starts at Read-only, whatever the last one was.
    state.set_access(FULL)
    other = tmp_path / "other"
    other.mkdir()
    new_window = app.MainWindow(rich_session(other))
    ui.install(new_window, QMenu(new_window), state)
    assert state.access == READ_ONLY
    # Nothing about the level is saved.
    state.set_access(FULL)
    assert "access" not in state.path.read_text().lower()
    assert ui.Connections(state.path).access == READ_ONLY


def test_a_model_edit_lands_in_the_window(qapp, state, window, session):
    full_access(state)
    in_thread(qapp, lambda: rpc(state, "initialize", {
        "protocolVersion": "2025-06-18", "clientInfo": {"name": "test-client", "title": "Test Model"}}))
    window._select(A)
    banner = window.banner.text()
    table = {"unit": "Area", "rate": {"type": "flat", "rate": 4.0}, "adjustments": []}
    result = call_tool(qapp, state, "set_land_table", neighborhood=A, table=table,
                       rationale="Rates here are half the market's")
    assert result["isError"] is False and result["structuredContent"]["changed"] is True
    assert result["structuredContent"]["undo"] == "Edit Land Table (Test Model)"

    # The same path as the user's edit: journaled, on screen at once, and theirs to undo.
    assert session.neighborhoods.neighborhoods[A].table == LandTable("Area", FlatRate(4.0))
    assert window.land_panel.draft == LandTable("Area", FlatRate(4.0)) and not window.land_panel.dirty
    assert window.banner.text() != banner
    assert window.undo_action.text() == "Undo Edit Land Table (Test Model)" and window.undo_action.isEnabled()
    message = window.statusBar().currentMessage()
    assert message.startswith("Test Model changed the land table of A: Rates here are half the market's")
    assert "Ctrl+Z" in message
    assert state.activity[-1].tool == "set_land_table" and state.activity[-1].error is None

    window.undo()  # the user's Ctrl+Z
    assert session.neighborhoods.neighborhoods[A].table == lake_table(session)
    assert window.redo_action.text() == "Redo Edit Land Table (Test Model)"
    window.redo()

    # The model takes back its own edit; the window follows.
    undone = call_tool(qapp, state, "undo_own_action")["structuredContent"]
    assert undone["undone"] == "Edit Land Table (Test Model)"
    assert session.neighborhoods.neighborhoods[A].table == lake_table(session)
    assert window.land_panel.draft == lake_table(session)
    assert window.statusBar().currentMessage() == "Test Model undid its own Edit Land Table"
    refused = call_tool(qapp, state, "undo_own_action")
    assert refused["isError"] and "is the user's" in refused["content"][0]["text"]

    children = call_tool(qapp, state, "apply_land_table_to_children", neighborhood=0, rationale="Clear them")
    assert [c["id"] for c in children["structuredContent"]["changed"]] == [A]  # B had no table already
    assert session.neighborhoods.neighborhoods[A].table is None and window.land_panel.draft is None
    assert "applied Everything's land table to 1 child neighborhoods" in window.statusBar().currentMessage()


def test_read_only_refuses_edits_over_the_wire(qapp, state, window, session):
    state.settings.port = 0
    state.start()
    before = (session.revision, session.neighborhoods.neighborhoods[A].table)
    refused = call_tool(qapp, state, "set_land_table", neighborhood=A, table=None, rationale="Because")
    assert refused["isError"] is True and "your access is read-only" in refused["content"][0]["text"]
    assert (session.revision, session.neighborhoods.neighborhoods[A].table) == before
    assert state.activity[-1].error and state.activity[-1].tool == "set_land_table"


def test_edits_wait_for_the_user(qapp, state, window, session):
    from PySide6.QtWidgets import QDialog

    full_access(state)
    table = {"unit": "Area", "rate": {"type": "flat", "rate": 5.0}}
    applied = session.neighborhoods.neighborhoods[A].table

    # The user's unapplied draft on the same neighborhood: refused, and the draft is untouched.
    window._select(A)
    draft = lake_table(session, 9.0)
    window.land_panel.draft = draft
    refused = call_tool(qapp, state, "set_land_table", neighborhood=A, table=table, rationale="Raise the rate")
    assert refused["isError"] and "the user is editing the land table of A" in refused["content"][0]["text"]
    assert session.neighborhoods.neighborhoods[A].table == applied and window.land_panel.draft == draft

    # An edit elsewhere goes through and still leaves the user's draft alone.
    elsewhere = call_tool(qapp, state, "set_land_table", neighborhood=B,
                          table={"unit": "Lot", "rate": {"type": "flat", "rate": 20000.0}}, rationale="B had none")
    assert elsewhere["isError"] is False and elsewhere["structuredContent"]["changed"]
    assert window.land_panel.draft == draft and window.land_panel.dirty and window.land_panel.neighborhood == A
    assert session.neighborhoods.neighborhoods[B].table == LandTable("Lot", FlatRate(20000.0))
    window.land_panel._revert()

    # A modal dialog is open: edits are refused (and can be retried), reads still answer.
    dialog = QDialog(window)
    dialog.setWindowTitle("Adjustment")
    dialog.setModal(True)
    dialog.show()
    qapp.processEvents()
    try:
        refused = call_tool(qapp, state, "set_land_table", neighborhood=A, table=table, rationale="Raise the rate")
        assert refused["isError"]
        assert "the user has a dialog open in Land Painter (Adjustment)" in refused["content"][0]["text"]
        assert "Try again" in refused["content"][0]["text"]
        assert call_tool(qapp, state, "get_metrics", neighborhood=A)["isError"] is False
    finally:
        dialog.close()
        qapp.processEvents()
    assert session.neighborhoods.neighborhoods[A].table == applied
    accepted = call_tool(qapp, state, "set_land_table", neighborhood=A, table=table, rationale="Raise the rate")
    assert accepted["isError"] is False

    # A stale expected_revision is refused; the current one is accepted.
    revision = accepted["structuredContent"]["revision"]
    window._apply_land_table(B, None)  # the user changes something
    stale = call_tool(qapp, state, "set_land_table", neighborhood=A, table=None, rationale="Clear",
                      expected_revision=revision)
    assert stale["isError"] and f"changed since revision {revision}" in stale["content"][0]["text"]
    fresh = call_tool(qapp, state, "set_land_table", neighborhood=A, table=None, rationale="Clear",
                      expected_revision=revision + 1)
    assert fresh["isError"] is False and fresh["structuredContent"]["revision"] == revision + 2


def test_unnamed_clients_are_attributed_generically(qapp, state, window, session):
    full_access(state)
    assert state.client_name() == "AI model"
    call_tool(qapp, state, "set_land_table", neighborhood=A, table=None, rationale="Clear")
    assert window.undo_action.text() == "Undo Edit Land Table (AI model)"
    in_thread(qapp, lambda: rpc(state, "initialize", {"clientInfo": {"name": "  claude-code  "}}))
    assert state.client_name() == "claude-code"


# --- Session id --------------------------------------------------------------------------------------


def test_each_session_a_model_sees_gets_the_next_id(qapp, state, window, session, tmp_path):
    from land_painter import app
    from land_painter.mcp import ui

    assert "last_session" not in (state.path.read_text() if state.path.exists() else "")
    first = state.context().session_id
    assert first == 1 and state.context().session_id == 1  # the same session keeps its id
    assert json.loads(state.path.read_text())["last_session"] == 1

    other = tmp_path / "other"
    other.mkdir()
    app._windows.append(app.MainWindow(rich_session(other)))  # the user opens another session
    assert state.context().session_id == 2

    # The app restarts: the count carries on, so a reconnecting model can't mistake the session.
    restarted = ui.Connections(state.path)
    try:
        assert restarted.context().session_id == 3
    finally:
        restarted.stop()
    assert state.context().session_id == 2  # this run's session is still the one it was
    third = tmp_path / "third"
    third.mkdir()
    app._windows.append(app.MainWindow(rich_session(third)))
    assert state.context().session_id == 4  # past what the other instance gave out


def test_an_edit_meant_for_another_session_is_refused(qapp, state, window, session, tmp_path):
    from land_painter import app

    full_access(state)
    seen = call_tool(qapp, state, "get_session")["structuredContent"]
    assert seen["session"] == 1
    other = tmp_path / "other"
    other.mkdir()
    replacement = rich_session(other)
    new_window = app.MainWindow(replacement)  # same neighborhood ids, a different session
    app._windows.append(new_window)
    state.set_access("full")  # the user grants it again for the new session
    table = {"unit": "Area", "rate": {"type": "flat", "rate": 9.0}}
    refused = call_tool(qapp, state, "set_land_table", neighborhood=A, table=table, rationale="Stale plan",
                        session=seen["session"])
    text = refused["content"][0]["text"]
    assert refused["isError"] and "you gave session 1, but the open session is 2" in text
    assert replacement.neighborhoods.neighborhoods[A].table == lake_table(replacement)
    assert call_tool(qapp, state, "get_session")["structuredContent"]["session"] == 2
    accepted = call_tool(qapp, state, "set_land_table", neighborhood=A, table=table, rationale="Re-read", session=2)
    assert accepted["isError"] is False and replacement.neighborhoods.neighborhoods[A].table.rate.rate == 9.0


def test_a_batch_lands_in_the_window_as_one_undo(qapp, state, window, session):
    full_access(state)
    in_thread(qapp, lambda: rpc(state, "initialize", {"clientInfo": {"name": "Test Model"}}))
    window._select(A)
    window.land_panel.draft = lake_table(session, 9.0)  # the user's unapplied edits on A
    arguments = {"tables": {"lot": {"unit": "Lot"}}, "rationale": "Flat lots here",
                 "edits": [{"neighborhood": A, "table": "lot", "rate": 30000}, {"neighborhood": B, "table": "lot",
                                                                                 "rate": 20000}]}
    refused = call_tool(qapp, state, "set_land_tables", **arguments)
    assert refused["isError"] and "the user is editing the land table of A" in refused["content"][0]["text"]
    assert session.neighborhoods.neighborhoods[B].table is None  # none of it was applied
    window.land_panel._revert()

    result = call_tool(qapp, state, "set_land_tables", **arguments)
    assert result["isError"] is False and result["structuredContent"]["changed"] == 2
    assert session.neighborhoods.neighborhoods[A].table == LandTable("Lot", FlatRate(30000.0))
    assert window.land_panel.draft == LandTable("Lot", FlatRate(30000.0)) and not window.land_panel.dirty
    assert window.undo_action.text() == "Undo Edit 2 Land Tables (Test Model)"
    message = window.statusBar().currentMessage()
    assert message.startswith("Test Model changed the land tables of 2 neighborhoods: Flat lots here")
    window.undo()  # one Ctrl+Z
    assert session.neighborhoods.neighborhoods[A].table == lake_table(session)
    assert session.neighborhoods.neighborhoods[B].table is None and window.land_panel.draft == lake_table(session)


def test_a_model_flags_sales_in_the_window(qapp, state, window, session):
    from land_painter.sales import DISQUALIFIED

    full_access(state)
    in_thread(qapp, lambda: rpc(state, "initialize", {"clientInfo": {"name": "Test Model"}}))
    window._select(A)
    banner = window.banner.text()
    result = call_tool(qapp, state, "flag_sales", flag="disqualified", neighborhood=A, type="vacant",
                       date_to="2024-06-30", rationale="Before the reassessment")
    assert result["isError"] is False
    changed = result["structuredContent"]["changed"]
    assert changed > 0 and int((session.sale_flags == DISQUALIFIED).sum()) == changed
    # The same refresh as the user's own flagging: the banner's ratio study moves, and it is theirs to undo.
    assert window.banner.text() != banner
    assert window.undo_action.text() == "Undo Flag Sales (Test Model)"
    message = window.statusBar().currentMessage()
    assert message.startswith(f"Test Model disqualified {changed} sales: Before the reassessment")

    undone = call_tool(qapp, state, "undo_own_action")["structuredContent"]
    assert undone["sales"] == changed and not session.sale_flags.any()
    assert window.banner.text() == banner
    assert window.statusBar().currentMessage() == "Test Model undid its own Flag Sales"

    # The user's own flagging takes the same path and is not announced as a model's.
    window._flag_sales(np.array([0]), DISQUALIFIED)
    assert window.undo_action.text() == "Undo Flag Sales" and session.sale_flags[0] == DISQUALIFIED
