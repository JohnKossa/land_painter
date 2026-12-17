"""The MCP protocol layer, over real HTTP on a loopback port."""

import json
import urllib.error
import urllib.request

import pytest

from land_painter.mcp.server import MAX_REQUEST_BYTES, PROTOCOL_VERSIONS, McpServer, Tool, ToolError

TOKEN = "test-token"


def _tools() -> list[Tool]:
    def add(arguments):
        return {"sum": arguments["a"] + arguments["b"]}

    def refuse(arguments):
        raise ToolError("Not allowed right now")

    def nan(arguments):
        return {"value": float("nan")}

    return [Tool("add", "Add two numbers", add), Tool("refuse", "Always refuses", refuse),
            Tool("nan", "Returns something JSON can't hold", nan),
            Tool("write", "Changes things", add, read_only=False)]


@pytest.fixture
def server():
    calls = []
    server = McpServer(_tools(), TOKEN, instructions="Test server",
                       log=lambda name, arguments, error: calls.append((name, arguments, error)))
    server.calls = calls
    server.start()
    yield server
    server.stop()


def post(server, body, *, token=TOKEN, headers=None, method="POST", path=None, raw=None):
    """(status, parsed JSON body or None, response headers)."""
    data = raw if raw is not None else json.dumps(body).encode()
    url = server.url if path is None else f"http://127.0.0.1:{server.port}{path}"
    request = urllib.request.Request(url, data=data if method == "POST" else None, method=method)
    request.add_header("Content-Type", "application/json")
    request.add_header("Accept", "application/json, text/event-stream")
    if token is not None:
        request.add_header("Authorization", f"Bearer {token}")
    for key, value in (headers or {}).items():
        request.add_header(key, value)
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            text = response.read()
            return response.status, json.loads(text) if text else None, response.headers
    except urllib.error.HTTPError as exc:
        text = exc.read()
        return exc.code, json.loads(text) if text else None, exc.headers


def rpc(server, method, params=None, request_id=1):
    message = {"jsonrpc": "2.0", "id": request_id, "method": method}
    if params is not None:
        message["params"] = params
    status, body, _ = post(server, message)
    assert status == 200
    return body


def test_initialize_negotiates_version(server):
    result = rpc(server, "initialize", {"protocolVersion": PROTOCOL_VERSIONS[-1], "capabilities": {},
                                        "clientInfo": {"name": "test", "version": "1"}})["result"]
    assert result["protocolVersion"] == PROTOCOL_VERSIONS[-1]
    assert result["capabilities"] == {"tools": {"listChanged": False}}
    assert result["serverInfo"]["name"] == "land-painter"
    assert result["instructions"] == "Test server"
    # A version we don't speak is answered with our newest.
    result = rpc(server, "initialize", {"protocolVersion": "2099-01-01"})["result"]
    assert result["protocolVersion"] == PROTOCOL_VERSIONS[0]


def test_notification_is_accepted_without_a_body(server):
    status, body, _ = post(server, {"jsonrpc": "2.0", "method": "notifications/initialized"})
    assert (status, body) == (202, None)


def test_ping_and_unknown_method(server):
    assert rpc(server, "ping")["result"] == {}
    assert rpc(server, "resources/list")["error"]["code"] == -32601


def test_tools_list(server):
    tools = {t["name"]: t for t in rpc(server, "tools/list")["result"]["tools"]}
    assert set(tools) == {"add", "refuse", "nan", "write"}
    assert tools["add"]["inputSchema"]["type"] == "object"
    assert tools["add"]["annotations"]["readOnlyHint"] is True
    assert tools["write"]["annotations"]["readOnlyHint"] is False


def test_tool_call_returns_structured_and_text(server):
    result = rpc(server, "tools/call", {"name": "add", "arguments": {"a": 2, "b": 3}})["result"]
    assert result["isError"] is False
    assert result["structuredContent"] == {"sum": 5}
    assert json.loads(result["content"][0]["text"]) == {"sum": 5}
    assert server.calls == [("add", {"a": 2, "b": 3}, None)]


def test_tool_failures_are_tool_results_not_protocol_errors(server):
    refused = rpc(server, "tools/call", {"name": "refuse"})["result"]
    assert refused["isError"] is True and refused["content"][0]["text"] == "Not allowed right now"
    crashed = rpc(server, "tools/call", {"name": "add", "arguments": {"a": 1}})["result"]  # KeyError inside the tool
    assert crashed["isError"] is True and "KeyError" in crashed["content"][0]["text"]
    unserializable = rpc(server, "tools/call", {"name": "nan"})["result"]  # NaN must never reach the wire
    assert unserializable["isError"] is True
    assert [error is not None for _, _, error in server.calls] == [True, True, True]


def test_unknown_tool_is_a_protocol_error(server):
    assert rpc(server, "tools/call", {"name": "nope"})["error"]["code"] == -32602


def test_runs_tools_through_the_run_hook():
    ran = []

    def run(call):
        ran.append("before")
        return call()

    server = McpServer(_tools(), TOKEN, run=run)
    server.start()
    try:
        assert rpc(server, "tools/call", {"name": "add", "arguments": {"a": 1, "b": 1}})["result"]["isError"] is False
    finally:
        server.stop()
    assert ran == ["before"]


def test_token_is_required(server):
    message = {"jsonrpc": "2.0", "id": 1, "method": "ping"}
    for token in (None, "wrong", ""):
        status, _, headers = post(server, message, token=token)
        assert status == 401
        assert headers["WWW-Authenticate"] == "Bearer"
    assert server.calls == []


def test_foreign_origin_and_host_are_refused(server):
    message = {"jsonrpc": "2.0", "id": 1, "method": "ping"}
    assert post(server, message, headers={"Origin": "https://evil.example"})[0] == 403
    assert post(server, message, headers={"Host": "evil.example"})[0] == 403
    assert post(server, message, headers={"Origin": f"http://localhost:{server.port}"})[0] == 200
    assert post(server, message, headers={"Origin": "http://127.0.0.1:5173"})[0] == 200


def test_only_the_endpoint_exists(server):
    assert post(server, {"jsonrpc": "2.0", "id": 1, "method": "ping"}, path="/other")[0] == 404
    assert post(server, None, path="/.well-known/oauth-protected-resource", method="GET")[0] == 404


def test_no_streaming(server):
    status, _, headers = post(server, None, method="GET")
    assert status == 405 and headers["Allow"] == "POST"
    assert post(server, None, method="DELETE")[0] == 405
    assert post(server, None, method="GET", token=None)[0] == 401


def test_bad_requests(server):
    status, body, _ = post(server, None, raw=b"{not json")
    assert status == 400 and body["error"]["code"] == -32700
    status, body, _ = post(server, {"id": 1, "method": "ping"})  # no jsonrpc version
    assert status == 200 and body["error"]["code"] == -32600
    status, body, _ = post(server, {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": [1]})
    assert body["error"]["code"] == -32602
    assert post(server, None, raw=b"x" * (MAX_REQUEST_BYTES + 1))[0] == 413


def test_batch(server):
    status, body, _ = post(server, [{"jsonrpc": "2.0", "id": 1, "method": "ping"},
                                    {"jsonrpc": "2.0", "method": "notifications/initialized"},
                                    {"jsonrpc": "2.0", "id": 2, "method": "nope"}])
    assert status == 200
    assert [a["id"] for a in body] == [1, 2] and "error" in body[1]
    assert post(server, [{"jsonrpc": "2.0", "method": "notifications/initialized"}])[0] == 202


def test_stop_releases_the_port_and_restart_works():
    server = McpServer(_tools(), TOKEN)
    port = server.start()
    server.stop()
    assert server.port is None and server.url is None
    assert server.start(port) == port
    server.stop()


def test_a_token_is_required_to_construct():
    with pytest.raises(ValueError):
        McpServer(_tools(), "")
