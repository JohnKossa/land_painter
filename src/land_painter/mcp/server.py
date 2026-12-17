"""The MCP protocol layer: a tools-only server over HTTP, on the standard library.

One endpoint, ``POST /mcp``, takes a JSON-RPC message and answers with plain
JSON. There is no streaming: the server never opens a server-to-client stream
(``GET`` is refused), so it sends no progress, no list-changed notifications and
no requests of its own. See MCP.md, "Implementation: hand-rolled, no streaming".

The server listens on the loopback interface only and requires a bearer token
on every request. It knows nothing about Land Painter: it is given a list of
``Tool`` objects and a ``run`` hook that decides where a tool's handler executes
(the Qt thread, in the app).
"""

from __future__ import annotations

import json
import secrets
import socket
import sys
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

# Protocol revisions this server speaks, newest first. A client asking for one of
# these gets it; any other request is answered with the newest.
PROTOCOL_VERSIONS = ("2025-06-18", "2025-03-26")

HOST = "127.0.0.1"
ENDPOINT = "/mcp"
MAX_REQUEST_BYTES = 1_000_000
SOCKET_TIMEOUT = 30.0  # seconds a connection may sit idle or stall mid-request
LOCAL_HOSTS = ("127.0.0.1", "localhost", "::1")

# JSON-RPC error codes
PARSE_ERROR, INVALID_REQUEST, METHOD_NOT_FOUND, INVALID_PARAMS, INTERNAL_ERROR = -32700, -32600, -32601, -32602, -32603


class ToolError(Exception):
    """A tool failed in a way the model should read and can act on (bad arguments,
    nothing matched, not allowed right now). Reported as a tool result, not a protocol error."""


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    handler: Callable[[dict], dict]  # arguments -> JSON-serializable result
    input_schema: dict = field(default_factory=lambda: {"type": "object", "properties": {}})
    output_schema: dict | None = None
    read_only: bool = True

    def listing(self) -> dict:
        entry = {"name": self.name, "description": self.description, "inputSchema": self.input_schema,
                 "annotations": {"readOnlyHint": self.read_only}}
        if self.output_schema is not None:
            entry["outputSchema"] = self.output_schema
        return entry


class _RpcError(Exception):
    def __init__(self, code: int, message: str):
        super().__init__(message)
        self.code, self.message = code, message


def _run_directly(call: Callable[[], dict]) -> dict:
    return call()


class _HttpServer(ThreadingHTTPServer):
    """Owns its port outright, so a taken port is an error (the caller then tries the next one).

    ``http.server`` sets SO_REUSEADDR, which on Windows lets a second process bind a port that is
    already listening and take its connections. There we ask for exclusive use instead.
    """
    daemon_threads = True
    if sys.platform == "win32":
        allow_reuse_address = False

        def server_bind(self) -> None:
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            super().server_bind()


class McpServer:
    """``run(call)`` executes a tool call and returns its result; the app passes a hook
    that runs it on the UI thread. ``log(tool name, arguments, error or None)`` is told
    about every tool call."""

    def __init__(self, tools: list[Tool], token: str, *, name: str = "land-painter", version: str = "0",
                 instructions: str = "", run: Callable[[Callable[[], dict]], dict] = _run_directly,
                 log: Callable[[str, dict, str | None], None] | None = None):
        if not token:
            raise ValueError("The server needs a token")
        self.tools = {tool.name: tool for tool in tools}
        self.token = token
        self.info = {"name": name, "version": version}
        self.instructions = instructions
        self.run = run
        self.log = log
        self.client_info: dict = {}  # the clientInfo of the latest client to initialize
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    # --- Lifecycle ---------------------------------------------------------------------

    def start(self, port: int = 0) -> int:
        """Listen on the loopback interface (``port`` 0 picks a free one); returns the port.
        Raises OSError when the port is already in use."""
        if self._httpd is not None:
            raise RuntimeError("The server is already running")
        server = self

        class Handler(_Handler):
            mcp = server

        self._httpd = _HttpServer((HOST, port), Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, name="mcp-server", daemon=True)
        self._thread.start()
        return self.port

    def stop(self) -> None:
        if self._httpd is None:
            return
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join()
        self._httpd = self._thread = None

    @property
    def port(self) -> int | None:
        return self._httpd.server_address[1] if self._httpd is not None else None

    @property
    def url(self) -> str | None:
        return f"http://{HOST}:{self.port}{ENDPOINT}" if self._httpd is not None else None

    # --- JSON-RPC ----------------------------------------------------------------------

    def handle(self, message) -> dict | None:
        """Answer one JSON-RPC message; None for a notification (nothing to send back)."""
        if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
            return _error(None, INVALID_REQUEST, "Not a JSON-RPC 2.0 message")
        method, request_id = message.get("method"), message.get("id")
        if not isinstance(method, str):
            # A response to a request of ours. We never send any, so there is nothing to match it to.
            return None if "result" in message or "error" in message else _error(
                request_id, INVALID_REQUEST, "Missing method")
        if "id" not in message:
            return None  # a notification (e.g. notifications/initialized): accepted, never answered
        params = message.get("params") or {}
        try:
            if not isinstance(params, dict):
                raise _RpcError(INVALID_PARAMS, "params must be an object")
            return {"jsonrpc": "2.0", "id": request_id, "result": self._dispatch(method, params)}
        except _RpcError as exc:
            return _error(request_id, exc.code, exc.message)
        except Exception as exc:  # noqa: BLE001 - a bug here must not take the connection down
            return _error(request_id, INTERNAL_ERROR, f"{type(exc).__name__}: {exc}")

    def _dispatch(self, method: str, params: dict) -> dict:
        if method == "initialize":
            if isinstance(params.get("clientInfo"), dict):
                self.client_info = params["clientInfo"]
            requested = params.get("protocolVersion")
            result = {
                "protocolVersion": requested if requested in PROTOCOL_VERSIONS else PROTOCOL_VERSIONS[0],
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": self.info,
            }
            if self.instructions:
                result["instructions"] = self.instructions
            return result
        if method == "ping":
            return {}
        if method == "tools/list":
            return {"tools": [tool.listing() for tool in self.tools.values()]}
        if method == "tools/call":
            return self._call_tool(params)
        raise _RpcError(METHOD_NOT_FOUND, f"Method not found: {method}")

    def _call_tool(self, params: dict) -> dict:
        tool = self.tools.get(params.get("name"))
        if tool is None:
            raise _RpcError(INVALID_PARAMS, f"Unknown tool: {params.get('name')}")
        arguments = params.get("arguments") or {}
        if not isinstance(arguments, dict):
            raise _RpcError(INVALID_PARAMS, "arguments must be an object")
        try:
            result = self.run(lambda: tool.handler(arguments))
            text = json.dumps(result, ensure_ascii=False, allow_nan=False)
        except ToolError as exc:
            self._log(tool.name, arguments, str(exc))
            return {"content": [{"type": "text", "text": str(exc)}], "isError": True}
        except Exception as exc:  # noqa: BLE001 - reported to the model, which may be able to recover
            message = f"{tool.name} failed: {type(exc).__name__}: {exc}"
            self._log(tool.name, arguments, message)
            return {"content": [{"type": "text", "text": message}], "isError": True}
        self._log(tool.name, arguments, None)
        # The text copy is for clients that don't read structuredContent.
        return {"content": [{"type": "text", "text": text}], "structuredContent": result, "isError": False}

    def _log(self, name: str, arguments: dict, error: str | None) -> None:
        if self.log is not None:
            self.log(name, arguments, error)


def _error(request_id, code: int, message: str) -> dict:
    return {"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": message}}


def _is_local(netloc: str) -> bool:
    """Whether a Host header or an Origin's authority names this machine (any port)."""
    try:
        host = urlsplit(f"//{netloc}").hostname
    except ValueError:
        return False
    return host in LOCAL_HOSTS


class _Handler(BaseHTTPRequestHandler):
    mcp: McpServer
    protocol_version = "HTTP/1.1"
    server_version = "LandPainterMCP"
    sys_version = ""
    timeout = SOCKET_TIMEOUT

    def log_message(self, format, *args) -> None:  # noqa: A002 - the base class's signature
        pass  # no per-request lines on stderr; tool calls are reported through McpServer.log

    # --- Replies -----------------------------------------------------------------------

    def _reply(self, status: HTTPStatus, body: dict | list | None = None, headers: dict | None = None) -> None:
        data = b"" if body is None else json.dumps(body, ensure_ascii=False).encode()
        self.send_response(status)
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        if body is not None:
            self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _refuse(self, status: HTTPStatus, message: str, headers: dict | None = None) -> None:
        self.close_connection = True  # the request body may be unread
        self._reply(status, _error(None, INVALID_REQUEST, message), headers)

    def _allowed(self) -> bool:
        """The checks every request must pass, in order of how little they reveal."""
        # A browser page that reaches us (e.g. by DNS rebinding) carries its own Origin
        # and, when rebinding, a foreign Host. Real MCP clients send neither a foreign one.
        origin = self.headers.get("Origin")
        if origin is not None and not _is_local(urlsplit(origin).netloc):
            self._refuse(HTTPStatus.FORBIDDEN, "Requests from this origin are not allowed")
            return False
        if not _is_local(self.headers.get("Host", "")):
            self._refuse(HTTPStatus.FORBIDDEN, "Unexpected Host header")
            return False
        if urlsplit(self.path).path != ENDPOINT:
            self._refuse(HTTPStatus.NOT_FOUND, "Not found")
            return False
        scheme, _, given = self.headers.get("Authorization", "").partition(" ")
        if scheme.lower() != "bearer" or not secrets.compare_digest(given.strip().encode(), self.mcp.token.encode()):
            self._refuse(HTTPStatus.UNAUTHORIZED, "Missing or wrong bearer token", {"WWW-Authenticate": "Bearer"})
            return False
        return True

    # --- Methods -----------------------------------------------------------------------

    def do_POST(self) -> None:
        if not self._allowed():
            return
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            return self._refuse(HTTPStatus.LENGTH_REQUIRED, "Content-Length is required")
        if not 0 < length <= MAX_REQUEST_BYTES:
            return self._refuse(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "Request is empty or too large")
        try:
            message = json.loads(self.rfile.read(length))
        except (ValueError, UnicodeDecodeError):
            return self._reply(HTTPStatus.BAD_REQUEST, _error(None, PARSE_ERROR, "Request body is not valid JSON"))

        if isinstance(message, list):  # a batch (protocol 2025-03-26 only)
            if not message:
                return self._reply(HTTPStatus.BAD_REQUEST, _error(None, INVALID_REQUEST, "Empty batch"))
            answers = [a for a in map(self.mcp.handle, message) if a is not None]
            return self._reply(HTTPStatus.OK, answers) if answers else self._reply(HTTPStatus.ACCEPTED)
        answer = self.mcp.handle(message)
        if answer is None:
            return self._reply(HTTPStatus.ACCEPTED)  # a notification or a response: nothing to send back
        self._reply(HTTPStatus.OK, answer)

    def _no_stream(self) -> None:
        if self._allowed():
            self._reply(HTTPStatus.METHOD_NOT_ALLOWED, _error(None, INVALID_REQUEST, "This server does not stream"),
                        {"Allow": "POST"})

    do_GET = _no_stream  # a client asking for a server-to-client stream: we don't offer one
    do_DELETE = _no_stream  # a client ending a session: we don't keep any
