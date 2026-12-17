"""Spike: a stub MCP server with one tool, to check that a client will connect.

    python -m land_painter.mcp [--port 47800]

It serves no session data. It answers one question: does an MCP client accept a
JSON-only server (no streaming) with a static bearer token? See MCP.md, phase 0.
"""

from __future__ import annotations

import argparse
import datetime
import secrets
import sys
import time

from .server import McpServer, Tool

DEFAULT_PORT = 47800


def stub_tools() -> list[Tool]:
    def hello(arguments: dict) -> dict:
        return {"message": f"Hello, {arguments.get('name') or 'world'}. The Land Painter stub server is reachable.",
                "server_time": datetime.datetime.now().astimezone().isoformat(timespec="seconds")}

    return [Tool(
        "hello",
        "Check the connection to Land Painter. Returns a greeting and the server's clock time.",
        hello,
        {"type": "object", "properties": {"name": {"type": "string", "description": "Who to greet"}}},
        {"type": "object", "properties": {"message": {"type": "string"}, "server_time": {"type": "string"}},
         "required": ["message", "server_time"]},
    )]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m land_painter.mcp")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--token", help="bearer token (default: a new random one)")
    args = parser.parse_args(argv)

    token = args.token or secrets.token_urlsafe(24)

    def log(name: str, arguments: dict, error: str | None) -> None:
        print(f"  tool call: {name}({arguments}){' -> ' + error if error else ''}", flush=True)

    server = McpServer(stub_tools(), token, version="spike",
                       instructions="A stub server for connection testing. It has no session data.", log=log)
    server.start(args.port)
    print(f"Land Painter MCP stub listening at {server.url}\n"
          f"Token: {token}\n\n"
          f"Claude Code:\n"
          f'  claude mcp add --transport http land-painter {server.url} --header "Authorization: Bearer {token}"\n\n'
          f"Ctrl+C to stop.", flush=True)
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        server.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
