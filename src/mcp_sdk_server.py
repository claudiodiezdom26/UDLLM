"""
Model Context Protocol server built with the official MCP Python SDK (same API as the course labs: mcp 2.x, MCPServer).

Exposes the three clinical tools over the standard MCP protocol (stdio transport), so any
MCP client (this project's agent, MCP Inspector, Claude Desktop, ...) can discover and call them.

Run it directly (it then waits for an MCP client on stdin/stdout):
    python -m src.mcp_sdk_server

The tool logic lives in src/mcp_server.py; this module only registers it with the SDK.
Anything the tools print goes to stderr, because stdout carries the protocol messages.
"""

import contextlib
import functools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mcp.server import MCPServer

with contextlib.redirect_stdout(sys.stderr):
    from src import mcp_server as tools
    tools.initialize_services()

mcp = MCPServer("Readmission Assistant")


def _quiet(fn):
    """Keep stray prints out of the protocol stream (stdout)."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with contextlib.redirect_stdout(sys.stderr):
            return fn(*args, **kwargs)
    return wrapper


mcp.tool()(_quiet(tools.get_patient_readmission_risk))
mcp.tool()(_quiet(tools.query_clinical_notes))
mcp.tool()(_quiet(tools.get_guidelines))


if __name__ == "__main__":
    mcp.run()
