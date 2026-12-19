"""
Synchronous MCP client for the agent.

Starts src/mcp_sdk_server.py as a subprocess and talks to it with the official MCP SDK
(stdio transport). A background thread keeps one session open, so the model and the
vector store are loaded once and every tool call reuses them.
"""

import asyncio
import json
import sys
import threading
from pathlib import Path
from typing import Any, Dict, List

from mcp import Client, StdioServerParameters

ROOT = Path(__file__).resolve().parent.parent


class MCPToolClient:
    def __init__(self, timeout: float = 60.0):
        self.timeout = timeout
        self._loop = asyncio.new_event_loop()
        self._ready = threading.Event()
        self._stop = None
        self._session = None
        self._error = None
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        if not self._ready.wait(timeout) or self._error:
            raise RuntimeError(f"Could not start the MCP server: {self._error or 'timeout'}")

    def _run(self):
        asyncio.set_event_loop(self._loop)
        self._loop.run_until_complete(self._main())

    async def _main(self):
        self._stop = asyncio.Event()
        params = StdioServerParameters(
            command=sys.executable, args=["-m", "src.mcp_sdk_server"], cwd=str(ROOT)
        )
        try:
            async with Client(params) as client:
                self._session = client
                self._ready.set()
                await self._stop.wait()
        except Exception as e:  # noqa: BLE001
            self._error = e
            self._ready.set()

    def _submit(self, coro):
        return asyncio.run_coroutine_threadsafe(coro, self._loop).result(self.timeout)

    def list_tools(self) -> List[Dict[str, Any]]:
        res = self._submit(self._session.list_tools())
        return [{"name": t.name, "description": t.description} for t in res.tools]

    def call_tool(self, name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        res = self._submit(self._session.call_tool(name, arguments))
        if res.is_error:
            return {"status": "error", "message": " ".join(getattr(c, "text", "") for c in res.content)}
        structured = getattr(res, "structured_content", None)
        if isinstance(structured, dict):
            return structured.get("result", structured) if set(structured) == {"result"} else structured
        for c in res.content:
            text = getattr(c, "text", None)
            if text:
                try:
                    return json.loads(text)
                except ValueError:
                    return {"status": "success", "text": text}
        return {"status": "error", "message": "empty MCP response"}

    def close(self):
        if self._stop is not None:
            self._loop.call_soon_threadsafe(self._stop.set)
        self._thread.join(5)
