"""
MCP Client — connects to a remote MCP server over Streamable HTTP transport
and provides typed wrappers for list_tools / call_tool.

The PII unmasking contract is enforced by the caller (AgentLoop):
  • token-substituted inputs are passed to call_tool()
  • raw MCP content blocks are returned for the FHIRProcessor to handle
"""

from __future__ import annotations

from typing import Any

from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client


class MCPClient:
    """
    Async client for a remote MCP server over Streamable HTTP.

    Usage:
        client = MCPClient()
        await client.connect("http://localhost:3000/mcp")
        tools  = await client.list_tools()            # Anthropic-format defs
        result = await client.call_tool("name", {})   # raw MCP content blocks
        await client.disconnect()
    """

    def __init__(self) -> None:
        self._session: ClientSession | None = None
        self._http_cm = None
        self._session_cm = None
        self._tools_cache: list[dict[str, Any]] | None = None

    # ── lifecycle ─────────────────────────────────────────────────────────────

    async def connect(
        self,
        url: str,
        headers: dict[str, str] | None = None,
    ) -> None:
        """Open a Streamable HTTP session to the MCP server at *url*."""
        self._http_cm = streamablehttp_client(url, headers=headers or {})
        read, write, _ = await self._http_cm.__aenter__()

        self._session_cm = ClientSession(read, write)
        self._session = await self._session_cm.__aenter__()

        await self._session.initialize()

    async def disconnect(self) -> None:
        """Close the session and underlying HTTP transport."""
        for cm in (self._session_cm, self._http_cm):
            if cm is not None:
                try:
                    await cm.__aexit__(None, None, None)
                except Exception:
                    pass
        self._session = None
        self._session_cm = None
        self._http_cm = None

    # ── tool discovery ────────────────────────────────────────────────────────

    async def list_tools(self) -> list[dict[str, Any]]:
        """
        Return available tools formatted for the Anthropic messages API:
          [{"name": ..., "description": ..., "input_schema": {...}}, ...]

        Result is cached after the first call; call invalidate_tools_cache()
        to force a refresh.
        """
        if self._tools_cache is not None:
            return self._tools_cache

        if not self._session:
            return []

        result = await self._session.list_tools()
        self._tools_cache = [
            {
                "name": t.name,
                "description": (t.description or f"FHIR tool: {t.name}").strip(),
                "input_schema": (
                    t.inputSchema
                    if isinstance(t.inputSchema, dict)
                    else {"type": "object", "properties": {}, "required": []}
                ),
            }
            for t in result.tools
        ]
        return self._tools_cache

    # ── tool execution ────────────────────────────────────────────────────────

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        """
        Execute a tool on the MCP server.

        *arguments* must already have PII tokens substituted with real values
        (responsibility of the caller — see AgentLoop._run_tool).

        Returns the raw content block list from the MCP response so that
        FHIRProcessor can handle different content shapes.

        Raises RuntimeError on MCP-level errors.
        """
        if not self._session:
            raise RuntimeError("MCPClient is not connected — call connect() first.")

        result = await self._session.call_tool(name, arguments)

        if result.isError:
            error_text = " ".join(
                getattr(c, "text", str(c)) for c in (result.content or [])
            )
            raise RuntimeError(f"MCP tool '{name}' returned an error: {error_text}")

        return result.content  # list of TextContent / BlobContent objects

    # ── properties ────────────────────────────────────────────────────────────

    @property
    def is_connected(self) -> bool:
        return self._session is not None

    def invalidate_tools_cache(self) -> None:
        """Force a re-fetch of tools on the next list_tools() call."""
        self._tools_cache = None
