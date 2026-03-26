"""
PII-Safe FHIR Healthcare Agent — FastAPI entry point.

Start with:
    uv run uvicorn main:app --reload --port 8000

Environment (see .env.example):
    ANTHROPIC_API_KEY   — required
    CLAUDE_MODEL        — default: claude-sonnet-4-6
    MCP_FHIR_URL        — Streamable HTTP URL of the FHIR MCP server
                          e.g. http://localhost:3000/mcp
    MCP_FHIR_HEADERS    — optional JSON object of request headers
                          e.g. {"Authorization": "Bearer token"}
    FHIR_CONFIG_PATH    — path to fhir_config.yaml (default: config/fhir_config.yaml)
    TRACE_ENABLED       — "true" / "false"  (default: true)
"""

from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from rich.console import Console

from agent.fhir_processor import FHIRProcessor
from agent.loop import AgentLoop
from agent.mcp_client import MCPClient
from api.routes import router

load_dotenv()

console = Console()


# ── application lifespan ──────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Start up: connect MCP over HTTP, build agent. Shut down: disconnect."""

    # ── MCP client ────────────────────────────────────────────────────────────
    mcp_client = MCPClient()
    app.state.mcp_client = mcp_client

    mcp_url = os.environ.get("MCP_FHIR_URL", "").strip()

    # Optional extra HTTP headers (e.g. Authorization)
    headers_raw = os.environ.get("MCP_FHIR_HEADERS", "").strip()
    headers: dict[str, str] = {}
    if headers_raw:
        try:
            headers = json.loads(headers_raw)
        except json.JSONDecodeError:
            console.print("[yellow]⚠ Could not parse MCP_FHIR_HEADERS as JSON — ignoring.[/yellow]")

    if mcp_url:
        console.print(f"[blue]Connecting to FHIR MCP server:[/blue] [cyan]{mcp_url}[/cyan]")
        try:
            await mcp_client.connect(mcp_url, headers or None)
            tools = await mcp_client.list_tools()
            from utils.tracer import tracer
            tracer.mcp_connected([t["name"] for t in tools])
        except Exception as exc:
            console.print(f"[red]✗ MCP connection failed:[/red] {exc}")
            console.print("[yellow]  Starting without FHIR MCP tools.[/yellow]")
    else:
        console.print("[yellow]⚠ MCP_FHIR_URL not set — starting without FHIR tools.[/yellow]")

    # ── FHIR processor ────────────────────────────────────────────────────────
    config_path = os.environ.get("FHIR_CONFIG_PATH", "config/fhir_config.yaml")
    fhir_processor = FHIRProcessor(config_path=config_path)

    # ── Agent loop ────────────────────────────────────────────────────────────
    model = os.environ.get("CLAUDE_MODEL", "claude-sonnet-4-6")
    agent_loop = AgentLoop(
        mcp_client=mcp_client,
        fhir_processor=fhir_processor,
        model=model,
    )
    app.state.agent_loop = agent_loop

    console.print(f"[green]✓ Agent ready.[/green]  Model: [cyan]{model}[/cyan]")
    console.print("[dim]  POST /api/v1/chat  |  GET /api/v1/health[/dim]\n")

    yield  # ── application runs ──────────────────────────────────────────────

    # ── shutdown ──────────────────────────────────────────────────────────────
    if mcp_client.is_connected:
        console.print("[blue]Disconnecting MCP server...[/blue]")
        await mcp_client.disconnect()
        console.print("[green]✓ MCP disconnected.[/green]")


# ── app ───────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="PII-Safe FHIR Healthcare Agent",
    description=(
        "Healthcare chat agent powered by Claude. "
        "Patient/practitioner/organisation identifiers are never exposed to the LLM — "
        "they are represented as placeholder tokens and substituted just-in-time "
        "before FHIR tool calls."
    ),
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router, prefix="/api/v1")
