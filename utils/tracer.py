"""
Tracer — Rich-based structured tracing for the agent loop.

Surfaces:
  • incoming chat requests
  • tool calls (with masked inputs shown, real inputs NOT logged)
  • PII token detection & substitution events
  • tool results (filtered Markdown preview)
  • final response unmasking

Toggle via TRACE_ENABLED env var or Tracer(enabled=False).
"""

from __future__ import annotations

import json
import os
from typing import Any

from rich.console import Console
from rich.panel import Panel
from rich.rule import Rule
from rich.table import Table
from rich.text import Text

_console = Console(highlight=False)


def _truncate(s: str, n: int = 600) -> str:
    if len(s) <= n:
        return s
    return s[:n] + f"  [dim]… (+{len(s) - n} chars)[/dim]"


class Tracer:
    """Thin wrapper around Rich console for structured agent traces."""

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled

    # ── helpers ───────────────────────────────────────────────────────────────

    def _print(self, *args: Any, **kwargs: Any) -> None:
        if self.enabled:
            _console.print(*args, **kwargs)

    # ── request / session ─────────────────────────────────────────────────────

    def request_start(self, session_id: str, message: str, context_fields: list[str]) -> None:
        if not self.enabled:
            return
        t = Table.grid(padding=(0, 1))
        t.add_row("[bold]Session[/bold]", f"[cyan]{session_id}[/cyan]")
        t.add_row("[bold]Message[/bold]", _truncate(message, 120))
        if context_fields:
            t.add_row(
                "[bold]PII tokens available[/bold]",
                f"[yellow]{', '.join(f'::::{f}:::::' for f in context_fields)}[/yellow]",
            )
        else:
            t.add_row("[bold]PII tokens available[/bold]", "[dim]none[/dim]")
        _console.print(Panel(t, title="[bold blue]▶ CHAT REQUEST[/bold blue]", border_style="blue"))

    def turn_start(self, turn: int) -> None:
        self._print(f"\n[dim]── Agent turn {turn} ──────────────────────────────[/dim]")

    def agent_text(self, text: str) -> None:
        """Print streaming text chunks from the assistant."""
        if self.enabled:
            _console.print(text, end="", markup=False)

    def agent_text_end(self) -> None:
        if self.enabled:
            _console.print()  # newline after streamed text

    # ── tool call ─────────────────────────────────────────────────────────────

    def tool_call_intercepted(
        self,
        tool_name: str,
        masked_inputs: dict[str, Any],
        token_fields: list[str],
    ) -> None:
        """Show the tool call with masked inputs and list any PII tokens detected."""
        if not self.enabled:
            return

        content_lines: list[str] = []

        if token_fields:
            content_lines.append(
                f"[yellow]⚠ PII tokens detected:[/yellow] "
                + ", ".join(f"[bold yellow]::::{f}:::::[/bold yellow]" for f in token_fields)
            )
            content_lines.append(
                "[dim]  → Tokens will be replaced with real values before the MCP call[/dim]"
            )
            content_lines.append("")

        content_lines.append("[bold]Parameters (as sent to Claude — tokens intact):[/bold]")
        try:
            pretty = json.dumps(masked_inputs, indent=2)
        except Exception:
            pretty = str(masked_inputs)
        content_lines.append(f"[cyan]{pretty}[/cyan]")

        _console.print(
            Panel(
                "\n".join(content_lines),
                title=f"[bold cyan]🔧 TOOL CALL[/bold cyan]  →  {tool_name}",
                border_style="cyan",
            )
        )

    def tool_call_executing(self, tool_name: str) -> None:
        """Confirm unmasking happened without showing real values."""
        self._print(
            f"  [dim]↳ Executing [bold]{tool_name}[/bold] "
            f"with substituted values [yellow](real PII not logged)[/yellow][/dim]"
        )

    def tool_result(self, tool_name: str, markdown: str) -> None:
        if not self.enabled:
            return
        _console.print(
            Panel(
                _truncate(markdown, 800),
                title=f"[bold green]📋 TOOL RESULT[/bold green]  ←  {tool_name}",
                border_style="green",
            )
        )

    def tool_error(self, tool_name: str, error: str) -> None:
        self._print(
            Panel(
                f"[red]{error}[/red]",
                title=f"[bold red]✗ TOOL ERROR[/bold red]  ←  {tool_name}",
                border_style="red",
            )
        )

    # ── final response ────────────────────────────────────────────────────────

    def response_unmasking(self, had_tokens: bool) -> None:
        if not self.enabled:
            return
        if had_tokens:
            self._print(
                "\n[yellow]🔓 Final response contains PII tokens — "
                "unmasking for user display.[/yellow]"
            )
            self._print(
                "[dim]   Conversation history retains tokens "
                "(real values never stored in memory).[/dim]"
            )
        else:
            self._print("[dim]   (No PII tokens in final response.)[/dim]")

    def response_complete(self, session_id: str, stop_reason: str) -> None:
        if not self.enabled:
            return
        _console.print(
            Rule(
                f"[dim]Session {session_id} complete · stop_reason={stop_reason}[/dim]",
                style="dim",
            )
        )

    # ── misc ──────────────────────────────────────────────────────────────────

    def info(self, msg: str) -> None:
        self._print(f"[blue]ℹ[/blue]  {msg}")

    def warn(self, msg: str) -> None:
        self._print(f"[yellow]⚠[/yellow]  {msg}")

    def error(self, msg: str, exc: BaseException | None = None) -> None:
        txt = f"[bold red]✗[/bold red]  {msg}"
        if exc:
            txt += f"\n  [red]{type(exc).__name__}: {exc}[/red]"
        self._print(txt)

    def mcp_connected(self, tool_names: list[str]) -> None:
        self._print(
            f"[green]✓ MCP connected.[/green] "
            f"Tools: [cyan]{', '.join(tool_names)}[/cyan]"
        )

    def mcp_not_connected(self) -> None:
        self._print("[yellow]⚠ MCP not connected — running without FHIR tools.[/yellow]")


# ── module-level singleton (import and use directly) ──────────────────────────

def _make_tracer() -> Tracer:
    enabled = os.environ.get("TRACE_ENABLED", "true").lower() not in ("false", "0", "no")
    return Tracer(enabled=enabled)


tracer: Tracer = _make_tracer()
