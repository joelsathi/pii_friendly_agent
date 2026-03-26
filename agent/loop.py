"""
Agent Loop — manual agentic loop using the Anthropic SDK.

Key PII-safety guarantees:
  1. The system prompt tells Claude which tokens exist but NOT their values.
  2. Tool-call inputs are scanned for PII tokens; tokens are substituted
     with real values just before the MCP call (and NEVER logged).
  3. Tool results (filtered FHIR Markdown) are stored in conversation history —
     they may contain FHIR data but not the original user-context PII literals
     that were passed in through the session context.
  4. The final assistant response is returned to the caller unmasked (tokens
     replaced) but the conversation history retains the tokenized form.
"""

from __future__ import annotations

import json
import uuid
from typing import Any

import anthropic

from agent.fhir_processor import FHIRProcessor
from agent.mcp_client import MCPClient
from agent.pii_handler import PIISession
from utils.tracer import tracer

# ── system prompt ─────────────────────────────────────────────────────────────

_SYSTEM_TEMPLATE = """\
You are a clinical healthcare assistant with access to FHIR medical records \
via tool calls.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
CONTEXT TOKENS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
The following placeholder tokens are available for the current session. \
Use them as-is in tool call parameters — the system will automatically \
substitute the real identifiers before executing each call. \
Do NOT ask the user for IDs that already have tokens.

{token_lines}

HOW TO USE TOKENS
─────────────────
• Pass a token directly as a parameter value, e.g.:
    patient: "::::patient_id:::::"
• The real value is injected at runtime; you will see the resolved \
FHIR data in the tool result.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
GUIDELINES
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
• Always retrieve data via tools before answering clinical questions.
• Present medical information clearly, concisely, and professionally.
• Do not speculate about diagnoses; report what the records show.
• If a tool returns an error, explain it to the user and suggest next steps.
"""


def _build_system(pii_session: PIISession) -> str:
    available = pii_session.available_tokens()  # {field: token}
    if available:
        lines = [
            f"  • [bold]{token}[/bold]  →  {field.replace('_', ' ').title()}"
            for field, token in available.items()
        ]
        # Strip Rich markup for actual prompt text
        plain_lines = [
            f"  • {token}  ({field.replace('_', ' ').title()})"
            for field, token in available.items()
        ]
        token_block = "\n".join(plain_lines)
    else:
        token_block = "  (no context tokens available for this session)"

    return _SYSTEM_TEMPLATE.format(token_lines=token_block)


# ── serialization helper ──────────────────────────────────────────────────────

def _to_serializable(obj: Any) -> Any:
    """Convert Anthropic SDK content block objects → plain dicts."""
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    if isinstance(obj, list):
        return [_to_serializable(i) for i in obj]
    if isinstance(obj, dict):
        return {k: _to_serializable(v) for k, v in obj.items()}
    return obj


def serialize_history(messages: list[dict]) -> list[dict]:
    """Return a JSON-safe copy of the conversation history."""
    return [
        {"role": m["role"], "content": _to_serializable(m["content"])}
        for m in messages
    ]


# ── agent loop ────────────────────────────────────────────────────────────────

class AgentLoop:
    """
    Manual agentic loop.

    - Uses streaming so that text chunks appear in the tracer in real time.
    - Intercepts every tool_use block to:
        1. Detect PII tokens in the parameters
        2. Unmask (substitute real values) before calling MCP
        3. Process the FHIR response into filtered Markdown
        4. Store ONLY the Markdown in the tool_result (not raw FHIR)
    - Unmasked final text is returned to the caller; conversation history
      keeps the tokenised version.
    """

    MAX_TURNS = 25

    def __init__(
        self,
        mcp_client: MCPClient,
        fhir_processor: FHIRProcessor,
        model: str = "claude-sonnet-4-6",
    ) -> None:
        self.mcp = mcp_client
        self.fhir = fhir_processor
        self.model = model
        self._client = anthropic.AsyncAnthropic()

    # ── public ────────────────────────────────────────────────────────────────

    async def run(
        self,
        message: str,
        pii_session: PIISession,
        history: list[dict] | None = None,
    ) -> tuple[str, list[dict]]:
        """
        Process one user turn.

        Args:
            message:     The user's message (may contain PII tokens if the
                         client chose to send them; they will be left as-is
                         since Claude will only see tokens anyway).
            pii_session: Per-request PII registry.
            history:     Previous conversation messages (JSON-safe dicts).

        Returns:
            (unmasked_response_for_user, updated_serializable_history)
        """
        session_id = str(uuid.uuid4())[:8]
        available_fields = list(pii_session.available_tokens().keys())
        tracer.request_start(session_id, message, available_fields)

        system_prompt = _build_system(pii_session)
        tools = await self.mcp.list_tools()

        messages: list[dict] = list(history or [])
        messages.append({"role": "user", "content": message})

        final_text = ""
        stop_reason = "unknown"

        for turn in range(1, self.MAX_TURNS + 1):
            tracer.turn_start(turn)

            # ── call Claude (streaming) ──────────────────────────────────────
            stream_kwargs: dict[str, Any] = dict(
                model=self.model,
                max_tokens=8096,
                system=system_prompt,
                messages=messages,
            )
            if tools:
                stream_kwargs["tools"] = tools

            async with self._client.messages.stream(**stream_kwargs) as stream:
                async for chunk in stream.text_stream:
                    tracer.agent_text(chunk)
                tracer.agent_text_end()
                response = await stream.get_final_message()

            stop_reason = response.stop_reason
            tracer.info(f"Stop reason: [bold]{stop_reason}[/bold]")

            # ── natural end ──────────────────────────────────────────────────
            if stop_reason == "end_turn":
                text_parts = [b.text for b in response.content if b.type == "text"]
                final_text = "\n".join(text_parts)

                # Store tokenised response in history
                messages.append({"role": "assistant", "content": response.content})

                # Unmask for the user but do NOT write back to messages
                unmasked = pii_session.unmask(final_text)
                tracer.response_unmasking(unmasked != final_text)
                tracer.response_complete(session_id, stop_reason)
                return unmasked, serialize_history(messages)

            # ── tool calls ───────────────────────────────────────────────────
            if stop_reason == "tool_use":
                messages.append({"role": "assistant", "content": response.content})

                tool_results: list[dict] = []
                for block in response.content:
                    if block.type != "tool_use":
                        continue
                    result_content = await self._run_tool(block, pii_session)
                    tool_results.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": block.id,
                            "content": result_content,
                        }
                    )

                messages.append({"role": "user", "content": tool_results})
                continue  # next turn

            # ── unexpected stop ──────────────────────────────────────────────
            tracer.warn(f"Unexpected stop_reason '{stop_reason}' — ending loop.")
            break

        tracer.warn(f"Reached max turns ({self.MAX_TURNS}). Returning partial response.")
        tracer.response_complete(session_id, stop_reason)

        # Return whatever text we have so far
        final_text = final_text or "I was unable to complete the request within the allowed steps."
        return pii_session.unmask(final_text), serialize_history(messages)

    # ── private ───────────────────────────────────────────────────────────────

    async def _run_tool(self, block: Any, pii_session: PIISession) -> str:
        """
        Execute a single tool_use block with PII unmasking.

        1. Scan inputs for PII tokens → trace (field names only, no values)
        2. Unmask inputs (substitute real values)
        3. Call MCP tool
        4. Process FHIR response → filtered Markdown
        5. Return Markdown (safe to store in history)
        """
        raw_input: dict = block.input or {}
        raw_json = json.dumps(raw_input)

        # Detect which PII tokens appear in the parameters
        token_fields = pii_session.tokens_in(raw_json)

        tracer.tool_call_intercepted(block.name, raw_input, token_fields)

        # Unmask — real values injected here, never logged
        unmasked_input: dict = pii_session.unmask_obj(raw_input)  # type: ignore[assignment]
        tracer.tool_call_executing(block.name)

        try:
            mcp_result = await self.mcp.call_tool(block.name, unmasked_input)
            markdown = self.fhir.process(mcp_result)
            tracer.tool_result(block.name, markdown)
            return markdown
        except Exception as exc:
            tracer.tool_error(block.name, str(exc))
            return f"**Tool error ({block.name}):** {exc}"
