"""
PII Handler — masks user context PII behind placeholder tokens.

Token format:  ::::field_name:::::
Example:        ::::patient_id:::::

The AI agent only ever sees these tokens, never the real values.
Real values are substituted just-in-time before MCP tool calls,
and the unmasked output is returned to the caller but never written
back into the conversation history.
"""

import re
from dataclasses import dataclass, field
from typing import Any

# ::::field_name::::: — 4 colons, field name, 5 colons
TOKEN_RE = re.compile(r"::::([a-zA-Z_]\w*?):::::")


def _make_token(field_name: str) -> str:
    return f"::::{field_name}:::::"


@dataclass
class UserContext:
    """Raw PII values received from the API caller. Never logged or stored."""

    patient_id: str | None = None
    patient_name: str | None = None
    practitioner_id: str | None = None
    organization_id: str | None = None


@dataclass
class PIISession:
    """
    Per-request PII registry.

    Maps field names → real values (never persisted, never sent to the LLM).
    The LLM only receives the token strings; real values are injected
    at the last possible moment before executing tool calls.
    """

    _values: dict[str, str] = field(default_factory=dict)

    # ── construction ──────────────────────────────────────────────────────────

    @classmethod
    def from_context(cls, ctx: UserContext) -> "PIISession":
        session = cls()
        for fname in ("patient_id", "patient_name", "practitioner_id", "organization_id"):
            val = getattr(ctx, fname, None)
            if val:
                session._values[fname] = val
        return session

    # ── token utilities ───────────────────────────────────────────────────────

    @staticmethod
    def token(field_name: str) -> str:
        return _make_token(field_name)

    def available_tokens(self) -> dict[str, str]:
        """Return {field_name: token} for every field with a real value."""
        return {k: _make_token(k) for k in self._values}

    # ── unmasking ─────────────────────────────────────────────────────────────

    def unmask(self, text: str) -> str:
        """Replace all ::::field::::: tokens in *text* with real values.

        If a token has no corresponding value it is left unchanged.
        """

        def _replace(m: re.Match) -> str:
            return self._values.get(m.group(1), m.group(0))

        return TOKEN_RE.sub(_replace, text)

    def unmask_obj(self, obj: Any) -> Any:
        """Recursively unmask tokens inside nested dicts / lists / strings."""
        if isinstance(obj, str):
            return self.unmask(obj)
        if isinstance(obj, dict):
            return {k: self.unmask_obj(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [self.unmask_obj(i) for i in obj]
        return obj

    # ── introspection ─────────────────────────────────────────────────────────

    def tokens_in(self, text: str) -> list[str]:
        """Return all field names whose tokens appear in *text*."""
        return TOKEN_RE.findall(text)

    def has_tokens(self, text: str) -> bool:
        return bool(TOKEN_RE.search(text))

    def field_count(self) -> int:
        return len(self._values)
