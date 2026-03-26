"""
Integration-style tests for the FastAPI routes using TestClient.

The AgentLoop and MCPClient are mocked so these tests run without
a live Anthropic API key or FHIR MCP server.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from api.models import ChatResponse


# ── helpers ───────────────────────────────────────────────────────────────────

def _make_mock_loop() -> AsyncMock:
    """AsyncMock that mimics AgentLoop."""
    loop = MagicMock()
    loop.model = "claude-sonnet-4-6"
    loop.run = AsyncMock(
        return_value=(
            "The patient John Doe has 3 active conditions.",
            [
                {"role": "user", "content": "What conditions does the patient have?"},
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": "The patient John Doe has 3 active conditions."}],
                },
            ],
        )
    )
    return loop


def _make_mock_mcp() -> MagicMock:
    """MagicMock that mimics MCPClient (no real subprocess)."""
    mcp = MagicMock()
    mcp.is_connected = True
    mcp.connect = AsyncMock()
    mcp.disconnect = AsyncMock()
    mcp.list_tools = AsyncMock(return_value=[])
    return mcp


# ── fixture ───────────────────────────────────────────────────────────────────

@pytest.fixture
def client():
    """
    FastAPI TestClient with the lifespan running, but MCPClient and AgentLoop
    replaced by mocks so no real Anthropic API key or MCP server is needed.
    """
    mock_mcp = _make_mock_mcp()
    mock_loop = _make_mock_loop()

    with (
        patch("main.MCPClient", return_value=mock_mcp),
        patch("main.AgentLoop", return_value=mock_loop),
        patch("main.FHIRProcessor"),
    ):
        from main import app

        with TestClient(app) as c:
            # Store mocks for assertions inside tests
            c._mock_loop = mock_loop
            c._mock_mcp = mock_mcp
            yield c


# ── /health ───────────────────────────────────────────────────────────────────

class TestHealth:
    def test_health_ok(self, client: TestClient):
        r = client.get("/api/v1/health")
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "ok"
        assert body["mcp_connected"] is True
        assert body["model"] == "claude-sonnet-4-6"


# ── /chat ─────────────────────────────────────────────────────────────────────

class TestChat:
    def test_basic_request(self, client: TestClient):
        payload = {
            "message": "What conditions does the patient have?",
            "user_context": {
                "patient_id": "P-12345",
                "patient_name": "John Doe",
            },
        }
        r = client.post("/api/v1/chat", json=payload)
        assert r.status_code == 200
        body = r.json()
        assert "response" in body
        assert "conversation_history" in body
        assert "session_id" in body
        assert "John Doe" in body["response"]

    def test_loop_called_with_correct_message(self, client: TestClient):
        payload = {
            "message": "List medications",
            "user_context": {"patient_id": "P-999"},
        }
        client.post("/api/v1/chat", json=payload)
        client._mock_loop.run.assert_called_once()
        call_kwargs = client._mock_loop.run.call_args.kwargs
        assert call_kwargs["message"] == "List medications"

    def test_pii_session_holds_real_values_not_passed_as_message(self, client: TestClient):
        """
        Raw PII must NOT appear in the message argument; it must be held
        inside the PIISession (for just-in-time substitution at tool-call time).
        """
        from agent.pii_handler import PIISession

        payload = {
            "message": "What conditions does the patient have?",
            "user_context": {"patient_id": "SENSITIVE-ID", "patient_name": "Sensitive Name"},
        }
        client.post("/api/v1/chat", json=payload)

        call_kwargs = client._mock_loop.run.call_args.kwargs
        pii_session: PIISession = call_kwargs["pii_session"]

        # Message must not contain the literal PII value
        assert "SENSITIVE-ID" not in call_kwargs["message"]
        # But the session must have stored it for token substitution
        assert pii_session._values.get("patient_id") == "SENSITIVE-ID"

    def test_conversation_history_forwarded(self, client: TestClient):
        history = [{"role": "user", "content": "hello"}]
        payload = {
            "message": "continue",
            "user_context": {},
            "conversation_history": history,
        }
        client.post("/api/v1/chat", json=payload)
        call_kwargs = client._mock_loop.run.call_args.kwargs
        assert call_kwargs["history"] == history

    def test_empty_user_context_allowed(self, client: TestClient):
        payload = {"message": "General question", "user_context": {}}
        r = client.post("/api/v1/chat", json=payload)
        assert r.status_code == 200

    def test_missing_message_rejected(self, client: TestClient):
        r = client.post("/api/v1/chat", json={"user_context": {}})
        assert r.status_code == 422

    def test_response_schema(self, client: TestClient):
        payload = {
            "message": "Hello",
            "user_context": {"patient_id": "P-1"},
        }
        r = client.post("/api/v1/chat", json=payload)
        body = r.json()
        parsed = ChatResponse(**body)
        assert isinstance(parsed.response, str)
        assert isinstance(parsed.conversation_history, list)
        assert len(parsed.session_id) > 0

    def test_no_loop_returns_503(self, client: TestClient):
        """If app.state.agent_loop is None the route returns 503."""
        from main import app

        original = app.state.agent_loop
        app.state.agent_loop = None
        try:
            r = client.post("/api/v1/chat", json={"message": "hi", "user_context": {}})
            assert r.status_code == 503
        finally:
            app.state.agent_loop = original
