"""Tests for agent/pii_handler.py — PII masking and unmasking logic."""

import pytest
from agent.pii_handler import PIISession, UserContext, _make_token, TOKEN_RE


# ── fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def full_context() -> UserContext:
    return UserContext(
        patient_id="P-12345",
        patient_name="John Doe",
        practitioner_id="PR-99",
        organization_id="ORG-7",
    )


@pytest.fixture
def full_session(full_context: UserContext) -> PIISession:
    return PIISession.from_context(full_context)


@pytest.fixture
def partial_session() -> PIISession:
    return PIISession.from_context(
        UserContext(patient_id="P-999")  # only patient_id set
    )


# ── token format ──────────────────────────────────────────────────────────────

class TestTokenFormat:
    def test_make_token(self):
        assert _make_token("patient_id") == "::::patient_id:::::"

    def test_token_regex_matches(self):
        assert TOKEN_RE.findall("::::patient_id:::::") == ["patient_id"]

    def test_token_regex_multiple(self):
        text = "::::patient_id::::: and ::::practitioner_id:::::"
        assert TOKEN_RE.findall(text) == ["patient_id", "practitioner_id"]

    def test_token_regex_no_match_partial(self):
        assert TOKEN_RE.findall(":::patient_id:::::") == []   # 3 colons before
        assert TOKEN_RE.findall("::::patient_id::::") == []    # 4 colons after


# ── session construction ──────────────────────────────────────────────────────

class TestPIISession:
    def test_from_context_all_fields(self, full_session: PIISession):
        tokens = full_session.available_tokens()
        assert set(tokens.keys()) == {"patient_id", "patient_name", "practitioner_id", "organization_id"}

    def test_from_context_none_fields_excluded(self):
        session = PIISession.from_context(UserContext())  # all None
        assert session.available_tokens() == {}
        assert session.field_count() == 0

    def test_from_context_partial(self, partial_session: PIISession):
        tokens = partial_session.available_tokens()
        assert set(tokens.keys()) == {"patient_id"}

    def test_token_values(self, full_session: PIISession):
        tokens = full_session.available_tokens()
        assert tokens["patient_id"] == "::::patient_id:::::"
        assert tokens["patient_name"] == "::::patient_name:::::"


# ── unmask (string) ───────────────────────────────────────────────────────────

class TestUnmask:
    def test_single_token(self, full_session: PIISession):
        result = full_session.unmask("Patient ID: ::::patient_id:::::")
        assert result == "Patient ID: P-12345"

    def test_multiple_tokens(self, full_session: PIISession):
        text = "::::patient_name::::: (::::patient_id:::::)"
        result = full_session.unmask(text)
        assert result == "John Doe (P-12345)"

    def test_all_tokens(self, full_session: PIISession):
        text = (
            "::::patient_id::::: ::::patient_name::::: "
            "::::practitioner_id::::: ::::organization_id:::::"
        )
        result = full_session.unmask(text)
        assert result == "P-12345 John Doe PR-99 ORG-7"

    def test_unknown_token_preserved(self, full_session: PIISession):
        text = "Hello ::::unknown_field:::::"
        result = full_session.unmask(text)
        assert result == "Hello ::::unknown_field:::::"  # unchanged

    def test_no_tokens(self, full_session: PIISession):
        text = "No tokens here."
        assert full_session.unmask(text) == text

    def test_token_at_start(self, full_session: PIISession):
        assert full_session.unmask("::::patient_id::::: is the patient") == "P-12345 is the patient"

    def test_token_at_end(self, full_session: PIISession):
        assert full_session.unmask("patient: ::::patient_id:::::") == "patient: P-12345"

    def test_repeated_token(self, full_session: PIISession):
        text = "::::patient_id::::: and again ::::patient_id:::::"
        assert full_session.unmask(text) == "P-12345 and again P-12345"


# ── unmask_obj (nested structures) ───────────────────────────────────────────

class TestUnmaskObj:
    def test_dict(self, full_session: PIISession):
        obj = {"patient": "::::patient_id:::::"}
        result = full_session.unmask_obj(obj)
        assert result == {"patient": "P-12345"}

    def test_nested_dict(self, full_session: PIISession):
        obj = {"query": {"subject": "::::patient_id:::::", "name": "::::patient_name:::::"}}
        result = full_session.unmask_obj(obj)
        assert result == {"query": {"subject": "P-12345", "name": "John Doe"}}

    def test_list(self, full_session: PIISession):
        obj = ["::::patient_id:::::", "::::practitioner_id:::::"]
        result = full_session.unmask_obj(obj)
        assert result == ["P-12345", "PR-99"]

    def test_mixed_types(self, full_session: PIISession):
        obj = {
            "patient": "::::patient_id:::::",
            "count": 42,
            "active": True,
            "tags": ["::::organization_id:::::", "direct"],
        }
        result = full_session.unmask_obj(obj)
        assert result == {
            "patient": "P-12345",
            "count": 42,
            "active": True,
            "tags": ["ORG-7", "direct"],
        }

    def test_passthrough_non_string(self, full_session: PIISession):
        assert full_session.unmask_obj(42) == 42
        assert full_session.unmask_obj(None) is None
        assert full_session.unmask_obj(3.14) == 3.14


# ── token detection ───────────────────────────────────────────────────────────

class TestTokenDetection:
    def test_has_tokens_true(self, full_session: PIISession):
        assert full_session.has_tokens("value: ::::patient_id:::::") is True

    def test_has_tokens_false(self, full_session: PIISession):
        assert full_session.has_tokens("plain text") is False

    def test_tokens_in_returns_names(self, full_session: PIISession):
        text = "::::patient_id::::: / ::::practitioner_id:::::"
        fields = full_session.tokens_in(text)
        assert set(fields) == {"patient_id", "practitioner_id"}

    def test_tokens_in_empty(self, full_session: PIISession):
        assert full_session.tokens_in("no tokens") == []


# ── safety: history vs user output ───────────────────────────────────────────

class TestMemorySafety:
    def test_history_retains_tokens(self, full_session: PIISession):
        """
        Simulate what the loop does:
        - store tokenized response in history
        - unmask separately for user display
        """
        agent_response = "Patient ::::patient_name::::: (::::patient_id:::::) has 3 conditions."
        # What goes into conversation history
        stored_in_history = agent_response
        # What the user sees
        shown_to_user = full_session.unmask(agent_response)

        assert "::::patient_name:::::" in stored_in_history
        assert "John Doe" not in stored_in_history
        assert "John Doe" in shown_to_user
        assert "::::patient_name:::::" not in shown_to_user

    def test_partial_session_missing_token_preserved(self, partial_session: PIISession):
        """Tokens for fields not in the session must pass through unchanged."""
        text = "::::patient_id::::: served by ::::practitioner_id:::::"
        result = partial_session.unmask(text)
        assert result == "P-999 served by ::::practitioner_id:::::"
