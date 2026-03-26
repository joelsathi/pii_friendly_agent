"""
API request / response Pydantic models.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class UserContext(BaseModel):
    """
    PII context provided by the caller.

    These values are NEVER forwarded to the LLM.  The agent only sees
    placeholder tokens (::::patient_id:::::, etc.).
    """

    patient_id: str | None = Field(default=None, description="FHIR Patient resource ID")
    patient_name: str | None = Field(default=None, description="Patient display name")
    practitioner_id: str | None = Field(default=None, description="FHIR Practitioner resource ID")
    organization_id: str | None = Field(default=None, description="FHIR Organization resource ID")


class ChatRequest(BaseModel):
    """Incoming chat request."""

    message: str = Field(..., description="The user's message / question")
    user_context: UserContext = Field(
        default_factory=UserContext,
        description="PII context — kept server-side, never sent to the LLM",
    )
    conversation_history: list[dict[str, Any]] | None = Field(
        default=None,
        description=(
            "Prior conversation turns (serialised Anthropic messages format). "
            "Pass the `conversation_history` from the previous response to maintain context."
        ),
    )


class ChatResponse(BaseModel):
    """Outgoing chat response."""

    response: str = Field(..., description="Assistant reply (PII tokens replaced with real values)")
    conversation_history: list[dict[str, Any]] = Field(
        ...,
        description=(
            "Updated conversation history. "
            "PII tokens are stored here as tokens, NOT as real values. "
            "Pass this back on the next request to maintain context."
        ),
    )
    session_id: str = Field(..., description="Short ID for this request (useful for log correlation)")


class HealthResponse(BaseModel):
    status: str
    mcp_connected: bool
    model: str
