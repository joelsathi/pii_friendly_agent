"""
FastAPI route definitions.
"""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, HTTPException, Request

from agent.loop import AgentLoop
from agent.pii_handler import PIISession
from agent.pii_handler import UserContext as PIIUserContext
from api.models import ChatRequest, ChatResponse, HealthResponse

router = APIRouter()


# ── dependency — pulls the shared AgentLoop from app.state ────────────────────

def _get_loop(request: Request) -> AgentLoop:
    loop: AgentLoop | None = getattr(request.app.state, "agent_loop", None)
    if loop is None:
        raise HTTPException(status_code=503, detail="Agent not initialised yet.")
    return loop


# ── routes ────────────────────────────────────────────────────────────────────

@router.post("/chat", response_model=ChatResponse, summary="Send a message to the healthcare agent")
async def chat(
    req: ChatRequest,
    loop: AgentLoop = Depends(_get_loop),
) -> ChatResponse:
    """
    Process a user message.

    - `user_context` values are kept server-side and replaced with tokens
      before being exposed to the LLM.
    - `conversation_history` lets you continue a multi-turn conversation;
      pass the value from the previous response.
    - The returned `conversation_history` stores PII as tokens, not real values.
    """
    # Build per-request PII session from the caller-supplied context
    pii_ctx = PIIUserContext(
        patient_id=req.user_context.patient_id,
        patient_name=req.user_context.patient_name,
        practitioner_id=req.user_context.practitioner_id,
        organization_id=req.user_context.organization_id,
    )
    pii_session = PIISession.from_context(pii_ctx)

    response_text, history = await loop.run(
        message=req.message,
        pii_session=pii_session,
        history=req.conversation_history,
    )

    return ChatResponse(
        response=response_text,
        conversation_history=history,
        session_id=str(uuid.uuid4())[:8],
    )


@router.get("/health", response_model=HealthResponse, summary="Health check")
async def health(request: Request) -> HealthResponse:
    mcp = getattr(request.app.state, "mcp_client", None)
    loop: AgentLoop | None = getattr(request.app.state, "agent_loop", None)
    return HealthResponse(
        status="ok",
        mcp_connected=mcp.is_connected if mcp else False,
        model=loop.model if loop else "not_initialised",
    )
