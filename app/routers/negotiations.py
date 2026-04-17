"""
API routes for negotiation operations.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from app.models.negotiations import (
    AgentResponse,
    IncomingMessage,
    NegotiationCreate,
    NegotiationState,
    NegotiationStatus,
)
from core.negotiation_engine import NegotiationEngine

router = APIRouter(prefix="/negotiations", tags=["negotiations"])

# Shared engine instance (injected from main.py)
_engine: NegotiationEngine | None = None


def set_engine(engine: NegotiationEngine) -> None:
    global _engine
    _engine = engine


def get_engine() -> NegotiationEngine:
    if _engine is None:
        raise RuntimeError("Negotiation engine not initialized")
    return _engine


@router.post("/", response_model=NegotiationStatus, status_code=201)
def create_negotiation(request: NegotiationCreate) -> NegotiationStatus:
    """Create a new negotiation."""
    engine = get_engine()
    try:
        state = engine.create_negotiation(request)
        return engine.get_negotiation_status(state.id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/{negotiation_id}/start", response_model=AgentResponse)
def start_negotiation(negotiation_id: str) -> AgentResponse:
    """
    Start a negotiation: transitions from INITIALIZED to OPENING,
    generates and returns the opening offer.
    """
    engine = get_engine()
    try:
        return engine.start_negotiation(negotiation_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="Negotiation not found")
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/{negotiation_id}/message", response_model=AgentResponse)
def receive_counterparty_message(
    negotiation_id: str, incoming: IncomingMessage
) -> AgentResponse:
    """
    Process an incoming message from the counterparty.
    Analyzes the message, updates models, and generates a strategic response.
    """
    engine = get_engine()
    try:
        return engine.process_counterparty_message(negotiation_id, incoming)
    except KeyError:
        raise HTTPException(status_code=404, detail="Negotiation not found")
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/{negotiation_id}", response_model=NegotiationStatus)
def get_negotiation_status(negotiation_id: str) -> NegotiationStatus:
    """Get the current status of a negotiation."""
    engine = get_engine()
    try:
        return engine.get_negotiation_status(negotiation_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="Negotiation not found")


@router.get("/{negotiation_id}/state", response_model=NegotiationState)
def get_negotiation_full_state(negotiation_id: str) -> NegotiationState:
    """Get the full internal state of a negotiation (admin/debug endpoint)."""
    engine = get_engine()
    try:
        return engine.get_state(negotiation_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="Negotiation not found")


@router.get("/", response_model=list[NegotiationStatus])
def list_negotiations() -> list[NegotiationStatus]:
    """List all negotiations."""
    engine = get_engine()
    return engine.list_negotiations()
