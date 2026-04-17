"""
API routes for strategy management.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException

from app.models.counterparty import CounterpartyProfile, ZOPAAnalysis
from app.models.negotiations import NegotiationState, StrategyConfig
from core.negotiation_engine import NegotiationEngine
from core.strategy import compute_full_zopa_analysis
from strategies.saas_renewal import get_saas_renewal_strategy
from strategies.vendor_contract import get_vendor_contract_strategy

router = APIRouter(prefix="/strategies", tags=["strategies"])

_engine: NegotiationEngine | None = None


def set_engine(engine: NegotiationEngine) -> None:
    global _engine
    _engine = engine


def get_engine() -> NegotiationEngine:
    if _engine is None:
        raise RuntimeError("Negotiation engine not initialized")
    return _engine


@router.put("/{negotiation_id}", response_model=NegotiationState)
def update_strategy(negotiation_id: str, config: StrategyConfig) -> NegotiationState:
    """
    Update the negotiation strategy mid-flight.

    Allows human operators to:
    - Change concession strategy parameters
    - Override the next offer
    - Force a phase transition
    - Add additional context
    """
    engine = get_engine()
    try:
        return engine.update_strategy(negotiation_id, config)
    except KeyError:
        raise HTTPException(status_code=404, detail="Negotiation not found")
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/{negotiation_id}/zopa", response_model=list[ZOPAAnalysis])
def get_zopa_analysis(negotiation_id: str) -> list[ZOPAAnalysis]:
    """
    Get the current ZOPA (Zone of Possible Agreement) analysis.

    Returns per-issue analysis of the estimated agreement zone based on
    our reservation prices and Bayesian estimates of the counterparty's.
    """
    engine = get_engine()
    try:
        state = engine.get_state(negotiation_id)
        counterparty = engine.get_counterparty_profile(negotiation_id)
        return compute_full_zopa_analysis(state, counterparty)
    except KeyError:
        raise HTTPException(status_code=404, detail="Negotiation not found")


@router.get("/{negotiation_id}/counterparty", response_model=CounterpartyProfile)
def get_counterparty_profile(negotiation_id: str) -> CounterpartyProfile:
    """
    Get the current Bayesian model of the counterparty.

    Shows estimated reservation prices, issue weights, negotiation style,
    sentiment tracking, and concession patterns.
    """
    engine = get_engine()
    try:
        return engine.get_counterparty_profile(negotiation_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="Negotiation not found")


@router.get("/templates/list", response_model=list[dict[str, Any]])
def list_strategy_templates() -> list[dict[str, Any]]:
    """List all available pre-built strategy templates."""
    templates = [
        {
            "name": "saas_renewal",
            "info": get_saas_renewal_strategy()["info"],
        },
        {
            "name": "vendor_contract",
            "info": get_vendor_contract_strategy()["info"],
        },
    ]
    return templates


@router.get("/templates/{template_name}", response_model=dict[str, Any])
def get_strategy_template(template_name: str) -> dict[str, Any]:
    """Get the full details of a strategy template."""
    templates = {
        "saas_renewal": get_saas_renewal_strategy,
        "vendor_contract": get_vendor_contract_strategy,
    }

    factory = templates.get(template_name)
    if factory is None:
        raise HTTPException(
            status_code=404,
            detail=f"Template '{template_name}' not found. Available: {list(templates.keys())}",
        )

    return factory()
