"""
API routes for negotiation analytics.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException

from app.models.negotiations import NegotiationPhase
from core.negotiation_engine import NegotiationEngine
from core.strategy import compute_full_zopa_analysis, compute_offer_utility

router = APIRouter(prefix="/analytics", tags=["analytics"])

_engine: NegotiationEngine | None = None


def set_engine(engine: NegotiationEngine) -> None:
    global _engine
    _engine = engine


def get_engine() -> NegotiationEngine:
    if _engine is None:
        raise RuntimeError("Negotiation engine not initialized")
    return _engine


@router.get("/{negotiation_id}/offer-history")
def get_offer_history(negotiation_id: str) -> dict[str, Any]:
    """
    Get the full offer history with utility analysis.

    Returns every offer made by both parties, with computed utility
    scores showing how each offer compared to our targets.
    """
    engine = get_engine()
    try:
        state = engine.get_state(negotiation_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="Negotiation not found")

    history = []
    for offer in state.offers:
        utility = compute_offer_utility(offer.values, state.issues)
        history.append({
            "round": offer.round_number,
            "is_ours": offer.is_ours,
            "values": offer.values,
            "utility_for_us": round(utility, 4),
            "tactic": offer.metadata.get("tactic", ""),
            "timestamp": offer.timestamp.isoformat(),
        })

    return {
        "negotiation_id": negotiation_id,
        "title": state.title,
        "total_offers": len(history),
        "offers": history,
    }


@router.get("/{negotiation_id}/concession-analysis")
def get_concession_analysis(negotiation_id: str) -> dict[str, Any]:
    """
    Analyze concession patterns for both parties.

    Shows how each party's positions have evolved over time, concession
    rates per round, and convergence trajectory.
    """
    engine = get_engine()
    try:
        state = engine.get_state(negotiation_id)
        counterparty = engine.get_counterparty_profile(negotiation_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="Negotiation not found")

    our_offers = state.get_our_offers()
    their_offers = state.get_their_offers()

    # Per-issue position tracking
    issue_trajectories: dict[str, dict[str, list]] = {}
    for issue in state.issues:
        issue_trajectories[issue.name] = {
            "our_positions": [],
            "their_positions": [],
            "gap_history": [],
        }

        for offer in our_offers:
            val = offer.values.get(issue.name)
            if val is not None:
                issue_trajectories[issue.name]["our_positions"].append({
                    "round": offer.round_number,
                    "value": val,
                })

        for offer in their_offers:
            val = offer.values.get(issue.name)
            if val is not None:
                issue_trajectories[issue.name]["their_positions"].append({
                    "round": offer.round_number,
                    "value": val,
                })

    # Compute gap history
    for issue in state.issues:
        our_pos = issue_trajectories[issue.name]["our_positions"]
        their_pos = issue_trajectories[issue.name]["their_positions"]

        # Match by rounds where both sides have offers
        our_by_round = {p["round"]: p["value"] for p in our_pos}
        their_by_round = {p["round"]: p["value"] for p in their_pos}

        all_rounds = sorted(set(our_by_round.keys()) | set(their_by_round.keys()))
        last_our = None
        last_their = None

        for r in all_rounds:
            if r in our_by_round:
                last_our = our_by_round[r]
            if r in their_by_round:
                last_their = their_by_round[r]
            if last_our is not None and last_their is not None:
                issue_trajectories[issue.name]["gap_history"].append({
                    "round": r,
                    "gap": round(abs(last_our - last_their), 2),
                })

    return {
        "negotiation_id": negotiation_id,
        "our_concession_count": len(our_offers),
        "their_concession_count": len(their_offers),
        "their_avg_concession_rate": counterparty.average_concession_rate,
        "their_concession_rates": counterparty.concession_rates,
        "issue_trajectories": issue_trajectories,
    }


@router.get("/{negotiation_id}/outcome-projection")
def get_outcome_projection(negotiation_id: str) -> dict[str, Any]:
    """
    Project likely negotiation outcomes based on current trajectory.

    Uses linear extrapolation of concession rates to estimate where
    positions will converge.
    """
    engine = get_engine()
    try:
        state = engine.get_state(negotiation_id)
        counterparty = engine.get_counterparty_profile(negotiation_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="Negotiation not found")

    zopa = compute_full_zopa_analysis(state, counterparty)
    projections = {}

    for analysis in zopa:
        issue_name = analysis.issue_name
        projection: dict[str, Any] = {
            "zopa_exists": analysis.zopa_exists,
            "zopa_size": analysis.zopa_size,
            "current_gap": analysis.gap,
        }

        if analysis.our_current_position is not None and analysis.their_current_position is not None:
            gap = analysis.gap or 0
            if analysis.zopa_size > 0:
                gap_as_pct_of_zopa = gap / analysis.zopa_size
                projection["gap_as_pct_of_zopa"] = round(gap_as_pct_of_zopa, 3)
            else:
                projection["gap_as_pct_of_zopa"] = None

            # Simple convergence estimate
            their_rate = counterparty.average_concession_rate
            if their_rate > 0 and gap > 0:
                issue_range = abs(
                    next(i.our_ideal - i.our_reservation for i in state.issues if i.name == issue_name)
                )
                their_move_per_round = their_rate * issue_range
                our_move_per_round = their_move_per_round * 0.8  # Conservative assumption
                total_per_round = their_move_per_round + our_move_per_round

                if total_per_round > 0:
                    rounds_to_converge = gap / total_per_round
                    projected_settlement = (
                        (analysis.our_current_position + analysis.their_current_position) / 2
                    )
                    projection["estimated_rounds_to_converge"] = round(rounds_to_converge, 1)
                    projection["projected_settlement_value"] = round(projected_settlement, 2)
                    projection["will_converge_in_time"] = (
                        rounds_to_converge <= (state.parameters.max_rounds - state.current_round)
                    )

        projections[issue_name] = projection

    # Overall assessment
    overall_convergence = all(
        p.get("will_converge_in_time", False) for p in projections.values()
        if "will_converge_in_time" in p
    )

    return {
        "negotiation_id": negotiation_id,
        "current_round": state.current_round,
        "max_rounds": state.parameters.max_rounds,
        "remaining_rounds": state.parameters.max_rounds - state.current_round,
        "phase": state.phase.value,
        "overall_likely_to_converge": overall_convergence,
        "per_issue_projections": projections,
        "counterparty_style": counterparty.classified_style.value,
        "counterparty_sentiment_trend": counterparty.sentiment_trend,
    }


@router.get("/dashboard/summary")
def get_dashboard_summary() -> dict[str, Any]:
    """
    Get a summary dashboard of all negotiations.
    """
    engine = get_engine()
    all_negotiations = engine.list_negotiations()

    phase_counts = {}
    for neg in all_negotiations:
        phase = neg.phase.value
        phase_counts[phase] = phase_counts.get(phase, 0) + 1

    active = [
        n for n in all_negotiations
        if n.phase not in (
            NegotiationPhase.SETTLED,
            NegotiationPhase.FAILED,
            NegotiationPhase.ESCALATED,
        )
    ]

    settled = [n for n in all_negotiations if n.phase == NegotiationPhase.SETTLED]
    escalated = [n for n in all_negotiations if n.phase == NegotiationPhase.ESCALATED]

    return {
        "total_negotiations": len(all_negotiations),
        "active_negotiations": len(active),
        "settled_negotiations": len(settled),
        "escalated_negotiations": len(escalated),
        "phase_distribution": phase_counts,
        "active_details": [
            {
                "id": n.id,
                "title": n.title,
                "phase": n.phase.value,
                "round": n.current_round,
                "counterparty": n.counterparty_name,
            }
            for n in active
        ],
    }
