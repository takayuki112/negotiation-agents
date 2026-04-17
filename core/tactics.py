"""
Tactical library for negotiation moves.

Implements concrete tactics backed by game theory and behavioral economics:
- Anchoring: First-mover advantage via extreme opening offers
- Concession patterns: Linear, exponential decay, tit-for-tat
- Deadline pressure: Exploiting or resisting time pressure
- Package deals: Multi-issue bundling for mutual gains
- Logrolling: Trading concessions across differently-valued issues
- Bracketing: Positioning offers so the expected midpoint is favorable
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from app.models.counterparty import CounterpartyProfile, ZOPAAnalysis
from app.models.negotiations import (
    NegotiationIssue,
    NegotiationParameters,
    NegotiationPhase,
    NegotiationState,
    Offer,
)
from core.strategy import (
    compute_anchoring_offer,
    compute_nash_bargaining_solution,
    compute_offer_utility,
    compute_pareto_frontier_point,
    compute_target_offer,
    find_logrolling_opportunities,
)


@dataclass
class TacticResult:
    """Output of a tactic execution."""

    tactic_name: str
    offer_values: dict[str, float]
    confidence: float  # 0-1, how confident the tactic is appropriate
    reasoning: str
    metadata: dict[str, Any]


def select_and_apply_tactic(
    state: NegotiationState,
    counterparty: CounterpartyProfile,
    zopa_analyses: list[ZOPAAnalysis],
) -> TacticResult:
    """
    Select the best tactic for the current situation and compute the resulting offer.

    Tactic selection uses a scoring system based on:
    - Current negotiation phase
    - Round number and time pressure
    - Counterparty behavior patterns
    - ZOPA analysis
    """
    candidates = _score_tactics(state, counterparty, zopa_analyses)

    # Pick highest-scoring tactic
    candidates.sort(key=lambda x: x[1], reverse=True)
    best_tactic_name, best_score = candidates[0]

    # Execute the selected tactic
    tactic_fn = TACTIC_REGISTRY[best_tactic_name]
    result = tactic_fn(state, counterparty, zopa_analyses)
    result.confidence = min(1.0, best_score)

    return result


def _score_tactics(
    state: NegotiationState,
    counterparty: CounterpartyProfile,
    zopa_analyses: list[ZOPAAnalysis],
) -> list[tuple[str, float]]:
    """Score each available tactic for the current situation."""
    scores = []
    phase = state.phase
    round_num = state.current_round
    max_rounds = state.parameters.max_rounds
    time_frac = round_num / max(max_rounds, 1)

    for name in TACTIC_REGISTRY:
        score = 0.0

        if name == "anchoring":
            # Best as opening move
            if phase == NegotiationPhase.OPENING and round_num <= 1:
                score = 0.95
            elif round_num <= 2:
                score = 0.5
            else:
                score = 0.05

        elif name == "concession":
            # Standard mid-negotiation move
            if phase in (NegotiationPhase.EXCHANGING, NegotiationPhase.BARGAINING):
                score = 0.7
                # Higher score if counterparty just conceded (reciprocity)
                if counterparty.concession_rates and counterparty.concession_rates[-1] > 0.03:
                    score = 0.8
            else:
                score = 0.3

        elif name == "package_deal":
            # Good when multiple issues and logrolling opportunities exist
            if len(state.issues) > 1 and state.parameters.use_package_deals:
                opportunities = find_logrolling_opportunities(state.issues, counterparty)
                if opportunities:
                    score = 0.65 + min(0.25, len(opportunities) * 0.1)
                    if phase == NegotiationPhase.BARGAINING:
                        score += 0.1  # Especially useful in bargaining phase
                else:
                    score = 0.2
            else:
                score = 0.0

        elif name == "deadline_pressure":
            # Effective near deadline
            if time_frac > 0.7:
                score = 0.6 + (time_frac - 0.7) * 1.0
                if counterparty.estimated_patience < 0.4:
                    score += 0.15  # More effective against impatient counterparty
            else:
                score = 0.1

        elif name == "bracketing":
            # Good mid-negotiation to set favorable midpoint expectations
            if phase in (NegotiationPhase.EXCHANGING, NegotiationPhase.BARGAINING):
                if state.latest_their_offer() is not None:
                    score = 0.55
                else:
                    score = 0.2
            else:
                score = 0.1

        elif name == "nash_fair_split":
            # Good for closing or when at impasse
            if phase == NegotiationPhase.CLOSING:
                score = 0.75
            elif phase == NegotiationPhase.BARGAINING and time_frac > 0.6:
                score = 0.6
            else:
                score = 0.2

        scores.append((name, score))

    return scores


# ──────────────────────────────────────────────
#  Tactic implementations
# ──────────────────────────────────────────────


def tactic_anchoring(
    state: NegotiationState,
    counterparty: CounterpartyProfile,
    zopa_analyses: list[ZOPAAnalysis],
) -> TacticResult:
    """
    Anchoring tactic: set an aggressive first offer to establish a favorable reference point.

    Based on Tversky & Kahneman's anchoring bias -- initial numbers
    disproportionately influence the final outcome.
    """
    multiplier = 1.10 + state.parameters.aggression * 0.15
    offer = compute_anchoring_offer(state.issues, state.parameters, multiplier)

    return TacticResult(
        tactic_name="anchoring",
        offer_values=offer,
        confidence=0.0,  # set by selector
        reasoning=(
            f"Opening with an anchoring offer at {multiplier:.0%} of aspiration. "
            f"Aggression={state.parameters.aggression:.1f}. "
            "This establishes a favorable reference point for subsequent bargaining."
        ),
        metadata={"multiplier": multiplier, "phase": "opening"},
    )


def tactic_concession(
    state: NegotiationState,
    counterparty: CounterpartyProfile,
    zopa_analyses: list[ZOPAAnalysis],
) -> TacticResult:
    """
    Computed concession based on the configured concession strategy.

    Implements multiple curves:
    - Linear: constant concession rate
    - Exponential decay: large early concessions, diminishing returns
    - Tit-for-tat: mirror counterparty's concession rate
    - Reciprocal (Boulware): minimal concession until deadline, then rapid
    """
    target = compute_target_offer(state, counterparty, state.current_round)

    # Calculate actual concession magnitude for reasoning
    our_last = state.latest_our_offer()
    concession_details = {}
    if our_last:
        for issue in state.issues:
            old_val = our_last.values.get(issue.name, target[issue.name])
            new_val = target[issue.name]
            move = abs(new_val - old_val)
            span = abs(issue.our_ideal - issue.our_reservation)
            pct = (move / span * 100) if span > 0 else 0
            concession_details[issue.name] = f"{pct:.1f}% of range"

    strategy_name = state.parameters.concession_strategy
    return TacticResult(
        tactic_name="concession",
        offer_values=target,
        confidence=0.0,
        reasoning=(
            f"Applying {strategy_name} concession strategy at round {state.current_round}. "
            f"Concessions: {concession_details}. "
            f"Aggression={state.parameters.aggression:.1f}, Patience={state.parameters.patience:.1f}."
        ),
        metadata={
            "strategy": strategy_name,
            "concession_details": concession_details,
            "round": state.current_round,
        },
    )


def tactic_package_deal(
    state: NegotiationState,
    counterparty: CounterpartyProfile,
    zopa_analyses: list[ZOPAAnalysis],
) -> TacticResult:
    """
    Package deal / logrolling tactic: propose a multi-issue trade that
    creates value for both sides.

    When parties value issues differently, we can concede on issues
    the counterparty cares about more (cheap for us) in exchange for
    gains on issues we care about more (cheap for them).
    """
    opportunities = find_logrolling_opportunities(state.issues, counterparty)
    base_target = compute_target_offer(state, counterparty, state.current_round)

    if not opportunities:
        # No logrolling possible -- fall back to standard concession
        return tactic_concession(state, counterparty, zopa_analyses)

    # Apply logrolling adjustments
    issue_map = {i.name: i for i in state.issues}
    package = dict(base_target)
    trades_made = []

    for concede_issue, gain_issue, surplus in opportunities[:2]:  # max 2 trades
        if concede_issue not in issue_map or gain_issue not in issue_map:
            continue

        ci = issue_map[concede_issue]
        gi = issue_map[gain_issue]

        # Concede more generously on the issue we care less about
        concession_bonus = abs(ci.our_ideal - ci.our_reservation) * 0.15
        if ci.is_higher_better_for_us:
            package[concede_issue] = round(base_target[concede_issue] - concession_bonus, 2)
            package[concede_issue] = max(package[concede_issue], ci.our_reservation)
        else:
            package[concede_issue] = round(base_target[concede_issue] + concession_bonus, 2)
            package[concede_issue] = min(package[concede_issue], ci.our_reservation)

        # Pull back on the issue we care more about
        gain_bonus = abs(gi.our_ideal - gi.our_reservation) * 0.10
        if gi.is_higher_better_for_us:
            package[gain_issue] = round(base_target[gain_issue] + gain_bonus, 2)
        else:
            package[gain_issue] = round(base_target[gain_issue] - gain_bonus, 2)

        trades_made.append(f"Concede on '{concede_issue}' for gains on '{gain_issue}'")

    return TacticResult(
        tactic_name="package_deal",
        offer_values=package,
        confidence=0.0,
        reasoning=(
            f"Proposing package deal with {len(trades_made)} logrolling trade(s): "
            f"{'; '.join(trades_made)}. "
            f"Expected joint surplus from trades: {sum(o[2] for o in opportunities[:2]):.2f}."
        ),
        metadata={
            "trades": trades_made,
            "opportunities_found": len(opportunities),
        },
    )


def tactic_deadline_pressure(
    state: NegotiationState,
    counterparty: CounterpartyProfile,
    zopa_analyses: list[ZOPAAnalysis],
) -> TacticResult:
    """
    Deadline pressure tactic: leverage time pressure to extract concessions.

    Uses the principle that the party with less time pressure has more
    bargaining power. If they're impatient, we slow our concession rate.
    If we're under pressure, we frame urgency to mutual benefit.
    """
    time_frac = state.current_round / max(state.parameters.max_rounds, 1)
    target = compute_target_offer(state, counterparty, state.current_round)

    # Assess who has more time pressure
    our_patience = state.parameters.patience
    their_patience = counterparty.estimated_patience

    if their_patience < our_patience:
        # They're more impatient -- tighten our offer
        tightening = 0.05 * (our_patience - their_patience)
        for issue in state.issues:
            span = abs(issue.our_ideal - issue.our_reservation)
            adjustment = span * tightening
            if issue.is_higher_better_for_us:
                target[issue.name] = round(target[issue.name] + adjustment, 2)
            else:
                target[issue.name] = round(target[issue.name] - adjustment, 2)
        pressure_direction = "exploiting their impatience"
    else:
        # We're under more pressure -- concede slightly faster
        loosening = 0.03 * (their_patience - our_patience) * time_frac
        for issue in state.issues:
            span = abs(issue.our_ideal - issue.our_reservation)
            adjustment = span * loosening
            if issue.is_higher_better_for_us:
                target[issue.name] = round(target[issue.name] - adjustment, 2)
                target[issue.name] = max(target[issue.name], issue.our_reservation)
            else:
                target[issue.name] = round(target[issue.name] + adjustment, 2)
                target[issue.name] = min(target[issue.name], issue.our_reservation)
        pressure_direction = "managing our time pressure"

    return TacticResult(
        tactic_name="deadline_pressure",
        offer_values=target,
        confidence=0.0,
        reasoning=(
            f"Applying deadline pressure at round {state.current_round}/{state.parameters.max_rounds} "
            f"(time fraction={time_frac:.2f}). Strategy: {pressure_direction}. "
            f"Our patience={our_patience:.1f}, their estimated patience={their_patience:.1f}."
        ),
        metadata={
            "time_fraction": time_frac,
            "our_patience": our_patience,
            "their_patience": their_patience,
            "pressure_direction": pressure_direction,
        },
    )


def tactic_bracketing(
    state: NegotiationState,
    counterparty: CounterpartyProfile,
    zopa_analyses: list[ZOPAAnalysis],
) -> TacticResult:
    """
    Bracketing tactic: position our offer so that the midpoint between
    our offer and their offer lands at a favorable point for us.

    If they offer X and we want the outcome to be T (our target),
    we offer 2T - X so the midpoint = (X + 2T - X) / 2 = T.
    """
    their_last = state.latest_their_offer()
    if their_last is None:
        return tactic_concession(state, counterparty, zopa_analyses)

    target = compute_target_offer(state, counterparty, state.current_round)
    bracket_offer = {}

    for issue in state.issues:
        their_val = their_last.values.get(issue.name)
        target_val = target.get(issue.name)
        if their_val is None or target_val is None:
            bracket_offer[issue.name] = target_val or issue.our_ideal
            continue

        # Place our offer so midpoint lands at target
        bracket_val = 2 * target_val - their_val

        # Clamp: don't go more extreme than our anchor
        anchor = compute_anchoring_offer(state.issues, state.parameters)
        if issue.is_higher_better_for_us:
            bracket_val = min(bracket_val, anchor.get(issue.name, bracket_val))
            bracket_val = max(bracket_val, issue.our_reservation)
        else:
            bracket_val = max(bracket_val, anchor.get(issue.name, bracket_val))
            bracket_val = min(bracket_val, issue.our_reservation)

        bracket_offer[issue.name] = round(bracket_val, 2)

    return TacticResult(
        tactic_name="bracketing",
        offer_values=bracket_offer,
        confidence=0.0,
        reasoning=(
            "Using bracketing: positioning our offer so the midpoint between "
            "positions lands at our target. "
            f"Their last: {their_last.values}, Target midpoint: {target}, "
            f"Our bracket offer: {bracket_offer}."
        ),
        metadata={
            "their_last_offer": their_last.values,
            "intended_midpoint": target,
        },
    )


def tactic_nash_fair_split(
    state: NegotiationState,
    counterparty: CounterpartyProfile,
    zopa_analyses: list[ZOPAAnalysis],
) -> TacticResult:
    """
    Nash Bargaining Solution tactic: propose a "fair" split based on
    game-theoretic principles.

    Useful for closing or breaking impasse by framing the offer as
    objectively fair (which it is -- the Nash solution maximizes the
    product of both parties' gains).
    """
    nash = compute_nash_bargaining_solution(state.issues, counterparty)

    # Slightly bias toward us (we propose, we get a small proposer's advantage)
    for issue in state.issues:
        bias = abs(issue.our_ideal - issue.our_reservation) * 0.03
        if issue.is_higher_better_for_us:
            nash[issue.name] = round(nash[issue.name] + bias, 2)
        else:
            nash[issue.name] = round(nash[issue.name] - bias, 2)

    return TacticResult(
        tactic_name="nash_fair_split",
        offer_values=nash,
        confidence=0.0,
        reasoning=(
            "Proposing Nash Bargaining Solution (with slight proposer advantage). "
            "This is the game-theoretically fair split that maximizes the product "
            "of both parties' gains over their disagreement points. "
            "Framing this as 'fair' leverages social norms around equity."
        ),
        metadata={"basis": "nash_bargaining_solution"},
    )


# Registry of available tactics
TACTIC_REGISTRY: dict[str, Any] = {
    "anchoring": tactic_anchoring,
    "concession": tactic_concession,
    "package_deal": tactic_package_deal,
    "deadline_pressure": tactic_deadline_pressure,
    "bracketing": tactic_bracketing,
    "nash_fair_split": tactic_nash_fair_split,
}
