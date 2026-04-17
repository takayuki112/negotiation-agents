"""
Strategic reasoning: BATNA calculation, reservation prices, aspiration prices,
and Zone of Possible Agreement (ZOPA) analysis.

Uses real game-theoretic concepts:
- Nash Bargaining Solution for fair split proposals
- Pareto frontier analysis for multi-issue trades
- Kalai-Smorodinsky bargaining for proportional gains
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linprog

from app.models.counterparty import CounterpartyProfile, ZOPAAnalysis
from app.models.negotiations import (
    NegotiationIssue,
    NegotiationParameters,
    NegotiationState,
    Offer,
)


def compute_zopa(
    issue: NegotiationIssue,
    counterparty: CounterpartyProfile,
) -> ZOPAAnalysis:
    """
    Compute the Zone of Possible Agreement for a single issue.

    The ZOPA exists where our acceptable range overlaps with the counterparty's
    estimated acceptable range. If we're selling (higher is better for us),
    our reservation is the floor and their reservation is the ceiling.
    """
    our_res = issue.our_reservation
    our_asp = issue.our_ideal
    their_res = counterparty.estimated_reservation_prices.get(issue.name)
    their_conf = counterparty.reservation_price_confidence.get(issue.name, 0.1)

    if their_res is None:
        # No estimate yet -- assume counterparty reservation is at our aspiration
        # (generous starting assumption that gets refined via Bayesian updates)
        their_res = our_asp
        their_conf = 0.05

    if issue.is_higher_better_for_us:
        # We're the seller: we want higher, they want lower
        # ZOPA = [our_reservation, their_reservation] if our_res < their_res
        zopa_lower = our_res
        zopa_upper = their_res
    else:
        # We're the buyer: we want lower, they want higher
        # ZOPA = [their_reservation, our_reservation] if their_res < our_res
        zopa_lower = their_res
        zopa_upper = our_res

    zopa_exists = zopa_lower <= zopa_upper
    zopa_size = max(0.0, zopa_upper - zopa_lower)
    midpoint = (zopa_lower + zopa_upper) / 2.0 if zopa_exists else None

    return ZOPAAnalysis(
        issue_name=issue.name,
        our_reservation=our_res,
        our_aspiration=our_asp,
        estimated_their_reservation=their_res,
        their_reservation_confidence=their_conf,
        zopa_exists=zopa_exists,
        zopa_lower=zopa_lower if zopa_exists else None,
        zopa_upper=zopa_upper if zopa_exists else None,
        zopa_size=zopa_size,
        midpoint=midpoint,
    )


def compute_full_zopa_analysis(
    state: NegotiationState,
    counterparty: CounterpartyProfile,
) -> list[ZOPAAnalysis]:
    """Compute ZOPA for all issues in the negotiation."""
    analyses = []
    for issue in state.issues:
        analysis = compute_zopa(issue, counterparty)
        # Fill in current positions from latest offers
        our_latest = state.latest_our_offer()
        their_latest = state.latest_their_offer()
        if our_latest and issue.name in our_latest.values:
            analysis.our_current_position = our_latest.values[issue.name]
        if their_latest and issue.name in their_latest.values:
            analysis.their_current_position = their_latest.values[issue.name]
        if analysis.our_current_position is not None and analysis.their_current_position is not None:
            analysis.gap = abs(analysis.our_current_position - analysis.their_current_position)
        analyses.append(analysis)
    return analyses


def compute_offer_utility(
    offer_values: dict[str, float],
    issues: list[NegotiationIssue],
) -> float:
    """
    Compute the normalized utility of an offer from our perspective.

    Returns a value in [0, 1] where:
      0 = at our reservation price on all issues
      1 = at our aspiration price on all issues
    Negative values mean below reservation (unacceptable).
    """
    total_weight = sum(i.weight for i in issues)
    if total_weight == 0:
        return 0.0

    utility = 0.0
    for issue in issues:
        value = offer_values.get(issue.name)
        if value is None:
            continue

        span = issue.our_ideal - issue.our_reservation
        if abs(span) < 1e-10:
            # Issue has no range -- full utility if at ideal, else 0
            issue_util = 1.0 if abs(value - issue.our_ideal) < 1e-10 else 0.0
        else:
            issue_util = (value - issue.our_reservation) / span

        # Clamp to [-1, 2] to allow some out-of-range signaling
        issue_util = max(-1.0, min(2.0, issue_util))
        utility += issue_util * (issue.weight / total_weight)

    return utility


def compute_nash_bargaining_solution(
    issues: list[NegotiationIssue],
    counterparty: CounterpartyProfile,
) -> dict[str, float]:
    """
    Compute the Nash Bargaining Solution -- the point that maximizes
    the product of both parties' gains over their disagreement points
    (reservation values).

    For each issue independently (single-issue Nash):
      x* = (our_res + their_res) / 2  (symmetric case)

    For multi-issue with weights, we use the asymmetric Nash solution.
    """
    result = {}
    for issue in issues:
        our_res = issue.our_reservation
        their_res = counterparty.estimated_reservation_prices.get(issue.name, issue.our_ideal)

        # Asymmetric Nash bargaining: weight by relative bargaining power
        # Bargaining power approximated by patience and aggression
        our_power = 0.5 + 0.2 * (counterparty.estimated_patience - 0.5)
        their_power = 1.0 - our_power

        if issue.is_higher_better_for_us:
            # Nash solution weighted toward party with more power
            nash_value = our_res * their_power + their_res * our_power
        else:
            nash_value = our_res * our_power + their_res * their_power

        result[issue.name] = round(nash_value, 2)
    return result


def compute_pareto_frontier_point(
    issues: list[NegotiationIssue],
    counterparty: CounterpartyProfile,
    our_utility_weight: float = 0.5,
) -> dict[str, float]:
    """
    Find a point on the Pareto frontier for multi-issue negotiations.

    Uses the fact that when parties have different issue priorities,
    there exist trades where both sides gain: concede on low-priority
    issues, gain on high-priority issues.

    This implements a weighted-sum scalarization approach.
    """
    result = {}
    for issue in issues:
        our_weight = issue.weight
        their_weight = counterparty.estimated_issue_weights.get(issue.name, 0.5)

        our_res = issue.our_reservation
        our_asp = issue.our_ideal
        their_res = counterparty.estimated_reservation_prices.get(issue.name, our_asp)

        # If we care much more about this issue, push toward our ideal
        # If they care much more, concede closer to their ideal
        if our_weight + their_weight == 0:
            ratio = 0.5
        else:
            ratio = our_weight / (our_weight + their_weight)

        # Blend based on relative importance, adjusted by utility_weight
        adjusted_ratio = ratio * our_utility_weight + (1 - our_utility_weight) * 0.5

        if issue.is_higher_better_for_us:
            value = their_res + adjusted_ratio * (our_asp - their_res)
        else:
            value = our_asp + (1 - adjusted_ratio) * (their_res - our_asp)

        result[issue.name] = round(value, 2)

    return result


def find_logrolling_opportunities(
    issues: list[NegotiationIssue],
    counterparty: CounterpartyProfile,
) -> list[tuple[str, str, float]]:
    """
    Identify logrolling (trade-across-issues) opportunities.

    A logrolling opportunity exists when parties rank issues differently:
    we can concede on issues we care less about in exchange for gains
    on issues we care more about.

    Returns list of (our_concession_issue, our_gain_issue, expected_joint_surplus).
    """
    opportunities = []

    issue_map = {i.name: i for i in issues}
    issue_names = list(issue_map.keys())

    for i, name_a in enumerate(issue_names):
        for name_b in issue_names[i + 1 :]:
            our_w_a = issue_map[name_a].weight
            our_w_b = issue_map[name_b].weight
            their_w_a = counterparty.estimated_issue_weights.get(name_a, 0.5)
            their_w_b = counterparty.estimated_issue_weights.get(name_b, 0.5)

            # Check if priorities are sufficiently different
            our_ratio = our_w_a / max(our_w_b, 0.01)
            their_ratio = their_w_a / max(their_w_b, 0.01)

            if our_ratio > 1 and their_ratio < 1:
                # We value A more, they value B more
                surplus = abs(our_ratio - their_ratio)
                opportunities.append((name_b, name_a, surplus))
            elif our_ratio < 1 and their_ratio > 1:
                # We value B more, they value A more
                surplus = abs(their_ratio - our_ratio)
                opportunities.append((name_a, name_b, surplus))

    # Sort by expected joint surplus (highest first)
    opportunities.sort(key=lambda x: x[2], reverse=True)
    return opportunities


def compute_anchoring_offer(
    issues: list[NegotiationIssue],
    parameters: NegotiationParameters,
    multiplier: float = 1.15,
) -> dict[str, float]:
    """
    Compute an aggressive opening anchor offer.

    Anchoring bias means the first number on the table pulls the negotiation
    toward it. We anchor beyond our aspiration by a multiplier that scales
    with our aggression setting.

    The anchor is placed at: aspiration + (aspiration - reservation) * excess
    where excess = (multiplier - 1) * (0.5 + aggression)
    """
    result = {}
    for issue in issues:
        if issue.our_initial_offer is not None:
            result[issue.name] = issue.our_initial_offer
            continue

        span = abs(issue.our_ideal - issue.our_reservation)
        excess = span * (multiplier - 1.0) * (0.5 + parameters.aggression)

        if issue.is_higher_better_for_us:
            # We want higher: anchor above aspiration
            result[issue.name] = round(issue.our_ideal + excess, 2)
        else:
            # We want lower: anchor below aspiration
            result[issue.name] = round(issue.our_ideal - excess, 2)

    return result


def compute_target_offer(
    state: NegotiationState,
    counterparty: CounterpartyProfile,
    round_number: int,
) -> dict[str, float]:
    """
    Compute the target offer for the current round based on concession strategy.

    This is the strategic "should be" position -- tactics may adjust it further.
    """
    params = state.parameters
    issues = state.issues

    # Compute time pressure factor (0 at start, 1 at deadline)
    time_pressure = min(1.0, round_number / max(params.max_rounds, 1))

    # Get concession amount based on strategy
    total_concession_frac = _compute_total_concession(
        strategy=params.concession_strategy,
        round_number=round_number,
        max_rounds=params.max_rounds,
        initial_rate=params.initial_concession_rate,
        decay=params.concession_decay,
        aggression=params.aggression,
        patience=params.patience,
        time_pressure=time_pressure,
        counterparty=counterparty,
        state=state,
    )

    result = {}
    for issue in issues:
        anchor = compute_anchoring_offer(issues, params).get(issue.name, issue.our_ideal)
        reservation = issue.our_reservation

        # Total distance we're willing to concede
        full_range = abs(anchor - reservation)
        concession_amount = full_range * total_concession_frac

        if issue.is_higher_better_for_us:
            result[issue.name] = round(anchor - concession_amount, 2)
        else:
            result[issue.name] = round(anchor + concession_amount, 2)

        # Clamp: never go past reservation
        if issue.is_higher_better_for_us:
            result[issue.name] = max(result[issue.name], reservation)
        else:
            result[issue.name] = min(result[issue.name], reservation)

    return result


def _compute_total_concession(
    strategy: str,
    round_number: int,
    max_rounds: int,
    initial_rate: float,
    decay: float,
    aggression: float,
    patience: float,
    time_pressure: float,
    counterparty: CounterpartyProfile,
    state: NegotiationState,
) -> float:
    """
    Compute cumulative concession fraction based on selected strategy.

    Returns a value in [0, 1] representing how far from our anchor toward
    our reservation we should be at this round.
    """
    t = round_number
    T = max(max_rounds, 1)

    if strategy == "linear":
        # Simple linear concession over time
        base = (t / T) * (1.0 - aggression * 0.4)

    elif strategy == "exponential_decay":
        # Concede a lot early, then slow down (Zeuthen strategy inspired)
        # c(t) = 1 - (1 - initial_rate) * decay^t
        base = 1.0 - ((1.0 - initial_rate) * (decay ** t))
        base = min(base, 1.0)

    elif strategy == "tit_for_tat":
        # Mirror counterparty's concession behavior
        avg_their_concession = counterparty.average_concession_rate
        if avg_their_concession > 0:
            # Match their concession rate, slightly modified by aggression
            per_round = avg_their_concession * (1.0 - aggression * 0.3)
        else:
            # No data yet -- use conservative concession
            per_round = initial_rate * 0.5
        base = min(1.0, per_round * t)

    elif strategy == "reciprocal":
        # Boulware-inspired: concede very little until near deadline
        # Then concede rapidly
        if time_pressure < 0.7:
            base = initial_rate * (t / T) * 0.3
        else:
            # Rapid concession in final 30% of rounds
            remaining_frac = (time_pressure - 0.7) / 0.3
            base = 0.3 * initial_rate + remaining_frac * (1.0 - 0.3 * initial_rate)
            base *= (1.0 - aggression * 0.3)

    else:
        # Default to exponential decay
        base = 1.0 - ((1.0 - initial_rate) * (decay ** t))

    # Patience modifier: patient agents concede slower
    patience_modifier = 1.0 - patience * 0.3
    base *= patience_modifier

    # Deadline pressure: accelerate concessions near deadline
    if state.deadline is not None:
        from datetime import datetime

        now = datetime.utcnow()
        total_duration = (state.deadline - state.created_at).total_seconds()
        elapsed = (now - state.created_at).total_seconds()
        if total_duration > 0:
            deadline_pressure = elapsed / total_duration
            if deadline_pressure > 0.8:
                # Strong acceleration in final 20% of time
                pressure_boost = (deadline_pressure - 0.8) / 0.2
                base = base + (1.0 - base) * pressure_boost * 0.5

    return max(0.0, min(1.0, base))


def evaluate_offer_acceptability(
    offer_values: dict[str, float],
    issues: list[NegotiationIssue],
    parameters: NegotiationParameters,
    round_number: int,
) -> tuple[bool, float, str]:
    """
    Determine if an offer from the counterparty is acceptable.

    Returns (is_acceptable, utility_score, reason).
    """
    utility = compute_offer_utility(offer_values, issues)

    # Compute our current concession position as a threshold
    time_frac = round_number / max(parameters.max_rounds, 1)

    # We accept if the utility is above our concession curve position
    # adjusted by a small acceptance premium (we're slightly easier
    # to satisfy than our target)
    acceptance_threshold = 1.0 - time_frac * (1.0 - parameters.aggression * 0.3)
    acceptance_threshold *= 0.85  # 15% acceptance premium

    # Check each issue individually
    for issue in issues:
        val = offer_values.get(issue.name)
        if val is None:
            continue
        if issue.is_higher_better_for_us and val < issue.our_reservation:
            return (
                False,
                utility,
                f"Offer on '{issue.name}' ({val}) is below our reservation ({issue.our_reservation})",
            )
        if not issue.is_higher_better_for_us and val > issue.our_reservation:
            return (
                False,
                utility,
                f"Offer on '{issue.name}' ({val}) is above our reservation ({issue.our_reservation})",
            )

    if utility >= acceptance_threshold:
        return (True, utility, "Offer meets or exceeds our acceptance threshold")

    return (
        False,
        utility,
        f"Utility {utility:.3f} is below acceptance threshold {acceptance_threshold:.3f}",
    )
