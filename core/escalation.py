"""
Escalation engine: determines when to escalate a negotiation to a human operator.

Escalation triggers:
1. Impasse detection: no meaningful progress for N rounds
2. High-stakes deviation: deal value drifting far from target
3. Anomalous behavior: counterparty acting outside expected patterns
4. Sentiment collapse: relationship at risk
5. Authority gaps: counterparty requires human-to-human interaction
6. Round limit: approaching max rounds without resolution
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from app.models.counterparty import CounterpartyProfile, MessageAnalysisResult
from app.models.negotiations import NegotiationState
from config import settings
from core.strategy import compute_offer_utility


@dataclass
class EscalationDecision:
    """Result of the escalation analysis."""

    should_escalate: bool
    urgency: float  # 0 (low) to 1 (critical)
    reasons: list[str]
    recommendation: str  # What to tell the human operator
    details: dict[str, Any]


def evaluate_escalation(
    state: NegotiationState,
    counterparty: CounterpartyProfile,
    latest_analysis: MessageAnalysisResult | None = None,
) -> EscalationDecision:
    """
    Run all escalation checks and return a combined decision.
    """
    if not state.parameters.escalation_enabled:
        return EscalationDecision(
            should_escalate=False,
            urgency=0.0,
            reasons=[],
            recommendation="Escalation is disabled for this negotiation.",
            details={},
        )

    reasons = []
    urgencies = []
    details: dict[str, Any] = {}

    # Check 1: Impasse detection
    impasse_result = _check_impasse(state, counterparty)
    if impasse_result:
        reasons.append(impasse_result[0])
        urgencies.append(impasse_result[1])
        details["impasse"] = impasse_result[2]

    # Check 2: Value-at-risk
    var_result = _check_value_at_risk(state)
    if var_result:
        reasons.append(var_result[0])
        urgencies.append(var_result[1])
        details["value_at_risk"] = var_result[2]

    # Check 3: Sentiment collapse
    sentiment_result = _check_sentiment(counterparty)
    if sentiment_result:
        reasons.append(sentiment_result[0])
        urgencies.append(sentiment_result[1])
        details["sentiment"] = sentiment_result[2]

    # Check 4: Anomalous behavior
    anomaly_result = _check_anomalous_behavior(state, counterparty)
    if anomaly_result:
        reasons.append(anomaly_result[0])
        urgencies.append(anomaly_result[1])
        details["anomaly"] = anomaly_result[2]

    # Check 5: Authority/human requirement
    if latest_analysis and latest_analysis.mentions_authority:
        reasons.append(
            "Counterparty has indicated need for internal approval or human authority."
        )
        urgencies.append(0.5)
        details["authority_mentioned"] = True

    # Check 6: Round limit approaching
    round_limit_result = _check_round_limit(state)
    if round_limit_result:
        reasons.append(round_limit_result[0])
        urgencies.append(round_limit_result[1])
        details["round_limit"] = round_limit_result[2]

    # Check 7: Counterparty sudden concession spike (possible trap)
    spike_result = _check_concession_spike(counterparty)
    if spike_result:
        reasons.append(spike_result[0])
        urgencies.append(spike_result[1])
        details["concession_spike"] = spike_result[2]

    should_escalate = len(reasons) > 0
    max_urgency = max(urgencies) if urgencies else 0.0

    recommendation = _generate_recommendation(reasons, details, state)

    return EscalationDecision(
        should_escalate=should_escalate,
        urgency=max_urgency,
        reasons=reasons,
        recommendation=recommendation,
        details=details,
    )


def _check_impasse(
    state: NegotiationState,
    counterparty: CounterpartyProfile,
) -> tuple[str, float, dict] | None:
    """
    Detect impasse: no meaningful concessions for several rounds.
    """
    threshold_rounds = settings.negotiation_defaults.escalation_impasse_rounds
    min_concession = settings.negotiation_defaults.min_concession_threshold

    recent_concessions = counterparty.concession_rates[-threshold_rounds:]
    if len(recent_concessions) < threshold_rounds:
        return None

    # Check if all recent concessions are below threshold
    avg_recent = np.mean(np.abs(recent_concessions))
    if avg_recent < min_concession:
        rounds_stalled = len(recent_concessions)
        urgency = min(1.0, 0.4 + rounds_stalled * 0.1)
        return (
            f"Impasse detected: no meaningful progress in last {rounds_stalled} rounds "
            f"(avg concession: {avg_recent:.4f}, threshold: {min_concession}).",
            urgency,
            {
                "stalled_rounds": rounds_stalled,
                "avg_concession": float(avg_recent),
                "threshold": min_concession,
            },
        )

    return None


def _check_value_at_risk(
    state: NegotiationState,
) -> tuple[str, float, dict] | None:
    """
    Check if the current trajectory is heading far from our target.

    Only triggers after at least 3 rounds -- early offers are expected
    to be far from our target, and that is normal opening behavior.
    """
    if state.current_round < 3:
        return None

    their_latest = state.latest_their_offer()
    if their_latest is None:
        return None

    utility = compute_offer_utility(their_latest.values, state.issues)
    threshold = settings.escalation_thresholds.value_at_risk_pct

    # Scale threshold by how far into the negotiation we are --
    # early rounds tolerate wider gaps.
    time_frac = state.current_round / max(state.parameters.max_rounds, 1)
    adjusted_threshold = threshold * (1.5 - time_frac * 0.5)

    # If utility is very negative, we're far from acceptable
    if utility < -adjusted_threshold:
        urgency = min(1.0, abs(utility) * 1.0)
        return (
            f"Value at risk: counterparty's latest offer has utility {utility:.3f}, "
            f"significantly below acceptable range (threshold: {-adjusted_threshold:.3f}).",
            urgency,
            {"utility": float(utility), "threshold": adjusted_threshold},
        )

    return None


def _check_sentiment(
    counterparty: CounterpartyProfile,
) -> tuple[str, float, dict] | None:
    """
    Check for sentiment collapse indicating relationship risk.
    """
    floor = settings.escalation_thresholds.sentiment_floor

    if counterparty.current_sentiment < floor:
        urgency = min(1.0, abs(counterparty.current_sentiment - floor))
        return (
            f"Counterparty sentiment has dropped to {counterparty.current_sentiment:.2f} "
            f"(floor: {floor}). Relationship may be at risk.",
            urgency,
            {
                "current_sentiment": counterparty.current_sentiment,
                "sentiment_trend": counterparty.sentiment_trend,
                "floor": floor,
            },
        )

    # Also check for rapid deterioration
    if (
        counterparty.sentiment_trend < -0.15
        and len(counterparty.sentiment_history) >= 3
    ):
        return (
            f"Rapid sentiment deterioration: trend slope = {counterparty.sentiment_trend:.3f}.",
            0.6,
            {
                "sentiment_trend": counterparty.sentiment_trend,
                "recent_sentiments": counterparty.sentiment_history[-5:],
            },
        )

    return None


def _check_anomalous_behavior(
    state: NegotiationState,
    counterparty: CounterpartyProfile,
) -> tuple[str, float, dict] | None:
    """
    Detect anomalous patterns that suggest unusual negotiation dynamics.

    Uses simple statistical outlier detection on concession rates.
    """
    if len(counterparty.concession_rates) < 3:
        return None

    rates = np.array(counterparty.concession_rates)
    mean_rate = np.mean(rates[:-1])  # Exclude latest
    std_rate = np.std(rates[:-1])
    latest_rate = rates[-1]

    if std_rate < 1e-6:
        return None

    # Z-score of latest concession
    z_score = abs(latest_rate - mean_rate) / std_rate

    threshold = settings.escalation_thresholds.unusual_pattern_score
    if z_score > threshold / 0.3:  # Map z-score to our 0-1 scale
        urgency = min(1.0, z_score * 0.3)
        return (
            f"Anomalous behavior detected: latest concession rate ({latest_rate:.4f}) "
            f"is {z_score:.1f} standard deviations from the mean ({mean_rate:.4f}).",
            urgency,
            {
                "z_score": float(z_score),
                "latest_rate": float(latest_rate),
                "mean_rate": float(mean_rate),
                "std_rate": float(std_rate),
            },
        )

    return None


def _check_round_limit(
    state: NegotiationState,
) -> tuple[str, float, dict] | None:
    """Check if approaching the maximum round limit."""
    max_rounds = state.parameters.max_rounds
    current = state.current_round
    remaining = max_rounds - current

    if remaining <= 2 and current > 0:
        urgency = 0.7 if remaining == 2 else 0.9
        return (
            f"Approaching round limit: {remaining} round(s) remaining "
            f"({current}/{max_rounds}).",
            urgency,
            {
                "current_round": current,
                "max_rounds": max_rounds,
                "remaining": remaining,
            },
        )

    return None


def _check_concession_spike(
    counterparty: CounterpartyProfile,
) -> tuple[str, float, dict] | None:
    """
    Detect if counterparty suddenly conceded much more than normal.

    A sudden large concession can indicate:
    - Genuine urgency (good for us)
    - A trap/strategic move (dangerous)
    - Internal pressure on their side
    """
    if len(counterparty.concession_rates) < 3:
        return None

    threshold = settings.escalation_thresholds.concession_rate_spike
    avg = counterparty.average_concession_rate

    if avg <= 0:
        return None

    latest = counterparty.concession_rates[-1]
    ratio = latest / avg if avg > 0 else 0

    if ratio > threshold:
        return (
            f"Concession spike: counterparty's latest concession ({latest:.4f}) "
            f"is {ratio:.1f}x their average ({avg:.4f}). "
            "This could indicate genuine urgency or a strategic trap.",
            0.5,
            {
                "latest_concession": float(latest),
                "average_concession": float(avg),
                "spike_ratio": float(ratio),
            },
        )

    return None


def _generate_recommendation(
    reasons: list[str],
    details: dict[str, Any],
    state: NegotiationState,
) -> str:
    """Generate a human-readable recommendation for the operator."""
    if not reasons:
        return "No escalation needed. Negotiation proceeding within parameters."

    parts = [
        f"Escalation recommended for negotiation '{state.title}' "
        f"(round {state.current_round}/{state.parameters.max_rounds}).",
        "",
        "Issues detected:",
    ]
    for i, reason in enumerate(reasons, 1):
        parts.append(f"  {i}. {reason}")

    parts.append("")
    parts.append("Recommended actions:")

    if "impasse" in details:
        parts.append(
            "  - Consider introducing new terms or creative options to break the impasse."
        )
    if "value_at_risk" in details:
        parts.append(
            "  - Review whether the current trajectory is within acceptable business parameters."
        )
    if "sentiment" in details:
        parts.append(
            "  - Consider a relationship-repair gesture or direct human-to-human conversation."
        )
    if "anomaly" in details:
        parts.append(
            "  - Verify counterparty's sudden change in behavior before proceeding."
        )
    if "authority_mentioned" in details:
        parts.append(
            "  - Counterparty may need to speak with a human decision-maker on our side."
        )

    return "\n".join(parts)
