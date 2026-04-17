"""
Theory of Mind: Bayesian modeling of the counterparty.

Maintains and updates beliefs about the counterparty's:
- Reservation prices (what they'll accept as minimum/maximum)
- Issue priorities (what matters most to them)
- Patience level
- Negotiation style
- Response patterns

Uses Bayesian updating: each observed action updates our posterior
beliefs based on what a rational agent with those parameters would do.
"""

from __future__ import annotations

import math
from datetime import datetime

import numpy as np
from scipy.stats import norm, beta as beta_dist

from app.models.counterparty import (
    CounterpartyProfile,
    MessageAnalysisResult,
    NegotiationStyle,
)
from app.models.negotiations import NegotiationIssue, NegotiationState, Offer
from config import settings


def create_initial_profile(
    state: NegotiationState,
) -> CounterpartyProfile:
    """
    Create an initial counterparty profile with uninformed priors.

    Uses the negotiation context to set reasonable starting beliefs.
    """
    profile = CounterpartyProfile(
        name=state.counterparty_name,
    )

    for issue in state.issues:
        # Prior: counterparty reservation is somewhere in the range between
        # our ideal and our reservation, with wide uncertainty
        if issue.is_higher_better_for_us:
            # We're selling; they want to pay less
            # Prior: their max willingness is near our ideal
            prior_mean = issue.our_ideal * 0.95
        else:
            # We're buying; they want higher
            # Prior: their min acceptance is near our ideal
            prior_mean = issue.our_ideal * 1.05

        profile.estimated_reservation_prices[issue.name] = prior_mean
        profile.reservation_price_confidence[issue.name] = 0.1  # Very uncertain

        # Prior: all issues equally weighted
        profile.estimated_issue_weights[issue.name] = 1.0 / len(state.issues)

    # Uniform prior over negotiation styles
    profile.style_probabilities = {s.value: 0.2 for s in NegotiationStyle}

    return profile


def update_profile_from_offer(
    profile: CounterpartyProfile,
    offer: Offer,
    state: NegotiationState,
) -> CounterpartyProfile:
    """
    Bayesian update of counterparty model based on a new offer.

    Key principle: An offer reveals information about reservation prices.
    A rational agent won't offer better terms than their reservation price.
    So each offer is a lower bound (if they want higher) or upper bound
    (if they want lower) on their reservation price.

    We use truncated normal Bayesian updating.
    """
    for issue in state.issues:
        offered_value = offer.values.get(issue.name)
        if offered_value is None:
            continue

        _update_reservation_price_belief(
            profile, issue, offered_value, state
        )
        _update_issue_weight_belief(
            profile, issue, offered_value, state
        )

    # Update concession tracking
    if len(state.get_their_offers()) >= 2:
        _update_concession_rate(profile, state)

    # Update patience estimate based on response timing
    if offer.timestamp and len(profile.response_times) > 0:
        _update_patience_estimate(profile)

    # Update style classification
    _update_style_classification(profile, state)

    profile.last_updated = datetime.utcnow()
    return profile


def _update_reservation_price_belief(
    profile: CounterpartyProfile,
    issue: NegotiationIssue,
    offered_value: float,
    state: NegotiationState,
) -> None:
    """
    Bayesian update of reservation price estimate.

    Model: offered_value = reservation_price + noise * strategic_buffer
    where strategic_buffer is how far from reservation they're willing to start.

    The buffer shrinks over rounds (they concede toward reservation).

    Likelihood: P(offer | reservation) ~ N(reservation + buffer, sigma)
    """
    current_estimate = profile.estimated_reservation_prices.get(
        issue.name, offered_value
    )
    current_confidence = profile.reservation_price_confidence.get(issue.name, 0.1)

    # The range of plausible values
    issue_range = abs(issue.our_ideal - issue.our_reservation)
    if issue_range < 1e-10:
        return

    # Estimate the strategic buffer (shrinks with round number)
    round_num = state.current_round
    max_rounds = max(state.parameters.max_rounds, 1)
    time_frac = round_num / max_rounds

    # Buffer estimate: starts at ~20% of range, decays to ~5%
    buffer_frac = 0.20 * (1.0 - time_frac * 0.75)
    buffer = issue_range * buffer_frac

    # Infer likely reservation price from this offer
    if issue.is_higher_better_for_us:
        # We want higher; they offered a price. Their reservation is above what they offered.
        inferred_reservation = offered_value + buffer
    else:
        # We want lower; they offered a price. Their reservation is below what they offered.
        inferred_reservation = offered_value - buffer

    # Bayesian update: combine prior (current_estimate) with new observation
    # Using precision-weighted averaging (conjugate normal update)
    prior_precision = current_confidence / max(issue_range * 0.1, 1e-6)
    observation_precision = (0.3 + time_frac * 0.5) / max(issue_range * 0.1, 1e-6)

    total_precision = prior_precision + observation_precision
    if total_precision > 0:
        posterior_mean = (
            prior_precision * current_estimate
            + observation_precision * inferred_reservation
        ) / total_precision
        posterior_confidence = min(
            0.95, current_confidence + (1.0 - current_confidence) * 0.15
        )
    else:
        posterior_mean = inferred_reservation
        posterior_confidence = 0.15

    profile.estimated_reservation_prices[issue.name] = round(posterior_mean, 2)
    profile.reservation_price_confidence[issue.name] = round(posterior_confidence, 3)


def _update_issue_weight_belief(
    profile: CounterpartyProfile,
    issue: NegotiationIssue,
    offered_value: float,
    state: NegotiationState,
) -> None:
    """
    Infer issue importance from concession behavior.

    Principle: Counterparties concede less on issues they value more.
    If they barely moved on issue A but moved a lot on issue B,
    they likely care more about A.
    """
    their_offers = state.get_their_offers()
    if len(their_offers) < 2:
        return

    prev_offer = their_offers[-2]
    prev_value = prev_offer.values.get(issue.name)
    if prev_value is None:
        return

    # How much did they move on this issue?
    issue_range = abs(issue.our_ideal - issue.our_reservation)
    if issue_range < 1e-10:
        return

    movement = abs(offered_value - prev_value) / issue_range

    # Less movement = higher weight (they're protecting this issue)
    # Use inverse movement as signal, with smoothing
    rigidity = 1.0 / (1.0 + movement * 10)  # 0-1, higher = more rigid

    # Bayesian update on weight
    current_weight = profile.estimated_issue_weights.get(issue.name, 0.5)
    learning_rate = 0.2
    updated_weight = current_weight * (1 - learning_rate) + rigidity * learning_rate

    profile.estimated_issue_weights[issue.name] = round(updated_weight, 3)

    # Renormalize weights across all issues
    total = sum(profile.estimated_issue_weights.values())
    if total > 0:
        for key in profile.estimated_issue_weights:
            profile.estimated_issue_weights[key] = round(
                profile.estimated_issue_weights[key] / total, 3
            )


def _update_concession_rate(
    profile: CounterpartyProfile,
    state: NegotiationState,
) -> None:
    """Track the counterparty's concession behavior over time."""
    their_offers = state.get_their_offers()
    if len(their_offers) < 2:
        return

    latest = their_offers[-1]
    previous = their_offers[-2]

    # Compute average concession across issues (toward our position)
    total_concession = 0.0
    num_issues = 0

    for issue in state.issues:
        latest_val = latest.values.get(issue.name)
        prev_val = previous.values.get(issue.name)
        if latest_val is None or prev_val is None:
            continue

        issue_range = abs(issue.our_ideal - issue.our_reservation)
        if issue_range < 1e-10:
            continue

        movement = latest_val - prev_val
        # Positive concession = movement toward our preference
        if issue.is_higher_better_for_us:
            concession = movement / issue_range  # Positive if they moved up (toward us)
        else:
            concession = -movement / issue_range  # Positive if they moved down (toward us)

        total_concession += concession
        num_issues += 1

    if num_issues > 0:
        avg_concession = total_concession / num_issues
        profile.concession_rates.append(round(avg_concession, 4))

        # Exponential moving average
        decay = settings.negotiation_defaults.offer_history_decay
        if profile.average_concession_rate == 0:
            profile.average_concession_rate = avg_concession
        else:
            profile.average_concession_rate = (
                decay * profile.average_concession_rate + (1 - decay) * avg_concession
            )
            profile.average_concession_rate = round(profile.average_concession_rate, 4)


def _update_patience_estimate(profile: CounterpartyProfile) -> None:
    """
    Update patience estimate from response time patterns.

    Faster responses suggest impatience or eagerness.
    Slower responses suggest patience or disinterest.
    """
    if not profile.response_times:
        return

    avg_time = np.mean(profile.response_times[-5:])  # Last 5 responses

    # Map response time to patience estimate
    # < 1 hour = impatient (0.2), 24 hours = neutral (0.5), > 72 hours = very patient (0.9)
    if avg_time <= 1:
        patience = 0.2
    elif avg_time <= 24:
        patience = 0.2 + 0.3 * (avg_time - 1) / 23
    elif avg_time <= 72:
        patience = 0.5 + 0.4 * (avg_time - 24) / 48
    else:
        patience = 0.9

    # Blend with current estimate
    profile.estimated_patience = round(
        0.7 * profile.estimated_patience + 0.3 * patience, 2
    )


def _update_style_classification(
    profile: CounterpartyProfile,
    state: NegotiationState,
) -> None:
    """
    Update Bayesian classification of counterparty's negotiation style.

    Uses observed behavior as evidence:
    - Competitive: low concessions, threats, aggressive anchoring
    - Collaborative: package proposals, asks about our interests, moderate concessions
    - Accommodating: large concessions, quick agreement, positive sentiment
    - Avoidant: delays, authority mentions, non-committal language
    - Compromising: consistent moderate concessions, split-the-difference proposals
    """
    probs = dict(profile.style_probabilities)

    # Evidence from concession behavior
    if profile.concession_rates:
        last_concession = profile.concession_rates[-1]
        avg_concession = profile.average_concession_rate

        if last_concession < 0.02:
            probs[NegotiationStyle.COMPETITIVE.value] *= 1.3
            probs[NegotiationStyle.AVOIDANT.value] *= 1.1
        elif last_concession < 0.05:
            probs[NegotiationStyle.COMPROMISING.value] *= 1.2
        elif last_concession < 0.10:
            probs[NegotiationStyle.COLLABORATIVE.value] *= 1.2
        else:
            probs[NegotiationStyle.ACCOMMODATING.value] *= 1.4

    # Evidence from threat behavior
    if profile.threat_count > 0:
        probs[NegotiationStyle.COMPETITIVE.value] *= 1.0 + 0.2 * profile.threat_count
        probs[NegotiationStyle.ACCOMMODATING.value] *= 0.7

    # Evidence from sentiment
    if profile.current_sentiment > 0.3:
        probs[NegotiationStyle.COLLABORATIVE.value] *= 1.2
        probs[NegotiationStyle.ACCOMMODATING.value] *= 1.1
    elif profile.current_sentiment < -0.3:
        probs[NegotiationStyle.COMPETITIVE.value] *= 1.2

    # Evidence from alternative mentions
    if profile.alternative_mentions > 0:
        probs[NegotiationStyle.COMPETITIVE.value] *= 1.2

    # Normalize to probabilities
    total = sum(probs.values())
    if total > 0:
        for key in probs:
            probs[key] = round(probs[key] / total, 3)

    profile.style_probabilities = probs
    # Update classified style to MAP estimate
    profile.classified_style = NegotiationStyle(
        max(probs, key=probs.get)  # type: ignore[arg-type]
    )


def update_profile_from_message_analysis(
    profile: CounterpartyProfile,
    analysis: MessageAnalysisResult,
) -> CounterpartyProfile:
    """
    Update counterparty profile from message analysis results.

    Complements the offer-based updates with behavioral signal updates.
    """
    # Sentiment
    profile.sentiment_history.append(analysis.sentiment_score)
    profile.current_sentiment = analysis.sentiment_score

    # Compute sentiment trend (slope over last 5 messages)
    if len(profile.sentiment_history) >= 2:
        recent = profile.sentiment_history[-5:]
        if len(recent) >= 2:
            x = np.arange(len(recent), dtype=float)
            y = np.array(recent)
            slope = np.polyfit(x, y, 1)[0]
            profile.sentiment_trend = round(float(slope), 3)

    # Threat tracking
    if analysis.contains_threat:
        profile.threat_count += 1
        # Threats suggest aggression
        profile.estimated_aggression = min(
            1.0, profile.estimated_aggression + 0.1
        )

    # Deadline mentions
    if analysis.contains_deadline:
        profile.deadline_mentions += 1

    # Alternative mentions
    if analysis.mentions_alternatives:
        profile.alternative_mentions += 1

    profile.last_updated = datetime.utcnow()
    return profile
