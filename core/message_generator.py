"""
Strategic message generation for negotiation responses.

Generates human-readable messages calibrated to the current tactic,
negotiation phase, and counterparty profile. Uses template-based
generation with strategic modifiers rather than relying on an LLM.
"""

from __future__ import annotations

import random
from typing import Any

from app.models.counterparty import CounterpartyProfile, NegotiationStyle
from app.models.negotiations import (
    NegotiationPhase,
    NegotiationState,
)
from core.tactics import TacticResult


def generate_response_message(
    state: NegotiationState,
    tactic_result: TacticResult,
    counterparty: CounterpartyProfile,
    action: str,
) -> str:
    """
    Generate a strategic response message based on the tactic and context.
    """
    if action == "accept":
        return _generate_acceptance(state, tactic_result, counterparty)
    elif action == "reject":
        return _generate_rejection(state, counterparty)
    elif action == "escalate":
        return _generate_escalation_message(state)
    elif action == "wait":
        return _generate_wait_message(state, counterparty)
    else:
        return _generate_counter_offer(state, tactic_result, counterparty)


def _generate_counter_offer(
    state: NegotiationState,
    tactic_result: TacticResult,
    counterparty: CounterpartyProfile,
) -> str:
    """Generate a counter-offer message calibrated to tactic and phase."""
    phase = state.phase
    tactic = tactic_result.tactic_name
    style = counterparty.classified_style
    offer_values = tactic_result.offer_values

    parts: list[str] = []

    # Opening acknowledgment
    parts.append(_opening_line(phase, style, state))

    # Tactic-specific framing
    parts.append(_tactic_framing(tactic, tactic_result, state, counterparty))

    # Present the offer
    parts.append(_format_offer(offer_values, state))

    # Strategic closing
    parts.append(_closing_line(phase, style, state, counterparty))

    return "\n\n".join(parts)


def _opening_line(
    phase: NegotiationPhase,
    style: NegotiationStyle,
    state: NegotiationState,
) -> str:
    """Context-appropriate opening line."""
    if phase == NegotiationPhase.OPENING:
        openers = [
            f"Thank you for the opportunity to discuss the terms for {state.title}.",
            f"We appreciate the chance to work together on {state.title}.",
            f"We're pleased to begin discussions regarding {state.title}.",
        ]
    elif phase in (NegotiationPhase.EXCHANGING, NegotiationPhase.BARGAINING):
        their_latest = state.latest_their_offer()
        if their_latest:
            openers = [
                "Thank you for your proposal. We've reviewed it carefully.",
                "We appreciate you sharing your updated position.",
                "Thank you for your continued engagement on this.",
            ]
        else:
            openers = [
                "We'd like to continue our discussion with an updated proposal.",
                "Following our review, we have a revised position to share.",
            ]
    elif phase == NegotiationPhase.CLOSING:
        openers = [
            "We believe we're close to reaching an agreement.",
            "We'd like to propose terms we believe work well for both sides.",
        ]
    else:
        openers = ["Thank you for your patience as we work through these details."]

    return random.choice(openers)


def _tactic_framing(
    tactic: str,
    tactic_result: TacticResult,
    state: NegotiationState,
    counterparty: CounterpartyProfile,
) -> str:
    """Frame the offer according to the tactic being used."""
    if tactic == "anchoring":
        return (
            "Based on our analysis of current market conditions and the value "
            "we believe this arrangement delivers, we'd like to start with "
            "the following position:"
        )

    elif tactic == "concession":
        strategy = state.parameters.concession_strategy
        if strategy == "tit_for_tat":
            return (
                "In the spirit of reciprocity, and recognizing the movement "
                "in your latest proposal, we've adjusted our position accordingly:"
            )
        else:
            return (
                "After careful consideration, we're prepared to adjust our "
                "position. Here is our revised proposal:"
            )

    elif tactic == "package_deal":
        trades = tactic_result.metadata.get("trades", [])
        if trades:
            return (
                "We'd like to propose a package arrangement that we believe "
                "creates value for both parties. Rather than negotiating each "
                "term in isolation, we've identified complementary adjustments "
                "that could work well for everyone:"
            )
        else:
            return "We have an updated comprehensive proposal:"

    elif tactic == "deadline_pressure":
        direction = tactic_result.metadata.get("pressure_direction", "")
        round_num = state.current_round
        max_rounds = state.parameters.max_rounds
        if "their impatience" in direction:
            return (
                "We want to ensure we reach a mutually beneficial agreement. "
                f"We're now at round {round_num} of our discussions, and we'd "
                "like to present what we see as a strong path forward:"
            )
        else:
            return (
                f"Given where we are in our discussions (round {round_num}/{max_rounds}), "
                "we'd like to present a proposal that we believe can move us "
                "efficiently toward a resolution:"
            )

    elif tactic == "bracketing":
        return (
            "We've carefully considered the gap between our positions and "
            "would like to propose terms we believe represent a balanced "
            "middle ground:"
        )

    elif tactic == "nash_fair_split":
        return (
            "In the interest of reaching a fair agreement, we'd like to "
            "propose terms based on a balanced analysis of both parties' "
            "needs and constraints. We believe this represents an equitable "
            "outcome:"
        )

    return "Here is our updated proposal:"


def _format_offer(
    offer_values: dict[str, float],
    state: NegotiationState,
) -> str:
    """Format offer values into a readable presentation."""
    issue_map = {i.name: i for i in state.issues}
    lines = []

    for name, value in offer_values.items():
        issue = issue_map.get(name)
        if issue:
            unit = f" {issue.unit}" if issue.unit else ""
            display_name = name.replace("_", " ").title()
            # Format large numbers with commas
            if abs(value) >= 1000:
                formatted = f"{value:,.0f}"
            elif abs(value) >= 1:
                formatted = f"{value:,.2f}"
            else:
                formatted = f"{value}"
            lines.append(f"  - {display_name}: {formatted}{unit}")
        else:
            lines.append(f"  - {name}: {value}")

    return "Our proposed terms:\n" + "\n".join(lines)


def _closing_line(
    phase: NegotiationPhase,
    style: NegotiationStyle,
    state: NegotiationState,
    counterparty: CounterpartyProfile,
) -> str:
    """Strategic closing line based on context."""
    # Adapt to counterparty style
    if style == NegotiationStyle.COLLABORATIVE:
        closings = [
            "We're confident these terms reflect the value of our partnership "
            "and look forward to your thoughts.",
            "We believe this proposal creates value for both organizations and "
            "welcome your feedback.",
        ]
    elif style == NegotiationStyle.COMPETITIVE:
        closings = [
            "These terms are based on our thorough analysis of the market and "
            "the value delivered. We look forward to your response.",
            "We believe this is a competitive and fair proposal. We're open to "
            "discussing the specifics.",
        ]
    elif style == NegotiationStyle.ACCOMMODATING:
        closings = [
            "We've aimed to find a position that works well for both of us. "
            "Please let us know your thoughts.",
            "We hope these terms align with your needs. We value this relationship "
            "and want to find the right balance.",
        ]
    else:
        closings = [
            "We look forward to your response and are committed to finding "
            "terms that work for both parties.",
            "Please review these terms at your convenience. We're ready to "
            "discuss any questions you may have.",
        ]

    closing = random.choice(closings)

    # Add urgency if appropriate
    time_frac = state.current_round / max(state.parameters.max_rounds, 1)
    if time_frac > 0.8:
        closing += (
            f" Given that we've been through {state.current_round} rounds of discussion, "
            "we'd appreciate a timely response so we can move forward."
        )

    return closing


def _generate_acceptance(
    state: NegotiationState,
    tactic_result: TacticResult,
    counterparty: CounterpartyProfile,
) -> str:
    """Generate an acceptance message."""
    their_offer = state.latest_their_offer()
    parts = [
        f"We're pleased to accept the terms you've proposed for {state.title}.",
    ]

    if their_offer:
        parts.append(
            "To confirm, the agreed terms are:\n"
            + _format_offer(their_offer.values, state)
        )

    parts.append(
        "We look forward to finalizing this agreement and building a productive "
        "relationship. Please let us know the next steps for documentation."
    )

    return "\n\n".join(parts)


def _generate_rejection(
    state: NegotiationState,
    counterparty: CounterpartyProfile,
) -> str:
    """Generate a respectful rejection message."""
    return (
        f"Thank you for your engagement in discussions regarding {state.title}. "
        "After careful review, we're unable to proceed with the terms as proposed, "
        "as they fall outside the parameters our organization can support at this time.\n\n"
        "We remain open to continuing discussions if there's flexibility on key terms. "
        "Otherwise, we respect your position and wish you the best."
    )


def _generate_escalation_message(state: NegotiationState) -> str:
    """Generate a message when escalating to a human."""
    return (
        f"Thank you for your patience in our {state.title} discussion. "
        "Given the importance of these terms, I'd like to bring in a senior "
        "member of our team to continue the conversation directly. "
        "They'll be in touch shortly to pick up where we left off.\n\n"
        "We remain committed to reaching a mutually beneficial agreement."
    )


def _generate_wait_message(
    state: NegotiationState,
    counterparty: CounterpartyProfile,
) -> str:
    """Generate a holding message when waiting for more information."""
    return (
        "Thank you for your message. We're reviewing the details and will "
        "get back to you with a comprehensive response shortly."
    )
