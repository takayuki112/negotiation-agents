"""
Pydantic models for negotiations, offers, and negotiation state.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class NegotiationPhase(str, Enum):
    """State machine phases for a negotiation."""

    INITIALIZED = "initialized"
    OPENING = "opening"
    EXCHANGING = "exchanging"
    BARGAINING = "bargaining"
    CLOSING = "closing"
    ESCALATED = "escalated"
    SETTLED = "settled"
    FAILED = "failed"


# Valid phase transitions
PHASE_TRANSITIONS: dict[NegotiationPhase, list[NegotiationPhase]] = {
    NegotiationPhase.INITIALIZED: [NegotiationPhase.OPENING],
    NegotiationPhase.OPENING: [
        NegotiationPhase.EXCHANGING,
        NegotiationPhase.ESCALATED,
        NegotiationPhase.FAILED,
    ],
    NegotiationPhase.EXCHANGING: [
        NegotiationPhase.BARGAINING,
        NegotiationPhase.SETTLED,  # counterparty can accept at any point
        NegotiationPhase.ESCALATED,
        NegotiationPhase.FAILED,
    ],
    NegotiationPhase.BARGAINING: [
        NegotiationPhase.CLOSING,
        NegotiationPhase.SETTLED,  # counterparty can accept at any point
        NegotiationPhase.EXCHANGING,  # can regress if new issues surface
        NegotiationPhase.ESCALATED,
        NegotiationPhase.FAILED,
    ],
    NegotiationPhase.CLOSING: [
        NegotiationPhase.SETTLED,
        NegotiationPhase.BARGAINING,  # can regress if closing falls through
        NegotiationPhase.ESCALATED,
        NegotiationPhase.FAILED,
    ],
    NegotiationPhase.ESCALATED: [],  # terminal
    NegotiationPhase.SETTLED: [],  # terminal
    NegotiationPhase.FAILED: [],  # terminal
}


class NegotiationIssue(BaseModel):
    """A single negotiable issue (e.g., price, term length, support tier)."""

    name: str = Field(description="Issue identifier, e.g. 'annual_price'")
    unit: str = Field(default="", description="Unit of measurement, e.g. 'USD', 'months'")
    our_ideal: float = Field(description="Our aspiration/ideal value")
    our_reservation: float = Field(description="Our walk-away value (reservation price)")
    our_initial_offer: float | None = Field(
        default=None, description="Our opening offer (if None, computed from anchoring strategy)"
    )
    weight: float = Field(
        default=1.0, description="Relative importance weight for this issue (0-1)"
    )
    is_higher_better_for_us: bool = Field(
        default=False,
        description="True if we prefer higher values (e.g., we're selling). "
        "False if we prefer lower (e.g., we're buying).",
    )


class Offer(BaseModel):
    """A concrete offer on all negotiation issues."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    round_number: int
    is_ours: bool = Field(description="True if this is our offer, False if counterparty's")
    values: dict[str, float] = Field(
        description="Issue name -> offered value, e.g. {'annual_price': 50000, 'term_months': 24}"
    )
    message: str = Field(default="", description="The accompanying message text")
    metadata: dict[str, Any] = Field(
        default_factory=dict, description="Extra metadata (tactic used, confidence, etc.)"
    )


class NegotiationParameters(BaseModel):
    """Strategic parameters governing negotiation behavior."""

    max_rounds: int = Field(default=20)
    concession_strategy: str = Field(
        default="exponential_decay",
        description="One of: linear, exponential_decay, tit_for_tat, reciprocal",
    )
    initial_concession_rate: float = Field(
        default=0.08, description="Fraction of ZOPA to concede in first concession"
    )
    concession_decay: float = Field(
        default=0.75, description="Decay factor for exponential concession strategy"
    )
    aggression: float = Field(
        default=0.5,
        description="0.0 = very cooperative, 1.0 = very aggressive. Affects anchoring & concessions.",
    )
    patience: float = Field(
        default=0.5,
        description="0.0 = eager to close, 1.0 = willing to wait. Affects deadline response.",
    )
    use_package_deals: bool = Field(
        default=True, description="Whether to propose multi-issue package trades"
    )
    escalation_enabled: bool = Field(
        default=True, description="Whether automatic human escalation is enabled"
    )


class NegotiationCreate(BaseModel):
    """Request body to start a new negotiation."""

    title: str = Field(description="Human-readable negotiation title")
    description: str = Field(default="")
    issues: list[NegotiationIssue] = Field(
        min_length=1, description="At least one negotiable issue"
    )
    parameters: NegotiationParameters = Field(default_factory=NegotiationParameters)
    counterparty_name: str = Field(default="Unknown")
    counterparty_context: str = Field(
        default="",
        description="Any known context about the counterparty (industry, size, history)",
    )
    strategy_template: str | None = Field(
        default=None, description="Name of a pre-built strategy template to load"
    )
    deadline: datetime | None = Field(
        default=None, description="Hard deadline for the negotiation"
    )


class NegotiationState(BaseModel):
    """Full state of an active negotiation."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)
    title: str
    description: str = ""
    phase: NegotiationPhase = NegotiationPhase.INITIALIZED
    current_round: int = 0
    issues: list[NegotiationIssue]
    parameters: NegotiationParameters
    offers: list[Offer] = Field(default_factory=list)
    counterparty_name: str = "Unknown"
    counterparty_context: str = ""
    deadline: datetime | None = None
    escalation_reason: str | None = None
    settlement: Offer | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    def get_our_offers(self) -> list[Offer]:
        return [o for o in self.offers if o.is_ours]

    def get_their_offers(self) -> list[Offer]:
        return [o for o in self.offers if not o.is_ours]

    def latest_offer(self) -> Offer | None:
        return self.offers[-1] if self.offers else None

    def latest_their_offer(self) -> Offer | None:
        theirs = self.get_their_offers()
        return theirs[-1] if theirs else None

    def latest_our_offer(self) -> Offer | None:
        ours = self.get_our_offers()
        return ours[-1] if ours else None


class NegotiationStatus(BaseModel):
    """Public status summary of a negotiation."""

    id: str
    title: str
    phase: NegotiationPhase
    current_round: int
    counterparty_name: str
    created_at: datetime
    updated_at: datetime
    num_offers: int
    our_last_offer: dict[str, float] | None = None
    their_last_offer: dict[str, float] | None = None
    estimated_zopa_overlap: float | None = None
    escalation_reason: str | None = None


class IncomingMessage(BaseModel):
    """An incoming message/offer from the counterparty."""

    message_text: str = Field(description="The raw text of the counterparty's message")
    extracted_values: dict[str, float] | None = Field(
        default=None,
        description="Manually extracted offer values. If None, system will parse from text.",
    )
    sender_name: str = Field(default="")
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class AgentResponse(BaseModel):
    """The agent's computed response to a counterparty message."""

    negotiation_id: str
    round_number: int
    phase: NegotiationPhase
    action: str = Field(description="One of: counter_offer, accept, reject, escalate, wait")
    our_offer: dict[str, float] | None = Field(
        default=None, description="Our counter-offer values (if action is counter_offer)"
    )
    message_text: str = Field(description="The generated response message")
    reasoning: str = Field(description="Internal reasoning (not shown to counterparty)")
    tactic_used: str = Field(description="Name of the tactic applied")
    confidence: float = Field(description="Agent's confidence in this move (0-1)")
    counterparty_analysis: dict[str, Any] = Field(
        default_factory=dict, description="Updated beliefs about counterparty"
    )
    escalation_reason: str | None = None


class StrategyConfig(BaseModel):
    """Configuration update for negotiation strategy mid-flight."""

    parameters: NegotiationParameters | None = None
    override_next_offer: dict[str, float] | None = Field(
        default=None, description="Human override: force these values as the next offer"
    )
    force_phase: NegotiationPhase | None = Field(
        default=None, description="Human override: force transition to this phase"
    )
    additional_context: str = Field(
        default="", description="Additional context from human operator"
    )
