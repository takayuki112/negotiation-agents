"""
Pydantic models for counterparty profiling and behavioral analysis.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field


class NegotiationStyle(str, Enum):
    """Classified negotiation styles based on observed behavior."""

    COMPETITIVE = "competitive"  # Aggressive, positional, win-lose
    COLLABORATIVE = "collaborative"  # Integrative, seeks mutual gains
    ACCOMMODATING = "accommodating"  # Yields easily, relationship-focused
    AVOIDANT = "avoidant"  # Delays, non-committal, sidesteps issues
    COMPROMISING = "compromising"  # Splits differences, seeks middle ground


class CounterpartyProfile(BaseModel):
    """Bayesian-updated model of the counterparty's negotiation characteristics."""

    name: str = "Unknown"
    organization: str = ""

    # Estimated reservation prices per issue (Bayesian posterior)
    estimated_reservation_prices: dict[str, float] = Field(
        default_factory=dict,
        description="Issue name -> estimated counterparty reservation price",
    )
    reservation_price_confidence: dict[str, float] = Field(
        default_factory=dict,
        description="Issue name -> confidence in reservation estimate (0-1)",
    )

    # Estimated priorities (what they care about most)
    estimated_issue_weights: dict[str, float] = Field(
        default_factory=dict,
        description="Issue name -> estimated weight the counterparty assigns (0-1)",
    )

    # Behavioral parameters
    estimated_patience: float = Field(
        default=0.5, description="Estimated patience (0=eager, 1=very patient)"
    )
    estimated_aggression: float = Field(
        default=0.5, description="Estimated aggression level"
    )
    classified_style: NegotiationStyle = Field(
        default=NegotiationStyle.COMPROMISING,
        description="Most likely negotiation style",
    )
    style_probabilities: dict[str, float] = Field(
        default_factory=lambda: {s.value: 0.2 for s in NegotiationStyle},
        description="Probability distribution over styles",
    )

    # Observed concession behavior
    concession_rates: list[float] = Field(
        default_factory=list,
        description="History of concession magnitudes (fraction of previous gap closed)",
    )
    average_concession_rate: float = Field(
        default=0.0, description="Running average concession rate"
    )

    # Sentiment tracking
    sentiment_history: list[float] = Field(
        default_factory=list, description="Historical sentiment scores (-1 to 1)"
    )
    current_sentiment: float = Field(default=0.0, description="Latest sentiment reading")
    sentiment_trend: float = Field(
        default=0.0, description="Slope of sentiment over last N messages"
    )

    # Threat and pressure tracking
    threat_count: int = 0
    deadline_mentions: int = 0
    alternative_mentions: int = 0

    # Time-based patterns
    avg_response_time_hours: float | None = None
    response_times: list[float] = Field(default_factory=list)

    last_updated: datetime = Field(default_factory=datetime.utcnow)


class MessageAnalysisResult(BaseModel):
    """Results from analyzing a counterparty's message."""

    # Extracted offer values
    extracted_values: dict[str, float] = Field(
        default_factory=dict,
        description="Parsed offer values from the message",
    )
    has_explicit_offer: bool = False

    # Sentiment and tone
    sentiment_score: float = Field(
        default=0.0, description="Compound sentiment (-1 to 1)"
    )
    subjectivity: float = Field(default=0.5, description="Objectivity score (0=objective, 1=subjective)")

    # Detected signals
    contains_threat: bool = False
    threat_severity: float = 0.0  # 0-1
    contains_deadline: bool = False
    deadline_urgency: float = 0.0  # 0-1
    contains_concession: bool = False
    concession_magnitude: float = 0.0  # estimated fraction of gap closed
    contains_acceptance: bool = False
    contains_rejection: bool = False
    mentions_alternatives: bool = False
    mentions_authority: bool = False  # "I need to check with my manager"

    # Extracted intents
    primary_intent: str = Field(
        default="unknown",
        description="One of: offer, counter, accept, reject, inquire, delay, threaten, concede",
    )

    # Keyword matches
    matched_threat_keywords: list[str] = Field(default_factory=list)
    matched_urgency_keywords: list[str] = Field(default_factory=list)
    matched_positive_keywords: list[str] = Field(default_factory=list)
    matched_concession_keywords: list[str] = Field(default_factory=list)

    # Raw NLP features
    key_phrases: list[str] = Field(default_factory=list)
    detected_numbers: list[float] = Field(default_factory=list)


class ZOPAAnalysis(BaseModel):
    """Zone of Possible Agreement analysis for each issue."""

    issue_name: str
    our_reservation: float
    our_aspiration: float
    estimated_their_reservation: float
    their_reservation_confidence: float
    zopa_exists: bool = Field(description="Whether a positive ZOPA exists")
    zopa_lower: float | None = Field(
        default=None, description="Lower bound of ZOPA"
    )
    zopa_upper: float | None = Field(
        default=None, description="Upper bound of ZOPA"
    )
    zopa_size: float = Field(
        default=0.0, description="Size of the ZOPA (0 if no overlap)"
    )
    midpoint: float | None = Field(
        default=None, description="ZOPA midpoint (Nash bargaining solution)"
    )
    our_current_position: float | None = None
    their_current_position: float | None = None
    gap: float | None = Field(
        default=None, description="Current gap between positions"
    )
