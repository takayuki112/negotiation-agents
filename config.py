"""
Configuration for the Autonomous Negotiation Agents system.
"""

from pydantic import BaseModel, Field


class NegotiationDefaults(BaseModel):
    """Default parameters for negotiations."""

    max_rounds: int = Field(default=20, description="Maximum rounds before forced escalation")
    escalation_impasse_rounds: int = Field(
        default=5, description="Rounds of no progress before escalation"
    )
    min_concession_threshold: float = Field(
        default=0.005,
        description="Minimum concession (as fraction of ZOPA) to count as progress",
    )
    deadline_pressure_start: float = Field(
        default=0.7, description="Fraction of max_rounds when deadline pressure kicks in"
    )
    anchoring_multiplier: float = Field(
        default=1.15,
        description="How aggressively to anchor above aspiration (1.0 = at aspiration)",
    )
    confidence_interval: float = Field(
        default=0.9, description="Confidence level for Bayesian counterparty estimates"
    )
    sentiment_weight: float = Field(
        default=0.3, description="Weight of sentiment analysis in counterparty modeling"
    )
    offer_history_decay: float = Field(
        default=0.85, description="Exponential decay for weighting older offers in analysis"
    )


class EscalationThresholds(BaseModel):
    """Thresholds that trigger human escalation."""

    value_at_risk_pct: float = Field(
        default=0.25, description="Escalate if deal value deviates >25% from target"
    )
    sentiment_floor: float = Field(
        default=-0.6, description="Escalate if counterparty sentiment drops below this"
    )
    unusual_pattern_score: float = Field(
        default=0.8, description="Escalate if anomaly detection score exceeds this"
    )
    concession_rate_spike: float = Field(
        default=3.0,
        description="Escalate if counterparty suddenly concedes >3x normal rate",
    )


class MessageAnalysisConfig(BaseModel):
    """Configuration for NLP message analysis."""

    threat_keywords: list[str] = Field(
        default=[
            "alternative",
            "competitor",
            "elsewhere",
            "walk away",
            "cancel",
            "terminate",
            "legal",
            "escalate",
            "final offer",
            "last chance",
            "non-negotiable",
            "take it or leave it",
        ]
    )
    urgency_keywords: list[str] = Field(
        default=[
            "deadline",
            "urgent",
            "immediately",
            "asap",
            "time-sensitive",
            "expiring",
            "today",
            "by end of",
            "running out",
            "limited time",
        ]
    )
    positive_signals: list[str] = Field(
        default=[
            "flexible",
            "open to",
            "willing",
            "consider",
            "partnership",
            "long-term",
            "value",
            "mutual",
            "collaborate",
            "agree",
            "reasonable",
        ]
    )
    concession_indicators: list[str] = Field(
        default=[
            "we can offer",
            "how about",
            "what if",
            "we could",
            "would you accept",
            "counter",
            "revised",
            "updated proposal",
            "new terms",
            "adjusted",
        ]
    )


class AppConfig(BaseModel):
    """Top-level application configuration."""

    app_name: str = "Autonomous Negotiation Agents"
    version: str = "0.1.0"
    debug: bool = False
    negotiation_defaults: NegotiationDefaults = NegotiationDefaults()
    escalation_thresholds: EscalationThresholds = EscalationThresholds()
    message_analysis: MessageAnalysisConfig = MessageAnalysisConfig()


settings = AppConfig()
