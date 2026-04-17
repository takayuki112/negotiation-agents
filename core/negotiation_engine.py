"""
Main negotiation orchestrator.

Manages the negotiation state machine, coordinates between strategy,
tactics, counterparty modeling, message analysis, and escalation.

State machine:
  INITIALIZED -> OPENING -> EXCHANGING -> BARGAINING -> CLOSING -> SETTLED
                    |            |             |           |
                    +------->  ESCALATED  <----+-----------+
                    |            |             |           |
                    +------->  FAILED  <------+-----------+
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from app.models.counterparty import CounterpartyProfile, MessageAnalysisResult
from app.models.negotiations import (
    AgentResponse,
    IncomingMessage,
    NegotiationCreate,
    NegotiationIssue,
    NegotiationParameters,
    NegotiationPhase,
    NegotiationState,
    NegotiationStatus,
    Offer,
    PHASE_TRANSITIONS,
    StrategyConfig,
)
from core.counterparty_model import (
    create_initial_profile,
    update_profile_from_message_analysis,
    update_profile_from_offer,
)
from core.escalation import EscalationDecision, evaluate_escalation
from core.message_analyzer import analyze_message
from core.message_generator import generate_response_message
from core.strategy import (
    compute_full_zopa_analysis,
    compute_offer_utility,
    evaluate_offer_acceptability,
)
from core.tactics import TacticResult, select_and_apply_tactic


class NegotiationEngine:
    """
    Core orchestrator for autonomous negotiations.

    Manages the full lifecycle: initialization, message processing,
    strategic response generation, and escalation.
    """

    def __init__(self) -> None:
        # In-memory stores (replace with database in production)
        self._negotiations: dict[str, NegotiationState] = {}
        self._counterparty_profiles: dict[str, CounterpartyProfile] = {}
        self._escalation_history: dict[str, list[EscalationDecision]] = {}

    # ──────────────────────────────────────────────
    #  Negotiation lifecycle
    # ──────────────────────────────────────────────

    def create_negotiation(self, request: NegotiationCreate) -> NegotiationState:
        """Create and initialize a new negotiation."""
        state = NegotiationState(
            title=request.title,
            description=request.description,
            issues=request.issues,
            parameters=request.parameters,
            counterparty_name=request.counterparty_name,
            counterparty_context=request.counterparty_context,
            deadline=request.deadline,
        )

        # Apply strategy template if specified
        if request.strategy_template:
            state = self._apply_strategy_template(state, request.strategy_template)

        # Create initial counterparty profile
        profile = create_initial_profile(state)
        profile.name = request.counterparty_name

        self._negotiations[state.id] = state
        self._counterparty_profiles[state.id] = profile
        self._escalation_history[state.id] = []

        return state

    def start_negotiation(self, negotiation_id: str) -> AgentResponse:
        """
        Transition from INITIALIZED to OPENING and generate the opening offer.
        """
        state = self._get_state(negotiation_id)
        counterparty = self._get_profile(negotiation_id)

        if state.phase != NegotiationPhase.INITIALIZED:
            raise ValueError(
                f"Cannot start negotiation in phase {state.phase}. "
                "Must be in INITIALIZED phase."
            )

        # Transition to OPENING
        self._transition_phase(state, NegotiationPhase.OPENING)
        state.current_round = 1

        # Generate opening offer using anchoring tactic
        zopa_analyses = compute_full_zopa_analysis(state, counterparty)
        tactic_result = select_and_apply_tactic(state, counterparty, zopa_analyses)

        # Record our opening offer
        offer = Offer(
            round_number=state.current_round,
            is_ours=True,
            values=tactic_result.offer_values,
            message="Opening offer",
            metadata={"tactic": tactic_result.tactic_name},
        )
        state.offers.append(offer)

        # Generate message
        message = generate_response_message(
            state, tactic_result, counterparty, action="counter_offer"
        )

        # Transition to EXCHANGING after sending opening
        self._transition_phase(state, NegotiationPhase.EXCHANGING)
        state.updated_at = datetime.utcnow()

        return AgentResponse(
            negotiation_id=negotiation_id,
            round_number=state.current_round,
            phase=state.phase,
            action="counter_offer",
            our_offer=tactic_result.offer_values,
            message_text=message,
            reasoning=tactic_result.reasoning,
            tactic_used=tactic_result.tactic_name,
            confidence=tactic_result.confidence,
            counterparty_analysis={
                "style": counterparty.classified_style.value,
                "estimated_patience": counterparty.estimated_patience,
            },
        )

    def process_counterparty_message(
        self,
        negotiation_id: str,
        incoming: IncomingMessage,
    ) -> AgentResponse:
        """
        Process an incoming counterparty message and generate a strategic response.

        This is the main decision loop:
        1. Analyze the message (NLP)
        2. Extract/validate offer values
        3. Update counterparty model (Bayesian)
        4. Check escalation triggers
        5. Evaluate offer acceptability
        6. Select tactic and compute response
        7. Generate message
        8. Update state
        """
        state = self._get_state(negotiation_id)
        counterparty = self._get_profile(negotiation_id)

        if state.phase in (
            NegotiationPhase.SETTLED,
            NegotiationPhase.FAILED,
            NegotiationPhase.ESCALATED,
        ):
            raise ValueError(
                f"Negotiation is in terminal phase {state.phase}. No further actions possible."
            )

        state.current_round += 1
        issue_names = [i.name for i in state.issues]

        # Previous counterparty values for concession estimation
        prev_their = state.latest_their_offer()
        prev_values = prev_their.values if prev_their else None

        # ── Step 1: Analyze message ──
        analysis = analyze_message(
            message_text=incoming.message_text,
            issue_names=issue_names,
            previous_values=prev_values,
        )

        # ── Step 2: Extract offer values ──
        offer_values = incoming.extracted_values or analysis.extracted_values

        # Record their offer
        their_offer = Offer(
            round_number=state.current_round,
            is_ours=False,
            values=offer_values,
            message=incoming.message_text,
            metadata={
                "sentiment": analysis.sentiment_score,
                "intent": analysis.primary_intent,
            },
        )
        state.offers.append(their_offer)

        # ── Step 3: Update counterparty model ──
        counterparty = update_profile_from_message_analysis(counterparty, analysis)
        if offer_values:
            counterparty = update_profile_from_offer(counterparty, their_offer, state)
        self._counterparty_profiles[negotiation_id] = counterparty

        # ── Step 4: Check escalation ──
        escalation = evaluate_escalation(state, counterparty, analysis)
        if escalation.should_escalate and escalation.urgency > 0.7:
            return self._handle_escalation(state, counterparty, escalation)

        # ── Step 5: Check for acceptance ──
        if analysis.contains_acceptance and offer_values:
            # Counterparty accepted our last offer
            return self._handle_their_acceptance(state, counterparty)

        # ── Step 6: Evaluate their offer ──
        action, tactic_result = self._decide_action(
            state, counterparty, analysis, offer_values
        )

        # ── Step 7: Generate response ──
        message = generate_response_message(state, tactic_result, counterparty, action)

        # ── Step 8: Record our response and update state ──
        if action == "counter_offer" and tactic_result.offer_values:
            our_offer = Offer(
                round_number=state.current_round,
                is_ours=True,
                values=tactic_result.offer_values,
                message=message,
                metadata={"tactic": tactic_result.tactic_name},
            )
            state.offers.append(our_offer)

        # Phase transitions based on progress
        self._update_phase(state, counterparty, action)
        state.updated_at = datetime.utcnow()

        # Record low-urgency escalation for monitoring
        if escalation.should_escalate:
            self._escalation_history[negotiation_id].append(escalation)

        return AgentResponse(
            negotiation_id=negotiation_id,
            round_number=state.current_round,
            phase=state.phase,
            action=action,
            our_offer=tactic_result.offer_values if action == "counter_offer" else None,
            message_text=message,
            reasoning=tactic_result.reasoning,
            tactic_used=tactic_result.tactic_name,
            confidence=tactic_result.confidence,
            counterparty_analysis={
                "style": counterparty.classified_style.value,
                "style_probabilities": counterparty.style_probabilities,
                "estimated_patience": counterparty.estimated_patience,
                "estimated_aggression": counterparty.estimated_aggression,
                "sentiment": counterparty.current_sentiment,
                "sentiment_trend": counterparty.sentiment_trend,
                "avg_concession_rate": counterparty.average_concession_rate,
                "estimated_reservation_prices": counterparty.estimated_reservation_prices,
            },
            escalation_reason=(
                escalation.reasons[0] if escalation.should_escalate else None
            ),
        )

    def _decide_action(
        self,
        state: NegotiationState,
        counterparty: CounterpartyProfile,
        analysis: MessageAnalysisResult,
        offer_values: dict[str, float],
    ) -> tuple[str, TacticResult]:
        """
        Core decision: accept, counter, reject, or escalate.
        """
        # If they made an offer, evaluate it
        if offer_values:
            is_acceptable, utility, reason = evaluate_offer_acceptability(
                offer_values, state.issues, state.parameters, state.current_round
            )

            if is_acceptable:
                # Accept the deal
                zopa = compute_full_zopa_analysis(state, counterparty)
                tactic_result = TacticResult(
                    tactic_name="acceptance",
                    offer_values=offer_values,
                    confidence=0.9,
                    reasoning=f"Accepting offer with utility {utility:.3f}. {reason}",
                    metadata={"utility": utility},
                )
                state.settlement = state.latest_their_offer()
                self._transition_phase(state, NegotiationPhase.SETTLED)
                return "accept", tactic_result

        # Otherwise, compute counter-offer
        zopa_analyses = compute_full_zopa_analysis(state, counterparty)
        tactic_result = select_and_apply_tactic(state, counterparty, zopa_analyses)

        # Check if our counter would be worse than their offer for them
        # (sanity check: don't counter with something already accepted)
        if offer_values:
            our_utility = compute_offer_utility(tactic_result.offer_values, state.issues)
            their_utility = compute_offer_utility(offer_values, state.issues)

            # If our new offer is barely different from theirs, just accept
            if abs(our_utility - their_utility) < 0.02 and their_utility > 0:
                tactic_result = TacticResult(
                    tactic_name="acceptance_convergence",
                    offer_values=offer_values,
                    confidence=0.85,
                    reasoning=(
                        f"Positions have converged (our utility: {our_utility:.3f}, "
                        f"from their offer: {their_utility:.3f}). Accepting to close deal."
                    ),
                    metadata={"convergence_gap": abs(our_utility - their_utility)},
                )
                state.settlement = state.latest_their_offer()
                self._transition_phase(state, NegotiationPhase.SETTLED)
                return "accept", tactic_result

        return "counter_offer", tactic_result

    def _handle_their_acceptance(
        self,
        state: NegotiationState,
        counterparty: CounterpartyProfile,
    ) -> AgentResponse:
        """Handle when the counterparty accepts our last offer."""
        our_last = state.latest_our_offer()
        state.settlement = our_last
        self._transition_phase(state, NegotiationPhase.SETTLED)
        state.updated_at = datetime.utcnow()

        tactic_result = TacticResult(
            tactic_name="acceptance_received",
            offer_values=our_last.values if our_last else {},
            confidence=1.0,
            reasoning="Counterparty has accepted our offer.",
            metadata={},
        )

        message = generate_response_message(
            state, tactic_result, counterparty, action="accept"
        )

        return AgentResponse(
            negotiation_id=state.id,
            round_number=state.current_round,
            phase=state.phase,
            action="accept",
            our_offer=our_last.values if our_last else None,
            message_text=message,
            reasoning="Counterparty accepted our last offer. Deal closed.",
            tactic_used="acceptance_received",
            confidence=1.0,
            counterparty_analysis={
                "style": counterparty.classified_style.value,
            },
        )

    def _handle_escalation(
        self,
        state: NegotiationState,
        counterparty: CounterpartyProfile,
        escalation: EscalationDecision,
    ) -> AgentResponse:
        """Handle escalation to human operator."""
        self._transition_phase(state, NegotiationPhase.ESCALATED)
        state.escalation_reason = "; ".join(escalation.reasons)
        state.updated_at = datetime.utcnow()
        self._escalation_history[state.id].append(escalation)

        tactic_result = TacticResult(
            tactic_name="escalation",
            offer_values={},
            confidence=escalation.urgency,
            reasoning=escalation.recommendation,
            metadata=escalation.details,
        )

        message = generate_response_message(
            state, tactic_result, counterparty, action="escalate"
        )

        return AgentResponse(
            negotiation_id=state.id,
            round_number=state.current_round,
            phase=state.phase,
            action="escalate",
            our_offer=None,
            message_text=message,
            reasoning=escalation.recommendation,
            tactic_used="escalation",
            confidence=escalation.urgency,
            counterparty_analysis={
                "style": counterparty.classified_style.value,
                "sentiment": counterparty.current_sentiment,
            },
            escalation_reason=state.escalation_reason,
        )

    def _update_phase(
        self,
        state: NegotiationState,
        counterparty: CounterpartyProfile,
        action: str,
    ) -> None:
        """
        Update the negotiation phase based on progress indicators.

        Transition logic:
        - EXCHANGING -> BARGAINING: when counterparty has made >= 2 offers
          and concession gap is narrowing
        - BARGAINING -> CLOSING: when offers are converging (gap < 15% of ZOPA)
        - CLOSING -> SETTLED: handled by acceptance logic
        """
        if action in ("accept", "escalate"):
            return  # Already handled

        current = state.phase

        if current == NegotiationPhase.EXCHANGING:
            their_offers = state.get_their_offers()
            if len(their_offers) >= 2:
                # Check if gap is narrowing (sign of real bargaining)
                zopa = compute_full_zopa_analysis(state, counterparty)
                narrowing = any(
                    z.gap is not None and z.zopa_size > 0 and z.gap < z.zopa_size * 0.8
                    for z in zopa
                )
                if narrowing or len(their_offers) >= 3:
                    self._transition_phase(state, NegotiationPhase.BARGAINING)

        elif current == NegotiationPhase.BARGAINING:
            zopa = compute_full_zopa_analysis(state, counterparty)
            converging = all(
                z.gap is not None and z.zopa_size > 0 and z.gap < z.zopa_size * 0.15
                for z in zopa
                if z.zopa_exists and z.gap is not None
            )
            if converging and len(state.get_their_offers()) >= 2:
                self._transition_phase(state, NegotiationPhase.CLOSING)

    # ──────────────────────────────────────────────
    #  Strategy configuration
    # ──────────────────────────────────────────────

    def update_strategy(
        self,
        negotiation_id: str,
        config: StrategyConfig,
    ) -> NegotiationState:
        """Update the strategy for an active negotiation."""
        state = self._get_state(negotiation_id)

        if config.parameters:
            state.parameters = config.parameters

        if config.force_phase:
            self._transition_phase(state, config.force_phase)

        if config.override_next_offer:
            state.metadata["override_next_offer"] = config.override_next_offer

        if config.additional_context:
            state.metadata.setdefault("additional_context", [])
            state.metadata["additional_context"].append(config.additional_context)

        state.updated_at = datetime.utcnow()
        return state

    # ──────────────────────────────────────────────
    #  Status and queries
    # ──────────────────────────────────────────────

    def get_negotiation_status(self, negotiation_id: str) -> NegotiationStatus:
        """Get a public status summary of a negotiation."""
        state = self._get_state(negotiation_id)
        counterparty = self._get_profile(negotiation_id)

        our_last = state.latest_our_offer()
        their_last = state.latest_their_offer()

        # Compute estimated ZOPA overlap
        zopa_analyses = compute_full_zopa_analysis(state, counterparty)
        overlap = None
        if zopa_analyses:
            overlapping = sum(1 for z in zopa_analyses if z.zopa_exists)
            overlap = overlapping / len(zopa_analyses)

        return NegotiationStatus(
            id=state.id,
            title=state.title,
            phase=state.phase,
            current_round=state.current_round,
            counterparty_name=state.counterparty_name,
            created_at=state.created_at,
            updated_at=state.updated_at,
            num_offers=len(state.offers),
            our_last_offer=our_last.values if our_last else None,
            their_last_offer=their_last.values if their_last else None,
            estimated_zopa_overlap=overlap,
            escalation_reason=state.escalation_reason,
        )

    def get_state(self, negotiation_id: str) -> NegotiationState:
        """Get the full state of a negotiation (internal use)."""
        return self._get_state(negotiation_id)

    def get_counterparty_profile(self, negotiation_id: str) -> CounterpartyProfile:
        """Get the counterparty profile for a negotiation."""
        return self._get_profile(negotiation_id)

    def list_negotiations(self) -> list[NegotiationStatus]:
        """List all negotiations with summary status."""
        return [
            self.get_negotiation_status(nid) for nid in self._negotiations
        ]

    # ──────────────────────────────────────────────
    #  Internal helpers
    # ──────────────────────────────────────────────

    def _get_state(self, negotiation_id: str) -> NegotiationState:
        state = self._negotiations.get(negotiation_id)
        if state is None:
            raise KeyError(f"Negotiation {negotiation_id} not found")
        return state

    def _get_profile(self, negotiation_id: str) -> CounterpartyProfile:
        profile = self._counterparty_profiles.get(negotiation_id)
        if profile is None:
            raise KeyError(f"Counterparty profile for {negotiation_id} not found")
        return profile

    def _transition_phase(
        self,
        state: NegotiationState,
        new_phase: NegotiationPhase,
    ) -> None:
        """Validate and execute a phase transition."""
        allowed = PHASE_TRANSITIONS.get(state.phase, [])
        if new_phase not in allowed:
            raise ValueError(
                f"Invalid phase transition: {state.phase} -> {new_phase}. "
                f"Allowed transitions: {allowed}"
            )
        state.phase = new_phase

    def _apply_strategy_template(
        self,
        state: NegotiationState,
        template_name: str,
    ) -> NegotiationState:
        """Apply a pre-built strategy template."""
        from strategies.saas_renewal import get_saas_renewal_strategy
        from strategies.vendor_contract import get_vendor_contract_strategy

        templates = {
            "saas_renewal": get_saas_renewal_strategy,
            "vendor_contract": get_vendor_contract_strategy,
        }

        factory = templates.get(template_name)
        if factory is None:
            raise ValueError(
                f"Unknown strategy template: {template_name}. "
                f"Available: {list(templates.keys())}"
            )

        template = factory()
        # Merge template parameters with user-specified ones
        # User specifications take precedence
        template_params = template.get("parameters", {})
        current = state.parameters.model_dump()
        for key, value in template_params.items():
            if key in current and current[key] == NegotiationParameters().model_dump().get(key):
                # Only apply template value if user didn't override
                setattr(state.parameters, key, value)

        # Add template metadata
        state.metadata["strategy_template"] = template_name
        state.metadata["template_info"] = template.get("info", {})

        return state
