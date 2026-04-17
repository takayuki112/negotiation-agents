"""
Vendor contract negotiation strategy template.

Pre-built strategy for negotiating new vendor contracts (procurement).
Optimized for B2B purchasing of services, hardware, or professional services.
"""

from __future__ import annotations

from typing import Any


VENDOR_BENCHMARKS = {
    "typical_vendor_margin": 0.30,  # 30% is typical vendor gross margin
    "target_discount_from_list": 0.15,  # Aim for 15% off list price minimum
    "aggressive_discount": 0.25,  # Top quartile buyers get 25%+
    "payment_terms_standard_days": 30,
    "payment_terms_favorable_days": 60,
    "typical_negotiation_rounds": 8,
    "volume_discount_break_points": [10, 50, 100, 500],
}


def get_vendor_contract_strategy() -> dict[str, Any]:
    """
    Return the vendor contract negotiation strategy configuration.

    This template optimizes for:
    1. Best possible unit price
    2. Favorable payment terms
    3. Service level guarantees
    4. Reasonable contract flexibility (exit clauses, scaling)
    """
    return {
        "info": {
            "name": "Vendor Contract",
            "description": (
                "Strategy for new vendor/procurement negotiations. "
                "Balances price optimization with relationship building "
                "and service quality assurance."
            ),
            "typical_issues": [
                "unit_price",
                "payment_terms_days",
                "sla_uptime_pct",
                "contract_term_months",
                "exit_notice_days",
            ],
            "benchmarks": VENDOR_BENCHMARKS,
            "key_leverage_points": [
                "Volume commitment: credible volume projections unlock tiered pricing",
                "Competitive bids: having 2-3 quotes is essential leverage",
                "Payment terms: net-60 or net-90 has real cash flow value for the buyer",
                "Reference customer: offering to be a reference/case study has value",
                "Timing: vendor fiscal quarter/year end creates deal pressure",
                "Multi-year: vendors prefer predictable revenue, will discount for it",
            ],
        },
        "parameters": {
            "max_rounds": 10,
            "concession_strategy": "reciprocal",
            "initial_concession_rate": 0.05,
            "concession_decay": 0.85,
            "aggression": 0.6,
            "patience": 0.7,
            "use_package_deals": True,
            "escalation_enabled": True,
        },
        "recommended_issues": [
            {
                "name": "unit_price",
                "unit": "USD",
                "description": "Per-unit price for the product/service",
                "weight": 0.40,
                "is_higher_better_for_us": False,
                "notes": (
                    "Set our_ideal at 25% below list price. "
                    "Set our_reservation at 10% below list price. "
                    "Anchor at 30-35% below to create room for concession."
                ),
            },
            {
                "name": "payment_terms_days",
                "unit": "days",
                "description": "Net payment terms in days",
                "weight": 0.15,
                "is_higher_better_for_us": True,
                "notes": (
                    "Longer payment terms benefit us (cash flow). "
                    "Ideal: net-60 or net-90. Reservation: net-30."
                ),
            },
            {
                "name": "sla_uptime_pct",
                "unit": "%",
                "description": "Service level agreement uptime percentage",
                "weight": 0.20,
                "is_higher_better_for_us": True,
                "notes": (
                    "Higher uptime guarantees are better. "
                    "Ideal: 99.95%. Reservation: 99.5%. "
                    "Push for financial penalties on SLA breaches."
                ),
            },
            {
                "name": "contract_term_months",
                "unit": "months",
                "description": "Contract duration",
                "weight": 0.15,
                "is_higher_better_for_us": False,
                "notes": (
                    "Shorter terms give flexibility. "
                    "But can trade longer terms for better pricing."
                ),
            },
            {
                "name": "exit_notice_days",
                "unit": "days",
                "description": "Required notice period for contract termination",
                "weight": 0.10,
                "is_higher_better_for_us": False,
                "notes": (
                    "Shorter exit notice is better for us. "
                    "Ideal: 30 days. Reservation: 90 days."
                ),
            },
        ],
        "counterparty_assumptions": {
            "description": "Typical vendor behavior in new contract negotiations",
            "estimated_patience": 0.5,
            "estimated_aggression": 0.55,
            "likely_style": "competitive",
            "notes": (
                "Vendors typically: (1) List price is 20-40% above their target, "
                "(2) Sales reps have limited discount authority (usually up to 15%), "
                "(3) Bigger discounts require manager approval, "
                "(4) They value contract term length highly, "
                "(5) SLA commitments are relatively cheap for them to improve, "
                "(6) Payment terms flexibility depends on their cash position."
            ),
        },
        "tactical_guidance": {
            "opening": (
                "Start with a clear statement of requirements and volume projections. "
                "Present competitive alternatives. Anchor below their likely floor."
            ),
            "mid_negotiation": (
                "Use conditional concessions: 'If you can do X on price, we can do Y on term.' "
                "Leverage the SLA/support issues as low-cost concession items for them. "
                "Keep payment terms as a late-stage concession to close the deal."
            ),
            "closing": (
                "Summarize total value of the package, not just unit price. "
                "Push for most-favored-customer clause. "
                "Ensure contract includes price protection on renewals."
            ),
        },
    }
