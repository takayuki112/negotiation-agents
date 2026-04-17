"""
SaaS renewal negotiation strategy template.

Pre-built strategy for negotiating SaaS contract renewals with benchmarking
data from typical enterprise SaaS deals. Includes:
- Standard issue definitions (price, term, seats, support tier)
- Market-calibrated reservation/aspiration prices
- Concession strategies tuned for renewal dynamics
- Typical counterparty profiles for SaaS vendors
"""

from __future__ import annotations

from typing import Any


# ── Market benchmarks for SaaS renewals ──
# Based on typical enterprise SaaS pricing patterns
SAAS_BENCHMARKS = {
    "typical_annual_increase": 0.05,  # 5% annual price increase is common
    "aggressive_increase": 0.15,  # 15%+ triggers aggressive negotiation
    "multi_year_discount": 0.10,  # 10% discount for 3-year commitment
    "volume_discount_per_100_seats": 0.03,  # 3% discount per 100 additional seats
    "support_tier_premium": {
        "basic": 0.0,
        "standard": 0.10,
        "premium": 0.25,
        "enterprise": 0.40,
    },
    "typical_negotiation_rounds": 6,
    "vendor_first_offer_markup": 0.12,  # Vendors typically open 12% above target
}


def get_saas_renewal_strategy() -> dict[str, Any]:
    """
    Return the SaaS renewal strategy configuration.

    This template optimizes for:
    1. Minimizing price increase (primary objective)
    2. Securing multi-year pricing protection
    3. Right-sizing seats to actual usage
    4. Maintaining or upgrading support levels
    """
    return {
        "info": {
            "name": "SaaS Renewal",
            "description": (
                "Optimized strategy for enterprise SaaS contract renewals. "
                "Focuses on controlling price increases, securing favorable terms, "
                "and leveraging renewal timing for maximum leverage."
            ),
            "typical_issues": [
                "annual_price",
                "term_months",
                "seat_count",
                "support_tier",
            ],
            "benchmarks": SAAS_BENCHMARKS,
            "key_leverage_points": [
                "Renewal timing: vendors face high churn costs, giving buyers leverage",
                "Multi-year commitment: can extract 8-15% discount for 2-3 year terms",
                "Usage data: actual vs. licensed seats is powerful negotiation ammo",
                "Competitive alternatives: credible alternatives increase BATNA significantly",
                "Budget constraints: citing budget caps creates an external constraint",
                "End of vendor fiscal quarter: vendors may offer better terms near quarter-end",
            ],
        },
        "parameters": {
            "max_rounds": 8,
            "concession_strategy": "exponential_decay",
            "initial_concession_rate": 0.06,
            "concession_decay": 0.80,
            "aggression": 0.55,
            "patience": 0.65,
            "use_package_deals": True,
            "escalation_enabled": True,
        },
        "recommended_issues": [
            {
                "name": "annual_price",
                "unit": "USD",
                "description": "Annual subscription price",
                "weight": 0.45,
                "is_higher_better_for_us": False,
                "notes": (
                    "Set our_ideal at current price (no increase) and "
                    "our_reservation at current + 8% maximum acceptable increase. "
                    "Anchor below current price if possible (cite market rates)."
                ),
            },
            {
                "name": "term_months",
                "unit": "months",
                "description": "Contract term length",
                "weight": 0.20,
                "is_higher_better_for_us": False,
                "notes": (
                    "Shorter terms give us more flexibility, but we can trade "
                    "term length for price concessions. Set our_ideal at 12 months, "
                    "our_reservation at 36 months."
                ),
            },
            {
                "name": "seat_count",
                "unit": "seats",
                "description": "Licensed user seats",
                "weight": 0.15,
                "is_higher_better_for_us": False,
                "notes": (
                    "Right-size to actual usage. Set our_ideal at actual active users, "
                    "our_reservation at current licensed count."
                ),
            },
            {
                "name": "support_tier_value",
                "unit": "tier",
                "description": "Support level (1=basic, 2=standard, 3=premium, 4=enterprise)",
                "weight": 0.20,
                "is_higher_better_for_us": True,
                "notes": (
                    "Higher support is better for us. Use as a bargaining chip: "
                    "we can concede on support tier in exchange for price concessions."
                ),
            },
        ],
        "counterparty_assumptions": {
            "description": "Typical SaaS vendor behavior in renewal negotiations",
            "estimated_patience": 0.4,
            "estimated_aggression": 0.6,
            "likely_style": "competitive",
            "notes": (
                "SaaS vendors typically: (1) Open with a 10-15% increase, "
                "(2) Have internal targets ~5% increase, "
                "(3) Care most about term length (longer = better for them), "
                "(4) Can flex on support tier more easily than price, "
                "(5) Face pressure near quarter-end and fiscal year-end."
            ),
        },
        "tactical_guidance": {
            "opening": (
                "Lead with data: usage rates, competitive quotes, market benchmarks. "
                "Anchor at a flat renewal or slight decrease. Cite budget constraints."
            ),
            "mid_negotiation": (
                "Use package deals: offer longer term in exchange for price lock. "
                "Mention competitive alternatives (even if exploratory). "
                "Reference published pricing of comparable products."
            ),
            "closing": (
                "Push for multi-year price protection clause. "
                "Request favorable payment terms (annual vs. quarterly). "
                "Ensure auto-renewal terms are reasonable (60-90 day opt-out)."
            ),
        },
    }
