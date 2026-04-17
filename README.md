# Autonomous Negotiation Agents

AI agents that conduct real, multi-round B2B negotiations. Uses game theory, Bayesian counterparty modeling, NLP message analysis, and configurable concession strategies.

## Architecture

```
negotiation-agents/
├── app/                          # FastAPI application
│   ├── main.py                   # App setup, router registration
│   ├── models/
│   │   ├── negotiations.py       # Negotiation state, offers, phases
│   │   └── counterparty.py       # Counterparty profiles, ZOPA, analysis results
│   └── routers/
│       ├── negotiations.py       # CRUD + message processing endpoints
│       ├── strategies.py         # Strategy config, ZOPA, counterparty profile
│       └── analytics.py          # Offer history, concession analysis, projections
├── core/                         # Core negotiation engine
│   ├── negotiation_engine.py     # State machine orchestrator
│   ├── strategy.py               # BATNA, ZOPA, Nash bargaining, Pareto frontier
│   ├── tactics.py                # Anchoring, concessions, package deals, bracketing
│   ├── counterparty_model.py     # Bayesian updating of counterparty beliefs
│   ├── message_analyzer.py       # NLP: sentiment, threats, offers, intent
│   ├── message_generator.py      # Strategic response message generation
│   └── escalation.py             # Impasse detection, risk thresholds
├── strategies/                   # Pre-built strategy templates
│   ├── saas_renewal.py           # SaaS renewal with market benchmarks
│   └── vendor_contract.py        # Vendor/procurement negotiation
├── config.py                     # Configuration and thresholds
├── requirements.txt
└── README.md
```

## Core Concepts

### State Machine

Negotiations follow a strict phase progression:

```
INITIALIZED -> OPENING -> EXCHANGING -> BARGAINING -> CLOSING -> SETTLED
                 |            |             |            |
                 +--------> ESCALATED <-----+------------+
                 |            |             |            |
                 +--------> FAILED <--------+------------+
```

### Game Theory

- **ZOPA Analysis**: Computes Zone of Possible Agreement per issue using our reservation prices and Bayesian estimates of the counterparty's
- **Nash Bargaining Solution**: Finds the game-theoretically fair split that maximizes the product of both parties' gains
- **Pareto Frontier**: Identifies multi-issue trades where both sides can gain (logrolling)
- **Concession Curves**: Exponential decay, linear, tit-for-tat, and Boulware (reciprocal) strategies with real mathematical formulations

### Bayesian Counterparty Modeling

Each counterparty message updates our beliefs about:
- **Reservation prices**: Precision-weighted Bayesian updating from observed offers
- **Issue priorities**: Inferred from differential concession rates (less movement = higher priority)
- **Negotiation style**: Bayesian classification over 5 styles (competitive, collaborative, accommodating, avoidant, compromising)
- **Patience**: Estimated from response timing patterns

### Tactics

| Tactic | When Used | Mechanism |
|--------|-----------|-----------|
| Anchoring | Opening | Sets aggressive first offer to exploit anchoring bias |
| Concession | Mid-negotiation | Follows configured concession curve (exp. decay, linear, etc.) |
| Package Deal | Multi-issue bargaining | Logrolling: concede on low-priority issues for high-priority gains |
| Deadline Pressure | Near deadline | Exploits or manages time pressure based on relative patience |
| Bracketing | After counterparty offers | Positions offer so midpoint lands at our target |
| Nash Fair Split | Closing / impasse | Proposes game-theoretically fair outcome |

### Escalation

Automatic human escalation triggers:
- Impasse (no progress for N rounds)
- Value at risk (trajectory far from target)
- Sentiment collapse (counterparty hostility)
- Anomalous behavior (statistical outlier detection)
- Concession spikes (possible trap)
- Round limit approaching

## Quick Start

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload
```

API docs at `http://localhost:8000/docs`

## API Usage

### 1. Create a Negotiation

```bash
curl -X POST http://localhost:8000/api/v1/negotiations/ \
  -H "Content-Type: application/json" \
  -d '{
    "title": "Acme SaaS Renewal 2026",
    "issues": [
      {
        "name": "annual_price",
        "unit": "USD",
        "our_ideal": 95000,
        "our_reservation": 108000,
        "weight": 0.5,
        "is_higher_better_for_us": false
      },
      {
        "name": "term_months",
        "unit": "months",
        "our_ideal": 12,
        "our_reservation": 36,
        "weight": 0.3,
        "is_higher_better_for_us": false
      }
    ],
    "counterparty_name": "Salesforce",
    "strategy_template": "saas_renewal"
  }'
```

### 2. Start (Generate Opening Offer)

```bash
curl -X POST http://localhost:8000/api/v1/negotiations/{id}/start
```

### 3. Process Counterparty Messages

```bash
curl -X POST http://localhost:8000/api/v1/negotiations/{id}/message \
  -H "Content-Type: application/json" \
  -d '{
    "message_text": "We propose $115,000 per year for 24 months."
  }'
```

### 4. View Analytics

```bash
# ZOPA analysis
curl http://localhost:8000/api/v1/strategies/{id}/zopa

# Counterparty model
curl http://localhost:8000/api/v1/strategies/{id}/counterparty

# Offer history with utility scores
curl http://localhost:8000/api/v1/analytics/{id}/offer-history

# Outcome projection
curl http://localhost:8000/api/v1/analytics/{id}/outcome-projection
```

### 5. Adjust Strategy Mid-Flight

```bash
curl -X PUT http://localhost:8000/api/v1/strategies/{id} \
  -H "Content-Type: application/json" \
  -d '{
    "parameters": {
      "aggression": 0.7,
      "concession_strategy": "tit_for_tat"
    },
    "additional_context": "We just received a competing quote at $90K"
  }'
```

## Strategy Templates

- **`saas_renewal`**: Optimized for SaaS contract renewals. Includes market benchmarks, typical vendor behavior models, and issue-specific guidance.
- **`vendor_contract`**: For new vendor/procurement negotiations. Balances price optimization with service quality and contract flexibility.
