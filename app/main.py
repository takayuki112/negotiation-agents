"""
FastAPI application for Autonomous Negotiation Agents.

Provides API endpoints for:
- Creating and managing negotiations
- Processing counterparty messages and generating strategic responses
- Configuring negotiation strategies mid-flight
- Viewing analytics and outcome projections
"""

from __future__ import annotations

from fastapi import FastAPI

from app.routers import analytics, negotiations, strategies
from config import settings
from core.negotiation_engine import NegotiationEngine

app = FastAPI(
    title=settings.app_name,
    version=settings.version,
    description=(
        "AI agents that conduct real, multi-round B2B negotiations. "
        "Uses game theory (ZOPA, Nash Bargaining, Pareto optimization), "
        "Bayesian counterparty modeling, NLP message analysis, and "
        "configurable concession strategies."
    ),
)

# Initialize the shared negotiation engine
engine = NegotiationEngine()

# Inject the engine into routers
negotiations.set_engine(engine)
strategies.set_engine(engine)
analytics.set_engine(engine)

# Register routers
app.include_router(negotiations.router, prefix="/api/v1")
app.include_router(strategies.router, prefix="/api/v1")
app.include_router(analytics.router, prefix="/api/v1")


@app.get("/")
def root() -> dict[str, str]:
    return {
        "service": settings.app_name,
        "version": settings.version,
        "docs": "/docs",
    }


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "healthy"}
