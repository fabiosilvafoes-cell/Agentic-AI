"""
Pydantic contracts exchanged between agents (Project Aura baseline).

Each agent "emits" one of these objects. CrewAI asks the LLM to return JSON
matching the schema and validates it; if a field is missing or has the wrong
type, validation fails fast instead of silently passing bad numbers downstream.
"""
from pydantic import BaseModel, Field


class MarketBrief(BaseModel):
    """Output of Agent 1 (Market Researcher): exact parameters from the dossier."""
    demand_intercept_a: float = Field(..., description="Inverse demand intercept a (EUR)")
    demand_slope_b: float = Field(..., description="Inverse demand slope b")
    entrant_marginal_cost: float = Field(..., description="VeloGrid marginal cost c1 (EUR/vehicle-month)")
    incumbent_marginal_cost: float = Field(..., description="MetroMove marginal cost c2 (EUR/vehicle-month)")
    municipal_fleet_cap: int = Field(..., description="Max combined vehicles allowed (both firms)")
    discount_threshold: int = Field(..., description="Fleet size above which the 15% social discount applies")
    key_regulatory_notes: list[str] = Field(..., description="Short summary of local rules")


class QuantitativeStrategy(BaseModel):
    """Output of Agent 2 (Quant Strategist): solver results, never mental math."""
    recommended_fleet_q1: float = Field(..., description="Optimal VeloGrid fleet size (vehicles)")
    expected_incumbent_q2: float = Field(..., description="Predicted MetroMove fleet (vehicles)")
    projected_market_price: float = Field(..., description="Equilibrium monthly price (EUR)")
    projected_monthly_profit: float = Field(..., description="VeloGrid net monthly profit (EUR)")
    regulatory_cap_violated: bool = Field(..., description="True if q1 + q2 > municipal_fleet_cap")
    rationale: str = Field(..., description="Concise game-theoretic justification")