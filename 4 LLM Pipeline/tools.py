"""
Deterministic economic tools (Project Aura baseline).

Golden rule: the LLM never does algebra. All numbers come from these functions.

Each tool is written twice on purpose:
  * a plain Python function (e.g. `cournot_equilibrium`) that we can reuse later
    in the Mesa simulation and test with pytest;
  * a thin @tool wrapper that CrewAI agents can call. Its docstring is sent to
    the LLM, so it explains WHEN to call the tool and what each argument means.
"""
from crewai.tools import tool

SOCIAL_DISCOUNT = 0.15  # 15% mandatory fare discount above the threshold


# ---------------------------------------------------------------------------
# Plain functions (pure math, no LLM)
# ---------------------------------------------------------------------------
def cournot_equilibrium(a: float, b: float, c1: float, c2: float) -> dict:
    """Asymmetric Cournot duopoly with inverse demand P = a - b*(q1 + q2)."""
    q1 = max(0.0, (a - 2 * c1 + c2) / (3 * b))
    q2 = max(0.0, (a - 2 * c2 + c1) / (3 * b))
    price = max(0.0, a - b * (q1 + q2))
    return {
        "q1_entrant_optimal": round(q1, 2),
        "q2_incumbent_optimal": round(q2, 2),
        "total_fleet": round(q1 + q2, 2),
        "equilibrium_price_eur": round(price, 2),
        "entrant_monthly_profit_eur": round((price - c1) * q1, 2),
        "incumbent_monthly_profit_eur": round((price - c2) * q2, 2),
    }


def regulated_profit(q1: float, q2: float, a: float, b: float, c1: float,
                     fleet_cap: int, discount_threshold: int) -> dict:
    """Entrant profit after the fleet cap and the 15% social-discount rule."""
    effective_q1 = min(q1, max(0.0, fleet_cap - q2))
    raw_price = max(0.0, a - b * (effective_q1 + q2))
    discount = effective_q1 > discount_threshold
    price = raw_price * (1 - SOCIAL_DISCOUNT) if discount else raw_price
    return {
        "effective_q1": round(effective_q1, 2),
        "cap_binding": (q1 + q2) > fleet_cap,
        "social_discount_triggered": discount,
        "effective_price_eur": round(price, 2),
        "adjusted_monthly_profit_eur": round((price - c1) * effective_q1, 2),
    }


# ---------------------------------------------------------------------------
# CrewAI tool wrappers (what the agents see)
# ---------------------------------------------------------------------------
@tool("cournot_equilibrium_solver")
def cournot_equilibrium_solver(a: float, b: float, c1: float, c2: float) -> dict:
    """
    ALWAYS call this to get Cournot-Nash fleet sizes; never compute them yourself.
    Returns exact equilibrium quantities (q1*, q2*), market price P* and monthly
    profits for an asymmetric duopoly with inverse demand P = a - b*(q1 + q2).
    Args: a = demand intercept, b = demand slope,
          c1 = VeloGrid (entrant) marginal cost, c2 = MetroMove (incumbent) marginal cost.
    """
    return cournot_equilibrium(a, b, c1, c2)


@tool("regulatory_and_retaliation_simulator")
def regulatory_and_retaliation_simulator(q1: float, q2: float, a: float, b: float, c1: float,
                                         fleet_cap: int, discount_threshold: int) -> dict:
    """
    Call this to audit a proposed VeloGrid fleet q1 against city rules. It applies:
      1) the municipal fleet cap (if q1 + q2 > fleet_cap, q1 is clipped to fleet_cap - q2);
      2) the mandatory 15% fare discount if VeloGrid's fleet exceeds discount_threshold.
    Returns the effective fleet, price and adjusted monthly profit.
    Call it several times with different q1 values to compare strategies
    (e.g. the unconstrained Nash q1 vs. q1 = discount_threshold).
    """
    return regulated_profit(q1, q2, a, b, c1, fleet_cap, discount_threshold)