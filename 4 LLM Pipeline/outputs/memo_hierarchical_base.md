# Board Entry Advisory Memo — VeloGrid Market Entry

**To:** Board of Directors, VeloGrid
**From:** Crew Manager
**Re:** Entry Decision — Cournot Duopoly vs. MetroMove (City Ordinance 2026-14)
**Date:** [Current]

---

## Decision: **CONDITIONAL GO**

Entry is financially attractive, but **only if** VeloGrid caps its fleet at **750 units** to avoid the mandatory 15% fare discount.

---

## Optimal Fleet Target: **750 units**

The unconstrained Cournot-Nash equilibrium (q1 = 766.67) is **not** the correct operating point. City Ordinance 2026-14 imposes a strict-inequality 15% fare discount on any operator deploying **more than 750** vehicles. The simulator confirms a **cliff-edge penalty**:

| Scenario | q1 | q2 | Price (€) | Monthly Profit (€) |
|---|---|---|---|---|
| Unconstrained Nash | 766.67 | 566.67 | 62.33 (discounted) | 20,955.43 |
| **Threshold-aware (recommended)** | **750** | 566.67 | **74.17** | **29,374.88** |
| Boundary check (q1 = 751) | 751 | 566.67 | 63.00 (discounted) | 21,027.27 |

Deploying just **one vehicle beyond 750** destroys ≈ **€8,348/month** in profit (−28.4%). At q1 = 750, VeloGrid captures essentially the full Nash profit (€29,374.88 vs. €29,388.89 pre-audit) **without** triggering the discount. Combined fleet (1,316.67) remains below the 1,400 municipal cap.

---

## Key Risks

1. **Regulatory cliff-edge (HIGH):** The 750-unit threshold is a hard binary. Any operational drift, fleet expansion, or miscount above 750 triggers an immediate 15% fare cut. Recommend a **hard internal cap at 745** as a safety buffer.
2. **Incumbent best-response (MEDIUM):** If MetroMove re-optimizes to q1 = 750, its best response rises to q2 = 583.33, compressing VeloGrid's margin. Ongoing monitoring of MetroMove's fleet is required.
3. **Cap headroom (LOW):** Combined fleet (1,316.67) leaves only ~83 units of headroom under the 1,400 cap. Coordinated expansion by either firm could bind the cap.
4. **Demand/cost assumption risk (MEDIUM):** Profit projections assume P = 140 − 0.05(q1+q2), c1 = 35, c2 = 45. Material shifts in demand intercept, slope, or cost structure would alter the optimal fleet.

---

## Conditions for GO

- Fleet deployment **strictly ≤ 750 units** (recommend 745 buffer).
- Real-time fleet-count monitoring with automated alert at 748.
- Quarterly re-run of the Cournot model against updated demand/cost data.
- Legal sign-off confirming the strict-inequality interpretation of Ordinance 2026-14.

**Bottom line:** Enter at 750 units. Do not exceed 750. The economics are strong (≈€29.4K/month) only on the correct side of the regulatory threshold.

---
*Word count: ~390*