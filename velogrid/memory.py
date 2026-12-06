"""
Phase 5.1 - VeloGrid's memory: what it decided and what happened.

Every round produces ONE record with three parts:
  * PLAN     - what VeloGrid decided (fleet per zone), what profit it expected,
               and why (rationale; written by the LLM from Phase 5.3 on)
  * OUTCOME  - what actually happened (profit, PAER, riders, bad rides, guardrail...)
  * LESSON   - what VeloGrid learned (written in the Reflect step, Phase 5.2)

The memory is used in the RECALL step of the agentic loop:
recall() turns the last k rounds into a SHORT text for the LLM prompt (the Groq
free tier limits input tokens, so the summary is kept compact on purpose), and
lessons() returns the most recent lessons.

The whole memory is also saved as memory.json in the run folder, so every
decision can be audited afterwards (useful for the report and the AI log).
"""
import json
from pathlib import Path

from pydantic import BaseModel, Field

from velogrid.config import CENTRAL_ZONES, PRIORITY_ZONES


class RoundMemory(BaseModel):
    """One round in VeloGrid's memory (a typed record, like the class Pydantic contracts)."""
    round: int
    # PLAN
    fleet_by_zone: dict[str, float]
    fleet_total: float
    expected_profit: float | None = Field(None, description="profit VeloGrid expected (EUR)")
    rationale: str = ""
    # OUTCOME
    realised_profit: float | None = None
    paer: float | None = None
    riding_priority_pct: float | None = None
    bad_rides: int | None = None
    discount: bool | None = None
    guardrail_triggered: bool | None = None
    equity_cost_eur: float | None = None
    rival_fleet_total: float | None = None
    # LESSON
    lesson: str = ""

    @property
    def profit_error_pct(self) -> float | None:
        """How wrong the expectation was: (realised - expected) / expected, in %."""
        if self.expected_profit and self.realised_profit is not None:
            return 100 * (self.realised_profit - self.expected_profit) / self.expected_profit
        return None


class AgentMemory:
    """Ordered list of RoundMemory records plus helpers to recall them."""

    def __init__(self):
        self.records: list[RoundMemory] = []

    # ---- writing --------------------------------------------------------------
    def add_plan(self, round_: int, fleet_by_zone: dict, expected_profit: float | None,
                 rationale: str = "") -> None:
        self.records.append(RoundMemory(
            round=round_, fleet_by_zone={z: round(q, 2) for z, q in fleet_by_zone.items()},
            fleet_total=round(sum(fleet_by_zone.values()), 2),
            expected_profit=None if expected_profit is None else round(expected_profit, 2),
            rationale=rationale))

    def add_outcome(self, round_: int, **outcome) -> None:
        rec = self.get(round_)
        for key, value in outcome.items():
            setattr(rec, key, value)

    def add_lesson(self, round_: int, lesson: str) -> None:
        self.get(round_).lesson = lesson

    def get(self, round_: int) -> RoundMemory:
        for rec in reversed(self.records):
            if rec.round == round_:
                return rec
        raise KeyError(f"No memory for round {round_}")

    # ---- reading (RECALL step) --------------------------------------------------
    def recall(self, k: int = 3) -> str:
        """The last k rounds as a compact text for the LLM prompt."""
        if not self.records:
            return "No previous rounds: this is the first decision."
        lines = []
        for r in self.records[-k:]:
            prio = sum(r.fleet_by_zone.get(z, 0) for z in PRIORITY_ZONES)
            cent = sum(r.fleet_by_zone.get(z, 0) for z in CENTRAL_ZONES)
            err = r.profit_error_pct
            lines.append(
                f"Round {r.round}: fleet {r.fleet_total:.0f} (priority zones {prio:.0f}, "
                f"central {cent:.0f}) | expected profit "
                f"{'n/a' if r.expected_profit is None else f'{r.expected_profit:,.0f}'} | "
                f"realised {'n/a' if r.realised_profit is None else f'{r.realised_profit:,.0f}'}"
                f"{'' if err is None else f' ({err:+.1f}%)'} | PAER "
                f"{'n/a' if r.paer is None else f'{r.paer:.2f}'} | riding in priority zones "
                f"{'n/a' if r.riding_priority_pct is None else f'{r.riding_priority_pct:.0f}%'} | "
                f"bad rides {r.bad_rides} | discount {'yes' if r.discount else 'no'} | "
                f"guardrail {'TRIGGERED' if r.guardrail_triggered else 'no'}")
        return "\n".join(lines)

    def lessons(self, n: int = 3) -> str:
        """The n most recent lessons (Reflect step output)."""
        found = [f"Round {r.round}: {r.lesson}" for r in self.records if r.lesson][-n:]
        return "\n".join(found) if found else "No lessons yet."

    def best_round(self) -> RoundMemory | None:
        done = [r for r in self.records if r.realised_profit is not None]
        return max(done, key=lambda r: r.realised_profit) if done else None

    # ---- saving -----------------------------------------------------------------
    def to_json(self, path: str | Path) -> None:
        data = [{**r.model_dump(), "profit_error_pct": r.profit_error_pct} for r in self.records]
        Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")