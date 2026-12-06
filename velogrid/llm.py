"""
Phase 5.2 - Talking to the LLM safely (Groq free tier) and getting typed answers.

  * get_llm(...)        - the Groq/Ollama model from .env (same idea as llm_config.py)
  * RateLimiter         - waits when needed so we never exceed the Groq free-tier
                          limits (about 1,000 output and 7,000 input tokens per minute)
  * ask_json(...)       - sends a prompt, extracts the JSON answer and validates it
                          against a Pydantic schema; retries on errors; returns None
                          if the answer is still invalid (the caller then falls back)
  * MockLLM             - a fake LLM that answers in the right format, for testing
                          the whole loop offline and in pytest (no key, no cost)
"""
import json
import os
import re
import time
from collections import deque

from dotenv import load_dotenv
from pydantic import BaseModel, ValidationError

load_dotenv()

OUTPUT_TOKENS_PER_MIN = 900     # Groq free tier: 1,000 (keep a margin)
INPUT_TOKENS_PER_MIN = 6000     # Groq free tier: 7,000 (keep a margin)


def get_llm(temperature: float = 0.3, max_tokens: int = 400):
    """LLM configured from .env (LLM_MODEL, LLM_BASE_URL, LLM_API_KEY)."""
    from crewai import LLM
    raw = os.getenv("LLM_MODEL", "qwen/qwen3.8-27b")
    model = raw if raw.startswith("openai/") else f"openai/{raw}"
    return LLM(model=model, base_url=os.getenv("LLM_BASE_URL"), api_key=os.getenv("LLM_API_KEY"),
               temperature=temperature, max_tokens=max_tokens)


class RateLimiter:
    """Keeps the tokens sent in any 60-second window under the free-tier limits."""

    def __init__(self):
        self.calls: deque = deque()   # (time, input_tokens, output_tokens_requested)

    def wait(self, input_tokens: int, output_tokens: int) -> float:
        waited = 0.0
        while True:
            now = time.time()
            while self.calls and now - self.calls[0][0] > 60:
                self.calls.popleft()
            used_in = sum(c[1] for c in self.calls)
            used_out = sum(c[2] for c in self.calls)
            if (used_in + input_tokens <= INPUT_TOKENS_PER_MIN
                    and used_out + output_tokens <= OUTPUT_TOKENS_PER_MIN) or not self.calls:
                self.calls.append((now, input_tokens, output_tokens))
                return waited
            pause = 61 - (now - self.calls[0][0])
            time.sleep(max(1.0, pause))
            waited += max(1.0, pause)


LIMITER = RateLimiter()


def extract_json(text: str) -> dict:
    """Take the first {...} block from the answer (handles ```json fences and extra text)."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)   # some models "think" aloud
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("no JSON object in the answer")
    return json.loads(text[start:end + 1])


def ask_json(llm, system: str, user: str, schema: type[BaseModel],
             max_tokens: int = 400, retries: int = 2, log: list | None = None):
    """
    Ask the LLM and return a validated `schema` object, or None if it keeps failing.
    Every attempt is appended to `log` (for the AI log and the multi-run analysis).
    """
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    for attempt in range(1, retries + 2):
        in_tokens = (len(system) + len(user)) // 4
        waited = 0.0 if isinstance(llm, MockLLM) else LIMITER.wait(in_tokens, max_tokens)
        t0 = time.time()
        entry = {"schema": schema.__name__, "attempt": attempt, "input_tokens_est": in_tokens,
                 "waited_s": round(waited, 1)}
        try:
            text = llm.call(messages)
            entry["seconds"] = round(time.time() - t0, 1)
            entry["raw"] = text[:1500]
            obj = schema(**extract_json(text))
            entry["valid"] = True
            if log is not None:
                log.append(entry)
            return obj
        except (ValueError, ValidationError, json.JSONDecodeError) as e:
            entry.update(valid=False, error=str(e)[:300])
            # tell the model what was wrong and try again
            messages.append({"role": "user", "content":
                             f"Your answer was not valid ({str(e)[:200]}). "
                             f"Reply with ONLY one JSON object matching the schema."})
        except Exception as e:                        # network, 429 rate limit, ...
            entry.update(valid=False, error=str(e)[:300])
            time.sleep(20 if "429" in str(e) or "rate" in str(e).lower() else 5)
        if log is not None:
            log.append(entry)
    return None


class MockLLM:
    """
    Offline stand-in for the real LLM: reads the prompt and answers with valid JSON.
    Strategy: keep 750 scooters and follow the 'adjust_next' intention of the last
    lesson. It lets us test the whole agentic loop without a key or network.
    """

    def call(self, messages) -> str:
        user = messages[-1]["content"] if isinstance(messages, list) else str(messages)
        if "CITY AUDIT" in user:                       # Phase 6.1 regulator review
            weak = re.search(r"coverage: (WARNING|OK)", user)
            same = re.search(r"riders in priority zones: plan ([\d.]+)% vs profit rule ([\d.]+)%", user)
            supported = "unclear" if not same else ("no" if same.group(1) == same.group(2) else "yes")
            return json.dumps({
                "summary": "No market-power or below-cost findings; coverage "
                           + ("below the threshold." if weak and weak.group(1) == "WARNING" else "adequate."),
                "claim_tested": "The Strategist's rationale for this round.",
                "claim_supported": supported,
                "challenge": "The profit rule kept the same riders, so the shift did not cause the retention."
                             if supported == "no" else "No contradiction with the counterfactual.",
                "recommendation": "restore_priority_coverage" if weak and weak.group(1) == "WARNING"
                                  else "no_action",
                "escalate_to_partner": False})
        if "EXECUTIVE BRIEF REQUEST" in user:           # Phase 6.2 Managing Partner
            num = lambda k: float(re.search(k + r"\)?: (-?[\d.]+)", user).group(1))
            fired = "rule fired: YES" in user
            return json.dumps({
                "decision": "approve_with_correction" if fired else "approve",
                "primary_sdgs": ["SDG 10", "SDG 11"],
                "sdg_justification": "Priority zones must keep fair access to scooters; the cost is small.",
                "paer_value": num(r"\(paer_value"), "paer_after": num(r"\(paer_after"),
                "equity_cost_eur": num(r"\(equity_cost_eur"),
                "response_to_regulator": "Coverage has been restored to the threshold.",
                "message_to_strategist": "Choose an option whose PAER is at least the threshold."})
        if "REFLECT" in user:
            bad = "bad rides" in user and re.search(r"bad rides (\d+)", user)
            many = bad and int(bad.group(1)) > 30
            return json.dumps({
                "assessment": "bad" if many else "good",
                "cause": "Many riders in priority zones had long waits." if many
                         else "Plan close to expectations; service stable.",
                "lesson": "Under-serving priority zones loses riders and future demand."
                          if many else "Keeping 750 scooters spread by demand works.",
                "adjust_next": "more_priority" if many else "keep"})
        shift = 20 if "more_priority" in user.split("LAST INTENTION")[-1][:80] else 0
        return ("```json\n" + json.dumps({
            "total_fleet": 750, "priority_shift_pct": shift,
            "rationale": "Stay at 750 to avoid the discount; follow last lesson.",
            "expected_risk": "MetroMove may react."}) + "\n```")