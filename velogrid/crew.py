"""
Phase 5.3 - The Strategist as a CrewAI agent with Pydantic contracts.

Until 5.2 the agentic loop called the LLM directly (llm.call) and validated the JSON
ourselves. Here the same PLAN and REFLECT steps run through CrewAI, as in the class
pipeline ("4 LLM Pipeline/crew_pipeline.py"):

    Agent  "VeloGrid Strategist"  (role / goal / backstory, no free tools)
    Task   "plan"     -> output_pydantic = FleetDecision
    Task   "reflect"  -> output_pydantic = Reflection
    Crew   one agent + one task, Process.sequential, kickoff() once per step

Design choices (see report / AI log):
  * The tools (option menu, service risk, outcome numbers) are run BY PYTHON before the
    task and their results are written into the task description. The agent gets no
    callable tools: with the small Groq model, free tool calling produced invented
    tool names (F2) and every tool round-trip costs another call against the
    1,000 output-tokens/minute limit. One kickoff = one LLM call.
  * CrewAI parses the answer into the Pydantic schema (output_pydantic) with a LOCAL
    converter (no hidden repair calls to the LLM). If that fails, the whole step is
    retried under our rate limiter with a correction note; after the retries the caller
    falls back to the profit rule.
  * Every kickoff is logged with CrewAI's own token counts (usage_metrics), so the
    multi-run analysis (Phase 7) can report JSON validity and token use per call.
"""
import os
import time
from typing import Any

os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")   # no "share trace?" prompt
os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")

from crewai import Agent, Crew, Process, Task               # noqa: E402
from crewai.llms.base_llm import BaseLLM                    # noqa: E402
from crewai.utilities.converter import Converter, ConverterError  # noqa: E402
from pydantic import BaseModel, ValidationError             # noqa: E402

import logging                                              # noqa: E402
logging.getLogger("crewai.llms.base_llm").setLevel(logging.ERROR)   # token-estimate warnings

from velogrid.llm import LIMITER, MockLLM, extract_json     # noqa: E402

CREW_OVERHEAD_TOKENS = 350    # CrewAI adds role/goal/backstory + format instructions


class TextModeLLM(BaseLLM):
    """
    Thin wrapper around the real Groq LLM. CrewAI, when a task has output_pydantic and
    the agent has no tools, asks the provider for "structured outputs" (strict
    json_schema). That mode is not guaranteed for every Groq model and would turn every
    round into an error and a fallback. The wrapper always makes the plain text call
    that already worked in 5.2; CrewAI still adds the JSON schema to the prompt and
    output_pydantic still validates the answer (through LocalConverter).
    """
    inner: Any = None

    def __init__(self, inner, **kwargs):
        super().__init__(model=getattr(inner, "model", "llm"), inner=inner, **kwargs)

    def call(self, messages, tools=None, callbacks=None, available_functions=None,
             from_task=None, from_agent=None, response_model=None):
        return self.inner.call(messages, callbacks=callbacks, from_task=from_task,
                               from_agent=from_agent)

    def get_token_usage_summary(self):
        return self.inner.get_token_usage_summary()

    def supports_function_calling(self) -> bool:
        return False

    def supports_stop_words(self) -> bool:
        return False

    def get_context_window_size(self) -> int:
        return 32000


class LocalConverter(Converter):
    """
    Turns the agent's text into the Pydantic schema WITHOUT calling the LLM again.
    CrewAI's default Converter asks the LLM up to 3 more times to repair a bad answer;
    on the Groq free tier those hidden calls bypass our rate limiter (one bad answer
    became 4 calls in the offline test). We repair locally instead and, if that fails,
    let crew_json retry the whole step under the rate limiter.
    """

    def to_pydantic(self, current_attempt: int = 1):
        try:
            return self.model(**extract_json(self.text))
        except Exception as e:
            raise ConverterError(f"local conversion failed: {e}") from e

    async def ato_pydantic(self, current_attempt: int = 1):
        return self.to_pydantic(current_attempt)


def make_agent(llm, role: str, goal: str, backstory: str) -> Agent:
    """A CrewAI agent with no free tools (tool results are given in the task)."""
    if not isinstance(llm, (CrewMockLLM, TextModeLLM)):    # real LLM -> plain text calls
        llm = TextModeLLM(llm)
    return Agent(role=role, goal=goal, backstory=backstory, llm=llm, tools=[],
                 allow_delegation=False, max_iter=1, verbose=False)


def make_strategist(llm) -> Agent:
    """The VeloGrid Strategist agent (one per run)."""
    return make_agent(
        llm, role="VeloGrid Strategist",
        goal="Maximise VeloGrid's profit over the whole season without losing customers",
        backstory=("You run fleet strategy for VeloGrid, an e-scooter operator in Porto. "
                   "You never do arithmetic: every number you use comes from the tool "
                   "tables in the task. You answer only with the requested JSON."))


def _usage(agent) -> dict:
    """Tokens used so far by the agent's LLM (CrewAI counts them cumulatively)."""
    try:
        u = agent.llm.get_token_usage_summary()
        return {"prompt": u.prompt_tokens, "completion": u.completion_tokens,
                "requests": u.successful_requests}
    except Exception:
        return {"prompt": 0, "completion": 0, "requests": 0}


def crew_json(agent: Agent, system: str, user: str, schema: type[BaseModel],
              expected: str, max_tokens: int = 400, retries: int = 2,
              log: list | None = None):
    """
    Run one Task for `agent` through a one-task Crew and return a validated `schema`
    object, or None if every attempt fails (the caller then uses the safety net).
    `system` holds the step instructions, `user` the observations and tool tables.
    """
    note = ""
    for attempt in range(1, retries + 2):
        description = f"{system}\n\n{user}{note}"
        in_tokens = int((len(description) // 4 + CREW_OVERHEAD_TOKENS) * 1.4)  # real/est ~1.35 (Groq log)
        mock = isinstance(agent.llm, CrewMockLLM)
        waited = 0.0 if mock else LIMITER.wait(in_tokens, max_tokens)
        entry = {"schema": schema.__name__, "backend": "crewai", "attempt": attempt,
                 "input_tokens_est": in_tokens, "waited_s": round(waited, 1)}
        t0 = time.time()
        before = _usage(agent)
        try:
            task = Task(description=description, expected_output=expected,
                        agent=agent, output_pydantic=schema,
                        converter_cls=LocalConverter)
            crew = Crew(agents=[agent], tasks=[task], process=Process.sequential,
                        verbose=False, max_rpm=20)
            out = crew.kickoff()
            entry["seconds"] = round(time.time() - t0, 1)
            entry["raw"] = (out.raw or "")[:1500]
            after = _usage(agent)
            entry["tokens"] = {k: after[k] - before[k] for k in after}
            obj = out.pydantic
            entry["parsed_by"] = "crewai"
            if not isinstance(obj, schema):              # CrewAI could not parse it
                obj = schema(**extract_json(out.raw or ""))
                entry["parsed_by"] = "own extractor"
            entry["valid"] = True
            if log is not None:
                log.append(entry)
            return obj
        except (ValueError, ValidationError) as e:       # bad JSON / out of range
            entry.update(valid=False, error=str(e)[:300])
            note = (f"\n\nYOUR PREVIOUS ANSWER WAS NOT VALID ({str(e)[:200]}). "
                    f"Reply with ONLY one JSON object matching the schema.")
        except Exception as e:                           # network, 429, CrewAI errors
            entry.update(valid=False, error=f"{type(e).__name__}: {str(e)[:300]}")
            time.sleep(20 if "429" in str(e) or "rate" in str(e).lower() else 5)
        if log is not None:
            log.append(entry)
    return None


class CrewMockLLM(BaseLLM):
    """
    Offline LLM that CrewAI accepts (subclass of CrewAI's BaseLLM). It answers with
    the same rules as MockLLM, so the CrewAI path can be tested without a key.
    """

    def __init__(self, **kwargs):
        super().__init__(model="mock-strategist", **kwargs)

    def call(self, messages, tools=None, callbacks=None, available_functions=None,
             from_task=None, from_agent=None, response_model=None):
        if isinstance(messages, str):
            messages = [{"role": "user", "content": messages}]
        text = "\n".join(str(m.get("content", "")) for m in messages)
        return MockLLM().call([{"role": "user", "content": text}])

    def supports_function_calling(self) -> bool:
        return False

    def supports_stop_words(self) -> bool:
        return False

    def get_context_window_size(self) -> int:
        return 32000