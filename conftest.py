"""
Shared test set-up.
  * puts the project root on sys.path, so `import velogrid` works with `uv run pytest`
  * switches the Groq rate limiter and the retry sleeps off: tests never call the
    real API (they use the offline MockLLM or small fake LLMs) and must run fast
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    import velogrid.llm as llm
    monkeypatch.setattr(llm.LIMITER, "wait", lambda *a, **k: 0.0)
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    try:
        import velogrid.crew as crew
        monkeypatch.setattr(crew.time, "sleep", lambda s: None)
    except Exception:          # CrewAI not installed: CrewAI tests are skipped anyway
        pass


@pytest.fixture(autouse=True)
def tmp_outputs(tmp_path, monkeypatch):
    """Runs that save files write into a temporary folder, not into outputs/."""
    monkeypatch.chdir(tmp_path)
    yield