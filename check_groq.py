"""
Check that the LLM connection in .env works (one short call to Groq).

  uv run python check_groq.py

Expected: a one-sentence answer. If you see an authentication error, check LLM_API_KEY
in .env; if you see a model error, check LLM_MODEL.
"""
from velogrid.llm import get_llm

if __name__ == "__main__":
    llm = get_llm(max_tokens=80)
    print(llm.call([{"role": "user",
                     "content": "In one sentence: what is a Nash equilibrium in a Cournot duopoly?"}]))