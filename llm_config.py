import os
from dotenv import load_dotenv
from crewai import LLM

load_dotenv()


def get_crew_llm(temperature: float = 0.2) -> LLM:
    """Cria o LLM a partir das variáveis do ficheiro .env."""
    raw_model = os.getenv("LLM_MODEL", "gemma4:e4b")
    base_url = os.getenv("LLM_BASE_URL", "http://localhost:11434/v1")
    api_key = os.getenv("LLM_API_KEY", "ollama")

    model_id = raw_model if raw_model.startswith("openai/") else f"openai/{raw_model}"
    return LLM(model=model_id, base_url=base_url, api_key=api_key, temperature=temperature)