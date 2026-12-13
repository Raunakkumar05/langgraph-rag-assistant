"""LLM factory — swap OpenAI <-> Groq <-> Ollama by changing .env only."""

from functools import lru_cache

from config import settings


@lru_cache(maxsize=1)
def get_llm():
    settings.validate_llm()

    if settings.llm_provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=settings.openai_llm_model,
            api_key=settings.openai_api_key,
            temperature=0,
        )

    if settings.llm_provider == "groq":
        from langchain_groq import ChatGroq

        return ChatGroq(
            model=settings.groq_llm_model,
            api_key=settings.groq_api_key,
            temperature=0,
        )

    if settings.llm_provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=settings.ollama_llm_model,
            base_url=settings.ollama_base_url,
            temperature=0,
        )

    raise ValueError(
        f"Unknown LLM_PROVIDER: {settings.llm_provider!r} (use 'openai', 'groq' or 'ollama')"
    )
