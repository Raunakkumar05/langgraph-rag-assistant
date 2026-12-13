"""Central configuration. Everything is read from environment / .env file."""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


def _env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


@dataclass(frozen=True)
class Settings:
    # Providers: "openai", "groq" or "ollama"
    llm_provider: str = _env("LLM_PROVIDER", "openai").lower()
    # Providers: "openai", "local" (free ONNX model, no key) or "ollama"
    embedding_provider: str = _env("EMBEDDING_PROVIDER", "openai").lower()

    openai_api_key: str = _env("OPENAI_API_KEY")
    openai_llm_model: str = _env("OPENAI_LLM_MODEL", "gpt-4o-mini")
    openai_embedding_model: str = _env("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")

    # Groq: fast free-tier inference (keys start with "gsk_"). No embeddings API.
    groq_api_key: str = _env("GROQ_API_KEY")
    groq_llm_model: str = _env("GROQ_LLM_MODEL", "openai/gpt-oss-120b")

    ollama_llm_model: str = _env("OLLAMA_LLM_MODEL", "llama3.2")
    ollama_embedding_model: str = _env("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text")
    ollama_base_url: str = _env("OLLAMA_BASE_URL", "http://localhost:11434")

    tavily_api_key: str = _env("TAVILY_API_KEY")

    # RAG / storage settings
    documents_dir: Path = BASE_DIR / "data" / "documents"
    chroma_dir: Path = BASE_DIR / "chroma_db"
    collection_name: str = "rag_documents"
    chunk_size: int = 1000
    chunk_overlap: int = 200
    retrieval_k: int = 4
    max_generation_attempts: int = 2

    def validate_llm(self) -> None:
        if self.llm_provider == "openai" and not self.openai_api_key:
            raise RuntimeError(
                "OPENAI_API_KEY is not set. Add it to .env, or set "
                "LLM_PROVIDER=groq with GROQ_API_KEY, or LLM_PROVIDER=ollama."
            )
        if self.llm_provider == "groq" and not self.groq_api_key:
            raise RuntimeError(
                "GROQ_API_KEY is not set. Add it to .env "
                "(Groq keys start with 'gsk_'), or switch LLM_PROVIDER."
            )

    def validate_embeddings(self) -> None:
        if self.embedding_provider == "openai" and not self.openai_api_key:
            raise RuntimeError(
                "EMBEDDING_PROVIDER=openai needs OPENAI_API_KEY. If you only have a "
                "Groq key, set EMBEDDING_PROVIDER=local (free, runs on your machine)."
            )


settings = Settings()
