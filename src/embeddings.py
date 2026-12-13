"""Embedding factory — swap OpenAI <-> local ONNX <-> Ollama by changing .env only.

Why a "local" option: Groq offers fast chat inference but no embeddings API.
The local embedder runs all-MiniLM-L6-v2 through onnxruntime (already installed
as a ChromaDB dependency) — 384-dim vectors, no API key, no PyTorch download.
"""

from functools import lru_cache

from langchain_core.embeddings import Embeddings

from config import settings


class LocalOnnxEmbeddings(Embeddings):
    """Adapter so ChromaDB's built-in ONNX model works as a LangChain embedder.

    The model (~80 MB) is downloaded once on first use and cached by Chroma in
    ~/.cache/chroma/onnx_models.
    """

    def __init__(self) -> None:
        from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

        self._fn = ONNXMiniLM_L6_V2()

    def embed_documents(self, texts):
        return [[float(x) for x in vector] for vector in self._fn(list(texts))]

    def embed_query(self, text):
        return [float(x) for x in self._fn([text])[0]]


@lru_cache(maxsize=1)
def get_embeddings():
    settings.validate_embeddings()

    if settings.embedding_provider == "openai":
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(
            model=settings.openai_embedding_model,
            api_key=settings.openai_api_key,
        )

    if settings.embedding_provider == "local":
        return LocalOnnxEmbeddings()

    if settings.embedding_provider == "ollama":
        from langchain_ollama import OllamaEmbeddings

        return OllamaEmbeddings(
            model=settings.ollama_embedding_model,
            base_url=settings.ollama_base_url,
        )

    raise ValueError(
        f"Unknown EMBEDDING_PROVIDER: {settings.embedding_provider!r} "
        "(use 'openai', 'local' or 'ollama')"
    )
