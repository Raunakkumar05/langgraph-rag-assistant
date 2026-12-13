"""ChromaDB wrapper: persistent local vector store.

Ingestion = load -> chunk -> embed -> store.
Retrieval = embed the question -> nearest neighbours by cosine similarity.
"""

from typing import List, Optional

from langchain_chroma import Chroma
from langchain_core.documents import Document

from config import settings
from src.embeddings import get_embeddings


class VectorStore:
    def __init__(self) -> None:
        self._store: Optional[Chroma] = None

    def _get_store(self) -> Chroma:
        if self._store is None:
            self._store = Chroma(
                collection_name=settings.collection_name,
                embedding_function=get_embeddings(),
                persist_directory=str(settings.chroma_dir),
            )
        return self._store

    def ingest(self, documents: List[Document]) -> int:
        """Replace the collection contents with freshly chunked documents."""
        store = self._get_store()
        try:
            existing = store.get()
            if existing["ids"]:
                store.delete(ids=existing["ids"])
        except Exception:
            pass  # empty / new collection — nothing to delete
        store.add_documents(documents)
        return len(documents)

    def count(self) -> int:
        # Deliberately NOT wrapped in try/except: a misconfigured provider
        # should surface a clear error to the CLI/UI, not masquerade as "0 docs".
        return len(self._get_store().get()["ids"])

    def stats(self) -> tuple[int, int]:
        """Return (chunk_count, document_count) for the current collection."""
        data = self._get_store().get()
        chunk_count = len(data.get("ids") or [])
        sources = {
            metadata.get("source")
            for metadata in (data.get("metadatas") or [])
            if metadata and metadata.get("source")
        }
        return chunk_count, len(sources)

    def retrieve(self, question: str, k: Optional[int] = None) -> List[Document]:
        """Return the k most similar chunks for a question."""
        return self._get_store().similarity_search(question, k=k or settings.retrieval_k)
