"""Ingestion + retrieval tests using a deterministic FAKE embedder.

This exercises the real ChromaDB code path — chunk -> embed -> persist ->
similarity search — without needing an API key or a running Ollama server.

Run:  python -m unittest discover -s tests -v
"""

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain_core.embeddings import Embeddings

from src import vector_store as vector_store_module
from src.document_loader import load_and_chunk_from_dir
from src.vector_store import VectorStore


class BagOfCharsEmbeddings(Embeddings):
    """Cheap deterministic embedder: 64-dim character-frequency vector.

    Not semantically meaningful, but stable and dimensionally consistent —
    exactly what Chroma needs to prove the plumbing works.
    """

    DIM = 64

    def _embed(self, text: str):
        vec = [0.0] * self.DIM
        for ch in text.lower():
            vec[ord(ch) % self.DIM] += 1.0
        total = sum(vec) or 1.0
        return [v / total for v in vec]

    def embed_documents(self, texts):
        return [self._embed(t) for t in texts]

    def embed_query(self, text):
        return self._embed(text)


class TestIngestAndRetrieve(unittest.TestCase):
    def setUp(self):
        # ignore_cleanup_errors: on Windows, Chroma keeps data_level0.bin open,
        # so rmtree can fail. The directory lives in %TEMP% and is harmless.
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.tmp_dir = Path(self._tmp.name)
        self.fake_settings = SimpleNamespace(
            collection_name="test_collection",
            chroma_dir=self.tmp_dir,
            retrieval_k=2,
        )
        self._patches = [
            patch.object(vector_store_module, "get_embeddings", return_value=BagOfCharsEmbeddings()),
            patch.object(vector_store_module, "settings", self.fake_settings),
        ]
        for p in self._patches:
            p.start()
        self.store = VectorStore()

    def tearDown(self):
        for p in self._patches:
            p.stop()
        try:
            self._tmp.cleanup()
        except OSError:
            pass  # Chroma may still hold a handle on Windows; harmless.

    def test_empty_store_counts_zero(self):
        self.assertEqual(self.store.count(), 0)

    def test_ingest_persists_all_chunks(self):
        chunks = load_and_chunk_from_dir(
            Path(__file__).resolve().parents[1] / "data" / "documents"
        )
        self.assertGreater(len(chunks), 0)
        written = self.store.ingest(chunks)
        self.assertEqual(written, len(chunks))
        self.assertEqual(self.store.count(), len(chunks))

    def test_retrieve_returns_requested_number(self):
        chunks = load_and_chunk_from_dir(
            Path(__file__).resolve().parents[1] / "data" / "documents"
        )
        self.store.ingest(chunks)
        results = self.store.retrieve("What is Corrective RAG?", k=2)
        self.assertEqual(len(results), 2)
        self.assertTrue(all(isinstance(d.page_content, str) for d in results))

    def test_stats_reports_chunks_and_documents(self):
        chunks = load_and_chunk_from_dir(
            Path(__file__).resolve().parents[1] / "data" / "documents"
        )
        self.store.ingest(chunks)
        chunk_count, document_count = self.store.stats()
        self.assertEqual(chunk_count, len(chunks))
        self.assertEqual(document_count, 1)

    def test_reingest_replaces_instead_of_duplicating(self):
        """Deleting before insert is what makes `--ingest` idempotent."""
        chunks = load_and_chunk_from_dir(
            Path(__file__).resolve().parents[1] / "data" / "documents"
        )
        self.store.ingest(chunks)
        first = self.store.count()
        self.store.ingest(chunks)
        self.assertEqual(self.store.count(), first)  # no duplicate accumulation


if __name__ == "__main__":
    unittest.main()
