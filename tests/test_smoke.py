"""Smoke tests that need NO API key and NO network.

Run:  python -m unittest discover -s tests -v
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain_core.documents import Document

from src.document_loader import split_documents
from src.nodes import heuristic_relevant


class TestChunking(unittest.TestCase):
    def test_long_document_is_split_with_metadata(self):
        doc = Document(page_content="word " * 800, metadata={"source": "t.txt"})
        chunks = split_documents([doc])
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(c.metadata["source"] == "t.txt" for c in chunks))
        self.assertTrue(all(len(c.page_content) <= 1200 for c in chunks))

    def test_short_document_stays_one_chunk(self):
        chunks = split_documents([Document(page_content="Short text.")])
        self.assertEqual(len(chunks), 1)


class TestHeuristicGrader(unittest.TestCase):
    def test_relevant_document(self):
        self.assertTrue(
            heuristic_relevant(
                "What is Corrective RAG?",
                "Corrective RAG grades retrieved documents for relevance first.",
            )
        )

    def test_irrelevant_document(self):
        self.assertFalse(
            heuristic_relevant(
                "What is Corrective RAG?",
                "The weather today is sunny with a high of thirty degrees.",
            )
        )


class TestGraphBuilds(unittest.TestCase):
    def test_graph_compiles_without_calling_llm(self):
        # Building the graph must not require API keys or a running LLM.
        from src.graph import build_graph

        class FakeStore:
            def retrieve(self, question, k=None):
                return [Document(page_content="x", metadata={"source": "t"})]

        graph = build_graph(FakeStore())
        node_names = set(graph.get_graph().nodes.keys())
        for expected in ("retrieve", "grade_documents", "generate",
                         "check_hallucination", "check_answer"):
            self.assertIn(expected, node_names)


if __name__ == "__main__":
    unittest.main()
