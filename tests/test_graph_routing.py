"""End-to-end graph tests with a FAKE LLM — no API key, no network.

These tests pin down the *routing logic* of the LangGraph workflow: does the
graph retry when hallucination is detected? Does it fall back to web search when
documents are irrelevant? Does it answer from general knowledge when nothing
usable is retrieved, and skip the groundedness check in that case?

Run:  python -m unittest discover -s tests -v
"""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain_core.documents import Document

from src import nodes
from src.graph import ask_question


class FakeLLM:
    """Answers yes/no grading prompts from flags, and 'generates' a canned text."""

    def __init__(self, document_relevant=True, grounded=True, useful=True, refuse=False):
        self.document_relevant = document_relevant
        self.grounded = grounded
        self.useful = useful
        self.refuse = refuse
        self.generate_calls = 0

    def invoke(self, prompt: str):
        lower = prompt.lower()
        if "is this document relevant" in lower:
            answer = "yes" if self.document_relevant else "no"
        elif "is the following answer grounded" in lower:
            answer = "yes" if self.grounded else "no"
        elif "is the following answer useful" in lower:
            answer = "yes" if self.useful else "no"
        else:
            self.generate_calls += 1
            if self.refuse:
                answer = "I don't have enough information in the provided documents to answer this."
            else:
                answer = f"Canned answer #{self.generate_calls}"
        return SimpleNamespace(content=answer)


class FakeStore:
    def __init__(self, docs):
        self.docs = docs

    def retrieve(self, question, k=None):
        return self.docs


def run_with(llm, store, question="What is CRAG?", tavily_key=""):
    fake_settings = SimpleNamespace(
        tavily_api_key=tavily_key,
        max_generation_attempts=2,
        retrieval_k=4,
    )
    with patch.object(nodes, "get_llm", return_value=llm), \
         patch.object(nodes, "settings", fake_settings):
        return ask_question(store, question)


DOC = Document(page_content="Corrective RAG grades documents.", metadata={"source": "a.md"})


class TestHappyPath(unittest.TestCase):
    def test_relevant_grounded_useful_answers_once(self):
        llm = FakeLLM()
        result = run_with(llm, FakeStore([DOC]))

        self.assertEqual(result["generation"], "Canned answer #1")
        self.assertEqual(llm.generate_calls, 1)  # no wasteful retries
        self.assertEqual(result["relevance_grade"], "relevant")
        self.assertEqual(result["hallucination_grade"], "grounded")
        self.assertEqual(result["answer_grade"], "useful")
        self.assertEqual(result["answer_source"], "documents")
        self.assertNotIn("general knowledge", result["generation"].lower())

    def test_steps_trace_every_node(self):
        result = run_with(FakeLLM(), FakeStore([DOC]))
        joined = " | ".join(result["steps"])
        for node in ("retrieve", "grade_documents", "generate",
                     "check_hallucination", "check_answer"):
            self.assertIn(node, joined)


class TestCorrectiveFallback(unittest.TestCase):
    def test_irrelevant_docs_trigger_web_search_branch(self):
        llm = FakeLLM(document_relevant=False)
        result = run_with(llm, FakeStore([DOC]))

        steps = " | ".join(result["steps"])
        self.assertIn("no relevant chunks", steps)
        self.assertIn("web_search", steps)
        self.assertEqual(result["relevance_grade"], "not_relevant")
        # Still produces an answer so the user is never left empty-handed.
        self.assertTrue(result["generation"])


class TestGeneralKnowledgeFallback(unittest.TestCase):
    def test_no_relevant_docs_answers_from_general_knowledge(self):
        llm = FakeLLM(document_relevant=False)
        result = run_with(llm, FakeStore([DOC]))

        self.assertEqual(result["answer_source"], "general_knowledge")
        self.assertIn("not found in your indexed documents", result["generation"].lower())
        self.assertEqual(llm.generate_calls, 1)
        steps = " | ".join(result["steps"])
        self.assertIn("general knowledge", steps)
        # There is no context to ground, so the groundedness check is skipped.
        self.assertNotIn("check_hallucination", steps)

    def test_general_answer_skips_grounding_retry(self):
        # grounded=False would cause a retry if the hallucination check ran.
        llm = FakeLLM(document_relevant=False, grounded=False)
        result = run_with(llm, FakeStore([DOC]))

        self.assertEqual(result["hallucination_grade"], "")
        self.assertEqual(llm.generate_calls, 1)


class TestRetryLogic(unittest.TestCase):
    def test_hallucination_triggers_exactly_one_regeneration(self):
        llm = FakeLLM(grounded=False)
        result = run_with(llm, FakeStore([DOC]))

        self.assertEqual(llm.generate_calls, 2)  # capped by max_generation_attempts
        self.assertEqual(result["attempts"], 2)
        self.assertEqual(result["hallucination_grade"], "not_grounded")
        # Graph must terminate, not loop forever.
        self.assertEqual(result["generation"], "Canned answer #2")

    def test_unuseful_answer_also_retries(self):
        llm = FakeLLM(useful=False)
        result = run_with(llm, FakeStore([DOC]))

        self.assertEqual(llm.generate_calls, 2)
        self.assertEqual(result["answer_grade"], "not_useful")

    def test_retry_prompt_is_stricter(self):
        """The second generation prompt must contain the anti-hallucination warning."""
        prompts_seen = []

        class RecordingLLM(FakeLLM):
            def invoke(self, prompt):
                prompts_seen.append(prompt)
                return super().invoke(prompt)

        run_with(RecordingLLM(grounded=False), FakeStore([DOC]))
        generation_prompts = [p for p in prompts_seen if "You are a helpful assistant" in p]
        self.assertEqual(len(generation_prompts), 2)
        self.assertNotIn("A previous answer contained claims", generation_prompts[0])
        self.assertIn("A previous answer contained claims", generation_prompts[1])

    def test_honest_refusal_is_not_retried(self):
        """A truthful 'I don't know' is a valid CRAG outcome — don't burn a retry on it."""
        llm = FakeLLM(refuse=True, useful=False)  # useful=False would normally retry
        result = run_with(llm, FakeStore([DOC]))

        self.assertEqual(llm.generate_calls, 1)
        self.assertEqual(result["answer_grade"], "useful")
        self.assertIn("honest refusal", " | ".join(result["steps"]))


if __name__ == "__main__":
    unittest.main()
