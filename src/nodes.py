"""LangGraph nodes. Each node: takes GraphState, returns a partial update dict.

Flow (Corrective RAG + self-checking generation):
    retrieve -> grade_documents --(relevant)--> generate -> check_hallucination
                     |                                ^            |
                     +--(not relevant)--> web_search--+   not grounded (retry)
                                                            | grounded
                                                            v
                                                     check_answer --useful--> END
                                                            | not useful (retry)
                                                            +--> generate

If retrieval and web search leave no usable context, generate answers from
general knowledge (clearly labelled) and goes straight to check_answer,
skipping the groundedness check because there is nothing to ground against.
"""

import re

from langchain_core.documents import Document

from config import settings
from src import prompts
from src.llm import get_llm
from src.state import GraphState

# The exact sentence generate_node is instructed to use when context is missing.
REFUSAL_MARKER = "i don't have enough information"

# Prefixed to answers generated without any retrieved context, so the user can
# always tell a general-knowledge answer from a document-grounded one.
GENERAL_ANSWER_PREFIX = (
    "[General knowledge — not found in your indexed documents]\n\n"
)


def _log(state: GraphState, message: str) -> dict:
    return {"steps": [*state.get("steps", []), message]}


def _format_context(documents) -> str:
    parts = []
    for doc in documents:
        source = doc.metadata.get("source", "unknown")
        parts.append(f"[Source: {source}]\n{doc.page_content}")
    return "\n\n---\n\n".join(parts)


def _content(response) -> str:
    return (getattr(response, "content", None) or str(response)).strip()


def _ask_yes_no(prompt: str) -> bool:
    """Run a yes/no grader prompt through the LLM. Returns True for 'yes'."""
    text = _content(get_llm().invoke(prompt)).lower()
    return text.startswith("yes")


def _answer_source(documents) -> str:
    """Classify where a generation's context came from.

    "general_knowledge" means there is no context at all (retrieval and web
    search both came up empty), "web" means Tavily results, and "documents"
    means indexed chunks.
    """
    if not documents:
        return "general_knowledge"
    sources = [str(doc.metadata.get("source", "")) for doc in documents]
    if all(source.startswith(("http://", "https://")) for source in sources):
        return "web"
    return "documents"


def heuristic_relevant(question: str, document_text: str) -> bool:
    """Fallback grader used when no LLM is configured / in tests.

    Counts how many meaningful question words appear in the document.
    """
    stop_words = {
        "the", "a", "an", "is", "are", "what", "how", "why", "when", "where",
        "who", "which", "do", "does", "of", "to", "in", "on", "for", "and",
    }
    words = {w for w in re.findall(r"[a-z0-9]+", question.lower()) if w not in stop_words}
    if not words:
        return False
    doc_words = set(re.findall(r"[a-z0-9]+", document_text.lower()))
    overlap = len(words & doc_words) / len(words)
    return overlap >= 0.3


# --------------------------------------------------------------------------
# Nodes
# --------------------------------------------------------------------------
def make_retrieve_node(vector_store):
    def retrieve_node(state: GraphState) -> dict:
        docs = vector_store.retrieve(state["question"])
        return {
            "documents": docs,
            **_log(state, f"retrieve: found {len(docs)} chunk(s) from ChromaDB"),
        }

    return retrieve_node


def make_grade_documents_node():
    def grade_documents_node(state: GraphState) -> dict:
        relevant = []
        for doc in state["documents"]:
            try:
                ok = _ask_yes_no(
                    prompts.RELEVANCE_PROMPT.format(
                        question=state["question"], document=doc.page_content[:2000]
                    )
                )
            except Exception:
                ok = heuristic_relevant(state["question"], doc.page_content)
            if ok:
                relevant.append(doc)

        if relevant:
            return {
                "documents": relevant,
                "relevance_grade": "relevant",
                **_log(state, f"grade_documents: {len(relevant)} relevant chunk(s) kept"),
            }
        return {
            "documents": [],
            "relevance_grade": "not_relevant",
            **_log(state, "grade_documents: no relevant chunks -> web search fallback"),
        }

    return grade_documents_node


def generate_node(state: GraphState) -> dict:
    attempt = state.get("attempts", 0) + 1
    documents = state.get("documents", [])
    source = _answer_source(documents)

    # Nothing relevant was retrieved and web search gave us nothing: answer
    # from general knowledge, clearly labelled, instead of refusing outright.
    if source == "general_knowledge":
        prompt = prompts.GENERAL_GENERATION_PROMPT.format(question=state["question"])
        if attempt > 1:
            prompt += prompts.GENERAL_REGENERATION_SUFFIX
        generation = GENERAL_ANSWER_PREFIX + _content(get_llm().invoke(prompt))
        return {
            "generation": generation,
            "attempts": attempt,
            "answer_source": source,
            **_log(
                state,
                "generate: answered from general knowledge "
                f"(attempt {attempt}, no document context)",
            ),
        }

    prompt = prompts.GENERATION_PROMPT.format(
        context=_format_context(documents), question=state["question"]
    )
    if attempt > 1:
        prompt += prompts.REGENERATION_SUFFIX
    generation = _content(get_llm().invoke(prompt))
    return {
        "generation": generation,
        "attempts": attempt,
        "answer_source": source,
        **_log(state, f"generate: answer produced from {source} (attempt {attempt})"),
    }


def web_search_node(state: GraphState) -> dict:
    """Corrective RAG fallback. No-ops gracefully without a Tavily key."""
    if not settings.tavily_api_key:
        return _log(state, "web_search: skipped (TAVILY_API_KEY not set)")
    try:
        from tavily import TavilyClient

        response = TavilyClient(api_key=settings.tavily_api_key).search(
            query=state["question"], max_results=3
        )
        docs = [
            Document(
                page_content=result.get("content", ""),
                metadata={"source": result.get("url", "web")},
            )
            for result in response.get("results", [])
            if result.get("content")
        ]
        return {
            "documents": docs,
            **_log(state, f"web_search: fetched {len(docs)} web result(s)"),
        }
    except Exception as exc:  # never crash the graph because of web search
        return _log(state, f"web_search: failed ({exc})")


def check_hallucination_node(state: GraphState) -> dict:
    try:
        grounded = _ask_yes_no(
            prompts.HALLUCINATION_PROMPT.format(
                context=_format_context(state["documents"])[:4000],
                generation=state["generation"],
            )
        )
    except Exception:
        grounded = True  # if we cannot grade, do not block the answer
    grade = "grounded" if grounded else "not_grounded"
    return {
        "hallucination_grade": grade,
        **_log(state, f"check_hallucination: {grade}"),
    }


def check_answer_node(state: GraphState) -> dict:
    generation = state.get("generation", "")

    # A truthful refusal is a valid outcome, not a failure. Deciding this in
    # code (not just in the prompt) makes it deterministic and saves an LLM call.
    if REFUSAL_MARKER in generation.lower():
        return {
            "answer_grade": "useful",
            **_log(state, "check_answer: useful (honest refusal — no retry needed)"),
        }

    try:
        useful = _ask_yes_no(
            prompts.ANSWER_PROMPT.format(
                question=state["question"], generation=generation
            )
        )
    except Exception:
        useful = True
    grade = "useful" if useful else "not_useful"
    return {
        "answer_grade": grade,
        **_log(state, f"check_answer: {grade}"),
    }
