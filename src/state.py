"""Graph state: the single dict that flows through every LangGraph node.

LangGraph nodes are plain functions that take this state and return a partial
dict of updates; the graph merges those updates before the next node runs.
"""

from typing import List, TypedDict

from langchain_core.documents import Document


class GraphState(TypedDict):
    question: str
    documents: List[Document]
    generation: str
    # "relevant" | "not_relevant"  (set by grade_documents_node)
    relevance_grade: str
    # "grounded" | "not_grounded"  (set by check_hallucination_node)
    hallucination_grade: str
    # "useful" | "not_useful"      (set by check_answer_node)
    answer_grade: str
    # "documents" | "web" | "general_knowledge" (set by generate_node)
    answer_source: str
    attempts: int
    # Human-readable log of which nodes ran — returned to the CLI and UI.
    steps: List[str]
