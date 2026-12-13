"""Build and compile the LangGraph workflow.

This file is the heart of the project. LangGraph = nodes (functions) +
edges (routing) + shared state. Conditional edges are what make this
more than a linear chain — the graph can retry or fall back.
"""

from langgraph.graph import END, START, StateGraph

from config import settings
from src import nodes
from src.state import GraphState


def _route_after_grading(state: GraphState) -> str:
    if state.get("relevance_grade") == "relevant":
        return "generate"
    return "web_search"


def _route_after_generation(state: GraphState) -> str:
    # General-knowledge answers have no context to ground, so skip the
    # hallucination check and go straight to the usefulness check.
    if state.get("answer_source") == "general_knowledge":
        return "check_answer"
    return "check_hallucination"


def _route_after_hallucination_check(state: GraphState) -> str:
    if state.get("hallucination_grade") == "grounded":
        return "check_answer"
    if state.get("attempts", 0) < settings.max_generation_attempts:
        return "generate"  # regenerate with the stricter prompt
    return "check_answer"  # out of attempts — show best effort, flagged in trace


def _route_after_answer_check(state: GraphState) -> str:
    if state.get("answer_grade") == "useful":
        return "end"
    if state.get("attempts", 0) < settings.max_generation_attempts:
        return "generate"
    return "end"


def build_graph(vector_store):
    workflow = StateGraph(GraphState)

    workflow.add_node("retrieve", nodes.make_retrieve_node(vector_store))
    workflow.add_node("grade_documents", nodes.make_grade_documents_node())
    workflow.add_node("web_search", nodes.web_search_node)
    workflow.add_node("generate", nodes.generate_node)
    workflow.add_node("check_hallucination", nodes.check_hallucination_node)
    workflow.add_node("check_answer", nodes.check_answer_node)

    workflow.add_edge(START, "retrieve")
    workflow.add_edge("retrieve", "grade_documents")

    workflow.add_conditional_edges(
        "grade_documents",
        _route_after_grading,
        {"generate": "generate", "web_search": "web_search"},
    )
    workflow.add_edge("web_search", "generate")

    workflow.add_conditional_edges(
        "generate",
        _route_after_generation,
        {"check_hallucination": "check_hallucination", "check_answer": "check_answer"},
    )
    workflow.add_conditional_edges(
        "check_hallucination",
        _route_after_hallucination_check,
        {"generate": "generate", "check_answer": "check_answer"},
    )
    workflow.add_conditional_edges(
        "check_answer",
        _route_after_answer_check,
        {"generate": "generate", "end": END},
    )

    return workflow.compile()


def ask_question(vector_store, question: str) -> GraphState:
    """Run one question through the compiled graph and return the final state."""
    graph = build_graph(vector_store)
    initial: GraphState = {
        "question": question,
        "documents": [],
        "generation": "",
        "relevance_grade": "",
        "hallucination_grade": "",
        "answer_grade": "",
        "answer_source": "",
        "attempts": 0,
        "steps": [],
    }
    return graph.invoke(initial)
