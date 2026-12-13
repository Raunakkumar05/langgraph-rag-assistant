"""All model prompts in one place, so behaviour can be tuned without touching node logic."""

# --- Document relevance grading (Corrective RAG) ---
RELEVANCE_PROMPT = """You are grading a retrieved document for relevance to a question.

Question: {question}

Document:
{document}

Is this document relevant to the question? A document is relevant only if it
contains information that helps answer the question.
Answer with exactly one word: yes or no."""

# --- Answer generation: answer ONLY from the retrieved context ---
GENERATION_PROMPT = """You are a helpful assistant. Answer the question using ONLY the
context below. If the context does not contain the answer, say exactly:
"I don't have enough information in the provided documents to answer this."

Context:
{context}

Question: {question}

Answer concisely. Cite the source file name in parentheses, for example
(sample_guide.md), when you use information from it."""

# Retry prompt: stricter instruction after a failed hallucination check.
REGENERATION_SUFFIX = """

IMPORTANT: A previous answer contained claims not supported by the context.
Strictly use ONLY facts present in the context above. Do not add anything else."""

# --- General-knowledge fallback: no relevant document or web context ---
# Used only when retrieval and web search produced nothing usable. The answer is
# clearly labelled in the UI/CLI and skips the groundedness check (there is no
# context to ground it in).
GENERAL_GENERATION_PROMPT = """You are a helpful assistant. The user's indexed documents did
not contain information that answers their question, so answer from your own general
knowledge.

Rules:
- Answer the question directly and concisely.
- Do NOT claim the answer came from the user's documents.
- Do NOT invent file names, page numbers or citations.
- If you are unsure, or the question is about very recent events, say so briefly.

Question: {question}

Answer:"""

GENERAL_REGENERATION_SUFFIX = """

Your previous answer did not directly address the question. Answer it directly and
concisely."""

# --- Hallucination / groundedness check ---
HALLUCINATION_PROMPT = """Is the following answer grounded in / supported by the context?

Context:
{context}

Answer:
{generation}

Answer with exactly one word: yes (fully supported) or no (contains unsupported claims)."""

# --- Answer usefulness check ---
ANSWER_PROMPT = """Is the following answer useful for answering the question?

Question: {question}

Answer:
{generation}

A useful answer directly addresses the question. A truthful statement that the
provided documents do not contain the answer ALSO counts as useful.
Answer with exactly one word: yes or no."""
