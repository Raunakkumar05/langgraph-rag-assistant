# Sample Guide: LangGraph and RAG (bundled sample document)

## What is RAG?
Retrieval-Augmented Generation (RAG) is a technique where a language model first
retrieves relevant documents from an external knowledge base, then uses those
documents as context to generate an answer. This grounds the model in factual
data instead of relying only on what it memorised during training. RAG reduces
hallucination because the answer must be based on retrieved text.

## What is LangGraph?
LangGraph is a library for building stateful, multi-step applications with
language models. Instead of a simple linear chain, you define a graph with
nodes (functions) and edges (routing logic). Nodes receive a shared state dict
and return partial updates. Conditional edges let the graph branch, loop, and
retry — for example, regenerate an answer if a hallucination check fails.

## What is Corrective RAG (CRAG)?
Corrective RAG improves plain RAG by grading the retrieved documents for
relevance before generating an answer. If the documents are not relevant, the
system can fall back to a web search or tell the user that the knowledge base
does not contain the answer. In this project, the grade_documents node performs
this relevance grading, and the web_search node is the fallback.

## Why check for hallucination?
A language model can produce fluent but unsupported statements. A hallucination
check compares every claim in the generated answer against the retrieved
context. If claims are not grounded, the system regenerates the answer with a
stricter prompt or flags it. This self-checking step is what makes the
generation trustworthy.

## How does chunking work in this project?
Documents are split into chunks of 1000 characters with a 200 character overlap
using a recursive character text splitter. The overlap ensures that a sentence
split at a chunk boundary still appears completely in a neighbouring chunk.
Each chunk keeps its source filename in metadata so answers can cite sources.

## What vector database does this project use?
This project uses ChromaDB, a local persistent vector database. Documents are
embedded into vectors, stored in ChromaDB on disk, and retrieved by similarity
search at question time. Chroma is simple to run locally with no server setup.

## What LLMs and embeddings are supported?
The project supports OpenAI models (gpt-4o-mini for chat and
text-embedding-3-small for embeddings) and free local models through Ollama
(llama3.2 for chat and nomic-embed-text for embeddings). You switch providers
by editing the LLM_PROVIDER and EMBEDDING_PROVIDER values in the .env file,
with no code changes required.
