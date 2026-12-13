# LangGraph RAG Assistant — Fresher Portfolio Project

A complete, interview-ready **Retrieval-Augmented Generation (RAG)** project built with
**LangGraph**, designed for a fresher to understand, run, demo, and explain confidently.

> Upload your PDFs / notes → the app chunks & embeds them → stores them in ChromaDB →
> LangGraph retrieves relevant chunks, **grades them**, generates an answer, and
> **checks the answer for hallucinations** before showing it to you. If nothing relevant
> is found, it falls back to web search, then to a clearly-labelled general-knowledge
> answer instead of a dead end.

---

## Why this project is good for a fresher interview

Most beginners build a *simple* RAG (retrieve → generate). This project goes one step
further with concepts interviewers actually ask about:

| Concept | Where it is in this project |
|---|---|
| LangGraph state machine | `src/graph.py` — nodes + conditional edges |
| Corrective RAG (CRAG) | `grade_documents` node — if docs are irrelevant, it falls back to web search, then to a labelled general-knowledge answer |
| Self-checking generation | `check_hallucination` + `check_answer` nodes — regenerates if groundedness/usefulness fails |
| Chunking strategy | `src/document_loader.py` (1000 chars, 200 overlap) |
| Vector DB | ChromaDB (persistent, local) in `src/vector_store.py` |
| Provider flexibility | Groq, OpenAI **or** free local Ollama via `.env` — no code change |
| Source citations | Streamlit UI shows which chunks were used |
| Execution trace | Every node logs a step, so you can *show* the graph working in a demo |

**One-line interview pitch:**
> "I built a Corrective RAG assistant using LangGraph where the graph first retrieves
> documents from ChromaDB, grades their relevance, generates an answer only from trusted
> context, and self-checks for hallucination — regenerating or falling back to web
> search when the context is not useful."

---

## Architecture

```mermaid
flowchart TD
    START([Question]) --> retrieve[retrieve<br/><small>ChromaDB similarity search, k=4</small>]
    retrieve --> grade[grade_documents<br/><small>is each chunk relevant?</small>]
    grade -- relevant --> generate[generate<br/><small>answer from context</small>]
    grade -- "not relevant" --> web[web_search<br/><small>Tavily, optional</small>]
    web --> generate
    generate -- "has context" --> halluc{check_hallucination<br/><small>is every claim supported?</small>}
    generate -- "no context" --> useful{check_answer<br/><small>does it address the question?</small>}
    halluc -- grounded --> useful
    halluc -- "not grounded<br/>(attempts < 2)" --> generate
    useful -- useful --> DONE([Answer + sources])
    useful -- "not useful<br/>(attempts < 2)" --> generate
```

Data flow:
`PDF/TXT/MD → chunk → embed → ChromaDB → retrieve → grade → generate → verify → answer`

When retrieval grades everything irrelevant and web search finds nothing, `generate`
switches to its general-knowledge prompt, prefixes the answer with a clear warning,
and skips the groundedness check (there is no context to ground it in).

---

## Project Structure

```
langgraph-rag-assistant/
├── app.py                  # Streamlit UI (upload docs, chat, show sources + graph trace)
├── main.py                 # CLI (ingest / ask one question / interactive chat)
├── config.py               # All settings loaded from .env
├── requirements.txt
├── .env.example            # Copy to .env and fill your keys
├── docs/
│   └── interview-qa.md     # 13 likely interview questions, answered
├── data/
│   └── documents/
│       └── sample_guide.md # Sample doc so you can run instantly, no PDF needed
├── src/
│   ├── __init__.py
│   ├── state.py            # GraphState TypedDict shared by all nodes
│   ├── llm.py              # LLM factory: Groq / OpenAI / Ollama
│   ├── embeddings.py       # Embedding factory: local ONNX / OpenAI / Ollama
│   ├── document_loader.py  # pypdf/TXT/MD loading + chunking
│   ├── vector_store.py     # ChromaDB wrapper
│   ├── prompts.py          # All prompts in one place
│   ├── nodes.py            # retrieve / grade / generate / check nodes
│   └── graph.py            # Builds & compiles the LangGraph workflow
└── tests/
    ├── test_smoke.py            # chunking + heuristic grader (no LLM)
    ├── test_graph_routing.py    # full graph with a FakeLLM (retries, fallback)
    └── test_ingest_retrieval.py # real Chroma ingest/search with fake embeddings
```

---

## Setup

> **Python 3.11 or newer.** Verified on Python 3.14 / Windows. (If an older vector-DB
> version lacks a wheel, upgrading pip usually fixes it: `python -m pip install -U pip`.)

### 1. Create and activate a virtual environment

```powershell
cd langgraph-rag-assistant
python -m venv venv
.\venv\Scripts\Activate.ps1     # Windows PowerShell
# source venv/bin/activate      # macOS/Linux
```

### 2. Install dependencies

```powershell
pip install -r requirements.txt
```

### 3. Configure environment — pick ONE option

Copy the example file and edit it:

```powershell
Copy-Item .env.example .env
```

**Option A — Groq (free tier, fast; keys start with `gsk_`)**

Groq serves chat models but **no embeddings**, so pair it with the free local embedder
(an 80 MB ONNX model that downloads once, no API key, no PyTorch):

```ini
LLM_PROVIDER=groq
EMBEDDING_PROVIDER=local
GROQ_API_KEY=gsk-your-key-here
GROQ_LLM_MODEL=openai/gpt-oss-120b
```

> Not sure which models your key can use? List them:
> ```powershell
> python -c "import os; from groq import Groq; [print(m.id) for m in Groq(api_key=os.getenv('GROQ_API_KEY')).models.list().data]"
> ```

**Option B — OpenAI (chat + embeddings from one key)**
```ini
LLM_PROVIDER=openai
EMBEDDING_PROVIDER=openai
OPENAI_API_KEY=sk-your-key-here
```

**Option C — Ollama (100% free, fully local, no key)**
Install [Ollama](https://ollama.com), then:
```powershell
ollama pull llama3.2
ollama pull nomic-embed-text
```
```ini
LLM_PROVIDER=ollama
EMBEDDING_PROVIDER=ollama
```

**Option D — Mixed:** any chat provider + any embedding provider. The two factories are
independent, e.g. Groq chat + Ollama embeddings.

Optional web search (used by the CRAG fallback node):
```ini
TAVILY_API_KEY=tvly-your-key-here
```

---

## Run it

### Option 1 — Streamlit UI (best for demo/interview)

```powershell
streamlit run app.py
```
1. Open your browser (usually http://localhost:8501)
2. Upload PDFs/TXT/MD in the sidebar → click **Ingest uploaded files**
   (or click **Ingest docs from data/documents/** to use the bundled sample guide)
3. Ask a question → see the answer, source chunks, and the LangGraph step trace

### Option 2 — CLI

```powershell
# 1. Index the sample documents into ChromaDB
python main.py --ingest

# 2. Ask a single question
python main.py --question "What is Corrective RAG?"

# 3. Interactive chat mode
python main.py --chat
```

Drop your own files into `data/documents/` (PDF, TXT, MD supported) and re-run `--ingest`.

---

## How each file works (read this before your interview)

- **`src/state.py`** — `GraphState`: one dict passed node-to-node holding the question,
  retrieved documents, generated answer, grades, attempt counter, and a step trace.
- **`src/nodes.py`** — one function per node:
  - `retrieve_node` — similarity search in Chroma.
  - `grade_documents_node` — LLM (or keyword fallback if no LLM call possible) scores docs
    relevant/not-relevant. No relevant docs ⇒ route to web search.
  - `generate_node` — answers strictly from context using `prompts.py`. If no context
    survived retrieval/web search, it answers from the model's general knowledge and
    prefixes the answer with a "not found in your indexed documents" warning.
  - `web_search_node` — Tavily search; gracefully no-ops if no key is set.
  - `check_hallucination_node` — is every claim supported by context?
  - `check_answer_node` — does the answer actually address the question?
- **`src/graph.py`** — wires nodes with `add_node`, `add_edge`, `add_conditional_edges`,
  compiles with `StateGraph(GraphState)`. This is the LangGraph pattern to explain.
- **`src/llm.py`** / **`src/embeddings.py`** — provider factories. Groq, OpenAI or Ollama for
  chat; OpenAI, local ONNX or Ollama for embeddings. Adding a provider is one branch.
- **`src/vector_store.py`** — persistent Chroma; rebuilt on ingest after clearing old data.
- **`config.py`** — single source of truth for models, paths, chunk size, `k`.

---

## Run the tests (no API key needed)

18 tests, all offline — safe to put in CI.

```powershell
python -m unittest discover -s tests -v
```

| Test file | What it proves |
|---|---|
| `test_smoke.py` | Chunking keeps metadata; heuristic grader separates relevant/irrelevant |
| `test_graph_routing.py` | Irrelevant docs trigger the web-search branch; with no context, a labelled general-knowledge answer skips the groundedness check; a failed hallucination check retries **exactly once**; the retry prompt is stricter; an honest refusal is **not** retried |
| `test_ingest_retrieval.py` | Real ChromaDB ingest → similarity search, and re-ingesting replaces instead of duplicating |

`test_graph_routing.py` injects a `FakeLLM` whose yes/no answers are controlled per
test, which is how you test LLM routing logic deterministically.

## Troubleshooting

| Problem | Fix |
|---|---|
| `OPENAI_API_KEY is not set` | Fill `.env`, or switch providers (`groq` / `ollama`) |
| 404 `model ... does not exist` | Your key lacks that model — list available models with the one-liner in Setup |
| Key starts with `gsk_` but provider is `openai` | That's a Groq key: set `LLM_PROVIDER=groq` |
| `EMBEDDING_PROVIDER=openai needs OPENAI_API_KEY` | If you only have a Groq key, set `EMBEDDING_PROVIDER=local` |
| Ollama connection refused | Start Ollama app/CLI, run `ollama pull llama3.2` |
| No documents to retrieve | Run `--ingest` first; check files are in `data/documents/` |
| Answers say "I don't know" | Happens when the retrieved chunks looked relevant but don't actually contain the answer — add relevant docs and re-ingest |
| Answer starts with "General knowledge" | No relevant chunks or web results were found, so the model answered from its own training data — add documents, or set `TAVILY_API_KEY` to search the web first |
| A PDF adds no chunks | It's probably a scan with no text layer — needs OCR |
| `streamlit` not recognised | Activate the venv first, or run `python -m streamlit run app.py` |

## Easy extensions (mention these in interviews as roadmap)

1. **Reranking** — add Cohere/CrossEncoder reranker after retrieval.
2. **Persistence/memory** — add a `MemorySaver` checkpointer for multi-turn chat.
3. **Streaming** — stream tokens in Streamlit with `graph.stream()`.
4. **Evaluation** — add RAGAS metrics (faithfulness, answer relevancy) in `tests/`.
5. **More formats** — DOCX/HTML loaders, OCR for scanned PDFs.
6. **Hybrid search** — BM25 + vector ensemble retriever.

## Tech stack

LangGraph · LangChain Core · ChromaDB · Groq / OpenAI / Ollama · Streamlit · pypdf · python-dotenv

## Before your interview

Read **[docs/interview-qa.md](docs/interview-qa.md)** — 13 questions you'll actually be
asked about this project ("why LangGraph?", "how do you prevent hallucination?", "how did
you test something that calls an LLM?"), each answered with a pointer to the exact file
that proves it.
