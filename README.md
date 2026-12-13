# LangGraph RAG Assistant

**Document Q&A that shows its work.** Upload PDFs, TXT, or Markdown, ask a
question, and get an answer that was retrieved, graded, generated, self-checked,
and cited — together with the LangGraph execution trace behind it.

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-0.2%2B-1C3C3C)
![ChromaDB](https://img.shields.io/badge/ChromaDB-persistent-FF6B6B)
![Streamlit](https://img.shields.io/badge/Streamlit-1.50%2B-FF4B4B?logo=streamlit&logoColor=white)
![Tests](https://img.shields.io/badge/tests-19%20offline-brightgreen)

---

## Contents

- [What it does](#what-it-does)
- [How it works](#how-it-works)
- [Answer provenance](#answer-provenance)
- [Tech stack](#tech-stack)
- [Project layout](#project-layout)
- [Quickstart](#quickstart)
- [Configuration](#configuration)
- [Embeddings: which model and why](#embeddings-which-model-and-why)
- [Interface](#interface)
- [Testing](#testing)
- [Deploy on Streamlit Community Cloud](#deploy-on-streamlit-community-cloud)
- [Design notes and limits](#design-notes-and-limits)
- [Roadmap](#roadmap)
- [Troubleshooting](#troubleshooting)

---

## What it does

Most RAG demos stop at `retrieve → generate`. This one adds the parts that decide
whether an answer can be trusted:

- **Graded retrieval** — every retrieved chunk is scored for relevance before it
  is allowed into the prompt.
- **Corrective fallback** — if nothing is relevant, the graph searches the web
  (when configured) instead of answering from bad context.
- **Groundedness check** — a generated answer is audited against the context and
  regenerated once with a stricter prompt if it drifts.
- **Usefulness check** — an answer that dodges the question is regenerated too.
- **Honest fallback** — when no context and no web result exist, the model may
  answer from general knowledge, but the answer is clearly labelled as *not
  found in your indexed documents*.
- **Visible reasoning** — the UI shows the answer source, the node-by-node trace,
  and the exact chunks used.

## How it works

```mermaid
flowchart TD
    START([Question]) --> retrieve["retrieve<br/><small>ChromaDB similarity search · k=4</small>"]
    retrieve --> grade["grade_documents<br/><small>is each chunk relevant?</small>"]
    grade -- relevant --> generate["generate<br/><small>answer from selected context</small>"]
    grade -- "not relevant" --> web["web_search<br/><small>Tavily · optional</small>"]
    web --> generate
    generate -- "grounded context" --> halluc{"check_hallucination<br/><small>is every claim supported?</small>"}
    generate -- "no context" --> useful{"check_answer<br/><small>does it address the question?</small>"}
    halluc -- grounded --> useful
    halluc -- "not grounded · retry" --> generate
    useful -- useful --> DONE([Answer + trace + sources])
    useful -- "retry" --> generate
```

The pipeline in one line:

```
PDF/TXT/MD → chunk → embed → ChromaDB → retrieve → grade → generate → verify → answer
```

`generate` records where its answer came from in `answer_source`. When the source
is `general_knowledge`, there is no context to ground against, so the graph skips
the hallucination check and goes straight to the usefulness check. Both checks
share a retry budget (`max_generation_attempts = 2`) so a question can never loop
indefinitely.

## Answer provenance

Every answer is tagged in the UI and in the CLI:

| Source | Meaning | UI badge |
|---|---|---|
| `documents` | Answer was generated from chunks in your index | **Grounded in documents** |
| `web` | Local chunks were irrelevant; answer used web results | **Web search** |
| `general_knowledge` | No usable context was found; answer is labelled and should be verified | **General knowledge** |

The general-knowledge answer is prefixed in the text itself, not just the badge,
so the distinction survives copy-paste and API use.

## Tech stack

| Layer | Choice |
|---|---|
| Orchestration | LangGraph (`StateGraph`, conditional edges, bounded retries) |
| LLM providers | Groq, OpenAI, or Ollama — selected by `.env`, no code change |
| Embeddings | Local ONNX `all-MiniLM-L6-v2` (default here), OpenAI, or Ollama |
| Vector store | ChromaDB, persistent on disk, cosine similarity |
| Document loading | `pypdf` for PDFs, plain readers for TXT/MD |
| UI | Streamlit with a dual light/dark theme and a branded sidebar |
| Web fallback | Tavily (optional) |
| Tests | `unittest`, fully offline via a fake LLM and fake embeddings |

## Project layout

```
langgraph-rag-assistant/
├── app.py                     # Streamlit UI: upload, chat, trace, sources
├── main.py                    # CLI: ingest, ask one question, interactive chat
├── config.py                  # All settings, loaded from .env
├── requirements.txt
├── .env.example               # Copy to .env and fill in your keys
├── .streamlit/
│   └── config.toml            # Theme (light + dark) and page defaults
├── assets/
│   ├── logo.svg               # App logo / favicon
│   └── styles.css             # Motion and depth layer for the Streamlit UI
├── data/
│   └── documents/
│       └── sample_guide.md    # Bundled corpus so the app runs immediately
├── src/
│   ├── state.py               # GraphState shared by every node
│   ├── llm.py                 # LLM factory: Groq / OpenAI / Ollama
│   ├── embeddings.py          # Embedding factory: local ONNX / OpenAI / Ollama
│   ├── document_loader.py     # PDF/TXT/MD loading and chunking
│   ├── vector_store.py        # ChromaDB wrapper (ingest, stats, retrieve)
│   ├── prompts.py             # Prompt templates
│   ├── nodes.py               # retrieve / grade / generate / check nodes
│   └── graph.py               # Graph wiring, routing, and retry policy
└── tests/
    ├── test_smoke.py            # Chunking and heuristic grader
    ├── test_graph_routing.py    # Routing, retries, and fallbacks via FakeLLM
    └── test_ingest_retrieval.py # Real Chroma ingest/search with fake embeddings
```

## Quickstart

**Requirements:** Python 3.11+. Verified on Windows with Python 3.14 and
Streamlit 1.68.

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1          # Windows
# source venv/bin/activate           # macOS / Linux

pip install -r requirements.txt
Copy-Item .env.example .env          # then edit .env
```

### 1. Choose a provider pair

Chat and embeddings are independent factories, so any combination works.

**Groq chat + local embeddings** (free, no embedding key needed):

```ini
LLM_PROVIDER=groq
EMBEDDING_PROVIDER=local
GROQ_API_KEY=gsk-your-key-here
GROQ_LLM_MODEL=openai/gpt-oss-120b
```

**OpenAI for both:**

```ini
LLM_PROVIDER=openai
EMBEDDING_PROVIDER=openai
OPENAI_API_KEY=sk-your-key-here
```

**Fully local with Ollama:**

```powershell
ollama pull llama3.2
ollama pull nomic-embed-text
```

```ini
LLM_PROVIDER=ollama
EMBEDDING_PROVIDER=ollama
```

Optional web fallback:

```ini
TAVILY_API_KEY=tvly-your-key-here
```

### 2. Ingest documents

Put PDFs, TXT, or Markdown in `data/documents/`, then:

```powershell
python main.py --ingest
```

Ingestion replaces the collection contents rather than appending, so re-running
it is always safe.

### 3. Run

**Streamlit UI**

```powershell
streamlit run app.py
```

Open <http://localhost:8501>, then either upload files in the sidebar or index
the bundled sample guide.

**CLI**

```powershell
python main.py --question "What is Corrective RAG?"
python main.py --chat
```

## Configuration

All settings live in `config.py` and are read from environment variables or `.env`.

| Variable | Default | Purpose |
|---|---|---|
| `LLM_PROVIDER` | `openai` | `openai`, `groq`, or `ollama` |
| `EMBEDDING_PROVIDER` | `openai` | `openai`, `local`, or `ollama` |
| `OPENAI_API_KEY` | — | Required for OpenAI chat or embeddings |
| `OPENAI_LLM_MODEL` | `gpt-4o-mini` | OpenAI chat model |
| `OPENAI_EMBEDDING_MODEL` | `text-embedding-3-small` | OpenAI embedding model |
| `GROQ_API_KEY` | — | Required for Groq chat |
| `GROQ_LLM_MODEL` | `openai/gpt-oss-120b` | Groq chat model |
| `OLLAMA_LLM_MODEL` | `llama3.2` | Ollama chat model |
| `OLLAMA_EMBEDDING_MODEL` | `nomic-embed-text` | Ollama embedding model |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama endpoint |
| `TAVILY_API_KEY` | — | Enables the web-search fallback |

Fixed RAG parameters in `config.py`: `chunk_size=1000`, `chunk_overlap=200`,
`retrieval_k=4`, `max_generation_attempts=2`, collection `rag_documents`,
storage in `chroma_db/`.

## Embeddings: which model and why

This deployment currently runs **`EMBEDDING_PROVIDER=local`**, which means:

| Property | Value |
|---|---|
| Model | `all-MiniLM-L6-v2` (Sentence Transformers) |
| Runtime | ONNX Runtime via ChromaDB's `ONNXMiniLM_L6_V2` |
| Adapter | `LocalOnnxEmbeddings` in `src/embeddings.py` |
| Vector size | 384 dimensions |
| Similarity | Vectors are L2-normalized; Chroma uses cosine distance |
| Input limit | 256 tokens per chunk, padded/truncated by the tokenizer |
| Download | ~80 MB once, cached in `~/.cache/chroma/onnx_models/` |
| Cost / key | Free, CPU-only, no API key, no PyTorch |

Why this default: it keeps the project runnable with only a Groq key, since Groq
serves chat but not embeddings. The same embedder is used for both document
chunks and queries — that is mandatory, because vectors from different models do
not share a space.

Trade-offs: the model is English-centric and small, and Chroma truncates input
at 256 tokens. Our 1000-character chunks stay comfortably inside that window, but
long multilingual documents are better served by a larger model.

Alternatives, switchable from `.env` alone:

| Provider | Model | Dimensions | Context | Notes |
|---|---|---|---|---|
| `local` | `all-MiniLM-L6-v2` | 384 | 256 tokens | Free, offline, fast on CPU |
| `openai` | `text-embedding-3-small` | 1536 | 8191 tokens | Paid, strong multilingual quality |
| `ollama` | `nomic-embed-text` | 768 | 8192 tokens | Free, fully local, needs Ollama |

**Changing the embedding model requires re-ingesting.** Dimensions and vector
spaces differ, so an index built with one model is not queryable with another.
Run `python main.py --ingest` (or use the sidebar button) after switching.

Ingestion flow: documents are loaded, split with a recursive character splitter
(1000 chars, 200 overlap), embedded in batches, and written to the persistent
`rag_documents` collection. Retrieval embeds the question with the same model and
returns the top 4 chunks.

## Interface

The Streamlit UI is built as a small product, not a form:

- Branded sidebar with live index statistics (chunks, documents, collection name).
- Upload and ingestion controls, plus a one-click re-index of the sample guide.
- Header badges showing the active chat model and embedding model, so the runtime
  configuration is always visible.
- Chat transcript that persists across reruns; each answer keeps its provenance
  badge, collapsible pipeline trace, and expandable source chunks.
- Suggestion pills for the first question and a clear-conversation action.
- Dual light/dark theme (`#4F46E5` indigo accent, Inter + JetBrains Mono) defined
  in `.streamlit/config.toml`, with a small motion layer in `assets/styles.css`
  (hero rise-in, shimmer, typing dots, hover lift) that respects
  `prefers-reduced-motion`.
- Graceful configuration errors instead of a blank page when a key is missing.

## Testing

The suite is fully offline — no API key, no network — so it is safe for CI.

```powershell
python -m unittest discover -s tests -v
```

19 tests cover:

| File | What it proves |
|---|---|
| `test_smoke.py` | Chunking preserves metadata; the heuristic grader separates relevant from irrelevant text |
| `test_graph_routing.py` | Irrelevant docs trigger web search; no-context answers are labelled and skip the groundedness check; a failed hallucination check retries exactly once with a stricter prompt; an honest refusal is not retried |
| `test_ingest_retrieval.py` | Real Chroma ingest → similarity search; stats report chunks and documents; re-ingesting replaces instead of duplicating |

`test_graph_routing.py` injects a `FakeLLM` with scripted yes/no answers, which
makes LLM-driven routing deterministic and fast.

## Design notes and limits

- **Retries are bounded.** `max_generation_attempts=2` means at most one
  regeneration after the first draft, then the best effort is returned and the
  trace shows why.
- **Checks are LLM-based.** Grading and verification use the configured chat
  model; they are only as reliable as that model. The keyword grader in
  `nodes.py` keeps retrieval routing usable when a call fails.
- **One collection at a time.** Ingestion replaces the previous index. There is no
  per-user isolation or document deletion endpoint yet.
- **No conversation memory in the graph.** Chat history is a UI concern; each
  question is answered independently.
- **Citations are chunk-level.** The UI shows filename, page (when available),
  and an excerpt — not a rendered page image.
- **`general_knowledge` answers are ungrounded by design**, which is why they are
  labelled in both the text and the UI.

## Roadmap

1. **Reranking** — cross-encoder or Cohere rerank after retrieval.
2. **Memory** — LangGraph `MemorySaver` for multi-turn context.
3. **Streaming** — token streaming through `graph.stream()`.
4. **Evaluation** — RAGAS faithfulness and answer-relevance scores in CI.
5. **More formats** — DOCX/HTML loaders and OCR for scanned PDFs.
6. **Hybrid search** — BM25 + vector ensemble retrieval.

## Deploy on Streamlit Community Cloud

The repo deploys as-is: `app.py` is the entry point, `requirements.txt` has every
dependency, and the bundled sample guide is indexed automatically when the store
is empty. Cloud containers have no persistent disk, so that auto-index is what
makes the public link answerable on first open.

1. Sign in at <https://share.streamlit.io> with the GitHub account that owns the repo.
2. **Create app** → **Deploy a public app from GitHub**.
3. Repository `Raunakkumar05/langgraph-rag-assistant`, branch `main`, main file `app.py`.
4. **Advanced settings** → Python version `3.12`.
5. **Advanced settings** → Secrets:

```toml
LLM_PROVIDER = "groq"
EMBEDDING_PROVIDER = "local"
GROQ_API_KEY = "gsk_your_key_here"
GROQ_LLM_MODEL = "openai/gpt-oss-120b"
# Optional: enables the web-search fallback
# TAVILY_API_KEY = "tvly_your_key_here"
```

6. **Deploy**. The first load downloads the ~80 MB ONNX embedding model and embeds
   the sample guide (tens of seconds); reloads after that are fast.

### What to expect on Cloud

| Topic | Behaviour |
|---|---|
| Secrets | `config.py` reads environment variables first, then `st.secrets`, so the same code runs locally and on Cloud |
| Storage | `chroma_db/` is gitignored and containers are ephemeral: the sample guide is re-indexed after a reboot, and uploaded files last only for the container's lifetime |
| Keys | Secrets stay server-side, but the app is public — anyone with the link can spend your Groq quota |
| Embeddings | `local` needs no key and runs on CPU; switching to `openai` requires an OpenAI key and a re-ingest |

## Troubleshooting

| Symptom | Fix |
|---|---|
| `OPENAI_API_KEY is not set` | Fill `.env`, or switch to `groq` / `ollama` |
| 404 `model ... does not exist` | Your key cannot access that model; list models with the provider SDK |
| `gsk_` key rejected by OpenAI provider | It is a Groq key — set `LLM_PROVIDER=groq` |
| `EMBEDDING_PROVIDER=openai needs OPENAI_API_KEY` | With only a Groq key, set `EMBEDDING_PROVIDER=local` |
| Ollama connection refused | Start Ollama, then `ollama pull llama3.2` |
| No documents to retrieve | Ingest first; confirm files are in `data/documents/` |
| Answer begins with a general-knowledge warning | Nothing relevant was indexed or found on the web — add documents or set `TAVILY_API_KEY` |
| A PDF adds no chunks | It is likely a scan without a text layer; OCR is not implemented |
| `streamlit` not recognised | Activate the venv or run `python -m streamlit run app.py` |
