"""Streamlit UI — grounded document Q&A with a visible LangGraph pipeline.

Run:  streamlit run app.py

Upload PDFs/TXT/MD in the sidebar, ingest them, then ask questions. Every answer
shows its source type, the graph steps that ran, and the chunks that were used.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import streamlit as st

from config import settings
from src.document_loader import load_and_chunk_from_dir, load_file, split_documents
from src.graph import ask_question
from src.vector_store import VectorStore

BASE_DIR = Path(__file__).resolve().parent
LOGO_PATH = BASE_DIR / "assets" / "logo.svg"
STYLES_PATH = BASE_DIR / "assets" / "styles.css"

st.set_page_config(
    page_title="LangGraph RAG Assistant",
    page_icon=str(LOGO_PATH),
    layout="centered",
    initial_sidebar_state="expanded",
)
# st.html treats a CSS path as a stylesheet and renders it without taking space.
st.html(STYLES_PATH)

# Streamlit 1.68 does not expose theme colors as CSS variables to app CSS, so
# pass the accent and ink for the active appearance explicitly.
_is_dark = st.context.theme.type == "dark"
_ACCENT = "#818cf8" if _is_dark else "#4f46e5"
_INK = "#e5e7eb" if _is_dark else "#0f172a"
st.html(f"<style>:root {{ --rag-accent: {_ACCENT}; --rag-ink: {_INK}; }}</style>")

st.logo(str(LOGO_PATH), size="large")

ASSISTANT_AVATAR = ":material/psychology:"
USER_AVATAR = ":material/person:"

TYPING_HTML = """
<div class="rag-typing" role="status" aria-live="polite">
  <span class="rag-typing__dots" aria-hidden="true">
    <span></span><span></span><span></span>
  </span>
  <span class="rag-typing__label">Running the LangGraph pipeline…</span>
</div>
"""

SUGGESTIONS = [
    "What is Corrective RAG?",
    "How does chunking work in this project?",
    "What vector database is used?",
    "How does the assistant avoid hallucinations?",
]

SOURCE_META = {
    "documents": ("Grounded in documents", ":material/verified:", "green"),
    "web": ("Web search", ":material/public:", "blue"),
    "general_knowledge": ("General knowledge", ":material/psychology:", "orange"),
}


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
@st.cache_resource
def get_vector_store() -> VectorStore:
    return VectorStore()


@st.cache_resource
def auto_index_sample_guide() -> str | None:
    """Index the bundled guide once per server when the store is empty.

    Streamlit Community Cloud resets the filesystem on restart, so a deployed
    demo would otherwise open with an empty index. Returns an error string when
    ingestion fails, so the page can stay usable.
    """
    try:
        ingest_sample_documents()
    except Exception as exc:
        return str(exc)
    return None


def load_index_stats() -> tuple[int, int, str | None]:
    """Return (chunks, documents, error) without blanking the page on failure."""
    store = get_vector_store()
    try:
        try:
            chunks, documents = store.stats()
        except AttributeError:
            # A long-running server can still hold a pre-reload module in memory.
            # Fall back to count() so the page stays usable until it restarts.
            chunks, documents = store.count(), 0
        return chunks, documents, None
    except Exception as exc:
        return 0, 0, str(exc)


def llm_label() -> str:
    if settings.llm_provider == "openai":
        return f"OpenAI · {settings.openai_llm_model}"
    if settings.llm_provider == "groq":
        return f"Groq · {settings.groq_llm_model}"
    if settings.llm_provider == "ollama":
        return f"Ollama · {settings.ollama_llm_model}"
    return settings.llm_provider.title()


def embedding_label() -> str:
    if settings.embedding_provider == "local":
        return "Local · all-MiniLM-L6-v2 (384-d)"
    if settings.embedding_provider == "openai":
        return f"OpenAI · {settings.openai_embedding_model}"
    if settings.embedding_provider == "ollama":
        return f"Ollama · {settings.ollama_embedding_model}"
    return settings.embedding_provider.title()


def ingest_uploaded_files(uploaded_files) -> int:
    """Save uploads to a temp dir, then reuse the same loader as the CLI."""
    documents = []
    with tempfile.TemporaryDirectory() as tmp:
        for uploaded in uploaded_files:
            path = Path(tmp) / uploaded.name
            path.write_bytes(uploaded.getvalue())
            for doc in load_file(path):
                doc.metadata["source"] = uploaded.name
                documents.append(doc)
    return get_vector_store().ingest(split_documents(documents))


def ingest_sample_documents() -> int:
    chunks = load_and_chunk_from_dir(settings.documents_dir)
    return get_vector_store().ingest(chunks)


def clear_conversation() -> None:
    st.session_state.messages = []


def queue_question(text: str | None) -> None:
    """Store the question before the rerun so the start screen is not rendered."""
    text = (text or "").strip()
    if not text:
        return
    st.session_state.setdefault("messages", []).append(
        {"role": "user", "content": text}
    )
    st.session_state.pending_prompt = text


def submit_question() -> None:
    value = st.session_state.get("rag-chat-input")
    queue_question(value if isinstance(value, str) else getattr(value, "text", ""))


def submit_suggestion() -> None:
    picked = st.session_state.get("rag-suggestions")
    st.session_state["rag-suggestions"] = None
    queue_question(picked)


def build_assistant_message(result: dict) -> dict:
    return {
        "role": "assistant",
        "content": result.get("generation") or "(no answer produced)",
        "answer_source": result.get("answer_source", ""),
        "steps": result.get("steps", []),
        "sources": [
            {
                "source": doc.metadata.get("source", "unknown"),
                "page": doc.metadata.get("page"),
                "excerpt": doc.page_content[:600],
            }
            for doc in result.get("documents", [])
        ],
    }


def render_trace(steps: list[str]) -> None:
    with st.status("Pipeline trace", state="complete", type="compact"):
        for step in steps:
            node, _, detail = step.partition(":")
            title = node.replace("_", " ").strip().title() or "Step"
            with st.status(title, state="complete", type="step"):
                st.caption(detail.strip() or "completed")


def render_sources(sources: list[dict], key_prefix: str) -> None:
    with st.expander(f"Sources · {len(sources)}", icon=":material/library_books:"):
        for index, source in enumerate(sources):
            with st.container(border=True, key=f"rag-source-{key_prefix}-{index}"):
                name = source.get("source", "unknown")
                page = source.get("page")
                suffix = f" · page {page}" if page else ""
                st.markdown(f"**{name}**{suffix}")
                st.caption(source.get("excerpt", ""))


def render_assistant_body(message: dict, key_prefix: str) -> None:
    st.markdown(message.get("content", ""))
    source_meta = SOURCE_META.get(message.get("answer_source", ""))
    if source_meta:
        label, icon, color = source_meta
        st.badge(label, icon=icon, color=color)
    if message.get("steps"):
        render_trace(message["steps"])
    if message.get("sources"):
        render_sources(message["sources"], key_prefix)


def render_hero(compact: bool = False) -> None:
    """Full hero on the start screen, a compact bar once a chat is open."""
    classes = "rag-hero rag-hero--compact" if compact else "rag-hero"
    subtitle = (
        ""
        if compact
        else """
            <p class="rag-hero__subtitle">
              Ask questions across your documents. Every answer is retrieved, graded,
              self-checked, and traceable to the chunks it came from.
            </p>"""
    )
    st.html(
        f"""
        <section class="{classes}">
          <div class="rag-hero__content">
            <span class="rag-hero__eyebrow">
              <span class="rag-hero__dot" aria-hidden="true"></span>
              Corrective RAG · LangGraph
            </span>
            <h1 class="rag-hero__title">LangGraph RAG Assistant</h1>{subtitle}
          </div>
        </section>
        """
    )


def render_message(message: dict, index: int, is_new: bool = False) -> None:
    key = f"{'msg-new' if is_new else 'msg'}-{index}-{message['role']}"
    with st.container(key=key):
        if message["role"] == "user":
            with st.chat_message("user", avatar=USER_AVATAR):
                st.markdown(message["content"])
            return
        with st.chat_message("assistant", avatar=ASSISTANT_AVATAR):
            render_assistant_body(message, key_prefix=f"m{index}")


# --------------------------------------------------------------------------
# Sidebar: knowledge base controls
# --------------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []
st.session_state.setdefault("pending_prompt", None)

chunks, documents, config_error = load_index_stats()

# A fresh deploy (or a restarted Cloud container) has no index. Seed it with the
# bundled guide so the demo is answerable on first open.
auto_index_error: str | None = None
if chunks == 0 and not config_error:
    with st.spinner("Indexing the sample guide…"):
        auto_index_error = auto_index_sample_guide()
    if auto_index_error is None:
        chunks, documents, config_error = load_index_stats()

with st.sidebar:
    st.subheader("Knowledge base", icon=":material/database:")
    st.html(
        f'<div class="rag-status {"is-live" if chunks else "is-idle"}">'
        '<span class="rag-status__dot" aria-hidden="true"></span>'
        f'{"Index live" if chunks else "Index empty"}</div>'
    )
    st.metric("Indexed chunks", f"{chunks:,}", border=True)
    st.caption(f"{documents:,} document(s) · `{settings.collection_name}`")
    if auto_index_error:
        st.caption(f":material/warning: Auto-index skipped: {auto_index_error}")

    with st.container(border=True):
        uploaded = st.file_uploader(
            "Add documents",
            type=["pdf", "txt", "md"],
            accept_multiple_files=True,
            help="PDF, TXT or Markdown. Each file is chunked, embedded, and stored in ChromaDB.",
        )
        if st.button(
            "Ingest uploaded files",
            type="primary",
            icon=":material/upload:",
            disabled=not uploaded,
            width="stretch",
        ):
            with st.spinner("Chunking and embedding…"):
                try:
                    inserted = ingest_uploaded_files(uploaded)
                except Exception as exc:
                    st.error(f"Ingestion failed: {exc}", icon=":material/error:")
                else:
                    st.toast(f"Indexed {inserted} chunk(s).", icon=":material/check_circle:")
                    st.rerun()

    if st.button(
        "Re-index sample guide",
        icon=":material/library_add:",
        width="stretch",
        help="Replace the index with the bundled guide in data/documents/.",
    ):
        with st.spinner("Chunking and embedding…"):
            try:
                inserted = ingest_sample_documents()
            except Exception as exc:
                st.error(f"Ingestion failed: {exc}", icon=":material/error:")
            else:
                st.toast(f"Indexed {inserted} chunk(s).", icon=":material/check_circle:")
                st.rerun()

    st.caption("PDF · TXT · MD. Ingesting replaces the current index.")

    with st.expander("Pipeline", icon=":material/account_tree:"):
        st.markdown(
            ":material/manage_search: **Retrieve** top-4 chunks from ChromaDB\n\n"
            ":material/fact_check: **Grade** keep chunks that answer the question\n\n"
            ":material/edit_note: **Generate** answer only from selected context\n\n"
            ":material/verified: **Verify** groundedness and usefulness"
        )

    st.button(
        "Clear conversation",
        icon=":material/delete_sweep:",
        type="tertiary",
        width="stretch",
        on_click=clear_conversation,
    )
    st.caption(f"{llm_label()}  \n{embedding_label()}")


# --------------------------------------------------------------------------
# Hero (full on the start screen, compact once a conversation is open)
# --------------------------------------------------------------------------
render_hero(compact=bool(st.session_state.messages))

with st.container(horizontal=True, wrap=True):
    st.badge(
        f"{chunks:,} chunk{'s' if chunks != 1 else ''}",
        icon=":material/database:",
        color="green" if chunks else "gray",
    )
    st.badge(
        f"{documents:,} document{'s' if documents != 1 else ''}",
        icon=":material/description:",
        color="blue" if documents else "gray",
    )
    st.badge(llm_label(), icon=":material/memory:", color="violet")
    st.badge(embedding_label(), icon=":material/graphic_eq:", color="primary")

st.caption(
    ":material/manage_search: Retrieve  →  :material/fact_check: Grade  →  "
    ":material/edit_note: Generate  →  :material/verified: Verify  →  "
    ":material/chat: Answer"
)

if config_error:
    st.error(
        f"**Knowledge base unavailable:** {config_error}\n\n"
        "Locally, copy `.env.example` to `.env` and fill in your keys. On "
        "Streamlit Cloud, add the same keys under **Settings → Secrets**, then "
        "reboot the app.",
        icon=":material/error:",
    )


# --------------------------------------------------------------------------
# Conversation
# --------------------------------------------------------------------------
pending_prompt = st.session_state.get("pending_prompt")
last_index = len(st.session_state.messages) - 1
for index, message in enumerate(st.session_state.messages):
    render_message(message, index, is_new=bool(pending_prompt) and index == last_index)

if not st.session_state.messages and not config_error:
    with st.container(border=True, key="rag-start-card"):
        st.subheader("Start with a question", icon=":material/chat:")
        st.write(
            "The assistant retrieves the most relevant chunks, grades them, and "
            "answers only from what survives. Open the trace under any answer to "
            "see the graph run."
        )
        if not chunks:
            st.caption(
                "No documents are indexed yet. Load the sample guide from the "
                "sidebar for grounded answers, or ask a general question to see "
                "the fallback."
            )

st.chat_input(
    "Ask a question about your documents…",
    key="rag-chat-input",
    disabled=bool(config_error),
    on_submit=submit_question,
)

if not st.session_state.messages and not config_error:
    st.pills(
        "Try one",
        SUGGESTIONS,
        key="rag-suggestions",
        label_visibility="collapsed",
        on_change=submit_suggestion,
    )

pending_prompt = st.session_state.pop("pending_prompt", None)
if pending_prompt:
    with st.container(key="msg-new-live-assistant"):
        with st.chat_message("assistant", avatar=ASSISTANT_AVATAR):
            thinking = st.empty()
            with thinking:
                st.html(TYPING_HTML)
            try:
                result = ask_question(get_vector_store(), pending_prompt)
            except Exception as exc:
                thinking.empty()
                st.error(f"Something went wrong: {exc}", icon=":material/error:")
                st.stop()
            thinking.empty()
            assistant_message = build_assistant_message(result)
            render_assistant_body(assistant_message, key_prefix="live")

    st.session_state.messages.append(assistant_message)
