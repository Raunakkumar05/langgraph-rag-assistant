"""Streamlit UI — the demo-friendly front end.

Run:  streamlit run app.py

Upload PDFs/TXT/MD in the sidebar, click Ingest, then ask questions.
The sidebar trace shows exactly which LangGraph nodes ran.
"""

import tempfile
from pathlib import Path

import streamlit as st

from config import settings
from src.document_loader import load_and_chunk_from_dir, load_file, split_documents
from src.graph import ask_question
from src.vector_store import VectorStore

st.set_page_config(page_title="LangGraph RAG Assistant", page_icon="🧠", layout="wide")
st.title("🧠 LangGraph RAG Assistant")
st.caption(
    f"LLM: `{settings.llm_provider}` · Embeddings: `{settings.embedding_provider}` · "
    "Flow: retrieve → grade → generate → hallucination-check → answer-check "
    "(general-knowledge fallback when no context is available)"
)


@st.cache_resource
def get_vector_store() -> VectorStore:
    return VectorStore()


def safe_count() -> tuple[int, str | None]:
    """Never let a missing API key blank out the whole page."""
    try:
        return get_vector_store().count(), None
    except Exception as exc:
        return 0, str(exc)


def ingest_uploaded_files(uploaded_files) -> int:
    """Save uploads to a temp dir, then reuse the same loader as the CLI.

    PDFs must be read from disk (PyPDFLoader needs a path), so we persist the
    uploaded bytes briefly instead of duplicating parsing logic here.
    """
    documents = []
    with tempfile.TemporaryDirectory() as tmp:
        for uploaded in uploaded_files:
            path = Path(tmp) / uploaded.name
            path.write_bytes(uploaded.getvalue())
            for doc in load_file(path):
                doc.metadata["source"] = uploaded.name
                documents.append(doc)
    chunks = split_documents(documents)
    return get_vector_store().ingest(chunks)


# ---------------- Sidebar: ingestion ----------------
count, config_error = safe_count()
if config_error:
    st.warning(
        f"**Not configured yet:** {config_error}\n\n"
        "Copy `.env.example` to `.env` and add your key — or set "
        "`LLM_PROVIDER=ollama` / `EMBEDDING_PROVIDER=ollama` to run fully offline."
    )

with st.sidebar:
    st.header("📄 Documents")
    st.write(f"Indexed chunks: **{count}**")

    uploaded = st.file_uploader(
        "Upload documents", type=["pdf", "txt", "md"], accept_multiple_files=True
    )
    if st.button("Ingest uploaded files", disabled=not uploaded):
        try:
            with st.spinner("Chunking & embedding..."):
                n = ingest_uploaded_files(uploaded)
            st.success(f"Ingested {n} chunk(s).")
            st.rerun()
        except Exception as exc:
            st.error(f"Ingestion failed: {exc}")

    if st.button("Ingest docs from data/documents/"):
        try:
            with st.spinner("Chunking & embedding..."):
                chunks = load_and_chunk_from_dir(settings.documents_dir)
                n = get_vector_store().ingest(chunks)
            st.success(f"Ingested {n} chunk(s).")
            st.rerun()
        except Exception as exc:
            st.error(f"Ingestion failed: {exc}")

    st.info(
        "Put your own PDFs into `data/documents/`, then click "
        "**Ingest docs from data/documents/** (or run `python main.py --ingest`)."
    )

# ---------------- Chat ----------------
if "history" not in st.session_state:
    st.session_state.history = []

for role, text in st.session_state.history:
    with st.chat_message(role):
        st.markdown(text)

question = st.chat_input("Ask a question about your documents...")
if question:
    st.session_state.history.append(("user", question))
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        if config_error:
            st.error(config_error)
        elif not count:
            st.warning("No documents indexed yet — ingest documents from the sidebar first.")
        else:
            with st.spinner("Running LangGraph workflow..."):
                try:
                    result = ask_question(get_vector_store(), question)
                except Exception as exc:
                    st.error(f"Something went wrong: {exc}")
                    st.stop()

            answer = result.get("generation") or "(no answer produced)"
            st.markdown(answer)
            st.session_state.history.append(("assistant", answer))

            with st.expander("🔍 LangGraph steps (which nodes ran?)"):
                for step in result.get("steps", []):
                    st.write(f"- {step}")

            with st.expander("📚 Source chunks used"):
                if result.get("documents"):
                    for doc in result["documents"]:
                        st.markdown(f"**{doc.metadata.get('source', 'unknown')}**")
                        st.write(doc.page_content[:600])
                else:
                    st.write(
                        "No document chunks were used — this answer came from the "
                        "model's general knowledge."
                    )
