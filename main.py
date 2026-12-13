"""CLI entry point.

Usage:
    python main.py --ingest                         # index data/documents/
    python main.py --question "What is CRAG?"       # ask one question
    python main.py --chat                           # interactive chat loop
"""

import argparse
import sys

# Windows consoles default to cp1252, which crashes on characters LLMs emit
# (e.g. non-breaking hyphens). Force UTF-8 with replacement instead.
for stream in (sys.stdout, sys.stderr):
    try:
        stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, OSError):
        pass

from config import settings
from src.document_loader import load_and_chunk_from_dir
from src.graph import ask_question
from src.vector_store import VectorStore


def ingest(vector_store: VectorStore) -> None:
    chunks = load_and_chunk_from_dir(settings.documents_dir)
    count = vector_store.ingest(chunks)
    print(f"Ingested {count} chunk(s) from {settings.documents_dir}")
    sources = sorted({c.metadata.get("source", "?") for c in chunks})
    print("Sources:", ", ".join(sources))


def run_question(vector_store: VectorStore, question: str) -> None:
    if vector_store.count() == 0:
        print("No documents indexed yet. Run:  python main.py --ingest")
        return
    result = ask_question(vector_store, question)
    print("\n--- Answer ---")
    print(result.get("generation") or "(no answer produced)")
    print("\n--- LangGraph steps ---")
    for step in result.get("steps", []):
        print(f"  - {step}")
    print("\n--- Sources used ---")
    for doc in result.get("documents", []):
        print(f"  - {doc.metadata.get('source', 'unknown')}: {doc.page_content[:120]}...")


def main() -> None:
    parser = argparse.ArgumentParser(description="LangGraph RAG Assistant (CLI)")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--ingest", action="store_true", help="Index documents in data/documents/")
    group.add_argument("--question", type=str, help="Ask a single question")
    group.add_argument("--chat", action="store_true", help="Interactive chat mode")
    args = parser.parse_args()

    vector_store = VectorStore()
    try:
        if args.ingest:
            ingest(vector_store)
        elif args.question:
            run_question(vector_store, args.question)
        elif args.chat:
            print("LangGraph RAG chat. Type 'exit' or 'quit' to leave.\n")
            while True:
                try:
                    question = input("You: ").strip()
                except (EOFError, KeyboardInterrupt):
                    break
                if question.lower() in {"exit", "quit", ""}:
                    break
                run_question(vector_store, question)
    except (RuntimeError, ValueError, FileNotFoundError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
