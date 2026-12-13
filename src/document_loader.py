"""Load PDF/TXT/MD files and split them into chunks ready for embedding.

Uses pypdf directly (no deprecated langchain-community loaders).

Chunking defaults:
- 1000 chars with 200 overlap keeps chunks focused without losing context.
- Overlap prevents an answer being split across a chunk boundary.
- The source filename and page number are kept in metadata for citations.
"""

from pathlib import Path
from typing import List, Union

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import settings

SUPPORTED_SUFFIXES = {".pdf", ".txt", ".md"}


def _splitter() -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )


def split_documents(documents: List[Document]) -> List[Document]:
    """Split documents into chunks (pure function — unit-testable)."""
    return _splitter().split_documents(documents)


def load_file(path: Path) -> List[Document]:
    """Load a single .pdf/.txt/.md file. Returns one Document per PDF page."""
    path = Path(path)
    suffix = path.suffix.lower()

    if suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        documents = []
        for page_number, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if not text:
                continue  # scanned page with no text layer — skipped, not empty-chunked
            documents.append(
                Document(
                    page_content=text,
                    metadata={"source": path.name, "page": page_number},
                )
            )
        if not documents:
            raise ValueError(
                f"No extractable text in {path.name}. If it is a scan, it needs OCR."
            )
        return documents

    if suffix in {".txt", ".md"}:
        text = path.read_text(encoding="utf-8", errors="ignore")
        return [Document(page_content=text, metadata={"source": path.name})]

    raise ValueError(f"Unsupported file type: {path.suffix} (use .pdf, .txt or .md)")


def load_documents_from_dir(directory: Union[str, Path]) -> List[Document]:
    """Load every supported file in a directory."""
    directory = Path(directory)
    if not directory.exists():
        raise FileNotFoundError(f"Documents directory not found: {directory}")

    documents: List[Document] = []
    for path in sorted(directory.iterdir()):
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES:
            documents.extend(load_file(path))

    if not documents:
        raise ValueError(
            f"No readable .pdf/.txt/.md files found in {directory}. "
            "Add documents there (or upload files in the Streamlit app)."
        )
    return documents


def load_and_chunk_from_dir(directory: Union[str, Path]) -> List[Document]:
    return split_documents(load_documents_from_dir(directory))
