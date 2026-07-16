"""
src/rag/ingest.py — chunk knowledge-base docs, embed with Google text-embedding-004,
build/persist a FAISS vector store.

Run directly to (re-)build the index:
    python -m src.rag.ingest
"""
from __future__ import annotations

import sys
from pathlib import Path

# Make sure the project root is on sys.path when run as __main__
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import warnings
with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)
    from langchain_community.document_loaders import DirectoryLoader, TextLoader
    from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from src.config import (
    GOOGLE_API_KEY,
    EMBEDDING_MODEL,
    KB_PATH,
    VECTOR_STORE_PATH,
)

# ── constants ─────────────────────────────────────────────────────────────────
CHUNK_SIZE = 800          # characters per chunk
CHUNK_OVERLAP = 120       # overlap between adjacent chunks


def load_documents():
    """Load all .md / .txt files from the knowledge base tree."""
    docs = []
    for ext in ("**/*.md", "**/*.txt"):
        loader = DirectoryLoader(
            str(KB_PATH),
            glob=ext,
            loader_cls=TextLoader,
            loader_kwargs={"encoding": "utf-8"},
            show_progress=False,
            use_multithreading=False,
        )
        docs.extend(loader.load())
    print(f"[ingest] Loaded {len(docs)} raw document(s).")
    return docs


def chunk_documents(docs):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n## ", "\n### ", "\n\n", "\n", " "],
    )
    chunks = splitter.split_documents(docs)
    # Tag each chunk with its domain (first path component below knowledge_base/)
    for chunk in chunks:
        source = chunk.metadata.get("source", "")
        try:
            rel = Path(source).relative_to(KB_PATH)
            domain = rel.parts[0]
        except (ValueError, IndexError):
            domain = "unknown"
        chunk.metadata["domain"] = domain
    print(f"[ingest] Split into {len(chunks)} chunk(s).")
    return chunks


def build_vector_store(chunks):
    print(f"[ingest] Embedding {len(chunks)} chunks with {EMBEDDING_MODEL} ...")
    embeddings = GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL,
        google_api_key=GOOGLE_API_KEY,
    )
    store = FAISS.from_documents(chunks, embeddings)
    VECTOR_STORE_PATH.mkdir(parents=True, exist_ok=True)
    store.save_local(str(VECTOR_STORE_PATH))
    print(f"[ingest] Vector store saved -> {VECTOR_STORE_PATH}")
    return store


def main():
    docs = load_documents()
    if not docs:
        print("[ingest] ERROR: no documents found. Check KB_PATH.")
        sys.exit(1)
    chunks = chunk_documents(docs)
    build_vector_store(chunks)
    print("[ingest] Done.")


if __name__ == "__main__":
    main()
