"""
src/rag/retriever.py — load the FAISS index and expose a retrieval function.

TODO (nice-to-have):  swap the caption-then-retrieve path for CLIP image embeddings
so uploaded images are retrieved by visual similarity rather than text caption.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import warnings
with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)
    from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.documents import Document

from src.config import (
    GOOGLE_API_KEY,
    EMBEDDING_MODEL,
    VECTOR_STORE_PATH,
    gemini_retry,
)

# Module-level singleton — loaded once, reused across all calls
_store: Optional[FAISS] = None


def _get_embeddings() -> GoogleGenerativeAIEmbeddings:
    return GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL,
        google_api_key=GOOGLE_API_KEY,
    )


def load_store() -> FAISS:
    """Load (or reload) the FAISS vector store from disk."""
    global _store
    if not VECTOR_STORE_PATH.exists():
        raise FileNotFoundError(
            f"Vector store not found at {VECTOR_STORE_PATH}. "
            "Run `python -m src.rag.ingest` first."
        )
    _store = FAISS.load_local(
        str(VECTOR_STORE_PATH),
        _get_embeddings(),
        allow_dangerous_deserialization=True,
    )
    print(f"[retriever] Vector store loaded from {VECTOR_STORE_PATH}.")
    return _store


def get_store() -> FAISS:
    """Return the cached store, loading it on first call."""
    global _store
    if _store is None:
        load_store()
    return _store


@gemini_retry
def retrieve(query: str, k: int = 5, domain_filter: str | None = None) -> list[Document]:
    """
    Retrieve the top-k most relevant chunks for *query*.

    Parameters
    ----------
    query:          Natural-language query string.
    k:              Number of chunks to return.
    domain_filter:  If given, only return chunks whose metadata["domain"] matches
                    this string (e.g. "healthcare", "college").

    Returns
    -------
    List of LangChain Document objects with .page_content and .metadata.
    """
    store = get_store()
    if domain_filter:
        # FAISS doesn't support metadata filtering natively; retrieve more then filter
        candidates = store.similarity_search(query, k=k * 4)
        docs = [d for d in candidates if d.metadata.get("domain") == domain_filter][:k]
        if not docs:  # fallback: no match after filtering -> return global top-k
            docs = store.similarity_search(query, k=k)
    else:
        docs = store.similarity_search(query, k=k)
    return docs


def format_context(docs: list[Document]) -> str:
    """
    Convert retrieved documents into a single context string for the LLM prompt.
    Each chunk is labelled with its source file and domain.
    """
    parts: list[str] = []
    for i, doc in enumerate(docs, start=1):
        source = Path(doc.metadata.get("source", "unknown")).name
        domain = doc.metadata.get("domain", "unknown")
        parts.append(
            f"[{i}] (domain={domain}, source={source})\n{doc.page_content.strip()}"
        )
    return "\n\n---\n\n".join(parts)
