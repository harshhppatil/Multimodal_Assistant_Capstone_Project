"""tests/test_rag.py — Unit tests for RAG retriever helpers."""
from __future__ import annotations

import pytest


def test_format_context_empty():
    """format_context([]) should return an empty string."""
    from src.rag.retriever import format_context
    assert format_context([]) == ""


def test_format_context_labels_domains(monkeypatch):
    """format_context should include domain and source labels."""
    from langchain_core.documents import Document
    from src.rag.retriever import format_context

    docs = [
        Document(
            page_content="Rice is a kharif crop.",
            metadata={"domain": "agriculture", "source": "crops_and_farming.md"},
        ),
        Document(
            page_content="The Taj Mahal was built by Shah Jahan.",
            metadata={"domain": "historical_monuments", "source": "monuments_north.md"},
        ),
    ]
    ctx = format_context(docs)
    assert "agriculture" in ctx
    assert "historical_monuments" in ctx
    assert "Rice is a kharif crop." in ctx
    assert "Taj Mahal" in ctx


def test_retrieve_domain_filter(monkeypatch):
    """retrieve() with domain_filter should call similarity_search and filter."""
    from langchain_core.documents import Document
    from src.rag import retriever as ret_mod

    # Mock FAISS store
    class _FakeStore:
        def similarity_search(self, query, k=5):
            return [
                Document(page_content="A", metadata={"domain": "agriculture"}),
                Document(page_content="B", metadata={"domain": "college"}),
                Document(page_content="C", metadata={"domain": "agriculture"}),
            ]

    ret_mod._store = _FakeStore()

    docs = ret_mod.retrieve("crops", k=2, domain_filter="agriculture")
    assert all(d.metadata["domain"] == "agriculture" for d in docs)
    assert len(docs) <= 2
