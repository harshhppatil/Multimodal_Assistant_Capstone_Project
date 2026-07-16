"""tests/test_pipeline.py — Integration-style tests for the pipeline (all mocked)."""
from __future__ import annotations

import pytest


def _patch_pipeline(monkeypatch):
    """Patch every external call so tests run without network / models."""
    # STT
    monkeypatch.setattr("src.stt.transcribe_gradio", lambda audio: "what is dengue fever")

    # Captioning
    monkeypatch.setattr(
        "src.vision.captioning.caption_image",
        lambda img, **kw: "A photo of a mosquito on human skin.",
    )

    # Retriever
    from langchain_core.documents import Document
    fake_docs = [
        Document(
            page_content="Dengue is spread by Aedes aegypti mosquito.",
            metadata={"domain": "healthcare", "source": "diseases.md"},
        )
    ]

    import src.rag.retriever as ret_mod
    class _FakeStore:
        def similarity_search(self, q, k=5):
            return fake_docs

    ret_mod._store = _FakeStore()

    # LLM
    monkeypatch.setattr(
        "src.llm.generate_answer",
        lambda query, context: "Dengue is a mosquito-borne viral infection.",
    )

    # TTS
    monkeypatch.setattr("src.tts.speak", lambda text, **kw: "/tmp/test_audio.mp3")


def test_text_pipeline(monkeypatch):
    _patch_pipeline(monkeypatch)
    from src.pipeline import run
    result = run(input_type="text", text_input="What is dengue fever?")
    assert result["answer_text"] == "Dengue is a mosquito-borne viral infection."
    assert result["audio_path"] == "/tmp/test_audio.mp3"
    assert result["query_text"] == "What is dengue fever?"


def test_speech_pipeline(monkeypatch):
    _patch_pipeline(monkeypatch)
    from src.pipeline import run
    result = run(input_type="speech", audio_input="fake_audio.wav")
    assert result["answer_text"] == "Dengue is a mosquito-borne viral infection."
    assert result["query_text"] == "what is dengue fever"


def test_image_pipeline(monkeypatch):
    _patch_pipeline(monkeypatch)
    from src.pipeline import run
    from PIL import Image
    img = Image.new("RGB", (32, 32))
    result = run(input_type="image", image_input=img)
    assert "mosquito" in result["caption"].lower()
    assert result["answer_text"] == "Dengue is a mosquito-borne viral infection."


def test_text_pipeline_empty_query(monkeypatch):
    _patch_pipeline(monkeypatch)
    from src.pipeline import run
    result = run(input_type="text", text_input="")
    assert "enter a question" in result["answer_text"].lower()


def test_speech_pipeline_no_audio(monkeypatch):
    _patch_pipeline(monkeypatch)
    from src.pipeline import run
    result = run(input_type="speech", audio_input=None)
    assert "no audio" in result["answer_text"].lower()


def test_image_pipeline_no_image(monkeypatch):
    _patch_pipeline(monkeypatch)
    from src.pipeline import run
    result = run(input_type="image", image_input=None)
    assert "upload an image" in result["answer_text"].lower()
