"""tests/test_captioning.py — Unit tests for image captioning."""
from __future__ import annotations

import pytest
from PIL import Image


def test_caption_image_returns_string(monkeypatch):
    """caption_image() should return a non-empty string."""
    # Mock Gemini response
    class _FakeResponse:
        text = "A lush green rice paddy field in India."

    class _FakeModel:
        def generate_content(self, parts, generation_config=None):
            return _FakeResponse()

    import google.generativeai as genai
    monkeypatch.setattr(genai, "GenerativeModel", lambda **kw: _FakeModel())
    monkeypatch.setattr("src.vision.captioning.genai.GenerativeModel",
                        lambda **kw: _FakeModel())

    from src.vision.captioning import caption_image
    # Create a tiny in-memory PIL image
    img = Image.new("RGB", (64, 64), color=(100, 150, 200))
    result = caption_image(img)
    assert isinstance(result, str)
    assert len(result) > 0


def test_caption_image_unsupported_type():
    """caption_image() should raise TypeError for unsupported input."""
    from src.vision.captioning import _load_image
    with pytest.raises(TypeError):
        _load_image(12345)
