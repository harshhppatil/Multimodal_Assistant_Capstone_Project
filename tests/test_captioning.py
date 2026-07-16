"""tests/test_captioning.py — Unit tests for image captioning."""
from __future__ import annotations

import pytest
from PIL import Image


def test_caption_image_returns_string(monkeypatch):
    """caption_image() should return a non-empty string."""
    # Mock the google.genai client used inside captioning.py
    class _FakeResponse:
        text = "A lush green rice paddy field in India."

    class _FakeModels:
        def generate_content(self, model, contents, config=None):
            return _FakeResponse()

    class _FakeClient:
        models = _FakeModels()

    import src.vision.captioning as cap_mod
    monkeypatch.setattr(cap_mod, "_client", _FakeClient())

    from src.vision.captioning import caption_image
    img = Image.new("RGB", (64, 64), color=(100, 150, 200))
    result = caption_image(img)
    assert isinstance(result, str)
    assert len(result) > 0


def test_caption_image_unsupported_type():
    """caption_image() should raise TypeError for unsupported input."""
    from src.vision.captioning import _load_image
    with pytest.raises(TypeError):
        _load_image(12345)
