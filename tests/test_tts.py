"""tests/test_tts.py — Unit tests for the TTS wrapper."""
from __future__ import annotations

import os
import pytest


def test_speak_returns_mp3_path(tmp_path, monkeypatch):
    """speak() should return a path that ends in .mp3 and exists on disk."""
    # Monkeypatch gTTS so this test runs offline
    class _FakeTTS:
        def __init__(self, text, lang, slow):
            self.text = text

        def save(self, path):
            with open(path, "wb") as f:
                f.write(b"ID3")  # minimal fake MP3 header

    monkeypatch.setattr("gtts.gTTS", _FakeTTS)
    # Override the TTS output directory to tmp_path
    import src.tts as tts_module
    monkeypatch.setattr(tts_module, "_TTS_DIR", tmp_path)

    from src.tts import speak
    path = speak("Hello, world!")
    assert path.endswith(".mp3"), "Return value should be an .mp3 file path"
    assert os.path.exists(path), "Returned path should exist on disk"


def test_speak_raises_on_empty():
    from src.tts import speak
    with pytest.raises(ValueError, match="empty"):
        speak("")


def test_speak_raises_on_whitespace():
    from src.tts import speak
    with pytest.raises(ValueError, match="empty"):
        speak("   ")
