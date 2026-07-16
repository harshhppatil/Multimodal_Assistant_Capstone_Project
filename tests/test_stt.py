"""tests/test_stt.py — Unit tests for the STT wrapper."""
from __future__ import annotations

import pytest


def test_transcribe_gradio_none():
    """transcribe_gradio(None) should return empty string, not raise."""
    from src.stt import transcribe_gradio
    result = transcribe_gradio(None)
    assert result == ""


def test_transcribe_gradio_tuple(monkeypatch, tmp_path):
    """transcribe_gradio((sr, array)) should write a temp WAV and call transcribe."""
    import numpy as np

    # Mock transcribe so we don't need a real Whisper model
    monkeypatch.setattr(
        "src.stt.transcribe",
        lambda path, **kw: "mocked transcription",
    )

    from src.stt import transcribe_gradio
    sr = 16000
    data = (np.zeros(sr, dtype=np.float32))   # 1 second of silence
    result = transcribe_gradio((sr, data))
    assert result == "mocked transcription"


def test_transcribe_gradio_filepath(monkeypatch, tmp_path):
    """transcribe_gradio(path_str) should call transcribe(path_str)."""
    fake_audio = tmp_path / "test.wav"
    fake_audio.write_bytes(b"\x00" * 44)  # minimal WAV bytes

    monkeypatch.setattr(
        "src.stt.transcribe",
        lambda path, **kw: "file path transcription",
    )

    from src.stt import transcribe_gradio
    result = transcribe_gradio(str(fake_audio))
    assert result == "file path transcription"
