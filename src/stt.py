"""
src/stt.py — Whisper speech-to-text wrapper.

Supports two backends, selectable via STT_BACKEND env var:
  - "whisper"       : openai-whisper  (default)
  - "faster_whisper": faster-whisper  (optional CPU-friendly alternative)

Usage::

    from src.stt import transcribe
    text = transcribe("path/to/audio.wav")
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

from src.config import STT_BACKEND, WHISPER_MODEL_SIZE

# ── lazy-loaded model singleton ───────────────────────────────────────────────
_whisper_model = None


def _load_model():
    global _whisper_model
    if _whisper_model is not None:
        return _whisper_model

    if STT_BACKEND == "faster_whisper":
        try:
            from faster_whisper import WhisperModel  # type: ignore
            _whisper_model = WhisperModel(WHISPER_MODEL_SIZE, device="cpu", compute_type="int8")
            print(f"[stt] faster-whisper '{WHISPER_MODEL_SIZE}' loaded.")
        except ImportError as exc:
            raise ImportError(
                "faster-whisper is not installed. "
                "Run: pip install faster-whisper"
            ) from exc
    else:
        import whisper  # openai-whisper
        _whisper_model = whisper.load_model(WHISPER_MODEL_SIZE)
        print(f"[stt] openai-whisper '{WHISPER_MODEL_SIZE}' loaded.")

    return _whisper_model


def transcribe(audio_path: str | Path, language: str | None = None) -> str:
    """
    Transcribe an audio file to text.

    Parameters
    ----------
    audio_path : path to a .wav / .mp3 / .ogg / .m4a file (or a numpy array
                 written to a temp file automatically if Gradio passes ndarray).
    language   : ISO 639-1 language code, e.g. "en", "hi".  None = auto-detect.

    Returns
    -------
    Transcribed text string (stripped).
    """
    audio_path = str(audio_path)
    model = _load_model()

    if STT_BACKEND == "faster_whisper":
        kwargs: dict = {}
        if language:
            kwargs["language"] = language
        segments, _info = model.transcribe(audio_path, **kwargs)
        text = " ".join(seg.text for seg in segments).strip()
    else:
        # openai-whisper
        kwargs = {}
        if language:
            kwargs["language"] = language
        result = model.transcribe(audio_path, **kwargs)
        text = result["text"].strip()

    print(f"[stt] Transcribed ({len(text)} chars): {text[:80]}…" if len(text) > 80 else f"[stt] Transcribed: {text}")
    return text


def transcribe_gradio(audio) -> str:
    """
    Convenience wrapper for Gradio's Audio component.

    Gradio can return:
      - a file path (str)
      - a tuple (sample_rate: int, numpy_array)

    This function handles both cases.
    """
    if audio is None:
        return ""

    if isinstance(audio, tuple):
        # (sample_rate, np.ndarray) — write to a temp WAV file
        import numpy as np
        import scipy.io.wavfile as wav

        sample_rate, data = audio
        if data.dtype != np.int16:
            # Normalise float32 -> int16
            data = (data * 32767).astype(np.int16)

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = tmp.name
        wav.write(tmp_path, sample_rate, data)
        try:
            return transcribe(tmp_path)
        finally:
            os.unlink(tmp_path)

    # Already a path
    return transcribe(audio)
