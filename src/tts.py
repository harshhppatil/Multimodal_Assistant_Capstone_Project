"""
src/tts.py — gTTS text-to-speech wrapper.

Converts a text string to an MP3 audio file and returns the file path.
Gradio's Audio(type="filepath") component can play the returned path directly.

Usage::

    from src.tts import speak
    audio_path = speak("Hello, how can I help you today?")
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

# Output directory for generated audio files
_TTS_DIR = Path(tempfile.gettempdir()) / "multimodal_assistant_tts"
_TTS_DIR.mkdir(parents=True, exist_ok=True)


def speak(text: str, lang: str = "en", slow: bool = False) -> str:
    """
    Convert *text* to speech using gTTS and write it to a temp MP3 file.

    Parameters
    ----------
    text : The text to synthesise.
    lang : BCP-47 language code (default "en"). Passed straight to gTTS.
    slow : If True, speak at a reduced speed (gTTS feature).

    Returns
    -------
    Absolute path to the generated .mp3 file (playable by Gradio's Audio component).

    Raises
    ------
    RuntimeError  if gTTS fails (e.g. no internet connection).
    """
    if not text or not text.strip():
        raise ValueError("Cannot synthesise empty text.")

    from gtts import gTTS  # imported lazily so the rest of the app loads offline

    try:
        tts = gTTS(text=text.strip(), lang=lang, slow=slow)
        # Use a persistent temp file with a predictable suffix so Gradio can detect MIME type
        tmp = tempfile.NamedTemporaryFile(
            dir=_TTS_DIR, suffix=".mp3", delete=False
        )
        tmp.close()
        tts.save(tmp.name)
        print(f"[tts] Audio saved -> {tmp.name}  ({len(text)} chars)")
        return tmp.name
    except Exception as exc:
        raise RuntimeError(f"gTTS failed: {exc}") from exc


def cleanup_old_audio(keep_last: int = 20) -> None:
    """
    Remove old TTS files, keeping only the *keep_last* most recent ones.
    Call this periodically (e.g. on Gradio startup) to avoid filling /tmp.
    """
    files = sorted(_TTS_DIR.glob("*.mp3"), key=lambda p: p.stat().st_mtime)
    for old in files[:-keep_last]:
        try:
            old.unlink()
        except OSError:
            pass
