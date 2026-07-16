"""
src/config.py — centralised env loading, Gemini client setup, retry decorator.
"""
from __future__ import annotations

import os
import time
import functools
from pathlib import Path

from dotenv import load_dotenv

# Load .env from project root (works however the process is started)
load_dotenv(dotenv_path=Path(__file__).resolve().parent.parent / ".env")


# ── API / model settings ──────────────────────────────────────────────────────
GOOGLE_API_KEY: str = os.environ.get("GOOGLE_API_KEY", "")
LLM_MODEL: str = os.environ.get("LLM_MODEL", "gemini-2.5-flash")
EMBEDDING_MODEL: str = os.environ.get("EMBEDDING_MODEL", "models/gemini-embedding-001")
IMAGE_BACKEND: str = os.environ.get("IMAGE_BACKEND", "imagen")   # "imagen" | "stable_diffusion"
STT_BACKEND: str = os.environ.get("STT_BACKEND", "whisper")       # "whisper" | "faster_whisper"
WHISPER_MODEL_SIZE: str = os.environ.get("WHISPER_MODEL_SIZE", "base")

# ── Paths ─────────────────────────────────────────────────────────────────────
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
VECTOR_STORE_PATH: Path = PROJECT_ROOT / os.environ.get(
    "VECTOR_STORE_PATH", "vector_store/faiss_index"
)
KB_PATH: Path = PROJECT_ROOT / "data" / "knowledge_base"

# ── Retry settings ────────────────────────────────────────────────────────────
GEMINI_MAX_RETRIES: int = int(os.environ.get("GEMINI_MAX_RETRIES", 3))
GEMINI_RETRY_WAIT: float = float(os.environ.get("GEMINI_RETRY_WAIT", 5))


def gemini_retry(func):
    """
    Decorator: retry a Gemini API call up to GEMINI_MAX_RETRIES times with
    exponential back-off starting at GEMINI_RETRY_WAIT seconds.

    Usage::

        @gemini_retry
        def call_gemini(...):
            ...
    """
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        last_exc: Exception | None = None
        wait = GEMINI_RETRY_WAIT
        for attempt in range(1, GEMINI_MAX_RETRIES + 1):
            try:
                return func(*args, **kwargs)
            except Exception as exc:  # noqa: BLE001 — intentionally broad
                last_exc = exc
                err_str = str(exc).lower()
                # Only retry on rate-limit / transient errors
                if any(
                    token in err_str
                    for token in ("429", "quota", "rate", "resource exhausted",
                                  "unavailable", "deadline", "timeout", "500", "503")
                ):
                    if attempt < GEMINI_MAX_RETRIES:
                        print(
                            f"[gemini_retry] attempt {attempt} failed ({type(exc).__name__}). "
                            f"Retrying in {wait:.0f}s ..."
                        )
                        time.sleep(wait)
                        wait *= 2          # exponential back-off
                    # else fall through to raise
                else:
                    raise  # non-retryable error — fail immediately
        raise last_exc  # type: ignore[misc]

    return wrapper
