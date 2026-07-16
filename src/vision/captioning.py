"""
src/vision/captioning.py — image captioning via Gemini multimodal vision.

Uses the current google-genai SDK (google.genai).
Decision: D-01 in DECISIONS.md — Gemini vision instead of Llama Vision.

Usage::

    from src.vision.captioning import caption_image
    text = caption_image("photo.jpg")
    text = caption_image(pil_image)
"""
from __future__ import annotations

from pathlib import Path

import google.genai as genai
from google.genai import types
from PIL import Image

from src.config import GOOGLE_API_KEY, LLM_MODEL, gemini_retry

_client = genai.Client(api_key=GOOGLE_API_KEY)

_CAPTION_PROMPT = (
    "You are a visual analysis assistant. "
    "Describe this image in one clear, informative paragraph. "
    "Focus on the main subjects, setting, notable objects, colours, and any text visible. "
    "Be factual and objective — do not speculate about things not visible in the image."
)


def _load_image(image_input) -> Image.Image:
    """Accept a file path (str/Path) or a PIL Image."""
    if isinstance(image_input, (str, Path)):
        return Image.open(image_input).convert("RGB")
    if isinstance(image_input, Image.Image):
        return image_input.convert("RGB")
    raise TypeError(f"Unsupported image type: {type(image_input)}")


@gemini_retry
def caption_image(image_input, prompt: str | None = None) -> str:
    """
    Generate a text caption for the given image.

    Parameters
    ----------
    image_input : str | Path | PIL.Image.Image
    prompt      : Optional custom instruction. Defaults to _CAPTION_PROMPT.

    Returns
    -------
    Caption text string.
    """
    img = _load_image(image_input)
    response = _client.models.generate_content(
        model=LLM_MODEL,
        contents=[prompt or _CAPTION_PROMPT, img],
        config=types.GenerateContentConfig(
            temperature=0.2,
            max_output_tokens=512,
        ),
    )
    caption = response.text.strip()
    print(
        f"[captioning] Caption ({len(caption)} chars): {caption[:100]}..."
        if len(caption) > 100
        else f"[captioning] {caption}"
    )
    return caption
