"""
src/vision/image_generation.py — text-to-image generation.

Primary  : Google Imagen via google.genai SDK
Fallback : Stable Diffusion v1-5 via diffusers (local CPU/GPU)

Decision: D-02 in DECISIONS.md.

IMAGE_BACKEND=imagen              (default)
IMAGE_BACKEND=stable_diffusion    (local fallback)

Usage::

    from src.vision.image_generation import generate_image
    pil_img = generate_image("a sunrise over the Taj Mahal")
"""
from __future__ import annotations

import io

from PIL import Image

from src.config import GOOGLE_API_KEY, IMAGE_BACKEND, gemini_retry

IMAGEN_MODEL = "imagen-3.0-generate-002"


@gemini_retry
def _generate_imagen(prompt: str) -> Image.Image:
    import google.genai as genai
    from google.genai import types

    client = genai.Client(api_key=GOOGLE_API_KEY)
    response = client.models.generate_images(
        model=IMAGEN_MODEL,
        prompt=prompt,
        config=types.GenerateImagesConfig(
            number_of_images=1,
            aspect_ratio="1:1",
            safety_filter_level="BLOCK_SOME",
            person_generation="ALLOW_ADULT",
        ),
    )
    img_obj = response.generated_images[0]
    # SDK returns an Image object with .image.image_bytes (bytes)
    raw: bytes = img_obj.image.image_bytes
    return Image.open(io.BytesIO(raw)).convert("RGB")


# ── Stable Diffusion fallback ─────────────────────────────────────────────────

_sd_pipe = None


def _get_sd_pipe():
    global _sd_pipe
    if _sd_pipe is not None:
        return _sd_pipe
    try:
        import torch
        from diffusers import StableDiffusionPipeline  # type: ignore

        model_id = "runwayml/stable-diffusion-v1-5"
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device == "cuda" else torch.float32
        _sd_pipe = StableDiffusionPipeline.from_pretrained(
            model_id, torch_dtype=dtype
        ).to(device)
        _sd_pipe.safety_checker = None
        print(f"[image_gen] Stable Diffusion loaded on {device}.")
    except ImportError as exc:
        raise ImportError(
            "diffusers / torch not installed. "
            "Run: pip install diffusers transformers accelerate torch"
        ) from exc
    return _sd_pipe


def _generate_sd(prompt: str) -> Image.Image:
    pipe = _get_sd_pipe()
    result = pipe(prompt, num_inference_steps=30, guidance_scale=7.5,
                  height=512, width=512)
    return result.images[0]


# ── Public entry point ────────────────────────────────────────────────────────

def generate_image(prompt: str) -> Image.Image:
    """
    Generate an image from a text prompt. Returns PIL.Image.Image.
    Falls back to Stable Diffusion if Imagen is unavailable/billing-gated.
    """
    if not prompt or not prompt.strip():
        raise ValueError("Prompt cannot be empty.")

    if IMAGE_BACKEND == "stable_diffusion":
        print("[image_gen] Using Stable Diffusion backend.")
        return _generate_sd(prompt.strip())

    try:
        print(f"[image_gen] Imagen request: '{prompt[:80]}'")
        img = _generate_imagen(prompt.strip())
        print("[image_gen] Imagen succeeded.")
        return img
    except Exception as exc:
        err_lower = str(exc).lower()
        if any(t in err_lower for t in ("permission", "billing", "403", "not supported",
                                         "quota", "not found", "404")):
            print(
                f"[image_gen] Imagen unavailable ({type(exc).__name__}: {exc}). "
                "Falling back to Stable Diffusion."
            )
            return _generate_sd(prompt.strip())
        raise
