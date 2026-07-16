"""
src/vision/image_generation.py — text-to-image generation.

Primary backend  : Google Imagen (imagen-3.0-generate-002) via google-generativeai
Fallback backend : Stable Diffusion v1-5 via diffusers (local CPU/GPU)

Decision: D-02 in DECISIONS.md.

Backend selection:
  IMAGE_BACKEND=imagen              (default; requires Google account with Imagen access)
  IMAGE_BACKEND=stable_diffusion    (local; no API key needed; slower on CPU)

Usage::

    from src.vision.image_generation import generate_image
    pil_img = generate_image("a sunrise over the Taj Mahal")
"""
from __future__ import annotations

import io

from PIL import Image

from src.config import GOOGLE_API_KEY, IMAGE_BACKEND, gemini_retry


# ── Imagen backend ────────────────────────────────────────────────────────────

IMAGEN_MODEL = "imagen-3.0-generate-002"


@gemini_retry
def _generate_imagen(prompt: str) -> Image.Image:
    import google.generativeai as genai

    genai.configure(api_key=GOOGLE_API_KEY)
    imagen = genai.ImageGenerationModel(IMAGEN_MODEL)
    result = imagen.generate_images(
        prompt=prompt,
        number_of_images=1,
        aspect_ratio="1:1",
        safety_filter_level="block_some",
        person_generation="allow_adult",
    )
    # result.images[0]._pil_image or result.images[0].image.data (bytes)
    img_obj = result.images[0]
    # Newer SDK versions: img_obj._pil_image
    if hasattr(img_obj, "_pil_image") and img_obj._pil_image is not None:
        return img_obj._pil_image
    # Fallback: raw bytes
    raw = img_obj.image.data if hasattr(img_obj, "image") else bytes(img_obj)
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
        _sd_pipe.safety_checker = None   # disable for demo; re-enable in production
        print(f"[image_gen] Stable Diffusion loaded on {device}.")
    except ImportError as exc:
        raise ImportError(
            "diffusers / torch not installed. "
            "Run: pip install diffusers transformers accelerate torch"
        ) from exc
    return _sd_pipe


def _generate_sd(prompt: str) -> Image.Image:
    pipe = _get_sd_pipe()
    result = pipe(
        prompt,
        num_inference_steps=30,
        guidance_scale=7.5,
        height=512,
        width=512,
    )
    return result.images[0]


# ── Public entry point ────────────────────────────────────────────────────────

def generate_image(prompt: str) -> Image.Image:
    """
    Generate an image from a text prompt.

    Returns a PIL.Image.Image object.  The caller can display it directly in
    Gradio or save it with img.save(...).

    Automatically falls back to Stable Diffusion if:
      - IMAGE_BACKEND is "stable_diffusion", OR
      - Imagen raises a PermissionDenied / billing error.
    """
    if not prompt or not prompt.strip():
        raise ValueError("Prompt cannot be empty.")

    if IMAGE_BACKEND == "stable_diffusion":
        print("[image_gen] Using Stable Diffusion backend.")
        return _generate_sd(prompt.strip())

    # Try Imagen first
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
        raise  # non-billing error — propagate
