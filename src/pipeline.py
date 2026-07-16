"""
src/pipeline.py — orchestrates the full multimodal input → answer → audio flow.

Input types handled:
  "text"   — plain text query
  "speech" — audio file/tuple → STT → query text → RAG → LLM → TTS
  "image"  — uploaded image → caption → RAG → LLM → TTS

The pipeline always returns a dict with:
    {
        "query_text"  : str,   # normalised text that was actually sent to RAG
        "answer_text" : str,   # LLM grounded answer
        "audio_path"  : str | None,   # path to TTS mp3, or None on failure
        "caption"     : str | None,   # non-None only when input_type == "image"
        "domain_hits" : list[str],    # domains of retrieved chunks
    }
"""
from __future__ import annotations

from pathlib import Path
from typing import Literal

InputType = Literal["text", "speech", "image"]


def run(
    input_type: InputType,
    text_input: str | None = None,
    audio_input=None,                # file path or (sample_rate, np.ndarray)
    image_input=None,                # file path or PIL.Image
    tts_enabled: bool = True,
    tts_lang: str = "en",
    top_k: int = 5,
) -> dict:
    """
    Run the full pipeline for a single turn.

    Parameters
    ----------
    input_type   : "text" | "speech" | "image"
    text_input   : used when input_type == "text"
    audio_input  : used when input_type == "speech"
    image_input  : used when input_type == "image"
    tts_enabled  : whether to run TTS on the answer
    tts_lang     : BCP-47 language code for TTS output
    top_k        : number of KB chunks to retrieve

    Returns
    -------
    dict — see module docstring for schema.
    """
    result: dict = {
        "query_text": "",
        "answer_text": "",
        "audio_path": None,
        "caption": None,
        "domain_hits": [],
    }

    # ── 1. Normalise input to text ────────────────────────────────────────────
    if input_type == "text":
        if not text_input or not text_input.strip():
            result["answer_text"] = "Please enter a question."
            return result
        query_text = text_input.strip()

    elif input_type == "speech":
        if audio_input is None:
            result["answer_text"] = "No audio received. Please record or upload audio."
            return result
        from src.stt import transcribe_gradio
        query_text = transcribe_gradio(audio_input)
        if not query_text:
            result["answer_text"] = "Could not transcribe audio. Please try again."
            return result

    elif input_type == "image":
        if image_input is None:
            result["answer_text"] = "No image received. Please upload an image."
            return result
        from src.vision.captioning import caption_image
        caption = caption_image(image_input)
        result["caption"] = caption
        # The caption becomes the query for RAG
        query_text = f"Image content: {caption}"

    else:
        raise ValueError(f"Unknown input_type: {input_type!r}")

    result["query_text"] = query_text

    # ── 2. Retrieve relevant KB chunks ────────────────────────────────────────
    from src.rag.retriever import retrieve, format_context, get_store

    try:
        get_store()   # ensure store is loaded (cached after first call)
        docs = retrieve(query_text, k=top_k)
        context = format_context(docs)
        result["domain_hits"] = list({d.metadata.get("domain", "unknown") for d in docs})
    except FileNotFoundError as exc:
        context = ""
        print(f"[pipeline] WARNING: {exc}")

    # ── 3. Generate grounded answer ───────────────────────────────────────────
    from src.llm import generate_answer
    answer = generate_answer(query=query_text, context=context)
    result["answer_text"] = answer

    # ── 4. Text-to-Speech (optional) ──────────────────────────────────────────
    if tts_enabled and answer:
        try:
            from src.tts import speak
            result["audio_path"] = speak(answer, lang=tts_lang)
        except Exception as exc:  # noqa: BLE001
            print(f"[pipeline] TTS failed (non-fatal): {exc}")

    return result
