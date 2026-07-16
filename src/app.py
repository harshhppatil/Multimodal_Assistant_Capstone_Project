"""
src/app.py — Gradio Blocks UI for the AI Multimodal Smart Knowledge Assistant.

Tabs:
  1. Ask (text / speech / image query)  → text answer + spoken audio
  2. Generate Image                      → text prompt → generated image
  3. Caption Image                       → upload image → caption text

Run:
    python src/app.py
or (from project root):
    python -m src.app
"""
from __future__ import annotations

import sys
from pathlib import Path

# Ensure project root is on path when run directly
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import gradio as gr

from src.tts import cleanup_old_audio


# ── helpers ────────────────────────────────────────────────────────────────────

def _domains_badge(domain_hits: list[str]) -> str:
    if not domain_hits:
        return ""
    return "**Domains matched:** " + " · ".join(f"`{d}`" for d in sorted(domain_hits))


# ── Tab 1 handlers ─────────────────────────────────────────────────────────────

def ask_text(query: str, tts_on: bool):
    if not query.strip():
        return "Please enter a question.", None, ""
    from src.pipeline import run
    result = run(input_type="text", text_input=query, tts_enabled=tts_on)
    return result["answer_text"], result["audio_path"], _domains_badge(result["domain_hits"])


def ask_speech(audio, tts_on: bool):
    if audio is None:
        return "", "No audio received.", None, ""
    from src.pipeline import run
    result = run(input_type="speech", audio_input=audio, tts_enabled=tts_on)
    return (
        result.get("query_text", ""),
        result["answer_text"],
        result["audio_path"],
        _domains_badge(result["domain_hits"]),
    )


def ask_image(image, tts_on: bool):
    if image is None:
        return "", "Please upload an image.", None, ""
    from src.pipeline import run
    result = run(input_type="image", image_input=image, tts_enabled=tts_on)
    return (
        result.get("caption", ""),
        result["answer_text"],
        result["audio_path"],
        _domains_badge(result["domain_hits"]),
    )


# ── Tab 2 handler ──────────────────────────────────────────────────────────────

def generate_img(prompt: str):
    if not prompt.strip():
        return None, "Please enter a prompt."
    from src.vision.image_generation import generate_image
    try:
        img = generate_image(prompt.strip())
        return img, "[OK] Image generated."
    except Exception as exc:
        return None, f"Error: {exc}"


# ── Tab 3 handler ──────────────────────────────────────────────────────────────

def caption_img(image):
    if image is None:
        return "Please upload an image."
    from src.vision.captioning import caption_image
    try:
        return caption_image(image)
    except Exception as exc:
        return f"Error: {exc}"


# ── Build UI ───────────────────────────────────────────────────────────────────

CSS = """
#header { text-align: center; padding: 8px 0 4px; }
#header h1 { font-size: 1.7em; margin-bottom: 2px; }
#header p  { color: #57606a; margin: 0; font-size: 0.95em; }
.domain-badge { font-size: 0.85em; color: #3b82d4; }
"""

DESCRIPTION = (
    "A single Gradio app that answers text, speech, and image queries "
    "from a multi-domain knowledge base, generates spoken audio responses, "
    "and can generate or caption images."
)

with gr.Blocks(
    title="AI Multimodal Smart Knowledge Assistant",
    css=CSS,
    theme=gr.themes.Soft(),
) as demo:

    gr.HTML(
        '<div id="header">'
        "<h1>🤖 AI Multimodal Smart Knowledge Assistant</h1>"
        f"<p>{DESCRIPTION}</p>"
        "</div>"
    )

    # ── Tab 1: Ask ─────────────────────────────────────────────────────────────
    with gr.Tab("💬 Ask (Text / Speech / Image)"):
        gr.Markdown(
            "Query the knowledge base with **text**, **spoken audio**, or an **image**. "
            "Domains: College · Tourism · Healthcare · Agriculture · Library · Museums · Historical Monuments"
        )
        tts_toggle = gr.Checkbox(label="🔊 Speak the answer (TTS)", value=True)

        with gr.Tabs():
            # ─ Sub-tab: text ─
            with gr.Tab("⌨️ Text"):
                txt_in = gr.Textbox(
                    label="Your question",
                    placeholder="e.g. What crops are grown in the Kharif season?",
                    lines=3,
                )
                txt_btn = gr.Button("Ask", variant="primary")
                txt_answer = gr.Textbox(label="Answer", lines=6, interactive=False)
                txt_audio = gr.Audio(label="Spoken answer", type="filepath", interactive=False)
                txt_domains = gr.Markdown(elem_classes=["domain-badge"])
                txt_btn.click(
                    fn=ask_text,
                    inputs=[txt_in, tts_toggle],
                    outputs=[txt_answer, txt_audio, txt_domains],
                )

            # ─ Sub-tab: speech ─
            with gr.Tab("🎤 Speech"):
                audio_in = gr.Audio(
                    label="Record or upload audio",
                    sources=["microphone", "upload"],
                    type="filepath",
                )
                speech_btn = gr.Button("Transcribe & Ask", variant="primary")
                speech_transcript = gr.Textbox(
                    label="Transcription", lines=2, interactive=False
                )
                speech_answer = gr.Textbox(label="Answer", lines=6, interactive=False)
                speech_audio = gr.Audio(
                    label="Spoken answer", type="filepath", interactive=False
                )
                speech_domains = gr.Markdown(elem_classes=["domain-badge"])
                speech_btn.click(
                    fn=ask_speech,
                    inputs=[audio_in, tts_toggle],
                    outputs=[speech_transcript, speech_answer, speech_audio, speech_domains],
                )

            # ─ Sub-tab: image query ─
            with gr.Tab("🖼️ Image Query"):
                img_in = gr.Image(
                    label="Upload an image to query the knowledge base",
                    type="pil",
                )
                img_query_btn = gr.Button("Caption & Ask", variant="primary")
                img_caption_out = gr.Textbox(
                    label="Auto-generated caption (used as query)", lines=3, interactive=False
                )
                img_answer = gr.Textbox(label="Answer", lines=6, interactive=False)
                img_audio = gr.Audio(
                    label="Spoken answer", type="filepath", interactive=False
                )
                img_domains = gr.Markdown(elem_classes=["domain-badge"])
                img_query_btn.click(
                    fn=ask_image,
                    inputs=[img_in, tts_toggle],
                    outputs=[img_caption_out, img_answer, img_audio, img_domains],
                )

    # ── Tab 2: Generate Image ──────────────────────────────────────────────────
    with gr.Tab("🎨 Generate Image"):
        gr.Markdown(
            "Enter a text prompt and the assistant will generate an image using "
            "**Google Imagen** (falls back to Stable Diffusion if Imagen is unavailable)."
        )
        gen_prompt = gr.Textbox(
            label="Image prompt",
            placeholder="e.g. A majestic elephant walking through lush green rice paddies at sunset",
            lines=2,
        )
        gen_btn = gr.Button("Generate", variant="primary")
        gen_img_out = gr.Image(label="Generated image", type="pil", interactive=False)
        gen_status = gr.Markdown()
        gen_btn.click(
            fn=generate_img,
            inputs=[gen_prompt],
            outputs=[gen_img_out, gen_status],
        )

    # ── Tab 3: Caption Image ───────────────────────────────────────────────────
    with gr.Tab("🔍 Caption Image"):
        gr.Markdown(
            "Upload any image and the assistant will generate a detailed, factual caption."
        )
        cap_img_in = gr.Image(label="Upload image", type="pil")
        cap_btn = gr.Button("Caption", variant="primary")
        cap_out = gr.Textbox(label="Caption", lines=5, interactive=False)
        cap_btn.click(fn=caption_img, inputs=[cap_img_in], outputs=[cap_out])

    gr.Markdown(
        "---\n"
        "**Note:** gTTS requires an internet connection. "
        "RAG index must be built before first use: `python -m src.rag.ingest`  "
        "| Gemini free-tier: [aistudio.google.com](https://aistudio.google.com/apikey)"
    )


# ── Entry point ────────────────────────────────────────────────────────────────

def main():
    cleanup_old_audio()
    demo.queue()          # enable queuing for concurrent requests
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        show_error=True,
    )


if __name__ == "__main__":
    main()
