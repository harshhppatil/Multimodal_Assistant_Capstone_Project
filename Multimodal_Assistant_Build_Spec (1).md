# AI Multimodal Smart Knowledge Assistant
### Build Specification for AI Coding Agents

**Instruction to the AI agent reading this file:** you are building this entire project autonomously. Read this document fully before writing any code. Then execute Section 6 ("Build Order") top to bottom, one step at a time, without stopping to ask the user what to do next — everything you need (architecture, tech choices, file structure, API key setup, what "done" looks like) is already specified below. Only pause and ask the user a question if you hit something genuinely undecidable from this document (e.g. a missing API key, a package that fails to install, an Imagen quota block). After each numbered build step, briefly report what you did before moving to the next one, so the user can follow along — but keep going through the full list rather than waiting for a go-ahead each time. Where a decision is left open, pick the most standard, well-documented option and log it in `DECISIONS.md` rather than asking.

---

## 1. Project Summary

A single Gradio app that accepts **text, speech, or an image** as input, retrieves relevant context from a small **multimodal knowledge base**, and answers with **text + spoken audio**, with a separate capability to **generate images from text prompts** and **caption uploaded images**.

Three functional modules, all sharing one UI and one backend:
- **Module 1 — Text & Speech**: STT in, LLM answer, TTS out.
- **Module 2 — Vision**: image captioning + text-to-image generation.
- **Module 3 — Multimodal RAG**: retrieval over a small knowledge base spanning College, Tourism, Healthcare, Agriculture, Library, Museums, Historical Monuments.

---

## 2. Architecture

```
                        ┌─────────────────────┐
   Text query ─────────►│                      │
   Speech (audio) ─────►│   Input Router        │──► normalized text query
   Image upload ───────►│  (STT / caption path) │──► caption text (if image)
                        └─────────────────────┘
                                   │
                                   ▼
                        ┌─────────────────────┐
                        │   RAG Retriever       │──► top-k chunks from KB
                        │  (LangChain + vector  │
                        │   store)               │
                        └─────────────────────┘
                                   │
                                   ▼
                        ┌─────────────────────┐
                        │   LLM Answer Gen      │──► text answer
                        │ (grounded in context) │
                        └─────────────────────┘
                                   │
                       ┌───────────┴───────────┐
                       ▼                       ▼
              ┌────────────────┐     ┌──────────────────┐
              │  TTS (speech    │     │  Text-to-Image     │
              │  output)        │     │  (on-demand, if     │
              │                 │     │  user requests an   │
              │                 │     │  image generation)  │
              └────────────────┘     └──────────────────┘
```

**Key design decision:** image upload can enter the pipeline two ways — (a) as the primary query (user wants to know about an uploaded photo → caption becomes/augments the query text), or (b) the user separately asks the assistant to *generate* a new image from a prompt (unrelated to RAG). Keep these as two distinct UI actions so they aren't conflated in code.

---

## 3. Module Breakdown

### Module 1 — Text & Speech
- **Text input**: plain Gradio `Textbox`.
- **Speech input**: Gradio `Audio` (microphone or file) → **Whisper** (local `openai-whisper` or `faster-whisper` for CPU-friendliness) → transcript text.
- **Text response**: LLM answer, grounded in retrieved context (Module 3).
- **Speech response**: answer text → **gTTS** → playable audio output in Gradio.

### Module 2 — Vision
- **Image captioning**: uploaded image → vision-language model → one-paragraph caption. The brief specifies a Llama Vision model, but since the project is running on a single Gemini API key, using **Gemini's native multimodal vision** (pass the image straight to the same `gemini-2.5-flash`/`gemini-2.5-pro` call used for text) is a reasonable, well-documented substitution — one fewer model/API to install and manage. A CLIP+BLIP local fallback is acceptable if Gemini vision calls aren't wanted for this path. Document whichever choice is made in `DECISIONS.md`, since it deviates from the brief's suggested tech table.
- **Image generation**: text prompt → generated image. The brief specifies DALL·E (OpenAI). Since only a Gemini key is available, the natural substitution is **Google's Imagen** via the same Google AI Studio account (check current free-tier availability — image generation quotas are often more restricted than text) — a Stable Diffusion fallback (local or hosted) is acceptable if Imagen isn't accessible on the free tier. Document whichever is used in `DECISIONS.md`.

### Module 3 — Multimodal RAG
- **Knowledge base**: a small curated set of documents (markdown/text/PDF) across the 7 domains listed in the brief (College, Tourism, Healthcare, Agriculture, Library, Museums, Historical Monuments). Aim for a handful of documents per domain — enough for meaningful retrieval, not a huge corpus.
- **"Multimodal" retrieval**: at minimum, retrieval is text-based (chunked KB docs embedded and searched via LangChain + a vector store). To genuinely earn the "multimodal" label, index a few images per domain too (e.g. embed image captions or use a CLIP embedding space) so an uploaded image can retrieve relevant KB entries by visual similarity, not just its generated caption text. Keep this as a clearly separated retriever so it can be demoed independently.
- **Grounded generation**: the LLM answer must cite/reflect retrieved chunks, not just answer from parametric knowledge — mirror the "don't hallucinate" discipline from the CampusAI Lite project even though there's no separate Validation Agent here (a lightweight grounding check in the prompt is sufficient for this project's scope).

---

## 4. Tech Stack

| Component | Suggested (per brief) | Notes |
|---|---|---|
| UI | Gradio (`gr.Blocks` — needed for the multi-tab/multi-modality layout) | |
| Speech-to-Text | Whisper | local `openai-whisper` or `faster-whisper` — no API key needed |
| Text-to-Speech | gTTS | simplest path; note it requires internet |
| Image Captioning | Gemini multimodal vision (`gemini-2.5-flash`) | substitution for the brief's Llama Vision suggestion, to stay on one API key; fallback: BLIP/CLIP locally |
| Image Generation | Google Imagen (via the same Gemini/AI Studio key) | substitution for the brief's DALL·E suggestion; fallback: Stable Diffusion if Imagen isn't available on the free tier |
| Retrieval | LangChain + a vector store (FAISS/Chroma) | |
| LLM | **Google Gemini API (free tier, e.g. `gemini-2.5-flash`)** via `langchain-google-genai` | keep it swappable via `.env` so any provider can be dropped in later |
| Embeddings | Google's `text-embedding-004` (or current Gemini embedding model) via `langchain-google-genai` | keeps ingestion on the same free key rather than adding a second provider |

The brief explicitly flags this table as subject to change with current trends — confirm model availability at build time rather than assuming names above are current, and record whatever substitutions are made in `DECISIONS.md`.

---

## 5. Repository Structure

```
multimodal-assistant/
├── README.md
├── DECISIONS.md
├── requirements.txt
├── .env.example
├── data/
│   └── knowledge_base/
│       ├── college/
│       ├── tourism/
│       ├── healthcare/
│       ├── agriculture/
│       ├── library/
│       ├── museums/
│       └── historical_monuments/
├── src/
│   ├── config.py                 # env loading, model client setup
│   ├── stt.py                    # Whisper wrapper
│   ├── tts.py                    # gTTS wrapper
│   ├── vision/
│   │   ├── captioning.py
│   │   └── image_generation.py
│   ├── rag/
│   │   ├── ingest.py             # builds/loads the vector store from data/knowledge_base
│   │   └── retriever.py
│   ├── llm.py                    # grounded answer generation
│   ├── pipeline.py                # orchestrates: input → (STT/caption) → retrieve → answer → (TTS)
│   └── app.py                     # Gradio Blocks UI, wires everything together
└── tests/
    ├── test_stt.py
    ├── test_tts.py
    ├── test_captioning.py
    ├── test_rag.py
    └── test_pipeline.py
```

---

## 6. Build Order

1. **Scaffold** repo structure; write `requirements.txt`, `.env.example`.
2. **Knowledge base** — populate `data/knowledge_base/` with real, concise content across all 7 domains (a few short docs each is fine).
3. **RAG ingest + retriever** (`src/rag/`) — chunk, embed, build vector store; test retrieval quality with a handful of manual queries per domain before moving on.
4. **STT** (`src/stt.py`) — wrap Whisper, test with a couple of short audio samples.
5. **TTS** (`src/tts.py`) — wrap gTTS, test that output audio plays correctly in Gradio.
6. **Image captioning** (`src/vision/captioning.py`) — wire the vision model, test on a few sample images.
7. **Image generation** (`src/vision/image_generation.py`) — wire DALL·E/fallback, test with a couple of prompts.
8. **LLM answer generation** (`src/llm.py`) — prompt template that takes `(query, retrieved_chunks)` → grounded answer; explicitly instruct the model to say when the KB doesn't cover the question rather than guessing.
9. **Pipeline** (`src/pipeline.py`) — orchestrate the full flow per the architecture diagram in section 2, handling all three input types.
10. **Gradio UI** (`src/app.py`) — build with `gr.Blocks`/`gr.Tabs`: one tab for Ask (text/speech/image query → text+speech answer), one tab for Generate Image (prompt → image).
11. **End-to-end test pass** — run at least 2 queries per KB domain (text and speech), 2 image-caption tests, 2 image-generation tests, and confirm audio output plays back correctly.
12. **README** — setup, API keys needed, how to run, architecture diagram, known limitations (e.g. gTTS needs internet, model substitutions made).

---

## 7. Evaluation Checklist

- [ ] Text input → correct, KB-grounded text answer
- [ ] Speech input → accurate transcription → correct answer
- [ ] Text answer → correct, intelligible spoken output
- [ ] Image upload → accurate, relevant caption
- [ ] Text prompt → reasonable generated image
- [ ] RAG retrieval returns relevant chunks across all 7 KB domains (demonstrate with a query per domain)
- [ ] Assistant declines/flags gracefully when a query is outside the KB's coverage, rather than fabricating an answer
- [ ] Single unified Gradio interface, no separate scripts needed to demo each modality
- [ ] `.env.example` documents every required API key/model endpoint
- [ ] `DECISIONS.md` logs any tech-stack substitutions and why

---

## 8. Guidance Notes for the Building Agent

- **Build and test each modality in isolation first** (steps 4–7) before wiring the pipeline — multimodal bugs are much harder to debug once STT, captioning, retrieval, and TTS are all chained together.
- **Single-key setup**: this build runs on one `GOOGLE_API_KEY`/`GEMINI_API_KEY` (free tier, from https://aistudio.google.com/apikey) covering the LLM, embeddings, vision captioning, and — if available on the free tier — Imagen. STT (Whisper) and TTS (gTTS) don't need API keys at all. If Imagen turns out to be gated behind billing, fall back to a local Stable Diffusion setup for image generation only, and note it in `DECISIONS.md`. `.env.example` should list a single `GOOGLE_API_KEY=` plus `LLM_MODEL=gemini-2.5-flash` — no other provider keys needed unless a fallback is used.
- **Gemini free-tier rate limits**: a single query can trigger 2-3 Gemini calls (retrieval-adjacent reasoning, answer generation, and possibly a captioning call) — fine for normal use, but add basic retry-with-backoff around Gemini calls so the end-to-end test pass (step 11) doesn't trip requests-per-minute limits.
- **Don't let "multimodal RAG" collapse into plain text RAG** — even a minimal image-aware retrieval path (e.g. captioning an uploaded image, then retrieving on the caption) satisfies the brief; true CLIP-embedding image retrieval is a nice-to-have if time allows.
- **Latency matters for a live demo** — STT + retrieval + LLM + TTS chained sequentially can feel slow; show a loading state in Gradio, and consider caching the vector store rather than rebuilding it on every launch.
- **Sample content only** — the knowledge base is a demo corpus, not real institutional data; keep it clearly fictional/generic per domain unless the user wants to plug in real content.

---

## 9. How to Run This With Any Coding Agent

Put this file in the repo root as `SPEC.md`. Then give the agent one message:

> "Read SPEC.md completely, then build this project end-to-end by working through Section 6 in order. Commit after each numbered step. Report progress as you go, but don't stop for approval between steps unless you hit something this document doesn't answer."

That's it — one message, not a running conversation. The agent has everything it needs in Section 6 (build order), Section 7 (what "correct" looks like), and Section 8 (scope guardrails, including which pieces are safe to build in isolation first). If a step produces something wrong, point at the specific step number when you correct it (*"redo step 5 — the vision captioning call isn't grounded in the actual uploaded image"*) rather than re-explaining the whole project.

If the agent stalls, loses context, or you're switching tools mid-build (e.g. Bob → Antigravity), the same opening message works unchanged — it doesn't matter which agent is reading it.

---

## 10. Definition of Done

A single Gradio app runs locally where a user can: type or speak a question and get a spoken + written answer grounded in the multi-domain knowledge base; upload an image and receive an accurate caption; and generate a new image from a text prompt — with all model/API substitutions clearly documented.
