# AI Multimodal Smart Knowledge Assistant

A single **Gradio** app that accepts **text, speech, or an image** as input,
retrieves relevant context from a multi-domain knowledge base, and responds with
**text + spoken audio**. It also **generates images** from text prompts and
**captions uploaded images**.

```
Text query ──────►│                    │──► normalised text query
Speech (audio) ──►│  Input Router      │──► transcript (STT via Whisper)
Image upload ────►│  (STT / caption)   │──► caption text (Gemini vision)
                  └────────────────────┘
                               │
                               ▼
                  ┌────────────────────┐
                  │   RAG Retriever    │──► top-k chunks from KB
                  │ (LangChain + FAISS)│
                  └────────────────────┘
                               │
                               ▼
                  ┌────────────────────┐
                  │  LLM Answer Gen    │──► grounded text answer
                  │  (Gemini 2.5 Flash)│
                  └────────────────────┘
                               │
               ┌───────────────┴───────────────┐
               ▼                               ▼
   ┌───────────────────┐           ┌──────────────────────┐
   │  TTS (gTTS)       │           │  Text-to-Image        │
   │  spoken answer    │           │  (Imagen / SD)        │
   └───────────────────┘           └──────────────────────┘
```

---

## Knowledge Base Domains

| Domain | Content |
|---|---|
| College | Greenfield University — overview, admissions, student life, clubs |
| Tourism | India destinations, Rajasthan, Kerala, Goa, travel tips |
| Healthcare | Preventive care, common diseases (diabetes, dengue, TB, COVID) |
| Agriculture | Crops & seasons, livestock, horticulture, govt schemes |
| Library | Meadowvale Public Library — services, collections, programmes |
| Museums | National Museum, Indian Museum, CSMVS, Salar Jung, etc. |
| Historical Monuments | Taj Mahal, Red Fort, Hampi, Ellora, Konark, Khajuraho, etc. |

---

## Tech Stack

| Component | Technology |
|---|---|
| UI | Gradio `gr.Blocks` |
| LLM + Vision | `gemini-2.5-flash` via `google-generativeai` |
| Embeddings | `text-embedding-004` via `langchain-google-genai` |
| Vector store | FAISS (local, persisted to `vector_store/`) |
| STT | `openai-whisper` (`base` model, local, no API key) |
| TTS | `gTTS` (internet required) |
| Image captioning | Gemini multimodal vision |
| Image generation | Google Imagen (auto-fallback to Stable Diffusion) |

See [`DECISIONS.md`](DECISIONS.md) for all substitutions from the spec's suggested stack.

---

## Requirements

- Python 3.10 +
- A free **Google API key** from [aistudio.google.com/apikey](https://aistudio.google.com/apikey)
- Internet connection (for Gemini API calls and gTTS)
- ~1 GB disk space for the Whisper `base` model (downloaded on first run)

---

## Setup

### 1. Create and activate a virtual environment

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate
```

### 2. Install dependencies (ordered smallest → largest)

```bash
pip install python-dotenv
pip install gTTS
pip install Pillow
pip install tenacity
pip install numpy
pip install scipy                        # needed for WAV writing in STT helper
pip install google-generativeai
pip install langchain langchain-community langchain-google-genai
pip install faiss-cpu
pip install gradio
pip install openai-whisper               # downloads ~150 MB ffmpeg-dependent model on first use
```

> **Optional — Stable Diffusion fallback** (only if Imagen is gated behind billing):
> ```bash
> pip install diffusers transformers accelerate torch
> ```

### 3. Set your API key

```bash
cp .env.example .env
# Edit .env and replace "your_key_here" with your Google API key
```

### 4. Build the vector store (one-time, ~1–2 minutes)

```bash
python -m src.rag.ingest
```

This reads all Markdown files under `data/knowledge_base/`, chunks them,
embeds them with `text-embedding-004`, and saves the FAISS index to
`vector_store/faiss_index/`.

### 5. Run the app

```bash
python src/app.py
```

Open [http://localhost:7860](http://localhost:7860) in your browser.

---

## Usage

### Ask tab

| Sub-tab | What to do |
|---|---|
| ⌨️ Text | Type a question and click **Ask** |
| 🎤 Speech | Record via microphone or upload an audio file, then **Transcribe & Ask** |
| 🖼️ Image Query | Upload an image — Gemini captions it and retrieves relevant KB chunks |

Toggle **🔊 Speak the answer** to enable/disable TTS audio output.

### Generate Image tab

Enter any descriptive text prompt and click **Generate**. Uses Imagen if available,
otherwise Stable Diffusion locally.

### Caption Image tab

Upload any image and click **Caption** to get a detailed factual description.

---

## Running Tests

```bash
pip install pytest
pytest tests/ -v
```

All tests are fully mocked — no API key or model downloads required to run them.

---

## Known Limitations

1. **gTTS requires internet** — TTS will fail without a network connection.
2. **Gemini free-tier rate limits** — rapid repeated queries may hit 429 errors;
   the built-in exponential-backoff retry handles most cases.
3. **Whisper first-run download** — the `base` model (~145 MB) is downloaded from
   the internet on first `transcribe()` call. Use `WHISPER_MODEL_SIZE=tiny` in
   `.env` for faster startup.
4. **Imagen quota** — Google Imagen may not be available on all free-tier accounts.
   Set `IMAGE_BACKEND=stable_diffusion` in `.env` if Imagen raises a billing error.
5. **Knowledge base is fictional** — all college/library names and statistics are
   sample/demo data, not real institutional information.
6. **CPU latency** — STT + retrieval + LLM + TTS chained takes 10–30 s on CPU.
   A loading spinner in the Gradio UI makes this visible.

---

## Project Structure

```
.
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
│   ├── config.py
│   ├── stt.py
│   ├── tts.py
│   ├── llm.py
│   ├── pipeline.py
│   ├── app.py
│   ├── vision/
│   │   ├── captioning.py
│   │   └── image_generation.py
│   └── rag/
│       ├── ingest.py
│       └── retriever.py
├── tests/
│   ├── test_stt.py
│   ├── test_tts.py
│   ├── test_captioning.py
│   ├── test_rag.py
│   └── test_pipeline.py
└── vector_store/         # created by ingest.py
    └── faiss_index/
```
