# DECISIONS.md — Tech-Stack Substitutions & Design Choices

This file records every place where the implementation diverges from the literal
tech table in the spec, and explains why.

---

## D-01  Image Captioning — Gemini multimodal vision instead of Llama Vision

**Spec suggestion:** Llama Vision (local model)  
**What we built:** `gemini-2.5-flash` multimodal vision via `google-generativeai`

**Reason:** The project is constrained to a single Google / Gemini API key.
Sending the image bytes directly to the same Gemini model used for text keeps
the dependency count low (no second model to download or host) and produces
higher-quality captions on the free tier than a quantised local Llama Vision
model would on CPU.  
**Fallback:** If Gemini vision calls are not desired, swap `captioning.py` for a
BLIP local model — the interface (function signature) is identical.

---

## D-02  Image Generation — Google Imagen (free-tier check at runtime) with
##         Stable Diffusion fallback

**Spec suggestion:** DALL·E (OpenAI)  
**What we built:** Google Imagen via `google-generativeai` (`imagen-3.0-generate-002`),
with automatic fallback to `diffusers` (Stable Diffusion v1-5) if Imagen raises
a `PermissionDenied` / billing-required error.

**Reason:** Only a Gemini/Google key is available; DALL·E requires an OpenAI key.
Imagen lives in the same Google AI Studio account and uses the same key.
If Imagen is gated behind billing on a given account, the fallback activates
automatically — no code change needed, just set `IMAGE_BACKEND=stable_diffusion`
in `.env`.

---

## D-03  Embeddings — `text-embedding-004` (Google)

**Spec suggestion:** any embedding model  
**What we built:** `models/text-embedding-004` via `langchain-google-genai`

**Reason:** Same free key, no extra provider. Supports up to 2 048-dimension
embeddings and handles the domain mix well.

---

## D-04  Vector store — FAISS (local, persisted to disk)

**Spec suggestion:** FAISS or Chroma  
**What we built:** `faiss-cpu` with LangChain's `FAISS` wrapper, saved to
`vector_store/faiss_index/`

**Reason:** FAISS is the lightest dependency, needs no server, and is easy to
persist/reload so the index survives restarts without re-embedding.

---

## D-05  STT — `openai-whisper` (local, no API key)

**Spec suggestion:** Whisper  
**What we built:** `openai-whisper` with `base` model as default (overridable via
`WHISPER_MODEL_SIZE` in `.env`)

**Reason:** Fully offline, no billing, and the `base` model gives acceptable
accuracy for a demo. Swap to `faster-whisper` by changing `STT_BACKEND=faster_whisper`
in `.env` — the interface is identical.

---

## D-06  "Multimodal" in RAG — caption-then-retrieve

**Spec suggestion:** CLIP embedding of images for visual-similarity retrieval (nice-to-have)  
**What we built:** caption-then-retrieve — when an image is uploaded as a query,
Gemini generates a caption; that caption text drives the vector retrieval.

**Reason:** Satisfies the brief's stated minimum ("captioning an uploaded image,
then retrieving on the caption"). True CLIP-embedding image retrieval requires
indexing every KB image, which adds significant compute and storage for a demo
corpus. A TODO is left in `src/rag/retriever.py` to swap in CLIP embeddings
when needed.

---

## D-07  Retry / rate-limit handling

Added `tenacity`-based exponential-backoff decorator around all Gemini API calls
(`src/config.py → gemini_retry`). Default: 3 retries, 5-second initial wait,
exponential back-off. Values configurable via `.env`.
