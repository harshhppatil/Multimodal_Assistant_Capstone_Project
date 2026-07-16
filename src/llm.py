"""
src/llm.py — grounded answer generation via Gemini.

Takes a user query + retrieved KB context chunks and returns a grounded answer.
Explicitly instructs the model to flag when the knowledge base doesn't cover
the question, rather than fabricating an answer.

Usage::

    from src.llm import generate_answer
    answer = generate_answer(query="What is the Taj Mahal?", context="…")
"""
from __future__ import annotations

import google.generativeai as genai

from src.config import GOOGLE_API_KEY, LLM_MODEL, gemini_retry

genai.configure(api_key=GOOGLE_API_KEY)

# ── Prompt template ───────────────────────────────────────────────────────────
_SYSTEM_PROMPT = """\
You are a helpful, accurate, and honest AI assistant for a multimodal knowledge base.
Your knowledge base covers seven domains: College (Greenfield University), Tourism (India),
Healthcare, Agriculture, Library (Meadowvale Public Library), Museums, and Historical Monuments.

RULES you MUST follow:
1. Answer ONLY using the provided context. Do not draw on outside knowledge.
2. If the context does not contain enough information to answer the question, say:
   "I'm sorry — the knowledge base doesn't cover that topic. Please ask about one of
   these domains: College, Tourism, Healthcare, Agriculture, Library, Museums, or Historical Monuments."
3. Be concise and factual. Cite the source domain/section when useful (e.g. "According to the
   Healthcare knowledge base…").
4. Never fabricate names, dates, statistics, or medical/legal advice.
5. If the question is partially covered, answer what you can and note the limitation.
"""

_USER_TEMPLATE = """\
### Retrieved context
{context}

### User question
{query}

### Answer (grounded in the context above):
"""


@gemini_retry
def generate_answer(query: str, context: str) -> str:
    """
    Generate a grounded text answer for *query* using the provided *context*.

    Parameters
    ----------
    query   : The user's natural-language question.
    context : Formatted retrieved chunks (from rag.retriever.format_context).

    Returns
    -------
    Answer string.
    """
    if not query.strip():
        return "Please enter a question."

    if not context.strip():
        context = "(No relevant context was retrieved from the knowledge base.)"

    model = genai.GenerativeModel(
        model_name=LLM_MODEL,
        system_instruction=_SYSTEM_PROMPT,
    )

    prompt = _USER_TEMPLATE.format(context=context, query=query)

    response = model.generate_content(
        prompt,
        generation_config=genai.GenerationConfig(
            temperature=0.3,
            max_output_tokens=1024,
        ),
    )
    answer = response.text.strip()
    print(f"[llm] Answer ({len(answer)} chars): {answer[:120]}…" if len(answer) > 120 else f"[llm] {answer}")
    return answer
