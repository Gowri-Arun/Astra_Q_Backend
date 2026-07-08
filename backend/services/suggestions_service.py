"""
backend/services/suggestions_service.py
Generate three short follow-up questions for a Q&A exchange.

One cheap Gemini call (first model in GEMINI_MODELS, tiny token budget),
cached by question hash; falls back to domain-term heuristics when the
API key is missing or quota is exhausted.
"""

import logging
import os
import re

from backend.answer_cache import get_cached_answer, set_cached_answer
from backend.domain_terms import PRODUCT_KEYWORDS, extract_satellite

logger = logging.getLogger(__name__)

_SUGGESTIONS_MODE = "suggestions"
_MAX_SUGGESTIONS = 3


def _heuristic_suggestions(question: str, answer: str) -> list[str]:
    """Deterministic fallbacks built from entities found in the exchange."""
    text = f"{question} {answer}"
    suggestions: list[str] = []

    satellite = extract_satellite(text)
    if satellite:
        suggestions.append(f"Which data products does {satellite} provide?")
        suggestions.append(f"What payloads does {satellite} carry?")

    for kw in PRODUCT_KEYWORDS:
        if kw in text.lower():
            suggestions.append(f"Which satellites observe {kw}?")
            break

    defaults = [
        "What data products are available on MOSDAC?",
        "How is sea surface temperature measured from satellites?",
        "Which satellites monitor rainfall over India?",
    ]
    for d in defaults:
        if len(suggestions) >= _MAX_SUGGESTIONS:
            break
        if d not in suggestions:
            suggestions.append(d)

    return suggestions[:_MAX_SUGGESTIONS]


def _parse_suggestions(raw: str) -> list[str]:
    lines = []
    for line in raw.splitlines():
        cleaned = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip()
        cleaned = cleaned.strip('"')
        if cleaned.endswith("?") and 10 <= len(cleaned) <= 120:
            lines.append(cleaned)
    return lines[:_MAX_SUGGESTIONS]


def generate_suggestions(question: str, answer: str) -> list[str]:
    cache_key = f"suggest:{question}"
    cached = get_cached_answer(cache_key, _SUGGESTIONS_MODE)
    if cached and cached.get("suggestions"):
        return cached["suggestions"]

    suggestions: list[str] = []
    api_key = os.getenv("GEMINI_API_KEY")
    if api_key:
        try:
            import google.generativeai as genai

            genai.configure(api_key=api_key)
            models = os.getenv("GEMINI_MODELS", "gemini-2.5-flash-lite")
            model_name = models.split(",")[0].strip()
            model = genai.GenerativeModel(model_name)

            prompt = (
                "You suggest follow-up questions for a satellite-data assistant. "
                "Based on this exchange, write exactly 3 short follow-up questions "
                "(each under 12 words, each on its own line, each ending with '?'). "
                "Output ONLY the 3 questions.\n\n"
                f"Question: {question[:500]}\n\nAnswer: {answer[:1500]}"
            )
            response = model.generate_content(
                prompt,
                generation_config={"max_output_tokens": 80, "temperature": 0.7},
            )
            suggestions = _parse_suggestions(response.text or "")
        except Exception as e:
            logger.warning("Suggestion generation failed, using heuristics: %s", e)

    if len(suggestions) < _MAX_SUGGESTIONS:
        for s in _heuristic_suggestions(question, answer):
            if len(suggestions) >= _MAX_SUGGESTIONS:
                break
            if s not in suggestions:
                suggestions.append(s)

    set_cached_answer(cache_key, _SUGGESTIONS_MODE, {"suggestions": suggestions})
    return suggestions
