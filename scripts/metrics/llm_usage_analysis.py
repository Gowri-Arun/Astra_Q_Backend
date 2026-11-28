#!/usr/bin/env python3
"""
scripts/metrics/llm_usage_analysis.py
Analyze LLM usage reduction through deterministic paths.
"""

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "artifacts" / "metrics"
sys.path.insert(0, str(ROOT))


def count_deterministic_queries():
    """Count queries that can be handled without LLM from domain analysis."""
    from backend.api.router_logic import (
        is_greeting,
        is_memory_write,
        is_memory_recall,
        needs_gemini,
        decide_mode,
    )
    from backend.api.glossary import lookup_glossary

    test_queries = [
        # Greetings (no LLM)
        "hello",
        "hi there",
        "good morning",
        "how are you",
        "bye",
        "thanks",
        "who are you",
        "what can you help me with",
        "hey",
        "sup",
        # Memory operations (no LLM)
        "remember that my name is Gowri",
        "remember that my test keyword is ASTRA-42",
        "note that my deadline is Friday",
        "what is my name",
        "do you remember my keyword",
        "what did I ask you to remember",
        # Glossary lookups (no LLM)
        "what is INSAT",
        "what is SST",
        "what is UTH",
        "what is AMV",
        "what is MOSDAC",
        "what is OLR",
        "what is TIR",
        "what is WV",
        "define INSAT-3D",
        "what are AMVs",
        # Deterministic KG listings (no LLM if clean answer)
        "which products does INSAT-3D provide",
        "which satellites observe rainfall",
        "list all satellites",
        # RAG queries (needs Gemini)
        "explain how SST is measured",
        "tell me about ocean color products",
        "how does cloud detection work",
        "compare INSAT-3D and Oceansat-2",
        "what is the difference between TIR and WV channels",
        # KG + RAG (needs Gemini for explanation)
        "explain INSAT-3D and its products",
        "describe the rainfall retrieval algorithm",
        # Irrelevant / open-ended (needs Gemini)
        "tell me a joke",
        "what is the weather today",
    ]

    deterministic_count = 0
    llm_count = 0
    breakdown = {"greeting": 0, "memory": 0, "glossary": 0, "kg_listing": 0, "rag": 0, "both": 0, "other": 0}

    for q in test_queries:
        mode = decide_mode(q)
        if is_greeting(q):
            breakdown["greeting"] += 1
            deterministic_count += 1
        elif is_memory_write(q) or is_memory_recall(q):
            breakdown["memory"] += 1
            deterministic_count += 1
        elif lookup_glossary(q):
            breakdown["glossary"] += 1
            deterministic_count += 1
        elif mode.value == "kg":
            breakdown["kg_listing"] += 1
            deterministic_count += 1
        elif not needs_gemini(q):
            deterministic_count += 1
            breakdown["other"] += 1
        else:
            if mode.value == "rag":
                breakdown["rag"] += 1
            elif mode.value == "both":
                breakdown["both"] += 1
            else:
                breakdown["other"] += 1
            llm_count += 1

    total = len(test_queries)
    return {
        "total_test_queries": total,
        "deterministic_count": deterministic_count,
        "llm_required_count": llm_count,
        "deterministic_percentage": round(deterministic_count / total * 100, 1) if total else 0,
        "breakdown": breakdown,
    }


def estimate_cost_per_1000_queries():
    """Estimate cost based on typical query patterns."""
    det = count_deterministic_queries()
    det_pct = det["deterministic_percentage"] / 100
    llm_pct = 1 - det_pct

    avg_input_tokens = 800
    avg_output_tokens = 300

    queries_per_1000_llm = int(1000 * llm_pct)
    queries_per_1000_det = int(1000 * det_pct)

    total_input_tokens = queries_per_1000_llm * avg_input_tokens
    total_output_tokens = queries_per_1000_llm * avg_output_tokens

    return {
        "queries_per_1000": 1000,
        "deterministic_queries": queries_per_1000_det,
        "llm_queries": queries_per_1000_llm,
        "deterministic_percentage": det["deterministic_percentage"],
        "avg_input_tokens_per_llm_query": avg_input_tokens,
        "avg_output_tokens_per_llm_query": avg_output_tokens,
        "total_input_tokens": total_input_tokens,
        "total_output_tokens": total_output_tokens,
        "note": "Cost estimates depend on Gemini model pricing. Configure via GEMINI_MODEL_COST env vars.",
        "cache_savings": "Additional reduction possible through answer cache (24h TTL, up to 500 entries)",
    }


def count_gemini_fallback_models():
    raw = os.getenv("GEMINI_MODELS", "gemini-2.5-flash-lite,gemini-2.5-flash")
    models = [m.strip() for m in raw.split(",") if m.strip()]
    return {"models": models, "count": len(models)}


def main():
    ARTIFACTS.mkdir(parents=True, exist_ok=True)

    analysis = {
        "deterministic_path_analysis": count_deterministic_queries(),
        "cost_estimate_per_1000_queries": estimate_cost_per_1000_queries(),
        "gemini_model_cascade": count_gemini_fallback_models(),
        "llm_usage_config": {
            "max_output_tokens": int(os.getenv("MAX_OUTPUT_TOKENS", "700")),
            "rag_top_k": int(os.getenv("RAG_TOP_K", "3")),
            "rag_history_messages": int(os.getenv("RAG_HISTORY_MESSAGES", "4")),
        },
    }

    output_path = ARTIFACTS / "llm_usage_results.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(analysis, f, indent=2, default=str)

    print(f"LLM usage analysis written to {output_path}")
    print(json.dumps(analysis, indent=2, default=str))


if __name__ == "__main__":
    main()
