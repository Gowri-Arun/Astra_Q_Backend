#!/usr/bin/env python3
"""
evaluation/run_evaluation.py
AstraQ RAG evaluation suite with three distinct modes:
  - static: dataset validation, route classification, corpus checks
  - retrieval: real FAISS retrieval without Gemini (Recall@K, MRR, baselines)
  - live: full end-to-end with all services (not yet implemented)
"""
import argparse
import json
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT / "evaluation"
RESULTS_DIR = EVAL_DIR / "results"
DATASET_PATH = EVAL_DIR / "dataset.jsonl"

sys.path.insert(0, str(ROOT))

from evaluation.core.source_matching import (  # noqa: E402
    normalize_source,
    any_source_matches,
)


def load_dataset():
    questions = []
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                questions.append(json.loads(line))
    return questions


# ─── STATIC MODE ────────────────────────────────────────────

def run_static(questions):
    """Dataset validation, route classification, corpus checks."""
    from backend.api.router_logic import decide_mode

    routing_results = []
    for q in questions:
        predicted = decide_mode(q["question"]).value
        expected = q["expected_mode"]
        routing_results.append({
            "id": q["id"],
            "question": q["question"],
            "expected_mode": expected,
            "predicted_mode": predicted,
            "correct": expected == predicted,
            "category": q["category"],
        })

    correct = sum(1 for r in routing_results if r["correct"])
    total = len(routing_results)
    accuracy = correct / total if total else 0

    # Per-mode metrics
    mode_tp = defaultdict(int)
    mode_fp = defaultdict(int)
    mode_fn = defaultdict(int)
    for r in routing_results:
        exp, pred = r["expected_mode"], r["predicted_mode"]
        if exp == pred:
            mode_tp[exp] += 1
        else:
            mode_fp[pred] += 1
            mode_fn[exp] += 1

    per_mode = {}
    all_modes = set(list(mode_tp.keys()) + list(mode_fp.keys()) + list(mode_fn.keys()))
    for mode in all_modes:
        tp, fp, fn = mode_tp[mode], mode_fp[mode], mode_fn[mode]
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        per_mode[mode] = {"precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4), "support": tp + fn}

    # Category accuracy
    cat_accuracy = defaultdict(lambda: {"correct": 0, "total": 0})
    for r in routing_results:
        cat_accuracy[r["category"]]["total"] += 1
        if r["correct"]:
            cat_accuracy[r["category"]]["correct"] += 1

    # Deterministic path analysis
    from backend.api.router_logic import is_greeting, is_memory_write, is_memory_recall, needs_gemini
    from backend.api.glossary import lookup_glossary

    det_count = 0
    det_breakdown = defaultdict(int)
    for q in questions:
        q_text = q["question"]
        if is_greeting(q_text.lower().strip()):
            det_count += 1
            det_breakdown["greeting"] += 1
        elif is_memory_write(q_text) or is_memory_recall(q_text):
            det_count += 1
            det_breakdown["memory"] += 1
        elif lookup_glossary(q_text):
            det_count += 1
            det_breakdown["glossary"] += 1
        elif not needs_gemini(q_text):
            det_count += 1
            det_breakdown["other_deterministic"] += 1
        else:
            det_breakdown["requires_llm"] += 1

    # Dataset validity checks
    faiss_available = (ROOT / "rag_pipeline" / "faiss_store" / "index.faiss").exists()
    from collections import Counter
    mode_dist = Counter(q["expected_mode"] for q in questions)
    cat_dist = Counter(q["category"] for q in questions)

    summary = {
        "mode": "static",
        "description": "Dataset validation, route classification, corpus checks",
        "total_questions": total,
        "routing_accuracy": round(accuracy, 4),
        "correct": correct,
        "per_mode": per_mode,
        "category_accuracy": {k: {"accuracy": round(v["correct"] / v["total"], 4) if v["total"] else 0, **v} for k, v in cat_accuracy.items()},
        "deterministic_path": {
            "count": det_count,
            "percentage": round(det_count / total * 100, 1) if total else 0,
            "breakdown": dict(det_breakdown),
        },
        "dataset_validity": {
            "faiss_index_available": faiss_available,
            "mode_distribution": dict(mode_dist),
            "category_distribution": dict(cat_dist),
        },
    }

    return summary, routing_results


# ─── RETRIEVAL MODE ────────────────────────────────────────

def _eligible_for_retrieval(q):
    """Determine if a question is eligible for retrieval evaluation."""
    mode = q.get("expected_mode", "")
    category = q.get("category", "")
    expected_sources = q.get("expected_sources", [])

    # Skip if no expected sources
    if not expected_sources:
        return False

    # Skip greetings, memory, irrelevant, no_answer
    if category in ("greeting", "memory", "irrelevant", "no_answer"):
        return False

    # Skip chat-only modes (glossary lookups)
    if mode == "chat":
        return False

    return True


def _classify_failure(q, retrieved_sources, first_relevant_rank, hit_at_k):
    """Classify the likely failure category for a retrieval miss."""
    expected = q.get("expected_sources", [])
    category = q.get("category", "")
    difficulty = q.get("difficulty", "")

    if first_relevant_rank is not None:
        return None  # Not a failure

    if not expected:
        return "incorrect_expected_source"

    # Check if any expected source exists in FAISS at all
    try:
        import pickle
        pkl_path = ROOT / "rag_pipeline" / "faiss_store" / "index.pkl"
        with open(pkl_path, "rb") as f:
            data = pickle.load(f)
        docstore = data[0]
        all_faiss_sources = set()
        for doc in docstore._dict.values():
            src = doc.metadata.get("source", "")
            if src:
                all_faiss_sources.add(normalize_source(src))

        any_expected_in_faiss = False
        for exp in expected:
            if normalize_source(exp) in all_faiss_sources:
                any_expected_in_faiss = True
                break

        if not any_expected_in_faiss:
            return "source_metadata_mismatch"

        # Check query quality
        if difficulty == "hard" and len(q.get("question", "").split()) < 5:
            return "weak_query_wording"

        if category in ("cross_document", "multi_hop"):
            return "ranking_failure"

        if not retrieved_sources:
            return "embedding_mismatch"

        return "ranking_failure"

    except Exception:
        return "unknown"


def run_retrieval(questions, k_values=(1, 3, 5, 10)):
    """Real FAISS retrieval without Gemini. Tests Recall@K, MRR, source hit rate."""
    from rag_pipeline.retrieve import _expand_query

    try:
        from rag_pipeline.retrieve import _get_retriever, _get_vectorstore
    except Exception as e:
        return {"mode": "retrieval", "status": "unavailable", "reason": str(e)}, [], []

    # Load index with timing
    cold_start = time.perf_counter()
    retriever = _get_retriever()
    vectorstore = _get_vectorstore()
    cold_load_time = (time.perf_counter() - cold_start) * 1000

    # Get all source names from docstore
    all_sources = set()
    if hasattr(vectorstore, "docstore") and hasattr(vectorstore.docstore, "_dict"):
        for doc in vectorstore.docstore._dict.values():
            src = doc.metadata.get("source", "")
            if src:
                all_sources.add(src)
                all_sources.add(normalize_source(src))

    # Filter eligible questions
    eligible = [q for q in questions if _eligible_for_retrieval(q)]
    non_eligible = [q for q in questions if not _eligible_for_retrieval(q)]

    recall_at_k = {k: 0 for k in k_values}
    mrr_sum = 0
    source_hit_count = 0
    document_hit_count = 0
    total_with_sources = len(eligible)
    latencies_embed = []
    latencies_search = []
    traces = []
    failures = []

    for q in eligible:
        query = q["question"]

        # Embedding time
        start_embed = time.perf_counter()
        expanded = _expand_query(query)
        embed_time = (time.perf_counter() - start_embed) * 1000
        latencies_embed.append(embed_time)

        # Search time
        start_search = time.perf_counter()
        docs = retriever.invoke(expanded)
        search_time = (time.perf_counter() - start_search) * 1000
        latencies_search.append(search_time)

        retrieved_sources = [d.metadata.get("source", "") for d in docs]
        retrieved_normalized = [normalize_source(s) for s in retrieved_sources]

        # Find first relevant rank
        first_hit_rank = None
        for k_idx, doc in enumerate(docs):
            doc_src = doc.metadata.get("source", "")
            if any_source_matches(q["expected_sources"], doc_src):
                first_hit_rank = k_idx + 1
                break

        if first_hit_rank is not None:
            source_hit_count += 1

        # Document hit: any expected source found in ANY retrieved doc
        doc_hit = first_hit_rank is not None
        if doc_hit:
            document_hit_count += 1

        # Recall@K
        for k in k_values:
            hit_at_k = False
            for doc in docs[:k]:
                doc_src = doc.metadata.get("source", "")
                if any_source_matches(q["expected_sources"], doc_src):
                    hit_at_k = True
                    break
            if hit_at_k:
                recall_at_k[k] += 1

        # MRR
        if first_hit_rank:
            mrr_sum += 1.0 / first_hit_rank

        # Build trace
        trace_retrieved = []
        for k_idx, doc in enumerate(docs[:10]):
            src = doc.metadata.get("source", "")
            trace_retrieved.append({
                "rank": k_idx + 1,
                "source": src,
                "canonical_source": normalize_source(src),
                "score": float(1.0 / (1.0 + doc.metadata.get("score", 0))) if "score" in doc.metadata else None,
                "chunk_preview": (doc.page_content[:150] + "...") if doc.page_content else "",
            })

        trace = {
            "id": q["id"],
            "question": query,
            "expected_sources": q["expected_sources"],
            "retrieved": trace_retrieved,
            "first_relevant_rank": first_hit_rank,
            "hit_at_1": first_hit_rank == 1 if first_hit_rank else False,
            "hit_at_3": first_hit_rank is not None and first_hit_rank <= 3,
            "hit_at_5": first_hit_rank is not None and first_hit_rank <= 5,
            "hit_at_10": first_hit_rank is not None and first_hit_rank <= 10,
        }
        traces.append(trace)

        if first_hit_rank is None:
            failure_cat = _classify_failure(q, retrieved_sources, first_hit_rank, False)
            failures.append({
                "id": q["id"],
                "question": query,
                "category": q.get("category", ""),
                "difficulty": q.get("difficulty", ""),
                "expected_sources": q["expected_sources"],
                "normalized_expected": [normalize_source(s) for s in q["expected_sources"]],
                "top_10_sources": retrieved_sources[:10],
                "normalized_retrieved": retrieved_normalized[:10],
                "first_relevant_rank": None,
                "failure_category": failure_cat or "unknown",
            })

    n = total_with_sources if total_with_sources else 1
    total_search_ms = sum(latencies_search)
    summary = {
        "mode": "retrieval",
        "description": "Real FAISS retrieval without Gemini",
        "total_questions": len(questions),
        "eligible_questions": total_with_sources,
        "non_eligible_questions": len(non_eligible),
        "non_eligible_reasons": {
            "no_expected_sources": sum(1 for q in non_eligible if not q.get("expected_sources")),
            "chat_mode": sum(1 for q in non_eligible if q.get("expected_mode") == "chat"),
            "greeting": sum(1 for q in non_eligible if q.get("category") == "greeting"),
            "memory": sum(1 for q in non_eligible if q.get("category") == "memory"),
            "irrelevant": sum(1 for q in non_eligible if q.get("category") == "irrelevant"),
            "no_answer": sum(1 for q in non_eligible if q.get("category") == "no_answer"),
        },
        "recall_at_k": {f"recall@{k}": round(recall_at_k[k] / n, 4) for k in k_values},
        "mrr": round(mrr_sum / n, 4),
        "source_hit_rate": round(source_hit_count / n, 4),
        "document_hit_rate": round(document_hit_count / n, 4),
        "queries_no_relevant_in_top10": total_with_sources - source_hit_count,
        "latency": {
            "cold_load_ms": round(cold_load_time, 3),
            "mean_embed_ms": round(statistics.mean(latencies_embed), 3) if latencies_embed else None,
            "mean_search_ms": round(statistics.mean(latencies_search), 3) if latencies_search else None,
            "median_search_ms": round(statistics.median(latencies_search), 3) if latencies_search else None,
            "p90_search_ms": round(sorted(latencies_search)[int(len(latencies_search) * 0.9)], 3) if len(latencies_search) > 1 else None,
            "p95_search_ms": round(sorted(latencies_search)[int(len(latencies_search) * 0.95)], 3) if len(latencies_search) > 1 else None,
            "p99_search_ms": round(sorted(latencies_search)[int(len(latencies_search) * 0.99)], 3) if len(latencies_search) > 1 else None,
            "total_search_ms": round(total_search_ms, 3),
        },
    }

    return summary, traces, failures


# ─── RETRIEVAL BASELINES ───────────────────────────────────

def run_retrieval_baselines(questions):
    """Compare retrieval configurations: raw query, expanded query, entity-appended, both."""
    from rag_pipeline.retrieve import _expand_query, _get_retriever

    try:
        retriever = _get_retriever()
    except Exception as e:
        return {"status": "unavailable", "reason": str(e)}, []

    eligible = [q for q in questions if _eligible_for_retrieval(q)]

    configs = {
        "raw": lambda q: q,
        "expanded": lambda q: _expand_query(q),
        "entity_appended": lambda q: _append_entities(q),
        "expanded_plus_entities": lambda q: _expand_query(_append_entities(q)),
    }

    results = {}
    for config_name, query_fn in configs.items():
        recall_at = {1: 0, 3: 0, 5: 0, 10: 0}
        mrr_sum = 0
        latencies = []

        for q in eligible:
            query_text = query_fn(q["question"])

            start = time.perf_counter()
            docs = retriever.invoke(query_text)
            elapsed = (time.perf_counter() - start) * 1000
            latencies.append(elapsed)

            first_rank = None
            for k_idx, doc in enumerate(docs):
                doc_src = doc.metadata.get("source", "")
                if any_source_matches(q["expected_sources"], doc_src):
                    first_rank = k_idx + 1
                    break

            for k in recall_at:
                hit = False
                for doc in docs[:k]:
                    if any_source_matches(q["expected_sources"], doc.metadata.get("source", "")):
                        hit = True
                        break
                if hit:
                    recall_at[k] += 1

            if first_rank:
                mrr_sum += 1.0 / first_rank

        n = len(eligible) if eligible else 1
        results[config_name] = {
            "recall@1": round(recall_at[1] / n, 4),
            "recall@3": round(recall_at[3] / n, 4),
            "recall@5": round(recall_at[5] / n, 4),
            "recall@10": round(recall_at[10] / n, 4),
            "mrr": round(mrr_sum / n, 4),
            "mean_latency_ms": round(statistics.mean(latencies), 3) if latencies else None,
        }

    return results, eligible


def _append_entities(question):
    """Append extracted domain entities to the query."""
    from backend.domain_terms import extract_satellite

    parts = [question]
    sat = extract_satellite(question)
    if sat:
        parts.append(sat)
    return " ".join(parts)


# ─── BENCHMARK LEAKAGE AUDIT ───────────────────────────────

def audit_benchmark_leakage(questions):
    """Check if evaluation questions appear in routing rules, glossary, tests, etc."""
    findings = []

    # 1. Check glossary
    from backend.api.glossary import _GLOSSARY
    q_texts = [q["question"].lower().strip() for q in questions]
    for term, definition in _GLOSSARY.items():
        for qt in q_texts:
            if term.lower() in qt:
                findings.append({
                    "source": "glossary",
                    "term": term,
                    "question_match": qt,
                    "severity": "info",
                    "note": f"Glossary term '{term}' appears in question (expected for acronym questions)",
                })

    # 2. Check test fixtures
    test_dir = ROOT / "tests"
    if test_dir.exists():
        for tf in test_dir.glob("test_*.py"):
            content = tf.read_text(encoding="utf-8", errors="ignore")
            for q in questions:
                q_text = q["question"]
                if q_text in content:
                    findings.append({
                        "source": f"tests/{tf.name}",
                        "question": q_text,
                        "severity": "warning",
                        "note": "Exact question text found in test file",
                    })

    # 3. Check hardcoded query maps in retrieve.py
    retrieve_path = ROOT / "rag_pipeline" / "retrieve.py"
    if retrieve_path.exists():
        content = retrieve_path.read_text(encoding="utf-8", errors="ignore")
        for q in questions:
            q_text = q["question"]
            if q_text in content:
                findings.append({
                    "source": "rag_pipeline/retrieve.py",
                    "question": q_text,
                    "severity": "warning",
                    "note": "Exact question text found in retrieve.py",
                })

    # 4. Check evaluation runner itself
    eval_path = ROOT / "evaluation" / "run_evaluation.py"
    if eval_path.exists():
        content = eval_path.read_text(encoding="utf-8", errors="ignore")
        for q in questions:
            q_text = q["question"]
            # Check for hardcoded question-specific logic (not just generic patterns)
            if f'"{q_text}"' in content or f"'{q_text}'" in content:
                findings.append({
                    "source": "evaluation/run_evaluation.py",
                    "question": q_text,
                    "severity": "critical",
                    "note": "Exact question hardcoded in evaluation runner",
                })

    # 5. Check domain_terms.py for hardcoded questions
    dt_path = ROOT / "backend" / "domain_terms.py"
    if dt_path.exists():
        content = dt_path.read_text(encoding="utf-8", errors="ignore")
        for q in questions:
            q_text = q["question"]
            if q_text in content:
                findings.append({
                    "source": "backend/domain_terms.py",
                    "question": q_text,
                    "severity": "warning",
                    "note": "Exact question text found in domain_terms.py",
                })

    severity_counts = defaultdict(int)
    for f in findings:
        severity_counts[f["severity"]] += 1

    return {
        "total_findings": len(findings),
        "severity_counts": dict(severity_counts),
        "findings": findings,
        "passed": severity_counts.get("critical", 0) == 0,
    }


# ─── REPORT GENERATION ─────────────────────────────────────

def generate_report(static_summary, routing_results, retrieval_summary, baselines, leakage_audit):
    lines = [
        "# AstraQ Evaluation Report",
        "",
        "## Evaluation Modes",
        "",
        "| Mode | Description | Status |",
        "|------|-------------|--------|",
        "| Static | Dataset validation, route classification | Evaluated |",
        f"| Retrieval | FAISS recall, MRR, source hit rate | {'Evaluated' if isinstance(retrieval_summary, dict) and retrieval_summary.get('status') != 'unavailable' else 'Not evaluated'} |",
        "| Live | End-to-end with Gemini, Neo4j, Firebase | Not evaluated (services unavailable) |",
        "",
        "---",
        "",
        "## Routing Evaluation",
        "",
        f"**Total questions:** {static_summary['total_questions']}",
        f"**Routing accuracy:** {static_summary['routing_accuracy']:.1%} ({static_summary['correct']}/{static_summary['total_questions']})",
        "",
        "### Per-Mode Metrics",
        "",
        "| Mode | Precision | Recall | F1 | Support |",
        "|------|-----------|--------|-----|---------|",
    ]

    for mode, m in sorted(static_summary["per_mode"].items()):
        lines.append(f"| {mode} | {m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} | {m['support']} |")

    lines.extend([
        "",
        "### Category Accuracy",
        "",
        "| Category | Accuracy | Correct | Total |",
        "|----------|----------|---------|-------|",
    ])

    for cat, data in sorted(static_summary["category_accuracy"].items()):
        lines.append(f"| {cat} | {data['accuracy']:.1%} | {data['correct']} | {data['total']} |")

    lines.extend([
        "",
        "### Deterministic Execution Rate",
        "",
        f"**Deterministic queries:** {static_summary['deterministic_path']['count']}/{static_summary['total_questions']} ({static_summary['deterministic_path']['percentage']}%)",
        "",
        "| Path | Count |",
        "|------|-------|",
    ])

    for path, count in sorted(static_summary["deterministic_path"]["breakdown"].items()):
        lines.append(f"| {path} | {count} |")

    lines.extend([
        "",
        "### Routing Failures",
        "",
    ])

    failures = [r for r in routing_results if not r["correct"]]
    if failures:
        for f in failures:
            lines.append(f"- **{f['id']}**: `{f['question']}` — expected `{f['expected_mode']}`, got `{f['predicted_mode']}`")
    else:
        lines.append("None — all routes correct.")

    # Retrieval section
    if retrieval_summary and isinstance(retrieval_summary, dict) and retrieval_summary.get("status") != "unavailable":
        lines.extend([
            "",
            "---",
            "",
            "## Retrieval Evaluation",
            "",
            f"**Total questions:** {retrieval_summary['total_questions']}",
            f"**Eligible for retrieval:** {retrieval_summary['eligible_questions']}",
            f"**Non-eligible:** {retrieval_summary['non_eligible_questions']}",
            "",
            "### Recall@K",
            "",
            "| Metric | Value |",
            "|--------|-------|",
        ])
        for metric, value in retrieval_summary["recall_at_k"].items():
            lines.append(f"| {metric} | {value:.1%} |")

        lines.extend([
            "",
            f"**MRR:** {retrieval_summary['mrr']:.4f}",
            f"**Source Hit Rate:** {retrieval_summary['source_hit_rate']:.1%}",
            f"**Document Hit Rate:** {retrieval_summary['document_hit_rate']:.1%}",
            f"**Queries with no relevant source in top 10:** {retrieval_summary['queries_no_relevant_in_top10']}/{retrieval_summary['eligible_questions']}",
            "",
            "### Retrieval Latency",
            "",
            "| Metric | Value |",
            "|--------|-------|",
            f"| Cold model-load | {retrieval_summary['latency']['cold_load_ms']:.1f}ms |",
            f"| Mean search | {retrieval_summary['latency']['mean_search_ms']:.3f}ms |",
            f"| Median search | {retrieval_summary['latency']['median_search_ms']:.3f}ms |",
            f"| P90 search | {retrieval_summary['latency']['p90_search_ms']:.3f}ms |" if retrieval_summary['latency']['p90_search_ms'] else "",
            f"| P95 search | {retrieval_summary['latency']['p95_search_ms']:.3f}ms |" if retrieval_summary['latency']['p95_search_ms'] else "",
            f"| P99 search | {retrieval_summary['latency']['p99_search_ms']:.3f}ms |" if retrieval_summary['latency']['p99_search_ms'] else "",
        ])

    # Baselines section
    if baselines and isinstance(baselines, dict) and baselines.get("status") != "unavailable":
        lines.extend([
            "",
            "### Retrieval Baseline Comparison",
            "",
            "| Config | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR | Mean Latency |",
            "|--------|----------|----------|----------|-----------|-----|--------------|",
        ])
        for config, metrics in baselines.items():
            lines.append(
                f"| {config} | {metrics['recall@1']:.1%} | {metrics['recall@3']:.1%} | "
                f"{metrics['recall@5']:.1%} | {metrics['recall@10']:.1%} | "
                f"{metrics['mrr']:.4f} | {metrics['mean_latency_ms']:.3f}ms |"
            )

    # Leakage audit
    lines.extend([
        "",
        "---",
        "",
        "## Benchmark Leakage Audit",
        "",
    ])

    if leakage_audit:
        if leakage_audit["passed"]:
            lines.append("**Status:** PASSED — no critical leakage found")
        else:
            lines.append("**Status:** FAILED — critical leakage detected")

        lines.extend([
            "",
            f"**Total findings:** {leakage_audit['total_findings']}",
            f"**Critical:** {leakage_audit['severity_counts'].get('critical', 0)}",
            f"**Warning:** {leakage_audit['severity_counts'].get('warning', 0)}",
            f"**Info:** {leakage_audit['severity_counts'].get('info', 0)}",
        ])

        if leakage_audit["findings"]:
            lines.extend(["", "### Findings", ""])
            for f in leakage_audit["findings"]:
                lines.append(f"- [{f['severity'].upper()}] {f['source']}: {f['note']}")
    else:
        lines.append("Audit not run.")

    lines.extend([
        "",
        "---",
        "",
        "*Report generated by AstraQ evaluation suite*",
    ])

    return "\n".join(lines)


def generate_retrieval_failures(failures):
    lines = ["# Retrieval Failure Analysis", ""]
    lines.append(f"Total retrieval failures: {len(failures)}")
    lines.append("")

    # Aggregate by failure category
    cat_counts = defaultdict(int)
    for f in failures:
        cat_counts[f["failure_category"]] += 1

    lines.append("## Failure Category Summary")
    lines.append("")
    lines.append("| Category | Count |")
    lines.append("|----------|-------|")
    for cat, count in sorted(cat_counts.items(), key=lambda x: -x[1]):
        lines.append(f"| {cat} | {count} |")
    lines.append("")

    lines.append("## Detailed Failures")
    lines.append("")

    for f in failures:
        lines.extend([
            f"### {f['id']}: `{f['question']}`",
            f"- **Category:** {f['category']}",
            f"- **Difficulty:** {f['difficulty']}",
            f"- **Expected sources:** {f['expected_sources']}",
            f"- **Normalized expected:** {f['normalized_expected']}",
            f"- **Top 5 retrieved:** {f['top_10_sources'][:5]}",
            f"- **Failure category:** {f['failure_category']}",
            "",
        ])

    return "\n".join(lines)


def generate_retrieval_baselines_md(baselines):
    lines = ["# Retrieval Baseline Comparison", ""]

    if not baselines or isinstance(baselines, dict) and baselines.get("status") == "unavailable":
        lines.append("Baselines not available.")
        return "\n".join(lines)

    lines.extend([
        "| Config | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR | Mean Latency |",
        "|--------|----------|----------|----------|-----------|-----|--------------|",
    ])

    for config, metrics in baselines.items():
        lines.append(
            f"| {config} | {metrics['recall@1']:.1%} | {metrics['recall@3']:.1%} | "
            f"{metrics['recall@5']:.1%} | {metrics['recall@10']:.1%} | "
            f"{metrics['mrr']:.4f} | {metrics['mean_latency_ms']:.3f}ms |"
        )

    # Recommendation
    best_recall5 = max(baselines.items(), key=lambda x: x[1]["recall@5"])
    best_mrr = max(baselines.items(), key=lambda x: x[1]["mrr"])

    lines.extend([
        "",
        "## Recommendation",
        "",
        f"**Best Recall@5:** {best_recall5[0]} ({best_recall5[1]['recall@5']:.1%})",
        f"**Best MRR:** {best_mrr[0]} ({best_mrr[1]['mrr']:.4f})",
    ])

    # Check if raw is close enough
    raw_r5 = baselines.get("raw", {}).get("recall@5", 0)
    expanded_r5 = baselines.get("expanded", {}).get("recall@5", 0)
    if expanded_r5 - raw_r5 < 0.05:
        lines.append("")
        lines.append("**Recommendation:** Keep `raw` configuration (negligible improvement from expansion).")
    else:
        lines.append("")
        lines.append(f"**Recommendation:** Use `expanded` configuration (improves Recall@5 by {expanded_r5 - raw_r5:.1%}).")

    return "\n".join(lines)


def write_reports(results_dir, static_summary, routing_results, retrieval_summary, baselines, leakage_audit, traces, failures):
    """Write evaluation outputs to an explicit directory."""
    results_dir.mkdir(parents=True, exist_ok=True)

    report = generate_report(static_summary, routing_results, retrieval_summary, baselines, leakage_audit)
    (results_dir / "report.md").write_text(report, encoding="utf-8")

    if failures:
        (results_dir / "retrieval_failures.md").write_text(
            generate_retrieval_failures(failures), encoding="utf-8"
        )

    if baselines and isinstance(baselines, dict) and baselines.get("status") != "unavailable":
        (results_dir / "retrieval_baselines.md").write_text(
            generate_retrieval_baselines_md(baselines), encoding="utf-8"
        )

    if traces:
        with open(results_dir / "retrieval_traces.jsonl", "w", encoding="utf-8") as f:
            for trace in traces:
                f.write(json.dumps(trace, default=str) + "\n")

    summary = {
        "static": static_summary,
        "retrieval": retrieval_summary if retrieval_summary else {"status": "not_evaluated"},
        "baselines": baselines if baselines else {"status": "not_evaluated"},
        "leakage_audit": leakage_audit,
        "live": {"status": "not_evaluated", "reason": "Services unavailable"},
    }
    (results_dir / "evaluation_summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )


# ─── MAIN ──────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="AstraQ RAG Evaluation Suite")
    parser.add_argument("--mode", choices=["static", "retrieval", "live", "all"], default="static")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    questions = load_dataset()
    print(f"Loaded {len(questions)} questions from {DATASET_PATH}\n")

    # Static mode
    print("=== STATIC MODE ===")
    static_summary, routing_results = run_static(questions)
    print(f"Routing accuracy: {static_summary['routing_accuracy']:.1%}")
    print(f"Deterministic: {static_summary['deterministic_path']['percentage']}%")

    # Retrieval mode
    retrieval_summary, traces, failures = [], [], []
    baselines = {}
    if args.mode in ("retrieval", "all"):
        print("\n=== RETRIEVAL MODE ===")
        retrieval_summary, traces, failures = run_retrieval(questions)
        if isinstance(retrieval_summary, dict) and retrieval_summary.get("status") != "unavailable":
            print(f"Eligible questions: {retrieval_summary['eligible_questions']}")
            print(f"Recall@5: {retrieval_summary['recall_at_k'].get('recall@5', 0):.1%}")
            print(f"MRR: {retrieval_summary['mrr']:.4f}")

            print("\n=== RETRIEVAL BASELINES ===")
            baselines, _ = run_retrieval_baselines(questions)
            for config, metrics in baselines.items():
                print(f"  {config}: R@5={metrics['recall@5']:.1%}, MRR={metrics['mrr']:.4f}")

    # Benchmark leakage audit
    print("\n=== BENCHMARK LEAKAGE AUDIT ===")
    leakage_audit = audit_benchmark_leakage(questions)
    print(f"Findings: {leakage_audit['total_findings']} (critical: {leakage_audit['severity_counts'].get('critical', 0)})")

    write_reports(
        RESULTS_DIR, static_summary, routing_results, retrieval_summary,
        baselines, leakage_audit, traces, failures,
    )

    print(f"\n{'='*60}")
    print(f"Reports written to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
