#!/usr/bin/env python3
"""
evaluation/run_evaluation.py
Run the AstraQ RAG evaluation suite.

Supports offline mode (deterministic path testing) and live mode (HTTP API).
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT / "evaluation"
RESULTS_DIR = EVAL_DIR / "results"
DATASET_PATH = EVAL_DIR / "dataset.jsonl"

sys.path.insert(0, str(ROOT))


def load_dataset():
    questions = []
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                questions.append(json.loads(line))
    return questions


def offline_predict(question_data):
    """Predict routing and answer using offline deterministic logic."""
    from backend.api.router_logic import (
        decide_mode,
        is_greeting,
        is_memory_write,
        is_memory_recall,
        handle_greeting,
        handle_memory_write,
        needs_gemini,
    )
    from backend.api.glossary import lookup_glossary

    q = question_data["question"]
    mode = decide_mode(q)

    predicted_answer = None
    predicted_sources = []
    needs_llm = needs_gemini(q)

    if is_greeting(q):
        predicted_answer = handle_greeting(q)
        mode_str = "chat"
    elif is_memory_write(q):
        predicted_answer = handle_memory_write(q)
        mode_str = "chat"
    elif is_memory_recall(q):
        predicted_answer = "Memory recall (requires history)"
        mode_str = "chat"
    else:
        glossary = lookup_glossary(q)
        if glossary:
            predicted_answer = glossary[1]
            predicted_sources = [glossary[0]]
            mode_str = "chat"
        elif mode.value == "kg":
            predicted_answer = "KG query (requires Neo4j)"
            mode_str = "kg"
        elif mode.value == "rag":
            predicted_answer = "RAG query (requires Gemini)"
            mode_str = "rag"
        elif mode.value == "both":
            predicted_answer = "Hybrid query (requires KG + RAG)"
            mode_str = "both"
        else:
            predicted_answer = "Unknown mode"
            mode_str = "chat"

    return {
        "predicted_mode": mode_str,
        "predicted_answer": predicted_answer,
        "predicted_sources": predicted_sources,
        "needs_llm": needs_llm,
    }


def evaluate_routing(predictions, questions):
    """Calculate routing accuracy metrics."""
    correct = 0
    total = 0
    mode_tp = defaultdict(int)
    mode_fp = defaultdict(int)
    mode_fn = defaultdict(int)
    confusion = defaultdict(lambda: defaultdict(int))

    for pred, q in zip(predictions, questions):
        expected = q["expected_mode"]
        got = pred["predicted_mode"]
        confusion[expected][got] += 1

        if expected == got:
            correct += 1
            mode_tp[expected] += 1
        else:
            mode_fp[got] += 1
            mode_fn[expected] += 1

        total += 1

    accuracy = correct / total if total else 0

    per_mode = {}
    all_modes = set(list(mode_tp.keys()) + list(mode_fp.keys()) + list(mode_fn.keys()))
    for mode in all_modes:
        tp = mode_tp[mode]
        fp = mode_fp[mode]
        fn = mode_fn[mode]
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        per_mode[mode] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": tp + fn,
        }

    return {
        "accuracy": round(accuracy, 4),
        "correct": correct,
        "total": total,
        "per_mode": per_mode,
        "confusion_matrix": dict(confusion),
    }


def evaluate_retrieval(predictions, questions):
    """Evaluate retrieval quality (deterministic offline checks)."""
    source_hit = 0
    total_with_expected = 0

    for pred, q in zip(predictions, questions):
        expected_sources = q.get("expected_sources", [])
        if not expected_sources:
            continue
        total_with_expected += 1
        predicted_sources_str = " ".join(pred.get("predicted_sources", [])).lower() + " " + pred.get("predicted_answer", "").lower()
        if any(s.lower() in predicted_sources_str for s in expected_sources):
            source_hit += 1

    return {
        "source_hit_rate": round(source_hit / total_with_expected, 4) if total_with_expected else 0,
        "source_hit_count": source_hit,
        "total_with_expected_sources": total_with_expected,
    }


def evaluate_answer_quality(predictions, questions):
    """Evaluate answer quality using deterministic checks."""
    grounded = 0
    no_answer_correct = 0
    total = 0
    total_should_answer = 0

    for pred, q in zip(predictions, questions):
        should_answer = q.get("should_answer", True)
        expected_answer = q.get("expected_answer", "")
        predicted_answer = pred.get("predicted_answer", "")

        total += 1
        if should_answer:
            total_should_answer += 1

        if not should_answer:
            if "don't have" in predicted_answer.lower() or "can help with" in predicted_answer.lower() or "not available" in predicted_answer.lower():
                no_answer_correct += 1
                grounded += 1
            continue

        expected_keywords = set(expected_answer.lower().split())
        predicted_keywords = set(predicted_answer.lower().split())
        if expected_keywords and predicted_keywords:
            overlap = len(expected_keywords & predicted_keywords) / len(expected_keywords)
            if overlap > 0.1:
                grounded += 1

    return {
        "grounded_answer_rate": round(grounded / total, 4) if total else 0,
        "no_answer_accuracy": round(no_answer_correct / (total - total_should_answer), 4) if (total - total_should_answer) > 0 else 0,
        "total_evaluated": total,
    }


def run_offline(questions):
    """Run evaluation in offline mode."""
    print(f"Running offline evaluation on {len(questions)} questions...")

    predictions = []
    for q in questions:
        pred = offline_predict(q)
        predictions.append(pred)

    routing = evaluate_routing(predictions, questions)
    retrieval = evaluate_retrieval(predictions, questions)
    answer_quality = evaluate_answer_quality(predictions, questions)

    det_count = sum(1 for p in predictions if not p["needs_llm"])
    llm_count = sum(1 for p in predictions if p["needs_llm"])

    summary = {
        "mode": "offline",
        "total_questions": len(questions),
        "deterministic_queries": det_count,
        "llm_required_queries": llm_count,
        "deterministic_percentage": round(det_count / len(questions) * 100, 1) if questions else 0,
        "routing": routing,
        "retrieval": retrieval,
        "answer_quality": answer_quality,
    }

    return summary, predictions


def main():
    parser = argparse.ArgumentParser(description="AstraQ RAG Evaluation Suite")
    parser.add_argument("--mode", choices=["offline", "live"], default="offline")
    parser.add_argument("--base-url", default="http://localhost:8000")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    questions = load_dataset()
    print(f"Loaded {len(questions)} questions from {DATASET_PATH}")

    if args.mode == "offline":
        summary, predictions = run_offline(questions)
    else:
        print("Live mode requires a running server. Use --mode offline for testing.")
        return

    summary_path = RESULTS_DIR / "summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"\nSummary written to {summary_path}")

    report = generate_report(summary, questions, predictions)
    report_path = RESULTS_DIR / "report.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"Report written to {report_path}")

    print(f"\n{'='*60}")
    print(f"Routing Accuracy: {summary['routing']['accuracy']:.1%}")
    print(f"Deterministic %: {summary['deterministic_percentage']:.1f}%")
    print(f"Source Hit Rate: {summary['retrieval']['source_hit_rate']:.1%}")
    print(f"Grounded Rate: {summary['answer_quality']['grounded_answer_rate']:.1%}")


def generate_report(summary, questions, predictions):
    lines = [
        "# AstraQ Evaluation Report",
        "",
        f"**Mode:** {summary['mode']}",
        f"**Total Questions:** {summary['total_questions']}",
        f"**Deterministic Queries:** {summary['deterministic_queries']} ({summary['deterministic_percentage']}%)",
        f"**LLM-Required Queries:** {summary['llm_required_queries']}",
        "",
        "## Routing Accuracy",
        "",
        "| Metric | Value |",
        "|--------|-------|",
        f"| Exact Routing Accuracy | {summary['routing']['accuracy']:.1%} |",
        f"| Correct / Total | {summary['routing']['correct']} / {summary['routing']['total']} |",
        "",
        "### Per-Mode Metrics",
        "",
        "| Mode | Precision | Recall | F1 | Support |",
        "|------|-----------|--------|-----|---------|",
    ]

    for mode, metrics in sorted(summary["routing"]["per_mode"].items()):
        lines.append(
            f"| {mode} | {metrics['precision']:.3f} | {metrics['recall']:.3f} | {metrics['f1']:.3f} | {metrics['support']} |"
        )

    lines.extend([
        "",
        "### Confusion Matrix",
        "",
        "| Actual \\ Predicted | " + " | ".join(sorted(set(
            list(summary["routing"]["confusion_matrix"].keys()) +
            [k2 for v in summary["routing"]["confusion_matrix"].values() for k2 in v.keys()]
        ))) + " |",
        "|---|" + "|".join(["---"] * len(set(
            list(summary["routing"]["confusion_matrix"].keys()) +
            [k2 for v in summary["routing"]["confusion_matrix"].values() for k2 in v.keys()]
        ))) + "|",
    ])

    all_modes = sorted(set(
        list(summary["routing"]["confusion_matrix"].keys()) +
        [k2 for v in summary["routing"]["confusion_matrix"].values() for k2 in v.keys()]
    ))
    for actual in all_modes:
        row = f"| {actual} |"
        for predicted in all_modes:
            count = summary["routing"]["confusion_matrix"].get(actual, {}).get(predicted, 0)
            row += f" {count} |"
        lines.append(row)

    lines.extend([
        "",
        "## Retrieval Quality",
        "",
        "| Metric | Value |",
        "|--------|-------|",
        f"| Source Hit Rate | {summary['retrieval']['source_hit_rate']:.1%} |",
        f"| Source Hits | {summary['retrieval']['source_hit_count']} / {summary['retrieval']['total_with_expected_sources']} |",
        "",
        "## Answer Quality",
        "",
        "| Metric | Value |",
        "|--------|-------|",
        f"| Grounded Answer Rate | {summary['answer_quality']['grounded_answer_rate']:.1%} |",
        f"| No-Answer Accuracy | {summary['answer_quality']['no_answer_accuracy']:.1%} |",
        f"| Total Evaluated | {summary['answer_quality']['total_evaluated']} |",
        "",
        "---",
        "",
        "*Report generated by AstraQ evaluation suite*",
    ])

    return "\n".join(lines)


if __name__ == "__main__":
    main()
