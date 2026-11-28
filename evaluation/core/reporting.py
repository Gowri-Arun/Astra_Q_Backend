"""
evaluation/core/reporting.py
Report generation utilities for evaluation results.
"""
import json
from pathlib import Path
from typing import Dict, List, Optional

from evaluation.core.metrics import AggregateMetrics


def generate_strategy_comparison_table(results: Dict[str, AggregateMetrics]) -> str:
    """Generate a markdown table comparing strategies."""
    lines = [
        "| Strategy | R@1 | R@3 | R@5 | R@10 | MRR | Median latency | Failures |",
        "| -------- | --: | --: | --: | ---: | --: | -------------: | -------: |",
    ]

    for name, metrics in results.items():
        display_name = name.replace("_", " ").title()
        lines.append(
            f"| {display_name} "
            f"| {metrics.recall_at_1:.1%} "
            f"| {metrics.recall_at_3:.1%} "
            f"| {metrics.recall_at_5:.1%} "
            f"| {metrics.recall_at_10:.1%} "
            f"| {metrics.mrr:.4f} "
            f"| {metrics.median_latency_ms:.1f}ms "
            f"| {metrics.failure_count} |"
        )

    return "\n".join(lines)


def generate_heldout_report(
    baseline: AggregateMetrics,
    selected: AggregateMetrics,
    selected_name: str,
    diagnostic: Optional[Dict[str, AggregateMetrics]] = None,
    dev_baseline: Optional[AggregateMetrics] = None,
    dev_selected: Optional[AggregateMetrics] = None,
) -> str:
    """Generate the held-out evaluation report."""
    lines = [
        "# Held-Out Retrieval Evaluation Report",
        "",
        "## Primary Comparison",
        "",
        "| Metric | FAISS baseline | Selected BM25 | Absolute change | Relative change |",
        "| ------ | -------------: | ------------: | --------------: | --------------: |",
    ]

    metrics = [
        ("Recall@1", "recall_at_1"),
        ("Recall@3", "recall_at_3"),
        ("Recall@5", "recall_at_5"),
        ("Recall@10", "recall_at_10"),
        ("MRR", "mrr"),
        ("Median latency", "median_latency_ms"),
        ("p95 latency", "p95_latency_ms"),
    ]

    for label, attr in metrics:
        base_val = getattr(baseline, attr)
        sel_val = getattr(selected, attr)
        abs_change = sel_val - base_val
        rel_change = (abs_change / base_val * 100) if base_val > 0 else 0.0

        # For latency, lower is better, so invert the sign convention
        if "latency" in attr.lower():
            abs_change_display = -abs_change  # Show improvement as positive
            rel_change_display = -rel_change
        else:
            abs_change_display = abs_change
            rel_change_display = rel_change

        sign = "+" if abs_change_display >= 0 else ""
        lines.append(
            f"| {label} "
            f"| {base_val:.4f} "
            f"| {sel_val:.4f} "
            f"| {sign}{abs_change_display:.4f} "
            f"| {sign}{rel_change_display:.1f}% |"
        )

    lines.extend([
        "",
        f"**Note:** Held-out set contains {selected.n_queries} questions. "
        f"One question change ≈ {100/selected.n_queries:.1f} percentage points.",
        "",
    ])

    # Diagnostic table
    if diagnostic:
        lines.extend([
            "## Diagnostic Comparison (Fusion Strategies)",
            "",
            "| Strategy | R@5 | R@10 | MRR | Failures |",
            "| -------- | --: | ---: | --: | -------: |",
        ])
        for name, metrics in diagnostic.items():
            display_name = name.replace("_", " ").title()
            lines.append(
                f"| {display_name} "
                f"| {metrics.recall_at_5:.1%} "
                f"| {metrics.recall_at_10:.1%} "
                f"| {metrics.mrr:.4f} "
                f"| {metrics.failure_count} |"
            )
        lines.append("")

    # Development vs held-out comparison
    if dev_baseline and dev_selected:
        lines.extend([
            "## Development vs Held-Out",
            "",
            "| Split | FAISS R@5 | BM25 R@5 | FAISS MRR | BM25 MRR |",
            "| ----- | --------: | --------: | ---------: | ---------: |",
            f"| Development "
            f"| {dev_baseline.recall_at_5:.1%} "
            f"| {dev_selected.recall_at_5:.1%} "
            f"| {dev_baseline.mrr:.4f} "
            f"| {dev_selected.mrr:.4f} |",
            f"| Held-out "
            f"| {baseline.recall_at_5:.1%} "
            f"| {selected.recall_at_5:.1%} "
            f"| {baseline.mrr:.4f} "
            f"| {selected.mrr:.4f} |",
            "",
        ])

    return "\n".join(lines)
