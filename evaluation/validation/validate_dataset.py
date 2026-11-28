#!/usr/bin/env python3
"""
evaluation/validate_dataset.py
Validate the evaluation dataset against the FAISS docstore and routing logic.
"""

import json
import pickle
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load_faiss_sources():
    pkl_path = ROOT / "rag_pipeline" / "faiss_store" / "index.pkl"
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)
    docstore = data[0]
    docs = list(docstore._dict.values())
    sources = set()
    source_chunks = {}
    for d in docs:
        src = d.metadata.get("source", "")
        if src:
            sources.add(src)
            basename = Path(src).stem.lower()
            sources.add(basename)
            sources.add(src.lower())
            source_chunks.setdefault(src, 0)
            source_chunks[src] += 1
    return sources, source_chunks


def normalize_source(s):
    """Normalize a source string for comparison."""
    import re
    from urllib.parse import unquote
    s = unquote(s).lower()
    s = re.sub(r"[?#].*$", "", s)
    s = s.replace("\\", "/")
    s = s.strip()
    s = re.sub(r"\s+", " ", s)
    return s


def source_matches(expected, faiss_sources):
    """Check if an expected source matches any FAISS source."""
    exp_norm = normalize_source(expected)
    for fs in faiss_sources:
        fs_norm = normalize_source(fs)
        if exp_norm == fs_norm:
            return True
        if exp_norm in fs_norm or fs_norm in exp_norm:
            return True
        # Check basename match
        exp_stem = Path(exp_norm).stem
        fs_stem = Path(fs_norm).stem
        if exp_stem and fs_stem and (exp_stem == fs_stem or exp_stem in fs_stem or fs_stem in exp_stem):
            return True
    return False


def validate_dataset():
    faiss_sources, source_chunks = load_faiss_sources()

    dataset_path = ROOT / "evaluation" / "dataset.jsonl"
    questions = []
    with open(dataset_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                questions.append(json.loads(line))

    valid_modes = {"chat", "kg", "rag", "both"}
    issues = []
    mode_dist = Counter()
    cat_dist = Counter()
    excluded = []

    for q in questions:
        qid = q["id"]
        mode = q.get("expected_mode", "")
        category = q.get("category", "")
        expected_sources = q.get("expected_sources", [])

        mode_dist[mode] += 1
        cat_dist[category] += 1

        # Check valid mode
        if mode not in valid_modes:
            issues.append(f"{qid}: invalid mode '{mode}'")
            excluded.append((qid, f"invalid mode '{mode}'"))

        # Check expected sources exist in FAISS
        unmatched_sources = []
        for src in expected_sources:
            if not source_matches(src, faiss_sources):
                unmatched_sources.append(src)
        if unmatched_sources and expected_sources:
            # Only flag as issue if ALL sources are unmatched
            if len(unmatched_sources) == len(expected_sources):
                issues.append(f"{qid}: no expected sources found in FAISS: {unmatched_sources}")

        # Check ground truth
        if not q.get("expected_answer"):
            issues.append(f"{qid}: missing expected_answer")

    print(f"=== DATASET VALIDATION ===")
    print(f"Total questions: {len(questions)}")
    print(f"Excluded: {len(excluded)}")
    print(f"Issues found: {len(issues)}")
    print()
    print("=== MODE DISTRIBUTION ===")
    for mode, count in mode_dist.most_common():
        print(f"  {mode}: {count}")
    print()
    print("=== CATEGORY DISTRIBUTION ===")
    for cat, count in cat_dist.most_common():
        print(f"  {cat}: {count}")
    print()
    if issues:
        print("=== ISSUES ===")
        for issue in issues:
            print(f"  {issue}")
    print()
    print("=== FAISS SOURCE COVERAGE ===")
    print(f"  Total FAISS sources: {len(source_chunks)}")
    print(f"  Total chunks: {sum(source_chunks.values())}")


if __name__ == "__main__":
    validate_dataset()
