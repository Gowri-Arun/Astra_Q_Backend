"""
evaluation/core/source_matching.py
Source name normalization and matching utilities for retrieval evaluation.

Provides canonical implementations for:
- Source name normalization (for BM25 and dense retrieval)
- Source name matching (any_source_matches)
"""
import re
from pathlib import PurePosixPath, PureWindowsPath
from typing import List
from urllib.parse import unquote


def normalize_source(source: str) -> str:
    """Canonicalize a source identifier to its decoded basename."""
    if not source:
        return ""

    normalized = unquote(source).replace("\\", "/")
    normalized = re.sub(r"[?#].*$", "", normalized).rstrip("/")
    normalized = PurePosixPath(normalized).name
    if not normalized:
        normalized = PureWindowsPath(source).name
    return re.sub(r"\s+", " ", normalized.lower()).strip()


def normalize_source_full(source: str) -> str:
    """Canonicalize parsed JSON/TXT derivatives to their PDF source name."""
    normalized = normalize_source(source)
    if normalized.endswith(".json"):
        return normalized[:-5] + ".pdf"
    if normalized.endswith(".txt"):
        return normalized[:-4] + ".pdf"
    return normalized


def sources_match(expected: str, retrieved: str) -> bool:
    """Match canonical source names without broad filename substring matching."""
    expected_normalized = normalize_source_full(expected)
    retrieved_normalized = normalize_source_full(retrieved)
    if not expected_normalized or not retrieved_normalized:
        return False
    return expected_normalized == retrieved_normalized


def normalize_for_bm25(source: str) -> str:
    """Normalize a source name for BM25 retrieval (keeps hyphens as separators)."""
    s = source.lower()
    s = re.sub(r"[^a-z0-9\-]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def normalize_for_dense(source: str) -> str:
    """Normalize a source name for dense retrieval (handles underscores)."""
    s = source.lower()
    s = s.replace("_", " ")
    s = re.sub(r"[^a-z0-9]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def any_source_matches(expected: List[str], retrieved: str) -> bool:
    """Check if a retrieved source matches any of the expected sources."""
    return any(sources_match(source, retrieved) for source in expected)
