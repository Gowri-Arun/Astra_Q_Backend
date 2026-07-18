#!/usr/bin/env python3
"""
evaluation/source_normalization.py
Canonical source normalization for FAISS metadata and expected sources.
Shared by dataset validation and retrieval evaluation.
"""
import re
from pathlib import PurePosixPath, PureWindowsPath
from urllib.parse import unquote


def normalize_source(source: str) -> str:
    """
    Canonical normalization for source identifiers.

    Steps:
    1. URL-decode
    2. Normalize path separators to forward slash
    3. Extract basename (last path component)
    4. Lowercase
    5. Strip repeated whitespace
    6. Remove query strings and fragments
    7. Remove trailing slashes
    8. Strip leading directories
    """
    if not source:
        return ""

    # URL-decode
    s = unquote(source)

    # Normalize path separators
    s = s.replace("\\", "/")

    # Strip query strings and fragments
    s = re.sub(r"[?#].*$", "", s)

    # Strip trailing slashes
    s = s.rstrip("/")

    # Extract basename
    s = PurePosixPath(s).name
    if not s:
        s = PureWindowsPath(source).name

    # Lowercase
    s = s.lower()

    # Strip repeated whitespace
    s = re.sub(r"\s+", " ", s).strip()

    return s


def normalize_source_full(source: str) -> str:
    """
    Full normalization including extension handling for PDF-derived artifacts.
    Maps .json and .txt derivatives to their canonical .pdf form.
    """
    s = normalize_source(source)

    # Map common PDF-derived artifacts
    # e.g., "V1_INSAT3D_ProductTypes%20and%20ProcessingLevel.pdf" -> already normalized
    # but handle .json/.txt extensions that come from parsing
    if s.endswith(".json"):
        base = s[:-5]
        return base + ".pdf"
    if s.endswith(".txt"):
        base = s[:-4]
        return base + ".pdf"

    return s


def sources_match(expected: str, retrieved: str) -> bool:
    """
    Check if an expected source matches a retrieved source.
    Uses canonical normalization for comparison.
    """
    exp = normalize_source_full(expected)
    ret = normalize_source_full(retrieved)

    if not exp or not ret:
        return False

    # Exact match
    if exp == ret:
        return True

    # Basename containment (handles cases where one has extra path prefix)
    exp_stem = PurePosixPath(exp).stem
    ret_stem = PurePosixPath(ret).stem

    if exp_stem and ret_stem:
        if exp_stem == ret_stem:
            return True
        # One contains the other (handles minor naming differences)
        if exp_stem in ret_stem or ret_stem in exp_stem:
            return True

    return False


def any_source_matches(expected_sources: list, retrieved_source: str) -> bool:
    """Check if a retrieved source matches any of the expected sources."""
    for exp in expected_sources:
        if sources_match(exp, retrieved_source):
            return True
    return False
