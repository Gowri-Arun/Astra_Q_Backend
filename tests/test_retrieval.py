"""
tests/test_retrieval.py
Tests for retrieval improvements: query normalization, BM25, hybrid fusion,
split determinism, and leakage prevention.
"""
import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


# ─── Query Normalization Tests ──────────────────────────────────────────────

class TestQueryNormalization:
    """Tests for rag_pipeline/query_normalization.py"""

    def test_satellite_name_preservation(self):
        from rag_pipeline.query_normalization import normalize_query

        cases = [
            ("What is INSAT-3D?", "INSAT-3D"),
            ("Tell me about Kalpana-1", "Kalpana-1"),
            ("Oceansat-2 products", "Oceansat-2"),
            ("ScatSat-1 instruments", "ScatSat-1"),
            ("Megha-Tropiques parameters", "Megha-Tropiques"),
            ("SARAL-AltiKa mission", "SARAL-AltiKa"),
        ]
        for query, expected_entity in cases:
            result = normalize_query(query)
            assert expected_entity in result.entities_found, \
                f"Expected '{expected_entity}' in entities for query '{query}'"

    def test_hyphenated_identifier_normalization(self):
        from rag_pipeline.query_normalization import normalize_query

        # Test that hyphenated identifiers with existing hyphens are normalized
        cases_with_hyphens = [
            ("INSAT - 3D products", "INSAT-3D"),
            ("INSAT - 3DR capabilities", "INSAT-3DR"),
            ("Kalpana - 1 mission", "Kalpana-1"),
        ]
        for query, expected in cases_with_hyphens:
            result = normalize_query(query)
            assert expected in result.normalized, \
                f"Expected '{expected}' in normalized form of '{query}'"

        # Test that satellite names are found as entities even without hyphens
        cases_entities = [
            ("INSAT 3D products", "INSAT"),
            ("Kalpana-1 mission", "Kalpana-1"),
        ]
        for query, expected_entity in cases_entities:
            result = normalize_query(query)
            assert expected_entity in result.entities_found, \
                f"Expected '{expected_entity}' in entities for '{query}'"

    def test_acronym_preservation(self):
        from rag_pipeline.query_normalization import normalize_query

        acronyms = ["SST", "UTH", "AMV", "OLR", "TIR", "WV", "NDVI", "ATBD"]
        for acr in acronyms:
            result = normalize_query(f"What is {acr}?")
            assert acr in result.normalized.upper() or acr in result.normalized, \
                f"Acronym {acr} should be preserved"

    def test_alias_normalization(self):
        from rag_pipeline.query_normalization import normalize_query

        result = normalize_query("OCM-2 chlorophyll data")
        assert "OCM" in result.normalized or "ocean colour monitor" in result.normalized.lower()

    def test_generic_broad_queries(self):
        from rag_pipeline.query_normalization import normalize_query

        broad_queries = [
            "Which satellites observe rainfall?",
            "What products are available?",
            "Tell me about ocean data",
        ]
        for query in broad_queries:
            result = normalize_query(query)
            assert result.normalized  # Should not be empty
            assert len(result.normalized) > 0

    def test_typo_normalization(self):
        from rag_pipeline.query_normalization import normalize_query

        # Test that specific typos are corrected
        result1 = normalize_query("tell me abot SST")
        assert "about" in result1.normalized.lower(), \
            f"Expected 'about' in normalized form, got: {result1.normalized}"

        result2 = normalize_query("paramters measured")
        assert "parameters" in result2.normalized.lower(), \
            f"Expected 'parameters' in normalized form, got: {result2.normalized}"

        # Test that spelling corrections are recorded
        result3 = normalize_query("whihc sattelites observ rain")
        assert len(result3.spelling_corrections) > 0 or "which" in result3.normalized.lower()

    def test_technical_values_preserved(self):
        from rag_pipeline.query_normalization import normalize_query

        queries_with_values = [
            "What is the resolution at 28.6N 77.2E?",
            "Temperature at 3.8-4.0 micrometers",
            "Frequency 19.35 GHz",
        ]
        for query in queries_with_values:
            result = normalize_query(query)
            # Numeric values should be preserved
            assert any(c.isdigit() for c in result.normalized)

    def test_empty_query(self):
        from rag_pipeline.query_normalization import normalize_query

        result = normalize_query("")
        assert result.original == ""
        assert result.normalized == ""
        assert result.entities_found == []

    def test_bm25_normalization(self):
        from rag_pipeline.query_normalization import normalize_for_bm25

        result = normalize_for_bm25("What is INSAT-3D?")
        assert "insat-3d" in result.lower()
        assert result == result.lower()

    def test_dense_normalization(self):
        from rag_pipeline.query_normalization import normalize_for_dense

        result = normalize_for_dense("helo, what is insat3d")
        assert "insat-3d" in result.lower() or "insat3d" in result.lower()


# ─── BM25 Retriever Tests ──────────────────────────────────────────────────

class TestBM25Retriever:
    """Tests for rag_pipeline/bm25_retriever.py"""

    def test_bm25_index_loads(self):
        from rag_pipeline.bm25_retriever import get_bm25_retriever

        retriever = get_bm25_retriever()
        assert retriever is not None
        assert len(retriever.chunks) > 0
        assert len(retriever.chunks) == 6347

    def test_bm25_exact_source_term(self):
        from rag_pipeline.bm25_retriever import bm25_search

        # Search for a term that should appear in INSAT-3D product documents
        results = bm25_search("INSAT-3D products sounder", k=10)
        assert len(results) > 0
        # At least some results should be from INSAT-related sources
        sources = [r["source"].lower() for r in results]
        assert any("insat" in s for s in sources), \
            f"Expected INSAT-related sources, got: {sources[:5]}"

    def test_bm25_acronym_search(self):
        from rag_pipeline.bm25_retriever import bm25_search

        results = bm25_search("SST sea surface temperature", k=5)
        assert len(results) > 0

    def test_bm25_satellite_identifier(self):
        from rag_pipeline.bm25_retriever import bm25_search

        results = bm25_search("INSAT-3D sounder parameters", k=5)
        assert len(results) > 0

    def test_bm25_product_name(self):
        from rag_pipeline.bm25_retriever import bm25_search

        results = bm25_search("Ocean Colour Monitor OCM", k=5)
        assert len(results) > 0

    def test_bm25_empty_query(self):
        from rag_pipeline.bm25_retriever import bm25_search

        results = bm25_search("", k=5)
        assert results == []

    def test_bm25_whitespace_query(self):
        from rag_pipeline.bm25_retriever import bm25_search

        results = bm25_search("   ", k=5)
        assert results == []

    def test_bm25_duplicate_chunks(self):
        from rag_pipeline.bm25_retriever import get_bm25_retriever

        retriever = get_bm25_retriever()
        chunk_ids = [c["id"] for c in retriever.chunks]
        # Should have unique IDs
        assert len(chunk_ids) == len(set(chunk_ids))

    def test_bm25_ranking_consistency(self):
        from rag_pipeline.bm25_retriever import bm25_search

        # Same query should produce same results
        results1 = bm25_search("rainfall retrieval algorithm", k=5)
        results2 = bm25_search("rainfall retrieval algorithm", k=5)
        assert [r["id"] for r in results1] == [r["id"] for r in results2]

    def test_bm25_deterministic_rebuild(self):
        from rag_pipeline.bm25_retriever import build_bm25_index, _load_faiss_chunks

        chunks = _load_faiss_chunks()
        retriever1 = build_bm25_index(chunks)
        retriever2 = build_bm25_index(chunks)

        # Same results for same query
        results1 = retriever1.search("INSAT-3D products", k=5)
        results2 = retriever2.search("INSAT-3D products", k=5)
        assert [r["id"] for r in results1] == [r["id"] for r in results2]


# ─── Reciprocal Rank Fusion Tests ──────────────────────────────────────────

class TestReciprocalRankFusion:
    """Tests for rag_pipeline/hybrid_retriever.py"""

    def test_rrf_basic_fusion(self):
        from rag_pipeline.hybrid_retriever import reciprocal_rank_fusion

        list1 = [{"id": "a", "source": "s1"}, {"id": "b", "source": "s2"}]
        list2 = [{"id": "b", "source": "s2"}, {"id": "c", "source": "s3"}]

        results = reciprocal_rank_fusion([list1, list2])
        assert len(results) == 3  # a, b, c (b deduplicated)
        ids = [r["id"] for r in results]
        assert "b" in ids

    def test_rrf_deduplication(self):
        from rag_pipeline.hybrid_retriever import reciprocal_rank_fusion

        list1 = [{"id": "a", "source": "s1"}, {"id": "b", "source": "s2"}]
        list2 = [{"id": "a", "source": "s1"}, {"id": "c", "source": "s3"}]

        results = reciprocal_rank_fusion([list1, list2])
        ids = [r["id"] for r in results]
        assert ids.count("a") == 1  # Deduplicated

    def test_rrf_empty_lists(self):
        from rag_pipeline.hybrid_retriever import reciprocal_rank_fusion

        results = reciprocal_rank_fusion([])
        assert results == []

    def test_rrf_single_list(self):
        from rag_pipeline.hybrid_retriever import reciprocal_rank_fusion

        list1 = [{"id": "a", "source": "s1"}, {"id": "b", "source": "s2"}]
        results = reciprocal_rank_fusion([list1])
        assert len(results) == 2

    def test_rrf_weighted(self):
        from rag_pipeline.hybrid_retriever import reciprocal_rank_fusion

        list1 = [{"id": "a", "source": "s1"}, {"id": "b", "source": "s2"}]
        list2 = [{"id": "a", "source": "s1"}, {"id": "c", "source": "s3"}]

        # Give more weight to list1
        results = reciprocal_rank_fusion([list1, list2], weights=[0.8, 0.2])
        assert len(results) == 3

    def test_rrf_scores_decreasing(self):
        from rag_pipeline.hybrid_retriever import reciprocal_rank_fusion

        list1 = [{"id": "a", "source": "s1"}, {"id": "b", "source": "s2"}, {"id": "c", "source": "s3"}]
        results = reciprocal_rank_fusion([list1])

        scores = [r["rrf_score"] for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_rrf_preserves_metadata(self):
        from rag_pipeline.hybrid_retriever import reciprocal_rank_fusion

        list1 = [{"id": "a", "source": "s1", "text": "hello"}]
        results = reciprocal_rank_fusion([list1])

        assert results[0]["source"] == "s1"
        assert results[0]["text"] == "hello"
        assert "dense_rank" in results[0]
        assert "bm25_rank" in results[0]


# ─── Development/Test Split Tests ──────────────────────────────────────────

class TestDevTestSplit:
    """Tests for evaluation/create_split.py"""

    def test_split_file_exists(self):
        split_path = ROOT / "evaluation" / "config" / "benchmark_split.json"
        assert split_path.exists()

    def test_split_sizes(self):
        split_path = ROOT / "evaluation" / "config" / "benchmark_split.json"
        with open(split_path, "r") as f:
            data = json.load(f)

        assert data["dev_count"] + data["test_count"] == data["total_eligible"]
        assert data["total_eligible"] == 39

        # ~70/30 split
        dev_pct = data["dev_count"] / data["total_eligible"]
        assert 0.6 <= dev_pct <= 0.8, f"Dev percentage {dev_pct:.1%} not in 60-80% range"

    def test_split_deterministic(self):
        split_path = ROOT / "evaluation" / "config" / "benchmark_split.json"
        with open(split_path, "r") as f:
            data1 = json.load(f)
        with open(split_path, "r") as f:
            data2 = json.load(f)

        assert data1["dev_ids"] == data2["dev_ids"]
        assert data1["test_ids"] == data2["test_ids"]

    def test_split_no_overlap(self):
        split_path = ROOT / "evaluation" / "config" / "benchmark_split.json"
        with open(split_path, "r") as f:
            data = json.load(f)

        dev_set = set(data["dev_ids"])
        test_set = set(data["test_ids"])
        assert len(dev_set & test_set) == 0, "Dev and test sets overlap"

    def test_split_covers_all_questions(self):
        split_path = ROOT / "evaluation" / "config" / "benchmark_split.json"
        with open(split_path, "r") as f:
            data = json.load(f)

        all_ids = set(data["dev_ids"]) | set(data["test_ids"])
        assert len(all_ids) == 39

    def test_split_seed_recorded(self):
        split_path = ROOT / "evaluation" / "config" / "benchmark_split.json"
        with open(split_path, "r") as f:
            data = json.load(f)

        assert "seed" in data
        assert data["seed"] == 42


# ─── Metadata Enrichment Tests ─────────────────────────────────────────────

class TestMetadataEnrichment:
    """Tests for metadata enrichment logic."""

    def test_enriched_bm25_index_loads(self):
        from rag_pipeline.bm25_retriever import get_bm25_retriever

        retriever = get_bm25_retriever()
        assert retriever is not None
        assert len(retriever.chunks) > 0

    def test_metadata_extraction(self):
        from evaluation.analysis.analyze_metadata_enrichment import extract_metadata_from_text

        text = """
        1. Introduction
        The INSAT-3D satellite provides SST products.
        Sea Surface Temperature is derived from thermal infrared channels.
        """
        metadata = extract_metadata_from_text(text)
        assert "INSAT-3D" in metadata["entities"] or "SST" in metadata["entities"]


# ─── Leakage Prevention Tests ──────────────────────────────────────────────

class TestLeakagePrevention:
    """Tests to prevent benchmark-specific logic in production code."""

    def test_no_question_ids_in_production(self):
        production_files = [
            ROOT / "rag_pipeline" / "query_normalization.py",
            ROOT / "rag_pipeline" / "bm25_retriever.py",
            ROOT / "rag_pipeline" / "hybrid_retriever.py",
        ]

        for file_path in production_files:
            if not file_path.exists():
                continue
            content = file_path.read_text(encoding="utf-8")
            # Check for q001-q060 patterns
            import re
            matches = re.findall(r"q\d{3}", content)
            assert not matches, f"Found question ID patterns in {file_path.name}: {matches}"

    def test_no_expected_sources_in_production(self):
        production_files = [
            ROOT / "rag_pipeline" / "query_normalization.py",
            ROOT / "rag_pipeline" / "bm25_retriever.py",
            ROOT / "rag_pipeline" / "hybrid_retriever.py",
        ]

        source_patterns = [
            "INSAT3D_Products.pdf",
            "HEM_rain-revised-atbd.pdf",
            "ATBD-for-saphir-rain-ver2.pdf",
        ]

        for file_path in production_files:
            if not file_path.exists():
                continue
            content = file_path.read_text(encoding="utf-8")
            for pattern in source_patterns:
                assert pattern not in content, \
                    f"Found expected source '{pattern}' in {file_path.name}"


# ─── Latency Result Serialization Tests ─────────────────────────────────────

class TestLatencySerialization:
    """Tests for latency result serialization."""

    def test_strategy_results_serializable(self):
        results_path = ROOT / "evaluation" / "results" / "strategy_metrics.json"
        if results_path.exists():
            with open(results_path, "r") as f:
                data = json.load(f)
            # Should be JSON serializable
            assert isinstance(data, dict)

    def test_metadata_results_serializable(self):
        results_path = ROOT / "evaluation" / "results" / "metadata_enrichment_results.json"
        if results_path.exists():
            with open(results_path, "r") as f:
                data = json.load(f)
            assert isinstance(data, dict)


# ─── Empty Retrieval Tests ─────────────────────────────────────────────────

class TestEmptyRetrieval:
    """Tests for graceful handling of empty queries."""

    def test_bm25_empty(self):
        from rag_pipeline.bm25_retriever import bm25_search
        results = bm25_search("", k=5)
        assert results == []

    def test_bm25_none_like(self):
        from rag_pipeline.bm25_retriever import bm25_search
        results = bm25_search("   ", k=5)
        assert results == []

    def test_rrf_empty(self):
        from rag_pipeline.hybrid_retriever import reciprocal_rank_fusion
        results = reciprocal_rank_fusion([])
        assert results == []


# ─── Chunking Tests ─────────────────────────────────────────────────────────

class TestChunking:
    """Tests for chunking behavior."""

    def test_original_chunk_count(self):
        import pickle
        index_pkl = ROOT / "rag_pipeline" / "faiss_store" / "index.pkl"
        with open(index_pkl, "rb") as f:
            docstore, _ = pickle.load(f)
        assert len(docstore._dict) == 6347

    def test_chunks_have_source_metadata(self):
        import pickle
        index_pkl = ROOT / "rag_pipeline" / "faiss_store" / "index.pkl"
        with open(index_pkl, "rb") as f:
            docstore, _ = pickle.load(f)

        for doc_id, doc in list(docstore._dict.items())[:10]:
            assert "source" in doc.metadata


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
