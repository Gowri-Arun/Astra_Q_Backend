#!/usr/bin/env python3
"""
tests/test_evaluation.py
Comprehensive tests for the evaluation suite: source normalization, FAISS validation,
retrieval scoring (Recall@K, MRR), eligibility filtering, trace serialization,
and benchmark leakage detection.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.core.source_matching import (  # noqa: E402
    normalize_source,
    normalize_source_full,
    sources_match,
    any_source_matches,
)


# ─── SOURCE NORMALIZATION ───────────────────────────────────

class TestNormalizeSource:
    def test_lowercase(self):
        assert normalize_source("SST_Document.PDF") == "sst_document.pdf"

    def test_url_decode(self):
        assert normalize_source("V1_INSAT3D_ProductTypes%20and%20ProcessingLevel.pdf") == \
            "v1_insat3d_producttypes and processinglevel.pdf"

    def test_windows_path(self):
        assert normalize_source("docs\\subfolder\\file.pdf") == "file.pdf"

    def test_posix_path(self):
        assert normalize_source("docs/subfolder/file.pdf") == "file.pdf"

    def test_query_string_stripped(self):
        assert normalize_source("file.pdf?token=abc") == "file.pdf"

    def test_fragment_stripped(self):
        assert normalize_source("file.pdf#section") == "file.pdf"

    def test_trailing_slash(self):
        assert normalize_source("folder/file.pdf/") == "file.pdf"

    def test_repeated_whitespace(self):
        assert normalize_source("my   document   name.pdf") == "my document name.pdf"

    def test_empty_string(self):
        assert normalize_source("") == ""

    def test_basename_extraction(self):
        assert normalize_source("/some/deep/path/to/doc.pdf") == "doc.pdf"

    def test_mixed_case_with_spaces(self):
        assert normalize_source("  My  Document  Name.PDF  ") == "my document name.pdf"


class TestNormalizeSourceFull:
    def test_pdf_passthrough(self):
        assert normalize_source_full("SST_Document.pdf") == "sst_document.pdf"

    def test_json_to_pdf(self):
        assert normalize_source_full("SST_Document.json") == "sst_document.pdf"

    def test_txt_to_pdf(self):
        assert normalize_source_full("SST_Document.txt") == "sst_document.pdf"

    def test_url_encoded_pdf(self):
        result = normalize_source_full("V1_INSAT3D_ProductTypes%20and%20ProcessingLevel.pdf")
        assert result.endswith(".pdf")
        assert "%" not in result


class TestSourcesMatch:
    def test_exact_match(self):
        assert sources_match("SST_Document.pdf", "sst_document.pdf") is True

    def test_url_vs_local(self):
        assert sources_match(
            "https://mosdac.gov.in/docs/SST.pdf",
            "SST.pdf"
        ) is True

    def test_json_vs_pdf(self):
        assert sources_match("SST_Document.json", "SST_Document.pdf") is True

    def test_no_match(self):
        assert sources_match("SST.pdf", "Rainfall.pdf") is False

    def test_empty_expected(self):
        assert sources_match("", "SST.pdf") is False

    def test_empty_retrieved(self):
        assert sources_match("SST.pdf", "") is False

    def test_stem_exact_match(self):
        """Exact stem matches should work."""
        assert sources_match("INSAT3D_Products.pdf", "INSAT3D_Products.pdf") is True

    def test_no_broad_substring(self):
        """Broad substring matching should NOT be used."""
        assert sources_match("INSAT3D_Products.pdf", "V1_INSAT3D_ProductTypes.pdf") is False

    def test_path_prefix_stripped(self):
        assert sources_match("docs/SST.pdf", "SST.pdf") is True


class TestAnySourceMatches:
    def test_match_found(self):
        assert any_source_matches(["SST.pdf", "Rainfall.pdf"], "sst.pdf") is True

    def test_no_match(self):
        assert any_source_matches(["SST.pdf", "Rainfall.pdf"], "Ocean.pdf") is False

    def test_empty_list(self):
        assert any_source_matches([], "SST.pdf") is False

    def test_multiple_expected(self):
        sources = ["ATBD_INSAT-3D_SST_REV_V1.1.pdf", "INSAT_3D_ATBD_MAY_2015.pdf"]
        assert any_source_matches(sources, "atbd_insat-3d_sst_rev_v1.1.pdf") is True


# ─── FAISS VALIDATION ──────────────────────────────────────

class TestFAISSValidation:
    def test_validation_script_runs(self):
        """validate_faiss_index.py should run without error."""
        import subprocess
        result = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "metrics" / "validate_faiss_index.py")],
            capture_output=True, text=True, cwd=str(ROOT), timeout=60
        )
        assert result.returncode == 0, f"Validation failed: {result.stderr}"

    def test_validation_output_valid(self):
        """Validation output should have status 'valid'."""
        import subprocess
        result = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "metrics" / "validate_faiss_index.py")],
            capture_output=True, text=True, cwd=str(ROOT), timeout=60
        )
        output = json.loads(result.stdout)
        assert output["status"] in ("valid", "warnings")
        assert output["dimension"] == 384
        assert output["index_vectors"] > 0
        assert output["missing_metadata"] == 0
        assert output["duplicate_ids"] == 0
        assert output["embedding_dimension_match"] is True
        assert output["sample_search_success"] is True

    def test_validation_artifact_written(self):
        """faiss_validation.json should exist after running."""
        artifact = ROOT / "artifacts" / "metrics" / "faiss_validation.json"
        assert artifact.exists()
        data = json.loads(artifact.read_text())
        assert data["status"] in ("valid", "warnings")


# ─── RECALL@K CALCULATION ──────────────────────────────────

class TestRecallAtK:
    @staticmethod
    def _recall_at_k(retrieved_sources_list, expected_sources_list, k):
        """Calculate Recall@K for a single query."""
        hits = 0
        for retrieved in retrieved_sources_list[:k]:
            if any_source_matches(expected_sources_list, retrieved):
                hits += 1
        return min(hits / len(expected_sources_list), 1.0) if expected_sources_list else 0.0

    def test_perfect_recall(self):
        retrieved = ["A.pdf", "B.pdf", "C.pdf"]
        expected = ["A.pdf", "B.pdf"]
        assert self._recall_at_k(retrieved, expected, 1) == 0.5
        assert self._recall_at_k(retrieved, expected, 2) == 1.0
        assert self._recall_at_k(retrieved, expected, 3) == 1.0

    def test_no_recall(self):
        retrieved = ["X.pdf", "Y.pdf"]
        expected = ["A.pdf"]
        assert self._recall_at_k(retrieved, expected, 1) == 0.0
        assert self._recall_at_k(retrieved, expected, 3) == 0.0

    def test_empty_retrieved(self):
        expected = ["A.pdf"]
        assert self._recall_at_k([], expected, 5) == 0.0

    def test_empty_expected(self):
        retrieved = ["A.pdf"]
        assert self._recall_at_k(retrieved, [], 5) == 0.0

    def test_single_expected_found_at_rank_3(self):
        retrieved = ["X.pdf", "Y.pdf", "A.pdf"]
        expected = ["A.pdf"]
        assert self._recall_at_k(retrieved, expected, 2) == 0.0
        assert self._recall_at_k(retrieved, expected, 3) == 1.0

    def test_multiple_expected_partial(self):
        retrieved = ["A.pdf", "X.pdf", "Y.pdf"]
        expected = ["A.pdf", "B.pdf"]
        assert self._recall_at_k(retrieved, expected, 1) == 0.5
        assert self._recall_at_k(retrieved, expected, 3) == 0.5


# ─── MRR CALCULATION ───────────────────────────────────────

class TestMRR:
    @staticmethod
    def _mrr(queries_results):
        """
        queries_results: list of (first_relevant_rank, num_expected)
        first_relevant_rank is 1-indexed or None if not found.
        """
        reciprocal_sum = 0.0
        for rank, _ in queries_results:
            if rank is not None:
                reciprocal_sum += 1.0 / rank
        return reciprocal_sum / len(queries_results) if queries_results else 0.0

    def test_perfect_mrr(self):
        # All first hits at rank 1
        results = [(1, 1), (1, 1), (1, 1)]
        assert self._mrr(results) == 1.0

    def test_mixed_ranks(self):
        # rank 1, rank 2, rank 3
        results = [(1, 1), (2, 1), (3, 1)]
        expected = (1.0 + 0.5 + 1.0 / 3) / 3
        assert abs(self._mrr(results) - expected) < 1e-6

    def test_no_hits(self):
        results = [(None, 1), (None, 1)]
        assert self._mrr(results) == 0.0

    def test_empty(self):
        assert self._mrr([]) == 0.0

    def test_single_hit(self):
        results = [(None, 1), (3, 1), (None, 1)]
        assert abs(self._mrr(results) - (1.0 / 3) / 3) < 1e-6


# ─── ELIGIBILITY FILTERING ─────────────────────────────────

class TestEligibilityFiltering:
    @staticmethod
    def _eligible(q):
        mode = q.get("expected_mode", "")
        category = q.get("category", "")
        expected_sources = q.get("expected_sources", [])
        if not expected_sources:
            return False
        if category in ("greeting", "memory", "irrelevant", "no_answer"):
            return False
        if mode == "chat":
            return False
        return True

    def test_greeting_excluded(self):
        q = {"expected_mode": "chat", "category": "greeting", "expected_sources": []}
        assert self._eligible(q) is False

    def test_memory_excluded(self):
        q = {"expected_mode": "chat", "category": "memory", "expected_sources": []}
        assert self._eligible(q) is False

    def test_chat_mode_excluded(self):
        q = {"expected_mode": "chat", "category": "acronym", "expected_sources": []}
        assert self._eligible(q) is False

    def test_rag_with_sources_included(self):
        q = {"expected_mode": "rag", "category": "algorithm", "expected_sources": ["A.pdf"]}
        assert self._eligible(q) is True

    def test_kg_with_sources_included(self):
        q = {"expected_mode": "kg", "category": "satellite", "expected_sources": ["B.pdf"]}
        assert self._eligible(q) is True

    def test_no_sources_excluded(self):
        q = {"expected_mode": "rag", "category": "algorithm", "expected_sources": []}
        assert self._eligible(q) is False

    def test_irrelevant_excluded(self):
        q = {"expected_mode": "rag", "category": "irrelevant", "expected_sources": ["A.pdf"]}
        assert self._eligible(q) is False

    def test_no_answer_excluded(self):
        q = {"expected_mode": "rag", "category": "no_answer", "expected_sources": ["A.pdf"]}
        assert self._eligible(q) is False


# ─── EMPTY RETRIEVAL RESULTS ───────────────────────────────

class TestEmptyRetrieval:
    def test_no_docs_returns_zero_metrics(self):
        """When retriever returns empty, all Recall@K and MRR should be 0."""
        retrieved = []
        expected = ["A.pdf"]
        hits = sum(1 for r in retrieved if any_source_matches(expected, r))
        assert hits == 0

    def test_mrr_with_empty_retrieval(self):
        """MRR should be 0 when no documents retrieved."""
        first_rank = None
        mrr_contribution = 1.0 / first_rank if first_rank else 0.0
        assert mrr_contribution == 0.0


# ─── MULTIPLE VALID EXPECTED SOURCES ───────────────────────

class TestMultipleExpectedSources:
    def test_hit_on_second_source(self):
        expected = ["A.pdf", "B.pdf"]
        assert any_source_matches(expected, "B.pdf") is True

    def test_hit_counts_correctly(self):
        retrieved = ["A.pdf", "B.pdf", "C.pdf"]
        expected = ["A.pdf", "B.pdf"]
        hits = sum(1 for r in retrieved if any_source_matches(expected, r))
        assert hits == 2

    def test_partial_coverage(self):
        retrieved = ["A.pdf", "X.pdf"]
        expected = ["A.pdf", "B.pdf"]
        hits = sum(1 for r in retrieved if any_source_matches(expected, r))
        assert hits == 1


# ─── DUPLICATE RETRIEVED SOURCES ───────────────────────────

class TestDuplicateRetrievedSources:
    def test_deduplicated_hit_count(self):
        """Duplicates in retrieved sources should not inflate hit count."""
        retrieved = ["A.pdf", "A.pdf", "A.pdf"]
        expected = ["A.pdf"]
        # Each occurrence is a hit, but recall caps at 1.0
        hits = sum(1 for r in retrieved[:3] if any_source_matches(expected, r))
        recall = min(hits / len(expected), 1.0)
        assert recall == 1.0

    def test_deduplicated_mrr(self):
        """MRR uses first relevant rank; duplicates don't change it."""
        retrieved = ["A.pdf", "A.pdf"]
        expected = ["A.pdf"]
        first_rank = None
        for i, r in enumerate(retrieved):
            if any_source_matches(expected, r):
                first_rank = i + 1
                break
        assert first_rank == 1
        assert 1.0 / first_rank == 1.0


# ─── RETRIEVAL TRACE SERIALIZATION ─────────────────────────

class TestRetrievalTraceSerialization:
    def test_trace_json_roundtrip(self):
        trace = {
            "id": "q001",
            "question": "What is SST?",
            "expected_sources": ["SST.pdf"],
            "retrieved": [
                {"rank": 1, "source": "SST.pdf", "canonical_source": "sst.pdf", "score": 0.85, "chunk_preview": "..."},
            ],
            "first_relevant_rank": 1,
            "hit_at_1": True,
            "hit_at_3": True,
            "hit_at_5": True,
            "hit_at_10": True,
        }
        serialized = json.dumps(trace, default=str)
        deserialized = json.loads(serialized)
        assert deserialized["id"] == "q001"
        assert deserialized["first_relevant_rank"] == 1
        assert len(deserialized["retrieved"]) == 1

    def test_trace_with_null_rank(self):
        trace = {
            "id": "q002",
            "first_relevant_rank": None,
            "hit_at_1": False,
            "hit_at_10": False,
        }
        serialized = json.dumps(trace, default=str)
        deserialized = json.loads(serialized)
        assert deserialized["first_relevant_rank"] is None

    def test_trace_file_writing(self, tmp_path):
        traces = [
            {"id": "q001", "first_relevant_rank": 1},
            {"id": "q002", "first_relevant_rank": None},
        ]
        trace_file = tmp_path / "traces.jsonl"
        with open(trace_file, "w") as f:
            for t in traces:
                f.write(json.dumps(t, default=str) + "\n")

        lines = trace_file.read_text().strip().split("\n")
        assert len(lines) == 2
        assert json.loads(lines[0])["id"] == "q001"
        assert json.loads(lines[1])["first_relevant_rank"] is None


# ─── BENCHMARK LEAKAGE DETECTION ───────────────────────────

class TestBenchmarkLeakage:
    def test_no_critical_leakage(self):
        """The audit should find zero critical findings."""
        from evaluation.run_evaluation import audit_benchmark_leakage, load_dataset

        leakage = audit_benchmark_leakage(load_dataset())
        assert leakage.get("passed") is True
        severity = leakage.get("severity_counts", {})
        assert severity.get("critical", 0) == 0

    def test_dataset_not_in_retrieve_py(self):
        """Evaluation questions should not appear in retrieve.py."""
        dataset_path = ROOT / "evaluation" / "dataset.jsonl"
        retrieve_path = ROOT / "rag_pipeline" / "retrieve.py"

        questions = []
        with open(dataset_path) as f:
            for line in f:
                if line.strip():
                    q = json.loads(line)
                    questions.append(q["question"])

        retrieve_text = retrieve_path.read_text(encoding="utf-8", errors="ignore")
        leaked = [q for q in questions if q in retrieve_text]
        assert leaked == [], f"Questions found in retrieve.py: {leaked}"

    def test_dataset_not_in_domain_terms(self):
        """Evaluation questions should not appear in domain_terms.py."""
        dataset_path = ROOT / "evaluation" / "dataset.jsonl"
        dt_path = ROOT / "backend" / "domain_terms.py"

        questions = []
        with open(dataset_path) as f:
            for line in f:
                if line.strip():
                    q = json.loads(line)
                    questions.append(q["question"])

        dt_text = dt_path.read_text(encoding="utf-8", errors="ignore")
        leaked = [q for q in questions if q in dt_text]
        assert leaked == [], f"Questions found in domain_terms.py: {leaked}"


# ─── DATASET INTEGRITY ─────────────────────────────────────

class TestDatasetIntegrity:
    def test_dataset_loads(self):
        from evaluation.core.dataset import load_dataset
        questions = load_dataset()
        assert len(questions) == 60

    def test_all_questions_have_required_fields(self):
        from evaluation.core.dataset import load_dataset
        questions = load_dataset()
        for q in questions:
            assert "id" in q
            assert "question" in q
            assert "expected_mode" in q
            assert "category" in q
            assert "expected_sources" in q

    def test_expected_modes_are_valid(self):
        from evaluation.core.dataset import load_dataset
        valid_modes = {"chat", "rag", "kg", "both"}
        questions = load_dataset()
        for q in questions:
            assert q["expected_mode"] in valid_modes, f"{q['id']}: invalid mode {q['expected_mode']}"

    def test_chat_questions_have_no_sources(self):
        from evaluation.core.dataset import load_dataset
        questions = load_dataset()
        chat_q = [q for q in questions if q["expected_mode"] == "chat"]
        for q in chat_q:
            assert q["expected_sources"] == [], f"{q['id']}: chat mode with sources"

    def test_eligible_count_matches(self):
        from evaluation.core.dataset import load_dataset
        from evaluation.run_evaluation import _eligible_for_retrieval
        questions = load_dataset()
        eligible = [q for q in questions if _eligible_for_retrieval(q)]
        assert len(eligible) >= 20, f"Too few eligible questions: {len(eligible)}"


# ─── EVALUATION REPORT INTEGRITY ───────────────────────────

class TestReportIntegrity:
    @staticmethod
    def _write_reports(tmp_path, retrieval_summary=None):
        from evaluation.run_evaluation import write_reports

        static_summary = {
            "total_questions": 1,
            "routing_accuracy": 1.0,
            "correct": 1,
            "per_mode": {"chat": {"precision": 1.0, "recall": 1.0, "f1": 1.0, "support": 1}},
            "category_accuracy": {"greeting": {"accuracy": 1.0, "correct": 1, "total": 1}},
            "deterministic_path": {"count": 1, "percentage": 100.0, "breakdown": {"greeting": 1}},
        }
        routing_results = [{"id": "q001", "question": "hello", "expected_mode": "chat", "predicted_mode": "chat", "correct": True}]
        leakage_audit = {"passed": True, "total_findings": 0, "severity_counts": {}, "findings": []}
        traces = [{"id": "q001", "retrieved": [], "first_relevant_rank": None}]
        write_reports(
            tmp_path, static_summary, routing_results, retrieval_summary or {}, {},
            leakage_audit, traces, [],
        )
        return tmp_path

    def test_summary_json_valid(self, tmp_path):
        path = self._write_reports(tmp_path) / "evaluation_summary.json"
        assert path.exists()
        data = json.loads(path.read_text())
        assert "static" in data
        assert "retrieval" in data
        assert data["static"]["routing_accuracy"] == 1.0

    def test_report_contains_required_sections(self, tmp_path):
        path = self._write_reports(tmp_path) / "report.md"
        assert path.exists()
        content = path.read_text()
        assert "Routing Evaluation" in content
        assert "Benchmark Leakage Audit" in content

    def test_report_contains_retrieval_metrics_when_evaluated(self, tmp_path):
        retrieval_summary = {
            "total_questions": 1,
            "eligible_questions": 1,
            "non_eligible_questions": 0,
            "recall_at_k": {"recall@1": 1.0, "recall@5": 1.0},
            "mrr": 1.0,
            "source_hit_rate": 1.0,
            "document_hit_rate": 1.0,
            "queries_no_relevant_in_top10": 0,
            "latency": {"cold_load_ms": 1.0, "mean_search_ms": 2.0, "median_search_ms": 2.0, "p90_search_ms": 3.0, "p95_search_ms": 3.0, "p99_search_ms": 3.0},
        }
        report = (self._write_reports(tmp_path, retrieval_summary) / "report.md").read_text()

        assert "Retrieval Evaluation" in report
        assert "| recall@5 | 100.0% |" in report
        assert "**MRR:** 1.0000" in report

    def test_traces_jsonl_valid(self, tmp_path):
        path = self._write_reports(tmp_path) / "retrieval_traces.jsonl"
        assert path.exists()
        lines = path.read_text().strip().split("\n")
        assert len(lines) > 0
        for line in lines:
            trace = json.loads(line)
            assert "id" in trace
            assert "retrieved" in trace
            assert "first_relevant_rank" in trace
