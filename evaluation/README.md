# AstraQ RAG Evaluation Suite

## Overview

This evaluation suite benchmarks AstraQ's routing accuracy, retrieval quality, and deterministic path coverage across 60 test questions derived from the indexed MOSDAC corpus.

## Setup

### Prerequisites

- Python 3.13+
- FAISS index built at `rag_pipeline/faiss_store/`

### Install dependencies

```bash
# Runtime dependencies (includes faiss-cpu and fastembed)
pip install -r requirements.txt

# Dev/test dependencies
pip install -r requirements-dev.txt
```

The FAISS index was built using `FastEmbedEmbeddings` (ONNX-based, via `langchain_community`) with the `sentence-transformers/all-MiniLM-L6-v2` model (384 dimensions). The `fastembed` package is required for the embedding model at retrieval time.

### Verify FAISS index

```bash
python scripts/metrics/validate_faiss_index.py
```

This validates index integrity, dimension compatibility, and metadata completeness.

## Running evaluations

### Static mode (routing evaluation, no services required)

```bash
python evaluation/run_evaluation.py --mode static
```

### Retrieval mode (real FAISS search, no Gemini/Neo4j required)

```bash
python evaluation/run_evaluation.py --mode retrieval
```

### All modes

```bash
python evaluation/run_evaluation.py --mode all
```

### Validate dataset against FAISS corpus

```bash
python evaluation/validate_dataset.py
```

## Output

Results are written to `evaluation/results/`:

| File | Description |
|------|-------------|
| `summary.json` | Machine-readable summary of all evaluation modes |
| `report.md` | Human-readable report with routing and retrieval tables |
| `retrieval_traces.jsonl` | Per-query retrieval diagnostics (rank, source, score) |
| `retrieval_failures.md` | Failure analysis for queries with no relevant source in top 10 |
| `retrieval_baselines.md` | Comparison of query configurations (raw, expanded, entity-appended) |

FAISS validation output: `artifacts/metrics/faiss_validation.json`

## Evaluation modes

### Routing evaluation

- 60 total questions across 14 categories
- Routing accuracy, per-mode precision/recall/F1
- Deterministic execution rate (glossary, greeting, memory, listing paths)

### Retrieval evaluation

- Real FAISS semantic search without Gemini LLM
- Recall@1, Recall@3, Recall@5, Recall@10
- MRR (Mean Reciprocal Rank)
- Source-hit rate and document-hit rate
- Retrieval latency (cold load, warm mean/median/p90/p95/p99)
- Baseline comparison: raw vs expanded vs entity-appended queries

### Benchmark leakage audit

Checks whether evaluation questions appear in routing rules, glossary entries, test fixtures, or hardcoded query maps.

## Source normalization

Expected sources and FAISS metadata may use different representations. The `evaluation/source_normalization.py` module provides canonical normalization:

- Lowercase
- URL decoding
- Path separator normalization
- Basename extraction
- Query string and fragment removal
- PDF-derived artifact mapping (.json/.txt -> .pdf)

## Reproduction

Full evaluation reproduction:

```bash
pip install -r requirements.txt -r requirements-dev.txt
python scripts/metrics/validate_faiss_index.py
python evaluation/validate_dataset.py
python evaluation/run_evaluation.py --mode all
python -m pytest tests/ -v
```
