"""
evaluation/core/config.py
Centralized configuration constants for evaluation.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = ROOT / "evaluation"

# Split configuration
SPLIT_SEED = 42

# Retrieval cutoffs
RETRIEVAL_K_VALUES = [1, 3, 5, 10]

# RRF configuration
RRF_K = 60
DENSE_WEIGHT = 0.5
BM25_WEIGHT = 0.5

# BM25 configuration
BM25_INDEX_PATH = ROOT.parent / "rag_pipeline" / "faiss_store" / "bm25_index.pkl"

# FAISS configuration
FAISS_FOLDER = ROOT.parent / "rag_pipeline" / "faiss_store"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Chunking configuration
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100

# Latency measurement
LATENCY_WARMUP_MS = 100

# Strategy names
STRATEGY_DENSE_RAW = "dense_raw"
STRATEGY_DENSE_NORMALIZED = "dense_normalized"
STRATEGY_BM25 = "bm25"
STRATEGY_FUSION_RAW = "fusion_raw"
STRATEGY_FUSION_NORMALIZED = "fusion_normalized"
STRATEGY_FUSION_ENTITY = "fusion_entity"

# Output paths
RESULTS_DIR = EVAL_DIR / "results"
CONFIG_DIR = EVAL_DIR / "config"
DATASET_PATH = EVAL_DIR / "dataset.jsonl"
SPLIT_PATH = CONFIG_DIR / "benchmark_split.json"
SELECTION_PATH = CONFIG_DIR / "retrieval_selection.json"

# Prohibited stale filenames (for leakage detection)
PROHIBITED_NAMES = [
    "RESUME_METRICS",
    "resume_metrics_audit",
    "COMPLETED_WORK",
    "AUDIT_SUMMARY",
    "retrieval_failure_audit",
    "leakage_audit",
    "heldout_retrieval_report",
    "selected_configuration.json",
    "retrieval_split.json",
]
