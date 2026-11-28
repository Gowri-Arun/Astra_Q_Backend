"""
evaluation/core/dataset.py
Canonical dataset loading and validation.
"""
import json
from pathlib import Path
from typing import List, Optional

ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = ROOT / "evaluation"
DATASET_PATH = EVAL_DIR / "dataset.jsonl"


def load_dataset(path: Optional[Path] = None) -> List[dict]:
    """Load evaluation dataset from JSONL file."""
    path = path or DATASET_PATH
    questions = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                questions.append(json.loads(line))
    return questions


def get_retrieval_eligible(questions: List[dict]) -> List[dict]:
    """Filter to questions with expected sources (retrieval-eligible)."""
    return [q for q in questions if q.get("expected_sources")]


def get_question_by_id(questions: List[dict], q_id: str) -> Optional[dict]:
    """Look up a question by its ID."""
    for q in questions:
        if q["id"] == q_id:
            return q
    return None
