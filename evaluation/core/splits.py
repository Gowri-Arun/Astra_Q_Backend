"""
evaluation/core/splits.py
Benchmark split loading and validation.
"""
import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = ROOT / "evaluation"
SPLIT_PATH = EVAL_DIR / "config" / "benchmark_split.json"


@dataclass
class BenchmarkSplit:
    """A reproducible train/test split of retrieval-eligible questions."""
    seed: int
    total_eligible: int
    dev_count: int
    test_count: int
    dev_ids: List[str]
    test_ids: List[str]
    dev_questions: List[dict]
    test_questions: List[dict]

    @property
    def dev_ratio(self) -> float:
        return self.dev_count / self.total_eligible if self.total_eligible else 0.0

    @property
    def test_ratio(self) -> float:
        return self.test_count / self.total_eligible if self.total_eligible else 0.0


def load_split(path: Optional[Path] = None) -> BenchmarkSplit:
    """Load the benchmark split from disk."""
    path = path or SPLIT_PATH
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    return BenchmarkSplit(
        seed=data["seed"],
        total_eligible=data["total_eligible"],
        dev_count=data["dev_count"],
        test_count=data["test_count"],
        dev_ids=data["dev_ids"],
        test_ids=data["test_ids"],
        dev_questions=data.get("dev_questions", []),
        test_questions=data.get("test_questions", []),
    )


def validate_split(split: BenchmarkSplit) -> List[str]:
    """Validate a split for correctness. Returns list of error messages."""
    errors = []

    if split.dev_count + split.test_count != split.total_eligible:
        errors.append("dev_count + test_count != total_eligible")

    if set(split.dev_ids) & set(split.test_ids):
        errors.append("Overlap between dev and test IDs")

    if len(split.dev_ids) != split.dev_count:
        errors.append(f"dev_ids length {len(split.dev_ids)} != dev_count {split.dev_count}")

    if len(split.test_ids) != split.test_count:
        errors.append(f"test_ids length {len(split.test_ids)} != test_count {split.test_count}")

    if not (0.55 <= split.dev_ratio <= 0.80):
        errors.append(f"dev_ratio {split.dev_ratio:.1%} outside 55-80% range")

    return errors
