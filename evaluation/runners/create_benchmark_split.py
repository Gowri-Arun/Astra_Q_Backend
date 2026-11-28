#!/usr/bin/env python3
"""
Create a reproducible development/test split for retrieval-eligible questions.

Split: ~70% development, ~30% held-out test
Method: Stratified by category and difficulty where possible
Seed: Fixed for reproducibility
Output: evaluation/results/retrieval_split.json
"""
import json
import random
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT / "evaluation"
DATASET_PATH = EVAL_DIR / "dataset.jsonl"
RESULTS_DIR = EVAL_DIR / "results"
SPLIT_PATH = RESULTS_DIR / "retrieval_split.json"

SEED = 42


def load_dataset():
    questions = []
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                questions.append(json.loads(line))
    return questions


def get_retrieval_eligible(questions):
    """Filter to retrieval-eligible questions (have expected sources)."""
    return [q for q in questions if q.get("expected_sources")]


def create_stratified_split(questions, seed=SEED):
    """
    Create stratified split ensuring:
    - Each category is represented in both splits
    - Each difficulty level is represented in both splits
    - Split is reproducible with fixed seed
    """
    rng = random.Random(seed)
    
    # Group by (category, difficulty) for stratification
    groups = defaultdict(list)
    for q in questions:
        key = (q.get("category", "unknown"), q.get("difficulty", "unknown"))
        groups[key].append(q)
    
    dev = []
    test = []
    
    for key, group_questions in groups.items():
        rng.shuffle(group_questions)
        
        # Calculate split point (70% dev)
        n = len(group_questions)
        dev_count = max(1, int(n * 0.7)) if n > 1 else 1
        
        # For very small groups (1-2 items), ensure at least 1 in dev
        if n <= 2:
            dev_count = 1
        
        dev.extend(group_questions[:dev_count])
        test.extend(group_questions[dev_count:])
    
    # Shuffle final splits
    rng.shuffle(dev)
    rng.shuffle(test)
    
    return dev, test


def main():
    print("Loading dataset...")
    questions = load_dataset()
    
    print(f"Total questions: {len(questions)}")
    
    # Filter to retrieval-eligible
    eligible = get_retrieval_eligible(questions)
    print(f"Retrieval-eligible questions: {len(eligible)}")
    
    # Create stratified split
    dev, test = create_stratified_split(eligible)
    
    print(f"\nSplit results:")
    print(f"  Development: {len(dev)} questions ({len(dev)/len(eligible)*100:.1f}%)")
    print(f"  Held-out test: {len(test)} questions ({len(test)/len(eligible)*100:.1f}%)")
    
    # Show category distribution
    print("\nCategory distribution:")
    dev_cats = defaultdict(int)
    test_cats = defaultdict(int)
    for q in dev:
        dev_cats[q.get("category", "unknown")] += 1
    for q in test:
        test_cats[q.get("category", "unknown")] += 1
    
    all_cats = sorted(set(list(dev_cats.keys()) + list(test_cats.keys())))
    for cat in all_cats:
        d = dev_cats.get(cat, 0)
        t = test_cats.get(cat, 0)
        print(f"  {cat}: dev={d}, test={t}")
    
    # Show difficulty distribution
    print("\nDifficulty distribution:")
    dev_diff = defaultdict(int)
    test_diff = defaultdict(int)
    for q in dev:
        dev_diff[q.get("difficulty", "unknown")] += 1
    for q in test:
        test_diff[q.get("difficulty", "unknown")] += 1
    
    all_diffs = sorted(set(list(dev_diff.keys()) + list(test_diff.keys())))
    for diff in all_diffs:
        d = dev_diff.get(diff, 0)
        t = test_diff.get(diff, 0)
        print(f"  {diff}: dev={d}, test={t}")
    
    # Create split JSON
    split_data = {
        "seed": SEED,
        "total_eligible": len(eligible),
        "dev_count": len(dev),
        "test_count": len(test),
        "dev_ids": [q["id"] for q in dev],
        "test_ids": [q["id"] for q in test],
        "dev_questions": dev,
        "test_questions": test,
    }
    
    # Save
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(SPLIT_PATH, "w", encoding="utf-8") as f:
        json.dump(split_data, f, indent=2, ensure_ascii=False)
    
    print(f"\nSplit saved to {SPLIT_PATH}")
    
    return split_data


if __name__ == "__main__":
    main()
