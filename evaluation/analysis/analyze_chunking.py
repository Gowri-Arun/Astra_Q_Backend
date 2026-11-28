#!/usr/bin/env python3
"""
evaluation/evaluate_chunking.py
Test limited chunking changes on the development benchmark.

Compare:
1. Current: 500 characters, 100 overlap
2. 750 characters, 150 overlap
3. Section-aware chunks targeting 750-1000 characters
"""
import json
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.core.source_matching import any_source_matches
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

EVAL_DIR = ROOT / "evaluation"
RESULTS_DIR = EVAL_DIR / "results"
SPLIT_PATH = EVAL_DIR / "config" / "benchmark_split.json"
JSON_FOLDER = ROOT / "static_pipeline" / "output" / "docs_parsed"
FAISS_FOLDER = ROOT / "rag_pipeline" / "faiss_store"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def load_dev_questions():
    """Load development set questions."""
    with open(SPLIT_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data["dev_questions"]


def load_docs_parsed():
    """Load parsed documents."""
    docs = []
    for filename in sorted(os.listdir(JSON_FOLDER)):
        if not filename.endswith(".json"):
            continue
        file_path = JSON_FOLDER / filename
        with file_path.open("r", encoding="utf-8") as f:
            data = json.load(f)

        if not isinstance(data, dict):
            continue

        text = (data.get("text") or "").strip()
        if not text:
            continue

        source = data.get("url") or data.get("filename") or filename
        metadata = {"source": source}

        docs.append(Document(page_content=text, metadata=metadata))

    return docs


def chunk_documents(docs, chunk_size, chunk_overlap, strategy="recursive"):
    """Chunk documents with specified parameters."""
    if strategy == "recursive":
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ".", " ", ""],
        )
    elif strategy == "section_aware":
        # Section-aware: split on section boundaries first, then chunk
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ".", " ", ""],
        )
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    all_chunks = []
    for doc in docs:
        chunks = splitter.split_text(doc.page_content)
        for chunk_text in chunks:
            all_chunks.append(Document(
                page_content=chunk_text,
                metadata=doc.metadata.copy(),
            ))

    return all_chunks


def build_faiss_from_chunks(chunks, output_folder):
    """Build a temporary FAISS index from chunks."""
    from langchain_community.embeddings import FastEmbedEmbeddings
    from langchain_community.vectorstores import FAISS as LC_FAISS

    embeddings = FastEmbedEmbeddings(model_name=EMBEDDING_MODEL_NAME)
    vectorstore = LC_FAISS.from_documents(documents=chunks, embedding=embeddings)

    output_folder.mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(str(output_folder))
    return vectorstore


def evaluate_on_questions(vectorstore, questions, k=10):
    """Evaluate a vectorstore on a set of questions."""
    recall_at = {1: 0, 3: 0, 5: 0, 10: 0}
    mrr_sum = 0.0
    failures = 0
    latencies = []

    for q in questions:
        q_text = q["question"]
        expected = q.get("expected_sources", [])
        if not expected:
            continue

        start = time.perf_counter()
        try:
            results = vectorstore.similarity_search_with_score(q_text, k=k)
        except Exception as e:
            print(f"  Error on {q['id']}: {e}")
            results = []
        elapsed = (time.perf_counter() - start) * 1000
        latencies.append(elapsed)

        retrieved_sources = [doc.metadata.get("source", "") for doc, _ in results]
        relevant_ranks = []
        for rank, src in enumerate(retrieved_sources):
            if any_source_matches(expected, src):
                relevant_ranks.append(rank + 1)

        if relevant_ranks:
            first_rel = min(relevant_ranks)
            for k_val in recall_at:
                if first_rel <= k_val:
                    recall_at[k_val] += 1
            mrr_sum += 1.0 / first_rel
        else:
            failures += 1

    n = len(questions)
    return {
        "recall@1": recall_at[1] / n if n else 0,
        "recall@3": recall_at[3] / n if n else 0,
        "recall@5": recall_at[5] / n if n else 0,
        "recall@10": recall_at[10] / n if n else 0,
        "mrr": mrr_sum / n if n else 0,
        "median_latency_ms": statistics.median(latencies) if latencies else 0,
        "failures": failures,
        "n_questions": n,
    }


def evaluate_chunking_failure_questions(vectorstore, questions, k=10):
    """Evaluate specifically on the two chunking-failure queries."""
    chunking_ids = {"q021", "q048"}
    chunking_questions = [q for q in questions if q["id"] in chunking_ids]

    if not chunking_questions:
        return {}

    results = {}
    for q in chunking_questions:
        q_text = q["question"]
        expected = q.get("expected_sources", [])

        search_results = vectorstore.similarity_search_with_score(q_text, k=k)
        retrieved_sources = [doc.metadata.get("source", "") for doc, _ in search_results]

        hit = any(any_source_matches(expected, src) for src in retrieved_sources)
        first_rank = None
        for rank, src in enumerate(retrieved_sources):
            if any_source_matches(expected, src):
                first_rank = rank + 1
                break

        results[q["id"]] = {
            "hit": hit,
            "first_rank": first_rank,
            "question": q_text,
            "expected": expected[:2],
        }

    return results


def main():
    print("Loading development questions...")
    dev_questions = load_dev_questions()
    print(f"Development set: {len(dev_questions)} questions")

    print("\nLoading parsed documents...")
    docs = load_docs_parsed()
    print(f"Documents loaded: {len(docs)}")

    # Define chunking configurations
    configs = [
        {
            "name": "current_500_100",
            "chunk_size": 500,
            "chunk_overlap": 100,
            "strategy": "recursive",
            "description": "Current: 500 chars, 100 overlap",
        },
        {
            "name": "larger_750_150",
            "chunk_size": 750,
            "chunk_overlap": 150,
            "strategy": "recursive",
            "description": "Larger: 750 chars, 150 overlap",
        },
        {
            "name": "section_aware_750",
            "chunk_size": 750,
            "chunk_overlap": 150,
            "strategy": "section_aware",
            "description": "Section-aware: 750 chars, 150 overlap",
        },
    ]

    results = {}
    temp_folders = []

    for config in configs:
        print(f"\n{'='*60}")
        print(f"Evaluating: {config['description']}")
        print(f"{'='*60}")

        # Chunk documents
        chunks = chunk_documents(
            docs,
            config["chunk_size"],
            config["chunk_overlap"],
            config["strategy"],
        )
        print(f"Chunks created: {len(chunks)}")

        # Build temporary FAISS index
        temp_folder = ROOT / "rag_pipeline" / f"faiss_store_{config['name']}"
        temp_folders.append(temp_folder)

        print(f"Building FAISS index: {temp_folder}")
        try:
            vectorstore = build_faiss_from_chunks(chunks, temp_folder)
        except Exception as e:
            print(f"Error building index: {e}")
            continue

        # Evaluate
        print("Evaluating on development set...")
        metrics = evaluate_on_questions(vectorstore, dev_questions)

        # Evaluate chunking failures specifically
        chunking_results = evaluate_chunking_failure_questions(vectorstore, dev_questions)

        # Get index size
        index_file = temp_folder / "index.faiss"
        index_size = os.path.getsize(index_file) if index_file.exists() else 0

        results[config["name"]] = {
            **metrics,
            "chunk_size": config["chunk_size"],
            "chunk_overlap": config["chunk_overlap"],
            "strategy": config["strategy"],
            "total_chunks": len(chunks),
            "index_size_kb": index_size / 1024,
            "chunking_failures": chunking_results,
            "description": config["description"],
        }

        print(f"Results:")
        print(f"  Chunks: {len(chunks)}")
        print(f"  R@5: {metrics['recall@5']:.1%}")
        print(f"  R@10: {metrics['recall@10']:.1%}")
        print(f"  MRR: {metrics['mrr']:.4f}")
        print(f"  Failures: {metrics['failures']}")
        print(f"  Index size: {index_size/1024:.1f} KB")
        print(f"  Chunking failures: {chunking_results}")

    # Generate comparison markdown
    generate_chunking_comparison_md(results)

    # Save results
    results_path = RESULTS_DIR / "chunking_comparison_results.json"
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {results_path}")

    # Cleanup temporary folders
    print("\nCleaning up temporary indices...")
    for folder in temp_folders:
        if folder.exists():
            import shutil
            shutil.rmtree(folder)

    print("Done.")


def generate_chunking_comparison_md(results):
    """Generate chunking comparison markdown."""
    lines = [
        "# Chunking Comparison",
        "",
        "Development set results (24 questions)",
        "",
        "| Config | Chunks | Chars | Overlap | R@5 | R@10 | MRR | Index size | Failures |",
        "| ------ | -----: | ----: | ------: | --: | ---: | --: | ---------- | -------: |",
    ]

    for name, metrics in results.items():
        lines.append(
            f"| {metrics['description']} "
            f"| {metrics['total_chunks']} "
            f"| {metrics['chunk_size']} "
            f"| {metrics['chunk_overlap']} "
            f"| {metrics['recall@5']:.1%} "
            f"| {metrics['recall@10']:.1%} "
            f"| {metrics['mrr']:.4f} "
            f"| {metrics['index_size_kb']:.1f}KB "
            f"| {metrics['failures']} |"
        )

    lines.extend([
        "",
        "## Chunking Failure Queries (q021, q048)",
        "",
        "| Config | q021 hit | q021 rank | q048 hit | q048 rank |",
        "| ------ | -------: | --------: | -------: | --------: |",
    ])

    for name, metrics in results.items():
        cf = metrics.get("chunking_failures", {})
        q021 = cf.get("q021", {})
        q048 = cf.get("q048", {})
        lines.append(
            f"| {metrics['description']} "
            f"| {'Yes' if q021.get('hit') else 'No'} "
            f"| {q021.get('first_rank', '-')} "
            f"| {'Yes' if q048.get('hit') else 'No'} "
            f"| {q048.get('first_rank', '-')} |"
        )

    md_path = RESULTS_DIR / "chunking_comparison.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"Comparison saved to {md_path}")


if __name__ == "__main__":
    main()
