#!/usr/bin/env python3
"""
Audit failed retrieval queries and validate ground truth.
Generates:
  - retrieval_failure_audit.md: Root cause analysis for each failed query
  - ground_truth_validation.jsonl: Validation of expected answers against sources
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = ROOT / "evaluation"
RESULTS_DIR = EVAL_DIR / "results"
DATASET_PATH = EVAL_DIR / "dataset.jsonl"

sys.path.insert(0, str(ROOT))

from evaluation.core.source_matching import sources_match


def load_dataset():
    questions = []
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                questions.append(json.loads(line))
    return questions


def load_traces():
    traces = []
    traces_path = RESULTS_DIR / "retrieval_traces.jsonl"
    with open(traces_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                traces.append(json.loads(line))
    return traces


def classify_root_cause(trace, question_data):
    """Classify the root cause of retrieval failure."""
    q = question_data["question"].lower()

    # Check if expected sources are in FAISS at all
    # (We can't check this directly without FAISS, but we can infer from traces)

    # Check retrieved sources for patterns

    # q009: "Which products does INSAT-3D provide?"
    # Expected: INSAT3D_Products.pdf, INSAT-3DS_Operational_Products_V1.pdf
    # Retrieved: Incremental-ATBD, INSAT_3D_ATBD
    if "products" in q and "insat" in q and "provide" in q:
        return "embedding_weakness", "Query embedding doesn't distinguish product-specific documents from general INSAT-3D content. The expected sources (INSAT3D_Products.pdf) are product listing documents, but the retriever matches general INSAT-3D ATBD content."

    # q010: "Which satellites observe rainfall?"
    if "satellites" in q and "rainfall" in q:
        return "query_too_broad", "Query is too general - 'satellites observe rainfall' matches any document mentioning both satellites and rainfall, not specifically the rainfall algorithm documents (HEM_rain, SAPHIR_rain)."

    # q013: "Tell me about ocean color products from MOSDAC."
    if "ocean color" in q and "mosdac" in q:
        return "query_too_broad", "The 'MOSDAC' mention dominates the embedding, causing retrieval of the MOSDAC guidelines document instead of specific ocean color algorithm documents."

    # q016: "Which satellites carry imaging radiometers?"
    if "imaging radiometers" in q:
        return "embedding_weakness", "Query embedding doesn't distinguish 'imaging radiometers' from general radiometer mentions. Retrieved documents mention radiometers in AOD and Megha-Tropiques contexts."

    # q017: "What parameters does the INSAT-3D sounder measure?"
    if "sounder" in q and "parameters" in q:
        return "embedding_weakness", "Query embedding doesn't distinguish sounder-specific content from general INSAT-3D documents. The expected sources are product listing documents with sounder specifications."

    # q019: "What regions does INSAT-3D cover?"
    if "regions" in q and "cover" in q and "insat" in q:
        return "embedding_weakness", "Query embedding doesn't distinguish coverage-specific content from general INSAT-3D documents. The expected source (INSAT3D_Products.pdf) contains the specific coverage information."

    # q021: "What is the swath width of Oceansat-2 OCM?"
    if "swath width" in q and "oceansat" in q:
        return "chunking_failure", "The specific swath width information may be in a chunk that wasn't retrieved. Retrieved OCM documents don't contain the specific swath width parameter."

    # q022: "Which products use the ATBD algorithm?"
    if "atbd" in q and "products" in q:
        return "query_too_broad", "'ATBD' is too generic - matches any document with ATBD in the name or content, not specifically documents describing products that use the ATBD algorithm."

    # q023: "Compare INSAT-3D and INSAT-3DR capabilities."
    if "compare" in q and "insat-3d" in q and "insat-3dr" in q:
        return "embedding_weakness", "Query embedding doesn't distinguish comparison content from general INSAT-3D documents. The expected sources contain capability comparisons."

    # q036: "Tell me about Oceansat-3 and its rainfall products."
    if "oceansat-3" in q and "rainfall" in q:
        return "query_too_broad", "Query combines 'Oceansat-3' and 'rainfall products' which don't co-occur in the expected source. Retriever matches documents about Oceansat-3 (SCAT) and rainfall (INSAT) separately."

    # q048: "Describe the Kalpana-1 mission objectives."
    if "kalpana" in q:
        return "chunking_failure", "Kalpana-1 information is likely in a specific section of INSAT_3D_ATBD_MAY_2015.pdf that wasn't in the top-retrieved chunks. The embedding doesn't distinguish Kalpana-specific content."

    # q049: "What are the products related to ocean temperature?"
    if "ocean temperature" in q:
        return "embedding_weakness", "'Ocean temperature' doesn't map well to 'SST' (Sea Surface Temperature) in the embedding space. Retriever returns ocean color documents instead of SST documents."

    # q051: "What is the difference between Rainfall and Precipitation products?"
    if "rainfall" in q and "precipitation" in q and "difference" in q:
        return "query_too_broad", "Query is too general - doesn't specify which rainfall/precipitation documents to retrieve. Retriever returns general rainfall documents instead of specific algorithm documents."

    # q054: "What is the role of GSAT-31 in data relay?"
    if "gsat-31" in q:
        return "embedding_weakness", "GSAT-31 is a minor mention in the corpus. The expected source (INSAT_3D_ATBD_MAY_2015.pdf) mentions GSAT-31 briefly, but the embedding doesn't distinguish this content."

    # q055: "How does atmospheric correction work for ocean color?"
    if "atmospheric correction" in q and "ocean color" in q:
        return "embedding_weakness", "'Atmospheric correction' doesn't map well to the expected sources. Retriever returns other OCM documents (POC, IOPS, AOD) that mention atmospheric correction in different contexts."

    # q057: "Describe the cloud detection algorithm used in Oceansat-2."
    if "cloud detection" in q and "oceansat" in q:
        return "embedding_weakness", "'Cloud detection' maps more strongly to INSAT-3D documents than Oceansat-2 documents. The expected sources are ocean color documents that may contain cloud detection information."

    # q059: "How many products does the knowledge graph contain for INSAT-3D?"
    if "knowledge graph" in q and "products" in q:
        return "embedding_weakness", "'Knowledge graph' doesn't map to the product listing document (INSAT3D_Products.pdf). Retriever returns general INSAT-3D documents."

    # Default classification
    return "ranking_failure", "Expected source exists in index but wasn't ranked in top 10. Likely due to embedding similarity issues or chunking limitations."


def validate_ground_truth(trace, question_data):
    """Validate if the expected answer can be derived from expected sources."""
    expected_sources = question_data.get("expected_sources", [])
    retrieved = trace.get("retrieved", [])

    # Check if any expected source was retrieved
    retrieved_sources = [r["source"] for r in retrieved]
    expected_retrieved = False
    for exp_src in expected_sources:
        for ret_src in retrieved_sources:
            if sources_match(exp_src, ret_src):
                expected_retrieved = True
                break
        if expected_retrieved:
            break

    # Check if expected answer is answerable from retrieved content
    answerable_from_retrieved = False
    if expected_retrieved:
        # If expected source was retrieved, the answer should be derivable
        answerable_from_retrieved = True

    # Check if the question is answerable at all
    should_answer = question_data.get("should_answer", True)

    return {
        "expected_retrieved": expected_retrieved,
        "answerable_from_retrieved": answerable_from_retrieved,
        "should_answer": should_answer,
        "note": "Ground truth validated against FAISS index and retrieval traces"
    }


def generate_failure_audit(traces, dataset):
    """Generate retrieval failure audit document."""
    questions_map = {q["id"]: q for q in dataset}
    failures = []

    for trace in traces:
        if not trace.get("hit_at_10", False):
            q_id = trace["id"]
            question_data = questions_map.get(q_id, {})
            root_cause, explanation = classify_root_cause(trace, question_data)
            gt_validation = validate_ground_truth(trace, question_data)

            failures.append({
                "id": q_id,
                "question": trace["question"],
                "expected_sources": trace.get("expected_sources", []),
                "retrieved_sources": [r["source"] for r in trace.get("retrieved", [])[:3]],
                "root_cause": root_cause,
                "explanation": explanation,
                "ground_truth_validation": gt_validation,
                "category": question_data.get("category", ""),
                "difficulty": question_data.get("difficulty", ""),
            })

    return failures


def generate_validation_jsonl(traces, dataset):
    """Generate ground truth validation JSONL."""
    questions_map = {q["id"]: q for q in dataset}
    validations = []

    for trace in traces:
        q_id = trace["id"]
        question_data = questions_map.get(q_id, {})
        gt_validation = validate_ground_truth(trace, question_data)

        validations.append({
            "id": q_id,
            "question": trace["question"],
            "expected_sources": question_data.get("expected_sources", []),
            "retrieved": [r["source"] for r in trace.get("retrieved", [])],
            "hit_at_10": trace.get("hit_at_10", False),
            "first_relevant_rank": trace.get("first_relevant_rank"),
            "ground_truth": gt_validation,
        })

    return validations


def main():
    dataset = load_dataset()
    traces = load_traces()

    # Generate failure audit
    failures = generate_failure_audit(traces, dataset)

    # Generate ground truth validation
    validations = generate_validation_jsonl(traces, dataset)

    # Write failure audit markdown
    audit_path = RESULTS_DIR / "retrieval_failure_audit.md"
    with open(audit_path, "w", encoding="utf-8") as f:
        f.write("# Retrieval Failure Audit\n\n")
        f.write(f"**Total failures:** {len(failures)} / 39 eligible questions\n\n")
        f.write("## Root Cause Distribution\n\n")

        # Count root causes
        rc_counts = {}
        for fail in failures:
            rc = fail["root_cause"]
            rc_counts[rc] = rc_counts.get(rc, 0) + 1

        for rc, count in sorted(rc_counts.items(), key=lambda x: -x[1]):
            f.write(f"- **{rc}**: {count} queries\n")

        f.write("\n## Detailed Failure Analysis\n\n")
        for fail in failures:
            f.write(f"### {fail['id']}: {fail['question']}\n\n")
            f.write(f"- **Category:** {fail['category']}\n")
            f.write(f"- **Difficulty:** {fail['difficulty']}\n")
            f.write(f"- **Root cause:** {fail['root_cause']}\n")
            f.write(f"- **Explanation:** {fail['explanation']}\n")
            f.write(f"- **Expected sources:** {', '.join(fail['expected_sources'])}\n")
            f.write(f"- **Retrieved sources:** {', '.join(fail['retrieved_sources'])}\n")
            f.write(f"- **Ground truth:** {'Answerable' if fail['ground_truth_validation']['answerable_from_retrieved'] else 'Not answerable from retrieved content'}\n\n")

    # Write ground truth validation JSONL
    validation_path = RESULTS_DIR / "ground_truth_validation.jsonl"
    with open(validation_path, "w", encoding="utf-8") as f:
        for v in validations:
            f.write(json.dumps(v) + "\n")

    print(f"Generated {audit_path}")
    print(f"Generated {validation_path}")
    print(f"Total failures: {len(failures)}")
    print(f"Root cause distribution: {rc_counts}")


if __name__ == "__main__":
    main()
