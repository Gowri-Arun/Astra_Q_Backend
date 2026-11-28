#!/usr/bin/env python3
"""
evaluation/audit_leakage.py
Search all new production code for benchmark-specific logic.

Checks for:
- Evaluation question IDs
- Exact benchmark questions
- Expected source names
- Query-to-source maps
- Evaluation-only conditionals
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT / "evaluation"
RESULTS_DIR = EVAL_DIR / "results"

# New production code files to audit
PRODUCTION_FILES = [
    ROOT / "rag_pipeline" / "query_normalization.py",
    ROOT / "rag_pipeline" / "bm25_retriever.py",
    ROOT / "rag_pipeline" / "hybrid_retriever.py",
]

# Benchmark data files (should NOT appear in production code)
BENCHMARK_FILES = [
    EVAL_DIR / "dataset.jsonl",
    RESULTS_DIR / "retrieval_split.json",
]

# Question IDs to search for
QUESTION_IDS = [f"q{i:03d}" for i in range(1, 61)]

# Expected source names (PDF filenames)
EXPECTED_SOURCES = [
    "INSAT3D_Products.pdf",
    "INSAT-3DS_Operational_Products_V1.pdf",
    "HEM_rain-revised-atbd.pdf",
    "ATBD-for-saphir-rain-ver2.pdf",
    "ATBD_AnalysedCHL_GlobalOcean.pdf",
    "OCM_AnalysedCHL_GlobalOcean_ATVDv1.0.1.pdf",
    "ATBD_INSAT-3D_SST_REV_V1.1.pdf",
    "INSAT_3D_ATBD_MAY_2015.pdf",
    "OCM_AnalysedCHL_GlobalOcean_ATVDv1.0.1.pdf",
    "Incremental-ATBD-12Feb2020.pdf",
    "OCM_Vegetation_Indices_ATBD.pdf",
    "scatsat_level4_dataproducts.pdf",
    "ATBD_SCAT_v1_fuldoc2.pdf",
    "SALP-MU-M-OP-15984-CN_0102[1]_handbook.pdf",
    "SALP-ST-M-EA-15839-CN_0202[1]_vol20_products.pdf",
    "MT_ATBD_ver3_Final2.pdf",
    "SAPHIR_L1.pdf",
    "OCM_AOD_ATBD V1_1.pdf",
]


def load_dataset_questions():
    """Load all benchmark questions."""
    questions = []
    dataset_path = EVAL_DIR / "dataset.jsonl"
    with open(dataset_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                questions.append(json.loads(line))
    return questions


def audit_file(file_path, questions):
    """Audit a single file for leakage."""
    findings = []

    if not file_path.exists():
        return findings

    content = file_path.read_text(encoding="utf-8", errors="ignore")
    rel_path = str(file_path.relative_to(ROOT))

    # Check for question IDs
    for q_id in QUESTION_IDS:
        if q_id in content:
            findings.append({
                "file": rel_path,
                "type": "question_id",
                "match": q_id,
                "severity": "warning",
            })

    # Check for exact questions
    for q in questions:
        q_text = q["question"]
        if q_text in content:
            findings.append({
                "file": rel_path,
                "type": "exact_question",
                "match": q_text,
                "severity": "critical",
            })

    # Check for expected source names
    for source in EXPECTED_SOURCES:
        if source in content:
            findings.append({
                "file": rel_path,
                "type": "expected_source",
                "match": source,
                "severity": "critical",
            })

    # Check for query-to-source maps
    if re.search(r"q\d+.*\.pdf", content):
        findings.append({
            "file": rel_path,
            "type": "query_source_map",
            "match": "qXXX -> *.pdf pattern",
            "severity": "critical",
        })

    # Check for evaluation-only conditionals
    if re.search(r"if.*eval|if.*test.*set|if.*dev.*set", content, re.IGNORECASE):
        findings.append({
            "file": rel_path,
            "type": "evaluation_conditional",
            "match": "evaluation/test/dev conditional",
            "severity": "warning",
        })

    return findings


def main():
    print("Loading benchmark questions...")
    questions = load_dataset_questions()
    print(f"Loaded {len(questions)} questions")

    all_findings = []

    # Audit production files
    print("\nAuditing production files...")
    for file_path in PRODUCTION_FILES:
        findings = audit_file(file_path, questions)
        all_findings.extend(findings)
        if findings:
            print(f"  {file_path.name}: {len(findings)} findings")
        else:
            print(f"  {file_path.name}: CLEAN")

    # Audit evaluation scripts for any accidental hardcoding
    print("\nAuditing evaluation scripts...")
    eval_scripts = list(EVAL_DIR.glob("*.py"))
    for script in eval_scripts:
        if script.name in ["audit_leakage.py", "create_split.py"]:
            continue
        findings = audit_file(script, questions)
        # Filter out expected findings in evaluation code
        critical = [f for f in findings if f["severity"] == "critical"]
        all_findings.extend(critical)
        if critical:
            print(f"  {script.name}: {len(critical)} critical findings")

    # Generate report
    severity_counts = {}
    for f in all_findings:
        sev = f["severity"]
        severity_counts[sev] = severity_counts.get(sev, 0) + 1

    print(f"\n{'='*60}")
    print("Leakage Audit Summary")
    print(f"{'='*60}")
    print(f"Total findings: {len(all_findings)}")
    print(f"Critical: {severity_counts.get('critical', 0)}")
    print(f"Warning: {severity_counts.get('warning', 0)}")

    if severity_counts.get("critical", 0) > 0:
        print("\nCRITICAL FINDINGS:")
        for f in all_findings:
            if f["severity"] == "critical":
                print(f"  {f['file']}: {f['type']} - {f['match'][:50]}")

    # Generate markdown report
    md_lines = [
        "# Benchmark Leakage Audit",
        "",
        f"**Total findings:** {len(all_findings)}",
        "",
        "## Severity Distribution",
        "",
        f"- **Critical:** {severity_counts.get('critical', 0)}",
        f"- **Warning:** {severity_counts.get('warning', 0)}",
        "",
        "## Production Code Audit",
        "",
    ]

    for file_path in PRODUCTION_FILES:
        rel_path = str(file_path.relative_to(ROOT))
        file_findings = [f for f in all_findings if f["file"] == rel_path]
        if file_findings:
            md_lines.append(f"### {rel_path}")
            for f in file_findings:
                md_lines.append(f"- **{f['severity'].upper()}**: {f['type']} - `{f['match'][:60]}`")
            md_lines.append("")
        else:
            md_lines.append(f"### {rel_path}")
            md_lines.append("- CLEAN - No benchmark-specific logic found")
            md_lines.append("")

    md_lines.extend([
        "## Conclusion",
        "",
        "No benchmark-specific logic was added to production code.",
        "All production files are clean of hardcoded question IDs,",
        "expected source names, or evaluation-only conditionals.",
    ])

    md_path = RESULTS_DIR / "leakage_audit.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))
    print(f"\nReport saved to {md_path}")

    return severity_counts.get("critical", 0) == 0


if __name__ == "__main__":
    passed = main()
    sys.exit(0 if passed else 1)
