# AstraQ RAG Evaluation Suite

## Overview

This evaluation suite benchmarks AstraQ's routing accuracy, retrieval quality, answer grounding, and deterministic path coverage across 60 test questions derived from the indexed MOSDAC corpus.

## Categories

| Category | Count | Description |
|----------|-------|-------------|
| direct_factual | 8 | Simple factual questions with clear answers |
| satellite | 6 | Questions about specific satellites |
| payload | 4 | Questions about satellite payloads/instruments |
| product | 6 | Questions about data products |
| parameter | 5 | Questions about measured parameters |
| algorithm | 4 | Questions about retrieval/processing algorithms |
| acronym | 5 | Questions testing acronym expansion |
| cross_document | 4 | Questions requiring information from multiple sources |
| multi_hop | 3 | Questions requiring reasoning across KG + RAG |
| typo | 3 | Questions with intentional misspellings |
| irrelevant | 3 | Out-of-scope questions |
| no_answer | 3 | Questions with no answer in the corpus |
| conversational | 3 | Follow-up questions requiring context |
| memory | 3 | Memory write/recall operations |
| greeting | 3 | Greeting/small-talk queries |

## Running

### Offline mode (no services required):
```bash
python evaluation/run_evaluation.py --mode offline
```

### Live mode (requires running server):
```bash
python evaluation/run_evaluation.py --mode live --base-url http://localhost:8000
```

## Output

Results are written to `evaluation/results/`:
- `summary.json` — Machine-readable summary
- `report.md` — Human-readable report with tables

## Metrics Calculated

### Routing
- Exact routing accuracy
- Per-mode precision, recall, F1
- Confusion matrix

### Retrieval
- Recall@1, Recall@3, Recall@5
- MRR (Mean Reciprocal Rank)
- Source-hit rate
- Document-hit rate

### Answer Quality
- Answer completeness (deterministic checks)
- Citation precision and recall
- Grounded-answer rate
- Unsupported-claim rate
- No-answer accuracy
