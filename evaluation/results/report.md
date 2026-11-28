# AstraQ Evaluation Report

## Evaluation Modes

| Mode | Description | Status |
|------|-------------|--------|
| Static | Dataset validation, route classification | Evaluated |
| Retrieval | FAISS recall, MRR, source hit rate | Not evaluated |
| Live | End-to-end with Gemini, Neo4j, Firebase | Not evaluated (services unavailable) |

---

## Routing Evaluation

**Total questions:** 60
**Routing accuracy:** 100.0% (60/60)

### Per-Mode Metrics

| Mode | Precision | Recall | F1 | Support |
|------|-----------|--------|-----|---------|
| both | 1.000 | 1.000 | 1.000 | 1 |
| chat | 1.000 | 1.000 | 1.000 | 15 |
| kg | 1.000 | 1.000 | 1.000 | 7 |
| rag | 1.000 | 1.000 | 1.000 | 37 |

### Category Accuracy

| Category | Accuracy | Correct | Total |
|----------|----------|---------|-------|
| acronym | 100.0% | 8 | 8 |
| algorithm | 100.0% | 8 | 8 |
| cross_document | 100.0% | 5 | 5 |
| direct_factual | 100.0% | 1 | 1 |
| greeting | 100.0% | 3 | 3 |
| irrelevant | 100.0% | 3 | 3 |
| memory | 100.0% | 3 | 3 |
| multi_hop | 100.0% | 2 | 2 |
| no_answer | 100.0% | 3 | 3 |
| parameter | 100.0% | 6 | 6 |
| payload | 100.0% | 2 | 2 |
| product | 100.0% | 5 | 5 |
| satellite | 100.0% | 8 | 8 |
| typo | 100.0% | 3 | 3 |

### Deterministic Execution Rate

**Deterministic queries:** 22/60 (36.7%)

| Path | Count |
|------|-------|
| glossary | 9 |
| greeting | 3 |
| memory | 3 |
| other_deterministic | 7 |
| requires_llm | 38 |

### Routing Failures

None — all routes correct.

---

## Benchmark Leakage Audit

**Status:** PASSED — no critical leakage found

**Total findings:** 46
**Critical:** 0
**Warning:** 3
**Info:** 43

### Findings

- [INFO] glossary: Glossary term 'insat' appears in question (expected for acronym questions)
- [INFO] glossary: Glossary term 'insat' appears in question (expected for acronym questions)
- [INFO] glossary: Glossary term 'insat' appears in question (expected for acronym questions)
- [INFO] glossary: Glossary term 'insat' appears in question (expected for acronym questions)
- [INFO] glossary: Glossary term 'insat' appears in question (expected for acronym questions)
- [INFO] glossary: Glossary term 'insat' appears in question (expected for acronym questions)
- [INFO] glossary: Glossary term 'insat' appears in question (expected for acronym questions)
- [INFO] glossary: Glossary term 'insat' appears in question (expected for acronym questions)
- [INFO] glossary: Glossary term 'insat' appears in question (expected for acronym questions)
- [INFO] glossary: Glossary term 'insat' appears in question (expected for acronym questions)
- [INFO] glossary: Glossary term 'insat' appears in question (expected for acronym questions)
- [INFO] glossary: Glossary term 'insat' appears in question (expected for acronym questions)
- [INFO] glossary: Glossary term 'insat' appears in question (expected for acronym questions)
- [INFO] glossary: Glossary term 'insat' appears in question (expected for acronym questions)
- [INFO] glossary: Glossary term 'insat-3d' appears in question (expected for acronym questions)
- [INFO] glossary: Glossary term 'insat-3d' appears in question (expected for acronym questions)
- [INFO] glossary: Glossary term 'insat-3d' appears in question (expected for acronym questions)
- [INFO] glossary: Glossary term 'insat-3d' appears in question (expected for acronym questions)
- [INFO] glossary: Glossary term 'insat-3d' appears in question (expected for acronym questions)
- [INFO] glossary: Glossary term 'insat-3d' appears in question (expected for acronym questions)
- [INFO] glossary: Glossary term 'insat-3d' appears in question (expected for acronym questions)
- [INFO] glossary: Glossary term 'insat-3d' appears in question (expected for acronym questions)
- [INFO] glossary: Glossary term 'insat-3d' appears in question (expected for acronym questions)
- [INFO] glossary: Glossary term 'insat-3d' appears in question (expected for acronym questions)
- [INFO] glossary: Glossary term 'insat-3d' appears in question (expected for acronym questions)
- [INFO] glossary: Glossary term 'insat-3d' appears in question (expected for acronym questions)
- [INFO] glossary: Glossary term 'insat-3dr' appears in question (expected for acronym questions)
- [INFO] glossary: Glossary term 'mosdac' appears in question (expected for acronym questions)
- [INFO] glossary: Glossary term 'mosdac' appears in question (expected for acronym questions)
- [INFO] glossary: Glossary term 'mosdac' appears in question (expected for acronym questions)
- [INFO] glossary: Glossary term 'mosdac' appears in question (expected for acronym questions)
- [INFO] glossary: Glossary term 'sst' appears in question (expected for acronym questions)
- [INFO] glossary: Glossary term 'sst' appears in question (expected for acronym questions)
- [INFO] glossary: Glossary term 'sst' appears in question (expected for acronym questions)
- [INFO] glossary: Glossary term 'sst' appears in question (expected for acronym questions)
- [INFO] glossary: Glossary term 'sst' appears in question (expected for acronym questions)
- [INFO] glossary: Glossary term 'uth' appears in question (expected for acronym questions)
- [INFO] glossary: Glossary term 'amv' appears in question (expected for acronym questions)
- [INFO] glossary: Glossary term 'olr' appears in question (expected for acronym questions)
- [INFO] glossary: Glossary term 'tir' appears in question (expected for acronym questions)
- [INFO] glossary: Glossary term 'tir' appears in question (expected for acronym questions)
- [INFO] glossary: Glossary term 'wv' appears in question (expected for acronym questions)
- [INFO] glossary: Glossary term 'wv' appears in question (expected for acronym questions)
- [WARNING] tests/test_chat_endpoint.py: Exact question text found in test file
- [WARNING] tests/test_evaluation.py: Exact question text found in test file
- [WARNING] tests/test_router_logic.py: Exact question text found in test file

---

*Report generated by AstraQ evaluation suite*