# AstraQ Repository Audit — Resume Metrics

## A. Current Architecture Summary

### End-to-End Request Flow

```
Client → CORS → SecurityHeaders → RequestID → Route
  → Authentication (Firebase ID token)
  → Rate Limiting (sliding window, per-user/IP)
  → Intent Routing (regex-based mode classification)
    ├── CHAT path: greeting / memory-write / memory-recall → deterministic response
    ├── Glossary path: deterministic lookup → return cached or fresh answer
    ├── KG path: Neo4j direct Cypher → fact filtering → answer formatting
    ├── RAG path: FAISS retrieval → query expansion → Gemini synthesis
    ├── BOTH path: KG + RAG executed in parallel → fused response
    └── Cache check → return cached answer if hit
  → Persistence (Firestore: messages, thread metadata, traces)
  → Response with sources, mode, latency trace
```

### Key Design Decisions

1. **Lazy loading**: All heavy resources (FAISS, Neo4j, Firebase, Gemini) are initialized lazily on first use, allowing the API to boot in a degraded state
2. **Gemini model cascade**: Tries models in priority order; on quota exhaustion, returns deterministic source snippets
3. **Intent routing**: Regex-based classifier routes to KG, RAG, BOTH, or CHAT modes — no LLM needed for routing
4. **Hybrid retrieval**: KG provides structured entity relationships; RAG provides unstructured document context
5. **Answer caching**: 24-hour TTL in-memory cache avoids redundant LLM calls for repeated queries

---

## B. Existing Measurable Metrics

### API Surface

| Metric | Value | Evidence | Resume-safe |
|--------|-------|----------|-------------|
| Total API routes | 22 | 4 app-level + 18 router-level | Yes |
| Authenticated routes | 18 | Routes using `rate_limited_user` or `get_current_user` | Yes |
| APIRouters | 8 | chat, threads, user, search, kg, upload, share, suggestions | Yes |
| Pydantic schemas | 12 | ChatRequest, ChatResponse, Source, ThreadItem, etc. | Yes |

### Source Code Scale

| Metric | Value | Command | Resume-safe |
|--------|-------|---------|-------------|
| Python source files | 56 | `Get-ChildItem *.py \| Measure` | Yes |
| Total Python LOC | ~3,800 | `Get-ChildItem *.py \| Measure -Line` | Yes |
| Backend LOC | ~2,400 | LOC in `backend/` | Yes |
| RAG pipeline LOC | ~710 | LOC in `rag_pipeline/` | Yes |
| KG pipeline LOC | ~1,290 | LOC in `kg_pipeline/` | Yes |
| Test LOC | ~890 | LOC in `tests/` | Yes |
| Largest file | 764 LOC | `kg_pipeline/kg_nl_demo.py` | N/A |

### Test Coverage

| Metric | Value | Command | Resume-safe |
|--------|-------|---------|-------------|
| Test files | 6 | `tests/test_*.py` | Yes |
| Test functions | 47 | `def test_` count | Yes |
| Test pass count | 47/47 | `pytest tests/ -v` | Yes |
| Test execution time | 13.19s | pytest output | Yes (local) |
| Additional script tests | 14 | `scripts/test_memory_and_routing.py` | Yes |
| Total test functions | 61 | Combined | Yes |

### Query Routing

| Metric | Value | Evidence | Resume-safe |
|--------|-------|----------|-------------|
| Supported query modes | 4 | KG, RAG, BOTH, CHAT (Mode enum) | Yes |
| Greeting patterns | 30+ | `_GREETING_RE` regex | Yes |
| Memory operations | 2 | write, recall | Yes |
| Domain entity patterns | 71 | SATELLITE_PATTERNS list | Yes |
| Product keywords | 17 | PRODUCT_KEYWORDS tuple | Yes |
| Glossary terms | 10 | _GLOSSARY dict keys | Yes |
| Query expansion terms | 10 | _QUERY_EXPANSIONS dict keys | Yes |

### Corpus and Indexing

| Metric | Value | Command | Resume-safe |
|--------|-------|---------|-------------|
| Scraped web pages | 94 | `json_pages/*.json` count | Yes |
| Parsed document files | 32 | `docs_parsed/*.json` count | Yes |
| Raw PDF documents | 32 | `docs_raw/*.pdf` count | Yes |
| FAISS index size | 12.8 MB | `index.faiss` + `index.pkl` | Yes |
| Embedding model | all-MiniLM-L6-v2 | `EMBEDDING_MODEL_NAME` | Yes |
| Embedding dimensions | 384 | Model specification | Yes |
| Chunk size | 500 chars | `CHUNK_SIZE` config | Yes |
| Chunk overlap | 100 chars | `CHUNK_OVERLAP` config | Yes |
| Top-K retrieval | 3 | `RAG_TOP_K` config | Yes |

### Knowledge Graph

| Metric | Value | Evidence | Resume-safe |
|--------|-------|----------|-------------|
| Entity types | 6 | Satellite, Product, Parameter, Region, Payload, Algorithm | Yes |
| Relationship types | 4 | PRODUCES, OBSERVES, COVERS, CARRIES, USES_ALGORITHM | Yes |
| Cypher query templates | 8+ | Direct queries in kg_nl_demo.py + neo4j_session.py | Yes |
| KG query patterns | 6 | products-for-satellite, satellites-for-parameter, metadata, etc. | Yes |

### Fallback Mechanisms

| Metric | Value | Evidence | Resume-safe |
|--------|-------|----------|-------------|
| Fallback paths | 6 | Gemini cascade, KG→RAG, cache, glossary, keyword, heuristic | Yes |
| Gemini models | 2 (configurable) | `GEMINI_MODELS` env | Yes |
| Cache TTL | 24 hours | `_DEFAULT_TTL = 86400` | Yes |
| Cache max entries | 500 | Eviction threshold | Yes |

### Deployment and Infrastructure

| Metric | Value | Evidence | Resume-safe |
|--------|-------|----------|-------------|
| CI workflows | 2 | backend-ci.yml, keep-alive.yml | Yes |
| Docker base image | python:3.11-slim | Dockerfile | Yes |
| Deployment target | Render free tier | docs/DEPLOYMENT.md | Yes |
| Auth methods | 3 | B64, JSON string, file path | Yes |
| Rate limit default | 20 req/min | `_DEFAULT_LIMIT = 20` | Yes |
| Max message length | 4000 chars | ChatRequest validator | Yes |
| Security headers | 4 | X-Content-Type, X-Frame, Referrer, Permissions | Yes |

### Latency Tracking

| Metric | Value | Evidence | Resume-safe |
|--------|-------|----------|-------------|
| Tracked latency stages | 1 | End-to-end in `save_trace_best_effort` | Partial |
| Trace persistence | Yes | Firestore `traces` collection | Yes |

---

## C. Contributor Attribution

### Git History Summary (24 commits)

| Contributor | Commits | Key Contributions |
|-------------|---------|-------------------|
| **a6hinandh** | 16 | Initial scaffolding, crawlers, backend restructure, docs, CI, Docker, security hardening (4 co-authored with Claude Fable 5) |
| **Gowri-Arun** | 6 | Knowledge Graph + RAG backend, Firebase integration, evaluation benchmarks, hybrid RAG+KG completion (2 co-authored with aider) |
| **gourisnair08** | 1 | Initial RAG commit |
| **Joswin-10** | 1 | Dynamic scraper |

### Detailed Attribution by Component

| Component | Primary Author | Evidence |
|-----------|---------------|----------|
| Initial project scaffolding | a6hinandh | Commits `d67a768`, `1d3b322` |
| Static content crawlers | a6hinandh | Commit `638f6f0` |
| Dynamic scraper (mosdac-scraper) | Joswin-10 | Commit `ef3d2b8` |
| Initial RAG pipeline | gourisnair08 | Commit `a589c8a` |
| Knowledge Graph + RAG backend | **Gowri-Arun** | Commit `215c0b5` (22 files, +2135 LOC) |
| Firebase integration | **Gowri-Arun** | Commit `25b2c74` (co-authored with aider) |
| Evaluation benchmarks | **Gowri-Arun** | Commit `81a2bb1` (co-authored with aider) |
| Hybrid RAG+KG completion | **Gowri-Arun** | Commit `674a6ad` (597 files) |
| Backend restructure (routers, lazy RAG, fastembed, tests) | a6hinandh | Commit `2eedb55` (co-authored with Claude Fable 5) |
| Security hardening + CI | a6hinandh | Commit `afcf6aa` (co-authored with Claude Fable 5) |
| Documentation suite | a6hinandh | Commit `e04b3cd` (co-authored with Claude Fable 5) |
| Bug fixes | a6hinandh | Commit `2ec4706` (co-authored with Claude Fable 5) |
| Version bumps (v2-v2.6) | a6hinandh | Commits `c91e513` through `e835de2` |

### Gowri-Arun's Verified Contributions

Based on git history, Gowri-Arun clearly authored or substantially modified:

1. **Knowledge Graph pipeline** (`kg_pipeline/`) — commit `215c0b5`
2. **FAISS RAG pipeline** (`rag_pipeline/`) — commit `215c0b5`
3. **Firebase authentication and session persistence** — commit `25b2c74`
4. **Hybrid RAG+KG Q&A with memory** — commit `674a6ad`
5. **Evaluation benchmarks framework** — commit `81a2bb1`
6. **Domain terms and entity extraction** — integrated in `215c0b5` and `674a6ad`

### Caveats

- The backend restructure (commit `2eedb55`, 44 files, +2246 LOC) was authored by a6hinandh with Claude — Gowri-Arun's earlier work was refactored during this
- Final file ownership cannot be determined solely from commits since later commits modify files originally created by others
- AI co-authorship (Claude, aider) is present in multiple commits across both main contributors
