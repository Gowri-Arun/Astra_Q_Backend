# 🛰️ Astra-Q Backend

[![Backend CI](../../actions/workflows/backend-ci.yml/badge.svg)](../../actions/workflows/backend-ci.yml)
![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi&logoColor=white)
![Neo4j](https://img.shields.io/badge/Neo4j-AuraDB-4581C3?logo=neo4j&logoColor=white)
![Firebase](https://img.shields.io/badge/Firebase-Auth%20%2B%20Firestore-FFCA28?logo=firebase&logoColor=black)

The API behind **Astra-Q** — an AI assistant for ISRO's [MOSDAC](https://www.mosdac.gov.in) satellite data portal. It answers natural-language questions about Indian satellites and their data products by combining **semantic document retrieval (RAG)** with a **Neo4j knowledge graph**, synthesized by **Gemini**.

> The frontend lives in the companion repo **AstraQ_Frontend** — React 19 + TypeScript + Tailwind.

## How a question is answered

```mermaid
flowchart TD
    Q[User question] --> R{Intent router<br/>regex, no LLM}
    R -->|greeting / memory| CHAT[Deterministic reply<br/>no API cost]
    R -->|glossary term| GLOSS[Glossary lookup<br/>cached]
    R -->|listing question| KG[Knowledge graph<br/>Cypher templates]
    R -->|explanation| RAG[FAISS retrieval<br/>fastembed ONNX]
    R -->|entity + explanation| BOTH[KG + RAG fused]
    KG -->|no results, needs synthesis| RAG
    RAG --> GEM{Gemini<br/>model fallback chain}
    BOTH --> GEM
    GEM -->|quota exhausted| FB[Deterministic fallback<br/>from retrieved snippets]
    GEM --> A[Answer + sources + thread_id]
    KG --> A
    CHAT --> A
    GLOSS --> A
```

Key properties:

- **Cheap first** — greetings, memory, and glossary terms never touch an LLM. Answers are cached (in-memory TTL) so repeated questions cost nothing.
- **Degrades gracefully** — if Neo4j is paused, KG questions fall back to RAG; if Gemini quota is exhausted, retrieved document snippets are returned directly.
- **Free-tier friendly** — embeddings run on `fastembed` (ONNX, no PyTorch), so the whole service fits in a 512 MB instance.

## Stack

| Concern | Technology |
|---|---|
| API | FastAPI + Uvicorn |
| Auth | Firebase Auth (Bearer ID tokens, verified server-side) |
| Sessions / threads | Firestore (`users/{uid}/threads/{id}/messages`) |
| Knowledge graph | Neo4j (`Satellite→PRODUCES→Product→OBSERVES→Parameter`, `COVERS→Region`, `CARRIES→Payload`) |
| Vector search | FAISS + `all-MiniLM-L6-v2` via fastembed |
| LLM | Gemini (configurable fallback chain via `GEMINI_MODELS`) |
| Rate limiting / cache | In-memory (single instance by design — see Deployment) |

## Quickstart

```bash
git clone <this repo> && cd AstraQ_Backend
python -m venv .venv && source .venv/bin/activate   # .venv\Scripts\activate on Windows
pip install -r requirements.txt -r requirements-dev.txt

cp .env.example .env   # fill in Firebase, Neo4j, Gemini credentials

uvicorn backend.main:app --reload
# → http://127.0.0.1:8000/docs (OpenAPI), /health
```

The FAISS index ships with the repo (`rag_pipeline/faiss_store/`), so RAG works out of the box. Firebase and Neo4j are optional at boot — the app starts degraded and reports component status at `/health`.

### Running tests

```bash
pytest          # 61 tests, fully offline — no Firebase/Neo4j/Gemini needed
ruff check backend rag_pipeline kg_pipeline tests
```

### Rebuilding the vector index

Needed only if you change the corpus (`static_pipeline/output/docs_parsed/`) or the embedding model:

```bash
pip install -r requirements-pipeline.txt
python -m rag_pipeline.build_vector_index
```

⚠️ The index **must** be built with the same embedding backend used at query time (fastembed / all-MiniLM-L6-v2) — mixing backends silently degrades retrieval.

### Populating the knowledge graph

```bash
pip install -r requirements-pipeline.txt
python kg_pipeline/populate_kg.py
```

## API surface

All endpoints under `/api`, authenticated with `Authorization: Bearer <Firebase ID token>` unless noted. Full reference in [docs/API.md](docs/API.md); live OpenAPI at `/docs`.

| Endpoint | Purpose |
|---|---|
| `POST /chat` | Main Q&A (returns answer, sources, mode, `thread_id`) |
| `GET/DELETE /threads`, `GET /thread/{id}` | Thread management + history with citations |
| `POST /threads/{id}/favorite`, `GET /threads/favorites` | Favorites |
| `POST/DELETE /threads/{id}/share`, `GET /share/{token}` | Public share links (the GET is unauthenticated) |
| `GET /kg/graph`, `/kg/satellites`, `/kg/satellites/{name}`, `/kg/products` | Knowledge-graph exploration |
| `GET /search`, `GET /search/docs` | Message search / semantic document search |
| `POST /suggestions` | Follow-up question chips |
| `POST /upload` | Text extraction from txt / pdf / docx |
| `GET /health`, `/health/ready` | Health probes (no auth) |

Rate-limited endpoints return `X-RateLimit-Limit` / `X-RateLimit-Remaining` headers, and `429` + `Retry-After` when exceeded.

## Deployment

Runs as a **Docker web service on Render's free tier** — full walkthrough in [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md), architecture deep-dive in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

**Single-instance by design:** the rate limiter and answer cache are in-memory. This is intentional for the free tier (one instance); scaling horizontally means swapping both for Redis — the seams are `backend/rate_limit.py` and `backend/answer_cache.py`.

**Free-tier realities** (documented behavior, not bugs):

- The instance sleeps after ~15 min idle; the first request afterwards takes ~50 s. The frontend shows a warm-up banner while this happens.
- Neo4j AuraDB Free pauses after days of inactivity — resume it from the Neo4j console. KG queries fall back to RAG in the meantime.

## Repository layout

```
backend/
  main.py              # app factory, middleware, CORS, health
  api/routes/          # one router per concern (chat, threads, kg, share, …)
  api/schemas.py       # Pydantic models
  services/            # chat orchestration, follow-up suggestions
  auth/                # Firebase token verification
  session/             # Firestore + Neo4j data access
  rate_limit.py        # in-memory sliding window
  answer_cache.py      # in-memory TTL cache
  domain_terms.py      # shared satellite/product keyword lists
rag_pipeline/          # FAISS index build + retrieval + Gemini synthesis
kg_pipeline/           # Neo4j population + NL→Cypher querying
static_pipeline/       # MOSDAC scraping & parsing (offline, not deployed)
tests/                 # pytest suite (offline, fake Firestore)
```

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).
