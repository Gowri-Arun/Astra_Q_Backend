# Astra-Q Architecture

## System overview

```mermaid
flowchart LR
    subgraph Client
        FE[React SPA<br/>Render Static Site]
    end
    subgraph Backend["FastAPI (Render Web Service, Docker)"]
        MW[Middleware<br/>CORS · security headers · request-id]
        ROUTES[Routers<br/>chat · threads · kg · search · share · …]
        SVC[chat_service<br/>intent routing + fusion]
        RL[Rate limiter<br/>in-memory]
        AC[Answer cache<br/>in-memory TTL]
    end
    subgraph Data
        FS[(Firestore<br/>threads · messages · prefs)]
        NEO[(Neo4j AuraDB<br/>knowledge graph)]
        FAISS[(FAISS index<br/>bundled with image)]
    end
    GEM[Gemini API]
    FBA[Firebase Auth]

    FE -->|Bearer ID token| MW --> ROUTES --> SVC
    ROUTES --> RL
    SVC --> AC
    ROUTES -->|verify token| FBA
    SVC --> FS
    SVC --> NEO
    SVC --> FAISS
    SVC --> GEM
```

## Request lifecycle (`POST /api/chat`)

1. **Auth** — `get_current_user` verifies the Firebase ID token (`check_revoked=True`). With `AUTH_REQUIRED=false` (local dev) requests fall back to an `anonymous` user.
2. **Rate limit** — per-user sliding window (`CHAT_RATE_LIMIT_PER_MINUTE`, default 20/min). Responses carry `X-RateLimit-*`; a 429 carries `Retry-After`.
3. **Intent routing** (`backend/api/router_logic.py`) — pure regex, no LLM:
   - `CHAT`: greetings, small talk, in-conversation memory (store/recall)
   - `KG`: listing questions ("which products does INSAT-3D provide?")
   - `RAG`: explanation questions ("how does rainfall estimation work?")
   - `BOTH`: entity-specific explanations ("explain INSAT-3D SST data")
4. **Cheap paths first** — glossary lookups and the answer cache short-circuit before any external call.
5. **KG execution** (`kg_pipeline/kg_nl_demo.py`) — hand-written Cypher templates for common patterns; falls back to a LangChain `GraphCypherQAChain` (Gemini, temperature 0) for everything else. Results are filtered/ranked and metadata nodes excluded.
6. **RAG execution** (`rag_pipeline/retrieve.py`) — query expansion for acronyms → FAISS top-k retrieval (fastembed `all-MiniLM-L6-v2`) → source dedup/rerank → Gemini synthesis with a hardened prompt (prompt-injection guard on retrieved text). Models in `GEMINI_MODELS` are tried in order; on full quota exhaustion the retrieved snippets are returned deterministically.
7. **Fusion** (`backend/services/chat_service.py::fuse_results`) — merges KG facts and RAG prose; skips boilerplate KG "not found" answers.
8. **Persistence** — the exchange (with `sources_json` and `mode`) goes to Firestore; the answer is cached; a latency trace is written best-effort.

## Data model

### Firestore

```
users/{uid}
  theme, language, display_name              # preferences (merged doc)
  threads/{threadId}
    title, created_at, updated_at, last_message,
    message_count, is_favorite, share_token
    messages/{messageId}
      role, content, timestamp, sources_json, mode
shared_threads/{token}                        # public share links
  user_id, thread_id, title, created_at
feedback/{autoId}                             # user ratings
traces/{traceId}                              # latency telemetry
```

- No composite indexes are required: favorites are sorted client-side, share lookups are direct document gets.
- `GET /api/search` scans a user's messages client-side (capped at 50 results). Acceptable at current scale; a known limitation — swap for a search index if per-user volume grows.

### Neo4j

```mermaid
graph LR
    S[Satellite] -->|PRODUCES| P[Product]
    P -->|OBSERVES| PAR[Parameter]
    P -->|COVERS| R[Region]
    P -->|USES_ALGORITHM| A[Algorithm]
    S -->|CARRIES| PL[Payload]
```

Populated offline by `kg_pipeline/populate_kg.py` from scraped MOSDAC content.

### FAISS

- Corpus: MOSDAC ATBDs and product pages, chunked at 500 chars / 100 overlap.
- Embeddings: `sentence-transformers/all-MiniLM-L6-v2` **via fastembed (ONNX)** — no PyTorch at runtime, which is what keeps the service inside Render's 512 MB free tier.
- The built index (`rag_pipeline/faiss_store/`, ~13 MB) is committed so deploys from git work without a build step.
- Loaded lazily on first use (warmed in a background thread post-startup, `RAG_WARMUP`); `allow_dangerous_deserialization=True` is safe because the pickle is always self-built.

## Operational design decisions

| Decision | Rationale |
|---|---|
| In-memory rate limiter + cache | Free tier runs exactly one instance. Redis adds cost/complexity with zero benefit at n=1. Seams are isolated for a future swap. |
| Lazy loading of FAISS/Gemini | Boot must succeed with missing credentials (degraded `/health` rather than crash loops), and tests import modules without env. |
| KG endpoints return 503 when Neo4j is down | The UI distinguishes "graph empty" from "graph unavailable" honestly. Chat, by contrast, silently falls back to RAG — best-effort answers matter more there. |
| Structured JSON logs with request-id | `LOG_FORMAT=json` (default) for Render's log view; `text` for local dev. Request-id propagates via contextvars and the `X-Request-ID` header. |
| Firebase key never in image | `.dockerignore` excludes all key material; the Dockerfile COPYes only runtime packages. Production uses `FIREBASE_SERVICE_ACCOUNT_B64`. |
