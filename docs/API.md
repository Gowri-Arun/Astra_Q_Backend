# Astra-Q API Reference

Base path: `/api`. Live interactive docs at `/docs` (OpenAPI).

**Authentication:** `Authorization: Bearer <Firebase ID token>` on every endpoint except `GET /share/{token}`, `/health`, and `/health/ready`. With `AUTH_REQUIRED=false` (dev only) unauthenticated requests act as the shared `anonymous` user.

**Rate limiting:** endpoints marked ⏱ are limited per user (`CHAT_RATE_LIMIT_PER_MINUTE`, default 20/min, sliding window). Successful responses include `X-RateLimit-Limit` and `X-RateLimit-Remaining`; exceeding the limit returns `429` with `Retry-After: 60`.

## Chat

### `POST /chat` ⏱

```json
{ "message": "explain INSAT-3D SST data", "thread_id": "thread_abc123" }
```

`thread_id` optional — omitted on the first message; the server generates one and **returns it** (persist it client-side for the rest of the conversation). `message` ≤ 4000 chars.

```json
{
  "answer": "…", "sources": [{ "source": "ATBD_SST.pdf", "content_preview": "…", "page": null, "cypher": null }],
  "mode": "both", "thread_id": "thread_abc123",
  "error": null, "gemini_used": true, "cache_hit": false,
  "kg_status": "ok", "kg_records_count": 5, "kg_filtered_count": 5
}
```

`mode` ∈ `chat | kg | rag | both`. `error` values worth handling: `gemini_quota_exhausted`, `kg_connection_error`, `no_results`.

### `POST /suggestions` ⏱

`{ "question": "...", "answer": "..." }` → `{ "suggestions": ["…?", "…?", "…?"] }` — three short follow-ups (Gemini flash-lite, cached, heuristic fallback so it always succeeds).

## Threads

| Method & path | Notes |
|---|---|
| `GET /threads` | All threads, newest first |
| `GET /thread/{thread_id}` | Message history: `role, content, timestamp, sources_json, mode` (render citations from `sources_json`) |
| `DELETE /threads/{thread_id}` | Deletes thread + messages |
| `POST /threads/{thread_id}/favorite` | Toggles; returns `{ "is_favorite": bool }` |
| `GET /threads/favorites` | Favorites, newest first |

## Sharing

| Method & path | Auth | Notes |
|---|---|---|
| `POST /threads/{id}/share` ⏱ | owner | → `{ "share_token": "…" }`. Idempotent — re-sharing returns the same token. 404 if thread unknown. |
| `DELETE /threads/{id}/share` ⏱ | owner | → `{ "revoked": bool }` |
| `GET /share/{token}` | **public** (IP rate-limited) | → `{ title, created_at, messages: [...] }` with user identifiers stripped. 404 if unknown/revoked. |

## Knowledge graph ⏱

| Method & path | Notes |
|---|---|
| `GET /kg/graph` | `{ nodes: [{id, label, type, properties}], edges: [{source, target, label}] }`, capped at 200 nodes |
| `GET /kg/satellites` | Satellites with product name lists |
| `GET /kg/satellites/{name}` | Full detail: props, payloads, products (parameters/regions/algorithms). Case-insensitive; 404 unknown |
| `GET /kg/products?satellite=` | Products, optionally filtered by satellite |

All KG endpoints return **503** when Neo4j is unreachable (AuraDB Free pauses when idle).

## Search

| Method & path | Notes |
|---|---|
| `GET /search?q=` ⏱ | Substring search over the caller's own messages (max 50 results) |
| `GET /search/docs?q=&k=` ⏱ | Semantic search over the MOSDAC corpus — no LLM call. `[{ source, content_preview, score }]`, score ∈ (0,1]. 503 if the index is unavailable |

## User & misc

| Method & path | Notes |
|---|---|
| `GET /user/me` / `PATCH /user/me` | Preferences: `theme, language, display_name` |
| `POST /feedback` | `{ rating: 1–5, text?, thread_id? }` |
| `POST /upload` ⏱ | multipart file (txt/pdf/docx, ≤10 MB) → `{ filename, size, extracted_text, chars }` (≤20 000 chars, 50 pdf pages) |
| `GET /health` | `{ status: ok\|degraded, firebase, neo4j, faiss, faiss_status }` |
| `GET /health/ready` | `{ ready: bool }` — Render health-check target |

## Error shape

FastAPI standard: `{ "detail": "message" }` with appropriate status (401 auth, 404 not found, 422 validation, 429 rate limit, 503 dependency down).
