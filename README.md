# Astra-Q Backend

AI-powered question-answering backend for India's [MOSDAC](https://mosdac.gov.in) satellite data. Ask natural language questions about Indian satellite products and receive accurate, context-aware answers.

## Overview

Astra-Q combines vector-based retrieval (RAG) with a Neo4j knowledge graph, routing each question to the most effective path automatically. Firebase handles authentication (token verification) and session persistence (Firestore for threads, messages, preferences, feedback, traces). Neo4j is used exclusively for the knowledge graph.

## Key Features

- **Hybrid retrieval** — RAG (FAISS + Gemini) for document answers, KG (Neo4j) for structured queries, fusion mode for both
- **Automatic mode routing** — greetings to deterministic path, listings to KG, explanations to RAG, mixed to fusion
- **Firebase Auth** — server-side token verification via `firebase-admin`, with `AUTH_REQUIRED` toggle for dev
- **Firestore sessions** — threads, messages, preferences, favorites, feedback, traces
- **Neo4j Knowledge Graph** — satellite/product/parameter relationships + exploration API
- **In-conversation memory** — store/recall values without LLM calls
- **Glossary lookups** — deterministic answers for MOSDAC acronyms (no Gemini call)
- **Answer caching** — in-memory TTL cache for repeated questions
- **Rate limiting** — per-user sliding-window limiter
- **File upload** — PDF/DOCX/TXT text extraction for context injection

## Architecture

```
User → FastAPI (backend/main.py)
         │
         ├── /api/chat              — query routing → RAG/KG/both → answer
         ├── /api/threads           — list / delete / favorite threads (Firestore)
         ├── /api/thread/{id}       — message history (Firestore)
         ├── /api/user/me           — get / update preferences (Firestore)
         ├── /api/feedback          — submit feedback (Firestore)
         ├── /api/search            — full-text search across messages (Firestore)
         ├── /api/kg/graph          — graph visualization data (Neo4j)
         ├── /api/kg/satellites     — satellite listing (Neo4j)
         ├── /api/kg/products       — product details (Neo4j)
         ├── /api/upload            — file text extraction
         │
         ├── Firebase Admin SDK     — auth + Firestore
         ├── Neo4j                  — KG queries
         ├── FAISS                  — vector search
         ├── Rate limiter           — in-memory sliding window
         └── Answer cache           — in-memory TTL cache
```

## Tech Stack

| Component | Technology |
|---|---|
| Language | Python 3.10+ |
| Web Framework | FastAPI |
| LLM | Google Gemini (auto-fallback across models) |
| Vector Store | FAISS + sentence-transformers |
| Knowledge Graph | Neo4j |
| Auth | Firebase Admin SDK |
| Persistence | Firestore |
| NLP | spaCy |

## Quick Start

```bash
# 1. Install
pip install -r requirements.txt

# 2. Configure
cp .env.example .env
# Edit .env: set Firebase credentials, Neo4j, Gemini API key

# 3. Run
uvicorn backend.main:app --reload

# 4. Check
# http://localhost:8000/health
```

## Environment Variables

| Variable | Required | Purpose |
|---|---|---|
| `GOOGLE_APPLICATION_CREDENTIALS` | Yes* | Path to Firebase service account JSON |
| `FIREBASE_SERVICE_ACCOUNT_B64` | Yes* | Base64-encoded service account (alt) |
| `AUTH_REQUIRED` | No | `false` to skip auth in dev (default: `true`) |
| `GEMINI_API_KEY` | Yes | Google Gemini API key |
| `NEO4J_URI` | Yes | Neo4j connection URI |
| `NEO4J_USERNAME` | Yes | Neo4j username |
| `NEO4J_PASSWORD` | Yes | Neo4j password |
| `ENABLE_KG` | No | `false` to disable KG (default: `true`) |
| `FRONTEND_ORIGINS` | No | Allowed CORS origins (default: localhost) |
| `CHAT_RATE_LIMIT_PER_MINUTE` | No | Rate limit (default: `20`) |

*One Firebase credential method is required.

## API Endpoints

### Chat
- `POST /api/chat` — send message, get AI answer (headers: `Authorization: Bearer <token>`)
- `GET /api/thread/{id}` — get thread message history
- `GET /api/threads` — list all threads
- `DELETE /api/threads/{id}` — delete thread

### Favorites
- `POST /api/threads/{id}/favorite` — toggle favorite
- `GET /api/threads/favorites` — list favorited threads

### User
- `GET /api/user/me` — get preferences
- `PATCH /api/user/me` — update preferences (theme, language, display_name)

### Feedback & Search
- `POST /api/feedback` — submit feedback (rating 1-5 + text)
- `GET /api/search?q=...` — search across messages

### Knowledge Graph
- `GET /api/kg/graph` — nodes + edges for visualization
- `GET /api/kg/satellites` — all satellites with products
- `GET /api/kg/products?satellite=X` — products with parameters + regions

### Other
- `POST /api/upload` — file upload (PDF/DOCX/TXT), returns extracted text
- `GET /health` — status check (Firebase + Neo4j + FAISS)
- `GET /health/ready` — readiness probe

## Docker

```bash
docker build -t astraq-backend .
docker run -p 8000:8000 --env-file .env astraq-backend
```

## License

CC BY-NC 4.0
