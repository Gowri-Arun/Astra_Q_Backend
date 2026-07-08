# Contributing to Astra-Q Backend

## Setup

```bash
python -m venv .venv && source .venv/bin/activate   # .venv\Scripts\activate on Windows
pip install -r requirements.txt -r requirements-dev.txt
cp .env.example .env    # fill in what you have; everything is optional for tests
uvicorn backend.main:app --reload
```

The app boots without any credentials (degraded mode). For full functionality you need Firebase (auth + Firestore), Neo4j, and a Gemini key — see `.env.example`.

## Before you open a PR

```bash
ruff check backend rag_pipeline kg_pipeline tests   # lint — must be clean
pytest                                              # 61 offline tests — must pass
```

CI runs both plus a Docker build that asserts no secrets land in the image.

## Ground rules

- **Never commit secrets.** `.env` and all key files are gitignored *and* dockerignored; keep it that way. Service-account JSON lives outside the repo.
- **Keep the runtime image lean.** `requirements.txt` must stay free of torch/spaCy/browser tooling — the service targets a 512 MB instance. Pipeline-only deps go in `requirements-pipeline.txt`.
- **Heavy resources load lazily.** Module import must never require credentials or download models (there's a test guarding this).
- **One router per concern** under `backend/api/routes/`; business logic goes in `backend/services/`; Pydantic models in `backend/api/schemas.py`.
- **Tests are offline.** Use the `FakeFirestore` fixture in `tests/conftest.py` and monkeypatch RAG/KG entry points — no network calls in tests.
- If you change the embedding model or corpus, rebuild and commit the FAISS index (`python -m rag_pipeline.build_vector_index`) in the same PR.

## Commit style

Imperative subject line, body explaining *why*. Reference issues where relevant.
