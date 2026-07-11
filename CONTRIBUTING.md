# Contributing to AstraQ Backend

Thank you for considering contributing to AstraQ! This guide will help you get started.

## Development Setup

```bash
git clone https://github.com/a6hinandh/AstraQ_Backend.git
cd AstraQ_Backend
python -m venv .venv && source .venv/bin/activate   # .venv\Scripts\activate on Windows
pip install -r requirements.txt -r requirements-dev.txt
cp .env.example .env    # Fill in what you have; everything is optional for tests
uvicorn backend.main:app --reload
```

The app boots without any credentials (degraded mode). For full functionality you need Firebase (auth + Firestore), Neo4j, and a Gemini key — see `.env.example`.

## Development Workflow

1. Create a feature branch from `main`
2. Make your changes
3. Ensure all checks pass (see below)
4. Open a pull request with a clear description

## Before Opening a PR

```bash
ruff check backend rag_pipeline kg_pipeline tests   # Lint — must be clean
ruff format --check backend rag_pipeline kg_pipeline tests  # Format check
pytest                                              # 61 offline tests — must pass
```

CI runs lint, tests, and a Docker build that asserts no secrets land in the image.

## Code Standards

### Security

- **Never commit secrets.** `.env` and all key files are gitignored *and* dockerignored. Service-account JSON lives outside the repo.
- Validate all user input via Pydantic models. Never trust client-provided data.
- Sanitize any user-provided text before including it in LLM prompts.

### Architecture

- **One router per concern** under `backend/api/routes/`
- Business logic goes in `backend/services/`
- Data access in `backend/session/`
- Pydantic models in `backend/api/schemas.py`
- Configuration via environment variables, never hardcoded

### Performance

- **Keep the runtime image lean.** `requirements.txt` must stay free of torch/spaCy/browser tooling — the service targets a 512 MB instance. Pipeline-only deps go in `requirements-pipeline.txt`.
- **Heavy resources load lazily.** Module import must never require credentials or download models (there's a test guarding this).
- Profile memory usage when adding new dependencies.

### Testing

- **Tests are offline.** Use the `FakeFirestore` fixture in `tests/conftest.py` and monkeypatch RAG/KG entry points — no network calls in tests.
- Test both happy paths and error/degradation scenarios.
- If you change the embedding model or corpus, rebuild and commit the FAISS index (`python -m rag_pipeline.build_vector_index`) in the same PR.

### Logging

- Use structured logging via the configured logger (not `print`).
- Never log user message content or PII.
- Include relevant context (thread_id, mode, latency) for debugging.

## Commit Messages

Use imperative mood in the subject line. Include body explaining *why* when the change isn't obvious:

```
Add rate limit headers to share endpoint

The public share endpoint was missing rate limiting, allowing
unauthenticated scrapers to hammer it. Added IP-based sliding
window at 30 req/min.
```

Reference issues where relevant (`Fixes #42`, `Closes #15`).

## Pipeline Changes

If your PR modifies:
- **Corpus files** (`static_pipeline/output/`): rebuild the FAISS index and commit the updated `rag_pipeline/faiss_store/`
- **Embedding model config**: rebuild the index — mixing backends silently degrades retrieval
- **Neo4j schema**: update `kg_pipeline/populate_kg.py` and document schema changes

## Questions?

Open a GitHub issue for questions about contributing. We're happy to help!
