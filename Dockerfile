FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy only the runtime packages (scrapers/pipelines are excluded — see
# requirements-pipeline.txt and .dockerignore).
COPY backend/ backend/
COPY rag_pipeline/ rag_pipeline/
COPY kg_pipeline/ kg_pipeline/
COPY static_pipeline/ static_pipeline/

EXPOSE 8000

# Render injects $PORT; default to 8000 locally.
CMD ["sh", "-c", "uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
