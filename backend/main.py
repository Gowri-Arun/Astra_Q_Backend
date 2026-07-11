import logging
import os
import threading
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from functools import lru_cache
import json
from dotenv import load_dotenv
from fastapi import FastAPI, Request, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, RedirectResponse
from starlette.middleware.base import BaseHTTPMiddleware

ROOT_DIR = Path(__file__).resolve().parents[1]
load_dotenv(ROOT_DIR / ".env")

from backend.logging_config import request_id_var, setup_logging  # noqa: E402

setup_logging()

from backend.api.routes.chat import router as chat_router  # noqa: E402
from backend.api.routes.kg import router as kg_router  # noqa: E402
from backend.api.routes.search import router as search_router  # noqa: E402
from backend.api.routes.share import router as share_router  # noqa: E402
from backend.api.routes.suggestions import router as suggestions_router  # noqa: E402
from backend.api.routes.threads import router as threads_router  # noqa: E402
from backend.api.routes.upload import router as upload_router  # noqa: E402
from backend.api.routes.user import router as user_router  # noqa: E402
from backend.session.firebase_session import init_firebase  # noqa: E402
from backend.session.neo4j_session import close_driver, get_driver  # noqa: E402

logger = logging.getLogger(__name__)


def _warm_up_rag() -> None:
    from rag_pipeline.retrieve import warm_up

    warm_up()


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        init_firebase()
        logger.info("Firebase initialized")
    except Exception as e:
        logger.warning("Firebase not available at startup: %s", e)

    try:
        get_driver()
        logger.info("Neo4j driver initialized")
    except Exception as e:
        logger.warning("Neo4j not available at startup: %s", e)

    if os.getenv("RAG_WARMUP", "true").strip().lower() in ("true", "1", "yes", "on"):
        threading.Thread(target=_warm_up_rag, name="rag-warmup", daemon=True).start()

    yield

    close_driver()
    logger.info("Neo4j driver closed")


app = FastAPI(
    title="Astra-Q API",
    description="AI assistant for ISRO MOSDAC satellite data — hybrid RAG + Knowledge Graph.",
    version="1.0.0",
    lifespan=lifespan,
)

app.include_router(chat_router, prefix="/api")
app.include_router(threads_router, prefix="/api")
app.include_router(user_router, prefix="/api")
app.include_router(search_router, prefix="/api")
app.include_router(kg_router, prefix="/api")
app.include_router(upload_router, prefix="/api")
app.include_router(share_router, prefix="/api")
app.include_router(suggestions_router, prefix="/api")

@lru_cache(maxsize=1)
def load_pdf_mapping() -> dict[str, str]:
    mapping = {}
    json_dir = ROOT_DIR / "static_pipeline" / "output" / "json_pages"
    if json_dir.exists():
        for file in json_dir.glob("*.json"):
            try:
                with open(file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    links = data.get("pdf_links", [])
                    for link in links:
                        fname = link.split("/")[-1]
                        mapping[fname] = link
            except Exception:
                pass
    return mapping


@app.get("/api/pdfs/{filename}")
def get_pdf(filename: str):
    pdf_dir = ROOT_DIR / "static_pipeline" / "output" / "docs_raw"
    local_file = pdf_dir / filename
    if local_file.exists():
        return FileResponse(local_file)

    mapping = load_pdf_mapping()
    url = mapping.get(filename)
    if url:
        return RedirectResponse(url)

    raise HTTPException(status_code=404, detail="PDF not found")


_SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
}


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        response = await call_next(request)
        for header, value in _SECURITY_HEADERS.items():
            response.headers[header] = value
        return response


app.add_middleware(SecurityHeadersMiddleware)


class RequestIDMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        request_id = str(uuid.uuid4())
        request.state.request_id = request_id
        token = request_id_var.set(request_id)
        try:
            response = await call_next(request)
        finally:
            request_id_var.reset(token)
        response.headers["X-Request-ID"] = request_id
        return response


app.add_middleware(RequestIDMiddleware)


_origins_raw = os.getenv("FRONTEND_ORIGINS", "")
if _origins_raw:
    origins = [o.strip() for o in _origins_raw.split(",") if o.strip()]
else:
    origins = [
        "http://localhost:5173",
        "http://localhost:5174",
        "http://127.0.0.1:5173",
        "http://127.0.0.1:5174",
    ]

if "*" in origins:
    logger.warning("FRONTEND_ORIGINS contains '*' — falling back to localhost defaults.")
    origins = [
        "http://localhost:5173",
        "http://localhost:5174",
        "http://127.0.0.1:5173",
        "http://127.0.0.1:5174",
    ]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
)


@app.get("/health")
async def health():
    neo4j_ok = False
    firebase_ok = False
    faiss_status = "missing"

    try:
        from backend.session.firebase_session import get_db

        get_db()
        firebase_ok = True
    except Exception:
        pass

    try:
        driver = get_driver()
        driver.verify_connectivity()
        neo4j_ok = True
    except Exception:
        pass

    try:
        from rag_pipeline.retrieve import vectorstore_status

        faiss_status = vectorstore_status()
    except Exception:
        pass

    status = "ok" if (firebase_ok and neo4j_ok) else "degraded"
    return {
        "status": status,
        "firebase": firebase_ok,
        "neo4j": neo4j_ok,
        "faiss": faiss_status in ("loaded", "available"),
        "faiss_status": faiss_status,
    }


@app.get("/health/ready")
async def health_ready():
    try:
        from backend.session.firebase_session import get_db

        get_db()
        return {"ready": True}
    except Exception:
        return {"ready": False}


@app.get("/")
async def root():
    return {"message": "Astra-Q backend is running"}
