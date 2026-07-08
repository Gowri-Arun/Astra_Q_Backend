import os
import uuid
import logging
from pathlib import Path
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.base import BaseHTTPMiddleware

from backend.api.routes.chat import router as chat_router
from backend.session.firebase_session import init_firebase
from backend.session.neo4j_session import get_driver, close_driver

ROOT_DIR = Path(__file__).resolve().parents[1]
load_dotenv(ROOT_DIR / ".env")

logger = logging.getLogger(__name__)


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

    yield

    close_driver()
    logger.info("Neo4j driver closed")


app = FastAPI(lifespan=lifespan)

app.include_router(chat_router, prefix="/api")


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
        response = await call_next(request)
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
    faiss_ok = False
    firebase_ok = False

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
        from rag_pipeline.retrieve import retriever
        faiss_ok = retriever is not None
    except Exception:
        pass

    status = "ok" if (firebase_ok and neo4j_ok) else "degraded"
    return {"status": status, "firebase": firebase_ok, "neo4j": neo4j_ok, "faiss": faiss_ok}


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
