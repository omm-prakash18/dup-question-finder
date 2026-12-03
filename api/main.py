"""
api/main.py
─────────────────────────────────────────────────────────────────────────────
FastAPI service — Similar Question Finder.

Layout
  api/settings.py        runtime settings (config.yaml + environment)
  api/security.py        API-key auth, rate limit, body limit, security headers
  api/feedback_store.py  SQLite feedback persistence
  api/routes.py          HTTP endpoints
  api/main.py            app factory + lifespan (this file)

Endpoints
  GET  /health              liveness/readiness
  GET  /metrics             operational metrics
  POST /find_similar        top-K similar questions
  POST /find_similar/batch  vectorised batch search
  POST /questions           add a question to the index   (requires X-API-Key)
  POST /feedback            log relevance feedback

The model and FAISS index are loaded ONCE at startup. Tests (or other
callers) can inject a retriever by setting `app.state.retriever` before the
app starts; the lifespan will not overwrite it.
"""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from api.feedback_store import FeedbackStore
from api.routes import router
from api.security import SecurityMiddleware
from api.settings import Settings

logger = logging.getLogger(__name__)


def _load_retriever(settings: Settings):
    if not settings.load_model_on_startup:
        return None
    paths = (settings.model_path, settings.index_path, settings.db_path)
    if not all(Path(p).exists() for p in paths):
        logger.warning("Model/index files not found; serving without a retriever (endpoints return 503).")
        return None
    try:
        from src.models.retriever import SimilarQuestionRetriever

        return SimilarQuestionRetriever(
            model_path=settings.model_path, index_path=settings.index_path, db_path=settings.db_path
        )
    except Exception:
        logger.exception("Failed to load model/index")
        return None


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.start_time = time.time()
        if getattr(app.state, "retriever", None) is None:
            logger.info("Loading SBERT model and FAISS index...")
            app.state.retriever = _load_retriever(settings)
        try:
            app.state.feedback_store.init()
        except Exception:
            logger.exception("Could not initialise feedback DB")
        if not settings.api_key:
            logger.warning("DQF_API_KEY not set: write endpoints (/questions) are disabled.")
        yield
        retriever = getattr(app.state, "retriever", None)
        if retriever is not None and hasattr(retriever, "persist_index"):
            try:
                retriever.persist_index()
            except Exception:
                logger.exception("Failed to persist FAISS index on shutdown")
        logger.info("Shutting down service.")

    app = FastAPI(
        title="Similar Question Finder API",
        description="Semantic duplicate question retrieval using Sentence-BERT + FAISS.",
        version="1.1.0",
        lifespan=lifespan,
        docs_url="/docs" if settings.enable_docs else None,
        redoc_url="/redoc" if settings.enable_docs else None,
        openapi_url="/openapi.json" if settings.enable_docs else None,
    )
    app.state.settings = settings
    app.state.retriever = None
    app.state.request_count = 0
    app.state.start_time = time.time()
    app.state.feedback_store = FeedbackStore(settings.feedback_db)

    # Middleware order: the last added runs first (outermost).
    if settings.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(settings.cors_origins),
            allow_methods=["GET", "POST"],
            allow_headers=["Content-Type", "X-API-Key"],
        )

    @app.middleware("http")
    async def log_requests(request: Request, call_next):
        start = time.perf_counter()
        app.state.request_count += 1
        response = await call_next(request)
        logger.info(
            "%s %s -> %d (%.1fms)",
            request.method, request.url.path, response.status_code, (time.perf_counter() - start) * 1000,
        )
        return response

    app.add_middleware(SecurityMiddleware, settings=settings)
    app.include_router(router)
    return app


logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s — %(message)s")
app = create_app()


if __name__ == "__main__":
    import uvicorn

    from src.config import API_CFG

    # Local dev: bind to loopback only. In containers, uvicorn is started by
    # the Dockerfile CMD with an explicit --host.
    uvicorn.run("api.main:app", host="127.0.0.1", port=API_CFG["port"], reload=True, workers=1)
