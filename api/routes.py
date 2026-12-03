"""
api/routes.py
─────────────────────────────────────────────────────────────────────────────
HTTP endpoints. Handlers are plain `def` (not `async def`) on purpose: SBERT
encoding and FAISS search are CPU/GPU-bound and blocking, so FastAPI runs
them in its thread pool instead of stalling the event loop for every other
request.

Errors are logged server-side with full detail but clients only get a
generic message, so internals (paths, SQL, stack info) never leak.
"""

from __future__ import annotations

import logging
import time

from fastapi import APIRouter, Depends, HTTPException, Request

from api.feedback_store import FeedbackStore
from api.schemas import (
    BatchSimilarQuestionRequest,
    BatchSimilarQuestionResponse,
    HealthResponse,
    IngestQuestionRequest,
    IngestQuestionResponse,
    MetricsResponse,
    SimilarQuestion,
    SimilarQuestionRequest,
    SimilarQuestionResponse,
    UserFeedbackRequest,
    UserFeedbackResponse,
)
from api.security import require_api_key

logger = logging.getLogger(__name__)
router = APIRouter()


# ── Dependencies ──────────────────────────────────────────────────────────────
def get_retriever(request: Request):
    retriever = getattr(request.app.state, "retriever", None)
    if retriever is None:
        raise HTTPException(status_code=503, detail="Model not available. Please try again later.")
    return retriever


def get_feedback_store(request: Request) -> FeedbackStore:
    return request.app.state.feedback_store


def _filter(raw: list[dict], threshold: float, top_k: int) -> list[SimilarQuestion]:
    return [SimilarQuestion(**r) for r in raw if r["score"] >= threshold][:top_k]


# ── Monitoring ────────────────────────────────────────────────────────────────
@router.get("/health", response_model=HealthResponse, tags=["Monitoring"])
def health_check(request: Request):
    retriever = getattr(request.app.state, "retriever", None)
    if retriever is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Check startup logs.")

    import torch

    return HealthResponse(
        status="ok",
        model_loaded=True,
        index_size=int(retriever.index.ntotal),
        device="cuda" if torch.cuda.is_available() else "cpu",
    )


@router.get("/metrics", response_model=MetricsResponse, tags=["Monitoring"])
def get_metrics(request: Request):
    state = request.app.state
    retriever = getattr(state, "retriever", None)
    hits = int(getattr(retriever, "cache_hits", 0)) if retriever else 0
    misses = int(getattr(retriever, "cache_misses", 0)) if retriever else 0
    total = hits + misses
    return MetricsResponse(
        total_requests=getattr(state, "request_count", 0),
        cache_hits=hits,
        cache_misses=misses,
        cache_hit_rate=round(hits / total, 4) if total else 0.0,
        index_size=int(retriever.index.ntotal) if retriever else 0,
        uptime_seconds=round(time.time() - getattr(state, "start_time", time.time()), 2),
    )


# ── Retrieval ─────────────────────────────────────────────────────────────────
@router.post("/find_similar", response_model=SimilarQuestionResponse, tags=["Retrieval"])
def find_similar(body: SimilarQuestionRequest, request: Request, retriever=Depends(get_retriever)):
    t0 = time.perf_counter()
    candidates = body.top_k * 2  # over-fetch so threshold filtering / reranking has headroom
    try:
        if hasattr(retriever, "search_with_cache"):
            raw, _ = retriever.search_with_cache(body.question, top_k=candidates)
        else:
            raw = retriever.search(body.question, top_k=candidates)
        if request.app.state.settings.rerank_enabled and hasattr(retriever, "rerank"):
            raw = retriever.rerank(body.question, raw, top_k=candidates)
    except Exception:
        logger.exception("Retrieval error")
        raise HTTPException(status_code=500, detail="Retrieval failed.")

    results = _filter(raw, body.score_threshold, body.top_k)
    latency_ms = (time.perf_counter() - t0) * 1000
    logger.info(
        "find_similar | query_len=%d top_k=%d threshold=%.2f results=%d latency=%.1fms",
        len(body.question), body.top_k, body.score_threshold, len(results), latency_ms,
    )
    return SimilarQuestionResponse(
        query=body.question, results=results, result_count=len(results), latency_ms=round(latency_ms, 2)
    )


@router.post("/find_similar/batch", response_model=BatchSimilarQuestionResponse, tags=["Retrieval"])
def find_similar_batch(body: BatchSimilarQuestionRequest, retriever=Depends(get_retriever)):
    t0 = time.perf_counter()
    try:
        if hasattr(retriever, "search_batch"):
            batch = retriever.search_batch(body.questions, top_k=body.top_k * 2)
        else:
            batch = [retriever.search(q, top_k=body.top_k * 2) for q in body.questions]
    except Exception:
        logger.exception("Batch retrieval error")
        raise HTTPException(status_code=500, detail="Batch retrieval failed.")

    total_ms = (time.perf_counter() - t0) * 1000
    per_query_ms = round(total_ms / len(body.questions), 2)
    responses = []
    for q, raw in zip(body.questions, batch):
        results = _filter(raw, body.score_threshold, body.top_k)
        responses.append(
            SimilarQuestionResponse(query=q, results=results, result_count=len(results), latency_ms=per_query_ms)
        )
    return BatchSimilarQuestionResponse(
        query_count=len(body.questions), responses=responses, total_latency_ms=round(total_ms, 2)
    )


# ── Management (authenticated) ────────────────────────────────────────────────
@router.post(
    "/questions",
    response_model=IngestQuestionResponse,
    tags=["Management"],
    dependencies=[Depends(require_api_key)],
)
def ingest_question(body: IngestQuestionRequest, retriever=Depends(get_retriever)):
    try:
        new_qid, _ = retriever.add_question(body.question_text)
    except Exception:
        logger.exception("Failed to ingest question")
        raise HTTPException(status_code=500, detail="Ingestion failed.")
    return IngestQuestionResponse(
        question_id=new_qid,
        question_text=body.question_text,
        index_size=int(retriever.index.ntotal),
        status="success",
    )


# ── Feedback ──────────────────────────────────────────────────────────────────
@router.post("/feedback", response_model=UserFeedbackResponse, tags=["Feedback"])
def submit_feedback(body: UserFeedbackRequest, store: FeedbackStore = Depends(get_feedback_store)):
    try:
        feedback_id = store.add(body.query, body.retrieved_question_id, body.is_relevant, body.user_rating)
    except Exception:
        logger.exception("Failed to log feedback")
        raise HTTPException(status_code=500, detail="Feedback logging failed.")
    return UserFeedbackResponse(feedback_id=feedback_id, status="logged")
