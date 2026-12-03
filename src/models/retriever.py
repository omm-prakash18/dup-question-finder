"""
src/models/retriever.py
─────────────────────────────────────────────────────────────────────────────
Online retrieval component: SBERT query embedding → FAISS search → SQLite
metadata lookup, plus a semantic query cache, live ingestion and optional
cross-encoder re-ranking.

This used to live inside `sbert_pipeline.py`, which meant the API imported
the whole training pipeline (and created data directories) just to serve
queries. It is now a standalone module with no training dependencies, and
its encoder/index can be injected so it can be tested without model files.

Thread safety: FastAPI runs the (sync) endpoints in a thread pool, so the
cache, counters and index/DB writes are guarded by locks.
"""

from __future__ import annotations

import copy
import logging
import sqlite3
import threading
from collections import deque
from pathlib import Path
from typing import Any, Optional, Protocol

import faiss
import numpy as np

from src.config import API_CFG, FAISS_CFG, SBERT_CFG

logger = logging.getLogger(__name__)


class Encoder(Protocol):
    """The subset of SentenceTransformer the retriever relies on."""

    def encode(self, sentences: list[str], **kwargs: Any) -> np.ndarray: ...


def _default_device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


class SimilarQuestionRetriever:
    """Encapsulates the full retrieval pipeline for use in evaluation and the API."""

    def __init__(
        self,
        model_path: Optional[str] = None,
        index_path: Optional[str] = None,
        db_path: Optional[str] = None,
        *,
        model: Optional[Encoder] = None,
        index: Optional[faiss.Index] = None,
        cache_threshold: Optional[float] = None,
        cache_max_size: Optional[int] = None,
    ):
        if db_path is None:
            raise ValueError("db_path is required")
        self.db_path = str(db_path)
        self.index_path = str(index_path) if index_path else None

        if model is None:
            if model_path is None:
                raise ValueError("Either model or model_path is required")
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(str(model_path), device=_default_device())
            model.max_seq_length = SBERT_CFG["max_seq_length"]
        self.model = model

        if index is None:
            if index_path is None:
                raise ValueError("Either index or index_path is required")
            logger.info("Loading FAISS index from %s", index_path)
            index = faiss.read_index(str(index_path))
            if FAISS_CFG.get("use_gpu", False) and hasattr(faiss, "StandardGpuResources"):
                index = faiss.index_cpu_to_gpu(faiss.StandardGpuResources(), 0, index)
                logger.info("FAISS index loaded onto GPU for search.")
        if hasattr(index, "nprobe"):
            index.nprobe = FAISS_CFG["nprobe"]
        self.index = index

        # Semantic cache: entries are (embedding, top_k, results); bounded FIFO.
        self.cache_threshold = (
            cache_threshold if cache_threshold is not None else API_CFG.get("cache_threshold", 0.95)
        )
        self.cache_max_size = (
            cache_max_size if cache_max_size is not None else API_CFG.get("cache_max_size", 1000)
        )
        self.cache: deque[tuple[np.ndarray, int, list[dict]]] = deque(maxlen=self.cache_max_size)
        self.cache_hits = 0
        self.cache_misses = 0
        self._cache_lock = threading.Lock()

        # Serialises index mutations / reads against concurrent ingestion.
        self._index_lock = threading.RLock()
        self._dirty = False

        self._reranker = None
        self._reranker_lock = threading.Lock()
        self._reconcile()
        logger.info("Retriever ready (index size=%d).", self.index.ntotal)

    def _reconcile(self) -> None:
        """
        Re-embed questions that SQLite has but the FAISS index lost — e.g. live
        ingestions from a process that crashed before persist_index() ran.
        """
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        try:
            rows = conn.execute(
                "SELECT faiss_idx, question_text FROM questions WHERE faiss_idx >= ? ORDER BY faiss_idx",
                (int(self.index.ntotal),),
            ).fetchall()
        except sqlite3.OperationalError:  # no faiss_idx column yet (index not built)
            return
        finally:
            conn.close()
        expected = list(range(int(self.index.ntotal), int(self.index.ntotal) + len(rows)))
        if not rows:
            return
        if [r[0] for r in rows] != expected:
            logger.error("FAISS/SQLite gap is not contiguous; run a full re-index.")
            return
        self.index.add(self.embed([r[1] for r in rows]))
        self._dirty = True
        logger.warning("Recovered %d question(s) missing from the FAISS index.", len(rows))

    # ── Embedding & search ────────────────────────────────────────────────────
    def embed(self, questions: list[str]) -> np.ndarray:
        emb = self.model.encode(
            questions,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(emb, dtype=np.float32)

    def embed_query(self, question: str) -> np.ndarray:
        """Embed a single query question. Returns a (1, dim) float32 array."""
        return self.embed([question])

    def _search_embeddings(self, embs: np.ndarray, top_k: int) -> list[list[dict]]:
        with self._index_lock:
            scores, ids = self.index.search(embs, top_k)
        return [self._fetch_from_sqlite(i.tolist(), s.tolist()) for s, i in zip(scores, ids)]

    def search(self, question: str, top_k: int = 5) -> list[dict]:
        """Return the top_k most similar questions: [{question_id, question_text, score}]."""
        return self._search_embeddings(self.embed_query(question), top_k)[0]

    def search_batch(self, questions: list[str], top_k: int = 5) -> list[list[dict]]:
        """Vectorized batch search for multiple questions."""
        return self._search_embeddings(self.embed(questions), top_k)

    def search_with_cache(self, question: str, top_k: int = 5) -> tuple[list[dict], bool]:
        """
        Search with an in-memory semantic cache. Returns (results, was_cached).

        A cached entry is only reused if it was computed with at least `top_k`
        results, and callers always get a copy, so downstream mutation (e.g.
        re-ranking rewrites scores) can never corrupt the cache.
        """
        query_emb = self.embed_query(question)

        with self._cache_lock:
            for cached_emb, cached_k, cached_res in reversed(self.cache):
                if cached_k >= top_k and float(np.dot(query_emb[0], cached_emb)) >= self.cache_threshold:
                    self.cache_hits += 1
                    return copy.deepcopy(cached_res[:top_k]), True
            self.cache_misses += 1

        results = self._search_embeddings(query_emb, top_k)[0]
        with self._cache_lock:
            self.cache.append((query_emb[0], top_k, copy.deepcopy(results)))
        return results, False

    def clear_cache(self) -> None:
        with self._cache_lock:
            self.cache.clear()

    # ── Ingestion ─────────────────────────────────────────────────────────────
    def add_question(self, question_text: str) -> tuple[int, int]:
        """
        Embed and insert a new question into FAISS and SQLite atomically.

        The SQLite row is written in a transaction that only commits after the
        vector has been added, so a failure on either side cannot leave the
        two stores out of sync. Returns (new_question_id, new_faiss_idx).
        """
        emb = self.embed_query(question_text)
        with self._index_lock:
            faiss_idx = int(self.index.ntotal)
            conn = sqlite3.connect(self.db_path, timeout=30.0)
            try:
                with conn:  # commits on success, rolls back on exception
                    new_qid = int(
                        conn.execute("SELECT COALESCE(MAX(question_id), 0) + 1 FROM questions").fetchone()[0]
                    )
                    conn.execute(
                        "INSERT INTO questions (question_id, question_text, faiss_idx) VALUES (?, ?, ?)",
                        (new_qid, question_text, faiss_idx),
                    )
                    self.index.add(emb)
            finally:
                conn.close()
            self._dirty = True

        # New content can change answers for semantically-close cached queries.
        self.clear_cache()
        logger.info("Ingested question id=%d, faiss_idx=%d", new_qid, faiss_idx)
        return new_qid, faiss_idx

    def persist_index(self) -> bool:
        """Write the index back to disk if live ingestion changed it."""
        if not self._dirty or not self.index_path:
            return False
        with self._index_lock:
            index = self.index
            if FAISS_CFG.get("use_gpu", False) and hasattr(faiss, "index_gpu_to_cpu"):
                try:
                    index = faiss.index_gpu_to_cpu(index)
                except Exception:  # already a CPU index
                    logger.debug("Index already on CPU; no GPU->CPU copy needed.")
            tmp_path = f"{self.index_path}.tmp"
            faiss.write_index(index, tmp_path)
            Path(tmp_path).replace(self.index_path)  # atomic swap
            self._dirty = False
        logger.info("Persisted FAISS index (%d vectors) to %s", self.index.ntotal, self.index_path)
        return True

    # ── Re-ranking ────────────────────────────────────────────────────────────
    def rerank(self, query: str, candidates: list[dict], top_k: int = 5) -> list[dict]:
        """Re-rank candidates with a cross-encoder (loaded lazily, once)."""
        if not candidates:
            return candidates

        if self._reranker is None:
            with self._reranker_lock:
                if self._reranker is None:
                    try:
                        from sentence_transformers import CrossEncoder

                        name = API_CFG.get("rerank_model", "cross-encoder/ms-marco-MiniLM-L-6-v2")
                        logger.info("Loading CrossEncoder reranker: %s", name)
                        self._reranker = CrossEncoder(name)
                    except Exception as e:
                        logger.warning("Could not load CrossEncoder (%s). Skipping reranking.", e)
                        return candidates[:top_k]

        scores = self._reranker.predict([[query, c["question_text"]] for c in candidates])
        reranked = [{**c, "score": round(float(s), 4)} for c, s in zip(candidates, scores)]
        reranked.sort(key=lambda x: x["score"], reverse=True)
        return reranked[:top_k]

    # ── Metadata lookup ───────────────────────────────────────────────────────
    def _fetch_from_sqlite(self, faiss_ids: list[int], scores: list[float]) -> list[dict]:
        """Map FAISS integer IDs back to question text with one parameterised query."""
        pairs = [(int(fid), float(s)) for fid, s in zip(faiss_ids, scores) if fid != -1]
        if not pairs:
            return []

        placeholders = ",".join("?" * len(pairs))  # only "?" chars: no injection surface
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        try:
            rows = conn.execute(
                f"SELECT faiss_idx, question_id, question_text FROM questions WHERE faiss_idx IN ({placeholders})",  # nosec B608
                [fid for fid, _ in pairs],
            ).fetchall()
        finally:
            conn.close()

        by_idx = {r[0]: (r[1], r[2]) for r in rows}
        return [
            {"question_id": by_idx[fid][0], "question_text": by_idx[fid][1], "score": round(score, 4)}
            for fid, score in pairs
            if fid in by_idx
        ]
