"""
tests/test_retriever.py — the REAL SimilarQuestionRetriever, with a fake
encoder and an in-memory FAISS index injected (no model download needed).

Covers bugs fixed in the refactor:
  - cached results were returned by reference, so re-ranking mutated the cache
  - a cache entry computed for top_k=2 was served for top_k=10 requests
  - FAISS and SQLite could fall out of sync on ingestion failure
"""

import sqlite3
import threading

import faiss
import numpy as np
import pytest

from src.models.retriever import SimilarQuestionRetriever

DIM = 16
CORPUS = [
    "How do I learn Python?",
    "What is machine learning?",
    "How to bake bread at home?",
    "Best way to learn Java?",
]


class FakeEncoder:
    """Deterministic bag-of-words hashing encoder, L2-normalised."""

    def encode(self, sentences, **_):
        out = np.zeros((len(sentences), DIM), dtype=np.float32)
        for i, s in enumerate(sentences):
            for tok in s.lower().replace("?", "").split():
                out[i, sum(map(ord, tok)) % DIM] += 1.0
        out /= np.linalg.norm(out, axis=1, keepdims=True) + 1e-9
        return out


@pytest.fixture
def retriever(tmp_path):
    db = tmp_path / "q.db"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE questions (question_id INTEGER PRIMARY KEY, question_text TEXT, faiss_idx INTEGER)")
    conn.executemany("INSERT INTO questions VALUES (?, ?, ?)", [(100 + i, t, i) for i, t in enumerate(CORPUS)])
    conn.commit()
    conn.close()

    enc = FakeEncoder()
    index = faiss.IndexFlatIP(DIM)
    index.add(enc.encode(CORPUS))
    return SimilarQuestionRetriever(db_path=str(db), model=enc, index=index, index_path=str(tmp_path / "q.index"))


def test_exact_match_is_top1(retriever):
    res = retriever.search("How to bake bread at home?", top_k=2)
    assert res[0]["question_id"] == 102
    assert res[0]["score"] == pytest.approx(1.0, abs=1e-3)


def test_batch_matches_single(retriever):
    qs = ["How do I learn Python?", "What is machine learning?"]
    assert retriever.search_batch(qs, top_k=3) == [retriever.search(q, top_k=3) for q in qs]


def test_cache_hit_and_counters(retriever):
    _, hit1 = retriever.search_with_cache("How do I learn Python?", top_k=2)
    _, hit2 = retriever.search_with_cache("How do I learn Python?", top_k=2)
    assert (hit1, hit2) == (False, True)
    assert (retriever.cache_hits, retriever.cache_misses) == (1, 1)


def test_cache_returns_copies(retriever):
    res, _ = retriever.search_with_cache("How do I learn Python?", top_k=2)
    res[0]["score"] = -42.0  # e.g. what rerank used to do in place
    again, hit = retriever.search_with_cache("How do I learn Python?", top_k=2)
    assert hit and again[0]["score"] != -42.0


def test_cache_not_reused_for_larger_top_k(retriever):
    retriever.search_with_cache("How do I learn Python?", top_k=1)
    res, hit = retriever.search_with_cache("How do I learn Python?", top_k=4)
    assert hit is False and len(res) == 4


def test_add_question_keeps_stores_in_sync(retriever):
    qid, fidx = retriever.add_question("How to grow tomatoes indoors?")
    assert (qid, fidx) == (104, 4)
    assert retriever.index.ntotal == 5
    assert retriever.search("How to grow tomatoes indoors?", top_k=1)[0]["question_id"] == 104


def test_add_question_rolls_back_db_if_index_add_fails(retriever, monkeypatch):
    def boom(_):
        raise RuntimeError("index failure")

    monkeypatch.setattr(retriever.index, "add", boom)
    with pytest.raises(RuntimeError):
        retriever.add_question("This should not persist?")
    conn = sqlite3.connect(retriever.db_path)
    assert conn.execute("SELECT COUNT(*) FROM questions").fetchone()[0] == len(CORPUS)
    conn.close()


def test_concurrent_ingestion_unique_ids(retriever):
    ids, errors = [], []

    def worker(i):
        try:
            ids.append(retriever.add_question(f"Concurrent question number {i}?")[0])
        except Exception as e:  # pragma: no cover
            errors.append(e)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(10)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert len(set(ids)) == 10
    conn = sqlite3.connect(retriever.db_path)
    assert conn.execute("SELECT COUNT(*) FROM questions").fetchone()[0] == retriever.index.ntotal
    conn.close()


def test_persist_index_roundtrip(retriever):
    assert retriever.persist_index() is False  # nothing changed yet
    retriever.add_question("Persist me to disk please?")
    assert retriever.persist_index() is True
    assert faiss.read_index(retriever.index_path).ntotal == len(CORPUS) + 1


def test_recovers_vectors_lost_in_crash(retriever):
    retriever.add_question("Question ingested right before a crash?")
    # Simulate a restart from the on-disk index that never got the new vector.
    enc = FakeEncoder()
    stale = faiss.IndexFlatIP(DIM)
    stale.add(enc.encode(CORPUS))
    restarted = SimilarQuestionRetriever(db_path=retriever.db_path, model=enc, index=stale)
    assert restarted.index.ntotal == len(CORPUS) + 1
    assert restarted.search("Question ingested right before a crash?", top_k=1)[0]["question_id"] == 104


def test_rerank_does_not_mutate_input(retriever):
    class CE:
        def predict(self, pairs):
            return np.array([0.1 * i for i in range(len(pairs))])

    retriever._reranker = CE()
    cands = [{"question_id": i, "question_text": f"q{i}", "score": 0.5} for i in range(3)]
    out = retriever.rerank("query", cands, top_k=2)
    assert [c["question_id"] for c in out] == [2, 1]
    assert all(c["score"] == 0.5 for c in cands)
