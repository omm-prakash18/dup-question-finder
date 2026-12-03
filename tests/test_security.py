"""
tests/test_security.py — API security controls
  - write endpoints require a valid API key, and are disabled when none is configured
  - per-client rate limiting returns 429
  - oversized bodies are rejected with 413
  - internal error details are never returned to clients
  - security headers are present; CORS is closed by default
  - every user-supplied string is length-bounded
"""

from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from api.settings import Settings
from tests.conftest import AUTH_HEADERS, TEST_API_KEY


def _retriever():
    r = MagicMock()
    r.index.ntotal = 10
    r.cache_hits = r.cache_misses = 0
    res = [{"question_id": 1, "question_text": "How to learn Python?", "score": 0.9}]
    r.search_with_cache.return_value = (res, False)
    r.search_batch.side_effect = lambda qs, top_k: [res for _ in qs]
    r.add_question.return_value = (11, 10)
    return r


def _client(tmp_path, **overrides) -> TestClient:
    settings = Settings(
        feedback_db=str(tmp_path / "fb.db"),
        api_key=overrides.pop("api_key", TEST_API_KEY),
        rate_limit_per_minute=overrides.pop("rate_limit_per_minute", 0),
        load_model_on_startup=False,
        **overrides,
    )
    app = create_app(settings)
    app.state.retriever = _retriever()
    return TestClient(app, raise_server_exceptions=False)


INGEST = {"question_text": "What is the capital of France?"}


class TestApiKeyAuth:
    def test_missing_key_rejected(self, tmp_path):
        res = _client(tmp_path).post("/questions", json=INGEST)
        assert res.status_code == 401

    def test_wrong_key_rejected(self, tmp_path):
        res = _client(tmp_path).post("/questions", json=INGEST, headers={"X-API-Key": "nope"})
        assert res.status_code == 401

    def test_valid_key_accepted(self, tmp_path):
        res = _client(tmp_path).post("/questions", json=INGEST, headers=AUTH_HEADERS)
        assert res.status_code == 200

    def test_writes_disabled_without_configured_key(self, tmp_path):
        res = _client(tmp_path, api_key=None).post("/questions", json=INGEST, headers=AUTH_HEADERS)
        assert res.status_code == 403

    def test_read_endpoints_do_not_need_key(self, tmp_path):
        res = _client(tmp_path).post("/find_similar", json={"question": "How to learn Python?"})
        assert res.status_code == 200


class TestRateLimit:
    def test_429_after_limit(self, tmp_path):
        c = _client(tmp_path, rate_limit_per_minute=3)
        codes = [c.post("/find_similar", json={"question": "How to learn Python?"}).status_code for _ in range(5)]
        assert codes[:3] == [200, 200, 200]
        assert codes[3:] == [429, 429]

    def test_health_exempt(self, tmp_path):
        c = _client(tmp_path, rate_limit_per_minute=1)
        assert all(c.get("/health").status_code == 200 for _ in range(3))


class TestInputLimits:
    def test_oversized_body_rejected(self, tmp_path):
        c = _client(tmp_path, max_body_bytes=1024)
        res = c.post("/find_similar", content=b'{"question": "' + b"a" * 2000 + b'"}',
                     headers={"Content-Type": "application/json"})
        assert res.status_code == 413

    def test_batch_items_length_bounded(self, tmp_path):
        c = _client(tmp_path)
        assert c.post("/find_similar/batch", json={"questions": ["x" * 1001]}).status_code == 422
        assert c.post("/find_similar/batch", json={"questions": ["ab"]}).status_code == 422

    def test_feedback_query_length_bounded(self, tmp_path):
        c = _client(tmp_path)
        body = {"query": "q" * 5000, "retrieved_question_id": 1, "is_relevant": True}
        assert c.post("/feedback", json=body).status_code == 422


class TestNoInfoLeak:
    def test_internal_error_details_hidden(self, tmp_path):
        c = _client(tmp_path)
        c.app.state.retriever.search_with_cache.side_effect = RuntimeError("secret path C:/internal/db.sqlite")
        res = c.post("/find_similar", json={"question": "How to learn Python?"})
        assert res.status_code == 500
        assert "secret" not in res.text and "C:/internal" not in res.text


class TestHeaders:
    def test_security_headers_present(self, tmp_path):
        res = _client(tmp_path).get("/health")
        assert res.headers["X-Content-Type-Options"] == "nosniff"
        assert res.headers["X-Frame-Options"] == "DENY"
        assert "Content-Security-Policy" in res.headers

    def test_cors_closed_by_default(self, tmp_path):
        res = _client(tmp_path).get("/health", headers={"Origin": "https://evil.example"})
        assert "access-control-allow-origin" not in res.headers

    def test_cors_allows_configured_origin(self, tmp_path):
        c = _client(tmp_path, cors_origins=("https://app.example",))
        res = c.get("/health", headers={"Origin": "https://app.example"})
        assert res.headers.get("access-control-allow-origin") == "https://app.example"

    @pytest.mark.parametrize("path", ["/docs", "/openapi.json"])
    def test_docs_can_be_disabled(self, tmp_path, path):
        assert _client(tmp_path, enable_docs=False).get(path).status_code == 404
