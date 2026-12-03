"""
Shared pytest setup. Environment is configured BEFORE `api.main` is imported
so the module-level `app` picks it up:
  - feedback writes go to a throwaway DB, not data/faiss/feedback.db
  - rate limiting is off for the functional tests (tested separately)
  - a known API key enables the authenticated write endpoints
  - no model is loaded from disk; tests inject retrievers
"""

import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TEST_API_KEY = "test-api-key-not-a-secret"
_tmp = tempfile.mkdtemp(prefix="dqf-tests-")

os.environ.setdefault("DQF_FEEDBACK_DB", str(Path(_tmp) / "feedback.db"))
os.environ.setdefault("DQF_RATE_LIMIT_PER_MIN", "0")
os.environ.setdefault("DQF_API_KEY", TEST_API_KEY)
os.environ.setdefault("DQF_LOAD_MODEL", "0")

AUTH_HEADERS = {"X-API-Key": TEST_API_KEY}
