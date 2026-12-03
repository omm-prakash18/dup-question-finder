"""
api/settings.py
─────────────────────────────────────────────────────────────────────────────
Runtime settings for the API. Static defaults come from config.yaml; anything
environment- or secret-specific comes from environment variables so secrets
never live in the repo.

Environment variables
  DQF_API_KEY            Key required (X-API-Key header) for write endpoints.
                         If unset, write endpoints are DISABLED (secure default).
  DQF_CORS_ORIGINS       Comma-separated allowed origins. Default: none.
  DQF_RATE_LIMIT_PER_MIN Requests per minute per client IP. 0 disables. Default 120.
  DQF_ENABLE_DOCS        "1" to expose /docs, /redoc, /openapi.json. Default "1".
  DQF_MAX_BODY_BYTES     Max request body size. Default 262144 (256 KiB).
  DQF_FEEDBACK_DB        Override path of the feedback SQLite DB.
  DQF_TRUSTED_PROXY      "1" to take client IP from X-Forwarded-For (only behind a proxy you control).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from src.config import (
    API_CFG,
    FAISS_INDEX_PATH,
    FEEDBACK_DB_PATH,
    METADATA_DB_PATH,
    SBERT_MODEL_PATH,
)


def _env_bool(name: str, default: bool) -> bool:
    val = os.environ.get(name)
    return default if val is None else val.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    val = os.environ.get(name)
    return default if val in (None, "") else int(val)


@dataclass(frozen=True)
class Settings:
    model_path: str = str(SBERT_MODEL_PATH)
    index_path: str = str(FAISS_INDEX_PATH)
    db_path: str = str(METADATA_DB_PATH)
    feedback_db: str = str(FEEDBACK_DB_PATH)

    api_key: str | None = None
    cors_origins: tuple[str, ...] = field(default_factory=tuple)
    rate_limit_per_minute: int = 120
    enable_docs: bool = True
    max_body_bytes: int = 256 * 1024
    trusted_proxy: bool = False

    rerank_enabled: bool = bool(API_CFG.get("rerank_enabled", False))
    load_model_on_startup: bool = True

    @classmethod
    def from_env(cls) -> "Settings":
        origins = os.environ.get("DQF_CORS_ORIGINS", "")
        return cls(
            feedback_db=os.environ.get("DQF_FEEDBACK_DB", str(FEEDBACK_DB_PATH)),
            api_key=os.environ.get("DQF_API_KEY") or None,
            cors_origins=tuple(o.strip() for o in origins.split(",") if o.strip()),
            rate_limit_per_minute=_env_int("DQF_RATE_LIMIT_PER_MIN", 120),
            enable_docs=_env_bool("DQF_ENABLE_DOCS", True),
            max_body_bytes=_env_int("DQF_MAX_BODY_BYTES", 256 * 1024),
            trusted_proxy=_env_bool("DQF_TRUSTED_PROXY", False),
            load_model_on_startup=_env_bool("DQF_LOAD_MODEL", True),
        )
