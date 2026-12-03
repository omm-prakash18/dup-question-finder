"""
src/config.py
─────────────────────────────────────────────────────────────────────────────
Single source of truth for configuration.

Every module used to re-open `config.yaml` itself and treat its relative
paths as relative to the *current working directory*, so running a script
from anywhere other than the repo root silently read/wrote the wrong files.
This module loads the YAML once and resolves every path against the project
root instead.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = Path(os.environ.get("DQF_CONFIG", PROJECT_ROOT / "config.yaml"))


@lru_cache(maxsize=1)
def load_config() -> dict[str, Any]:
    """Load and cache config.yaml (safe_load: no arbitrary object construction)."""
    with open(CONFIG_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_path(path: str | os.PathLike) -> Path:
    """Resolve a config path against the project root (absolute paths pass through)."""
    p = Path(path)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


CFG = load_config()

PROCESSED_DIR = resolve_path(CFG["paths"]["processed_data"])
RAW_DIR = resolve_path(CFG["paths"]["raw_data"])
MODEL_DIR = resolve_path(CFG["paths"]["model_dir"])
FAISS_DIR = resolve_path(CFG["paths"]["faiss_dir"])

SBERT_CFG = CFG["sbert"]
FAISS_CFG = CFG["faiss"]
API_CFG = CFG["api"]

SBERT_MODEL_PATH = resolve_path(SBERT_CFG["output_model_dir"])
FAISS_INDEX_PATH = FAISS_DIR / FAISS_CFG["index_filename"]
METADATA_DB_PATH = FAISS_DIR / FAISS_CFG["metadata_db"]
FEEDBACK_DB_PATH = resolve_path(API_CFG.get("feedback_db", "data/faiss/feedback.db"))


def ensure_data_dirs() -> None:
    """Create data directories. Called by pipeline scripts, never at import time."""
    for d in (PROCESSED_DIR, RAW_DIR, MODEL_DIR, FAISS_DIR):
        d.mkdir(parents=True, exist_ok=True)
