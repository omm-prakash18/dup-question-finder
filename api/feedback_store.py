"""
api/feedback_store.py
─────────────────────────────────────────────────────────────────────────────
SQLite persistence for user relevance feedback (all queries parameterised).
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Optional

_SCHEMA = """
CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
    query TEXT NOT NULL,
    retrieved_question_id INTEGER NOT NULL,
    is_relevant INTEGER NOT NULL,
    user_rating INTEGER
)
"""


class FeedbackStore:
    def __init__(self, db_path: str | Path):
        self.db_path = str(db_path)
        self._initialised = False

    def _connect(self) -> sqlite3.Connection:
        if not self._initialised:
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        if not self._initialised:
            with conn:
                conn.execute(_SCHEMA)
            self._initialised = True
        return conn

    def init(self) -> None:
        self._connect().close()

    def add(self, query: str, retrieved_question_id: int, is_relevant: bool, user_rating: Optional[int]) -> int:
        conn = self._connect()
        try:
            with conn:
                cur = conn.execute(
                    "INSERT INTO feedback (query, retrieved_question_id, is_relevant, user_rating) VALUES (?, ?, ?, ?)",
                    (query, retrieved_question_id, int(is_relevant), user_rating),
                )
            return int(cur.lastrowid)
        finally:
            conn.close()
