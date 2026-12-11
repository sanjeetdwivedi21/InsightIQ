"""
src/ai/cache.py

Remembers answers that were already CHECKED, so asking the same thing again costs no AI call:
  "sql"      a question's SQL, saved only after it ran successfully
  "insight"  an insight, saved only after it passed verification
Cached insights are verified again before use. Off by default; switch on with LLM_CACHE=on.
Entries expire after 7 days and only the newest `max_rows` are kept. Lives in the app database.
"""
from __future__ import annotations

import hashlib
import os
import sqlite3
import time
from pathlib import Path

from config.settings import get_settings


class AnswerCache:
    def __init__(self, path: Path | str | None = None, ttl_seconds: float = 7 * 86400, max_rows: int = 500) -> None:
        self.path = Path(path) if path else Path(get_settings().app_db_path)
        self.ttl_seconds, self.max_rows = ttl_seconds, max_rows
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute("CREATE TABLE IF NOT EXISTS answer_cache (key TEXT PRIMARY KEY, kind TEXT NOT NULL, "
                         "created_at REAL NOT NULL, value TEXT NOT NULL)")

    @classmethod
    def from_env(cls) -> "AnswerCache | None":
        return cls() if os.getenv("LLM_CACHE", "off").strip().lower() == "on" else None

    @staticmethod
    def key(*parts: str) -> str:
        return hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path)

    def get(self, kind: str, key: str) -> str | None:
        with self._connect() as conn:
            row = conn.execute("SELECT value FROM answer_cache WHERE key = ? AND kind = ? AND created_at >= ?",
                               (key, kind, time.time() - self.ttl_seconds)).fetchone()
        return row[0] if row else None

    def put(self, kind: str, key: str, value: str) -> None:
        with self._connect() as conn:
            conn.execute("INSERT OR REPLACE INTO answer_cache (key, kind, created_at, value) VALUES (?,?,?,?)",
                         (key, kind, time.time(), value))
            conn.execute("DELETE FROM answer_cache WHERE key NOT IN "
                         "(SELECT key FROM answer_cache ORDER BY created_at DESC LIMIT ?)", (self.max_rows,))

    def count(self) -> int:
        with self._connect() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM answer_cache").fetchone()[0])

    def clear(self) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM answer_cache")