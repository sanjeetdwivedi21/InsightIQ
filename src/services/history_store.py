"""
src/services/history_store.py

Remembers every question in a small SQLite file (the APP database, separate from the read-only business
database): the question, route, status, SQL, timing, a preview of the result and the insight text.
Uses parameterised queries only, and keeps at most `max_rows` entries so it cannot grow without limit.
"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from config.settings import get_settings
from src.analytics.common import to_py

PREVIEW_ROWS = 50
MAX_PREVIEW_CHARS = 100_000

_SCHEMA = """
CREATE TABLE IF NOT EXISTS query_history (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at       TEXT NOT NULL,
    question         TEXT NOT NULL,
    route            TEXT,
    status           TEXT NOT NULL,
    message          TEXT,
    sql              TEXT,
    row_count        INTEGER,
    elapsed_seconds  REAL,
    llm_calls        INTEGER,
    insight_source   TEXT,
    insight_verified INTEGER,
    insight_markdown TEXT,
    insight_json     TEXT,
    result_json      TEXT,
    warnings_json    TEXT
)"""
LIST_COLUMNS = ["id", "created_at", "question", "route", "status", "row_count", "elapsed_seconds", "llm_calls",
                "insight_source"]


class HistoryStore:
    def __init__(self, path: Path | str | None = None, max_rows: int = 1000) -> None:
        self.path = Path(path) if path else Path(get_settings().app_db_path)
        self.max_rows = max_rows
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute(_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        return conn

    # ------------------------------------------------------------------ write
    def add(self, result) -> int:
        """Store one AnalysisResult; returns its id."""
        df = result.dataframe
        preview = ""
        if df is not None and len(df):
            preview = json.dumps({"columns": [str(c) for c in df.columns],
                                  "rows": to_py(df.head(PREVIEW_ROWS)), "total_rows": int(len(df))}, default=str)
            if len(preview) > MAX_PREVIEW_CHARS:
                preview = json.dumps({"columns": [str(c) for c in df.columns], "rows": to_py(df.head(10)),
                                      "total_rows": int(len(df))}, default=str)
        ins = result.insight
        row = (datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"), result.question, result.route,
               result.status, result.message or "", result.sql or "", int(len(df)) if df is not None else 0,
               float(result.elapsed_seconds or 0.0), int(result.llm_calls or 0),
               ins.source if ins else None, int(bool(ins.verification.get("passed"))) if ins else None,
               ins.to_markdown() if ins else None, json.dumps(ins.to_dict(), default=str) if ins else None,
               preview or None, json.dumps(list(result.warnings or [])))
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO query_history (created_at, question, route, status, message, sql, row_count, "
                "elapsed_seconds, llm_calls, insight_source, insight_verified, insight_markdown, insight_json, "
                "result_json, warnings_json) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", row)
            new_id = cur.lastrowid
            conn.execute("DELETE FROM query_history WHERE id NOT IN "
                         "(SELECT id FROM query_history ORDER BY id DESC LIMIT ?)", (self.max_rows,))
        return int(new_id)

    def clear(self) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM query_history")

    # ------------------------------------------------------------------ read
    def count(self) -> int:
        with self._connect() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM query_history").fetchone()[0])

    def list(self, limit: int = 200, status: str | None = None, search: str | None = None) -> pd.DataFrame:
        sql, params = f"SELECT {', '.join(LIST_COLUMNS)} FROM query_history", []
        where = []
        if status:
            where.append("status = ?")
            params.append(status)
        if search:
            where.append("question LIKE ?")
            params.append(f"%{search}%")
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY id DESC LIMIT ?"
        params.append(int(limit))
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return pd.DataFrame([dict(r) for r in rows], columns=LIST_COLUMNS)

    def get(self, entry_id: int) -> dict | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM query_history WHERE id = ?", (int(entry_id),)).fetchone()
        if row is None:
            return None
        d = dict(row)
        d["warnings"] = json.loads(d.pop("warnings_json") or "[]")
        d["insight"] = json.loads(d["insight_json"]) if d.get("insight_json") else None
        return d

    def result_preview(self, entry_id: int) -> pd.DataFrame | None:
        entry = self.get(entry_id)
        if not entry or not entry.get("result_json"):
            return None
        data = json.loads(entry["result_json"])
        return pd.DataFrame(data["rows"], columns=data["columns"])

    def reportable(self, limit: int = 100) -> pd.DataFrame:
        """Successful analyses that have an insight (what the Reports page can export)."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, created_at, question, route, insight_source FROM query_history "
                "WHERE status = 'success' AND insight_markdown IS NOT NULL ORDER BY id DESC LIMIT ?",
                (int(limit),)).fetchall()
        return pd.DataFrame([dict(r) for r in rows], columns=["id", "created_at", "question", "route", "insight_source"])


DISPLAY_NAMES = {"id": "#", "created_at": "Time (UTC)", "question": "Question", "route": "Route", "status": "Status",
                 "row_count": "Rows", "elapsed_seconds": "Seconds", "llm_calls": "AI calls",
                 "insight_source": "Answer by"}


def display_frame(df: pd.DataFrame) -> pd.DataFrame:
    """The history list as people should read it: readable headings, seconds rounded to one decimal,
    'llm' shown as 'AI' and 'template' as 'verified summary'."""
    out = df.rename(columns=DISPLAY_NAMES).copy()
    if "Seconds" in out:
        out["Seconds"] = out["Seconds"].astype(float).round(1)
    if "Answer by" in out:
        out["Answer by"] = out["Answer by"].map({"llm": "AI", "template": "verified summary"}).fillna("")
    return out
