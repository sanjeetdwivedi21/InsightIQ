"""
src/reports/report_store.py

Keeps the PDF reports that were created, so the Reports page can list and re-download them. They live in the
APP database (not the read-only business database) as small BLOBs, and only the newest `max_reports` are kept.
"""
from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from config.settings import get_settings

_SCHEMA = """
CREATE TABLE IF NOT EXISTS reports (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at  TEXT NOT NULL,
    history_id  INTEGER,
    question    TEXT NOT NULL,
    route       TEXT,
    filename    TEXT NOT NULL,
    size_bytes  INTEGER NOT NULL,
    pdf         BLOB NOT NULL
)"""
LIST_COLUMNS = ["id", "created_at", "question", "route", "size_kb", "filename"]


def make_filename(generated_at: datetime) -> str:
    return f"insightiq_report_{generated_at:%Y%m%d_%H%M%S}.pdf"


class ReportStore:
    def __init__(self, path: Path | str | None = None, max_reports: int = 30) -> None:
        self.path = Path(path) if path else Path(get_settings().app_db_path)
        self.max_reports = max_reports
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute(_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        return conn

    def add(self, pdf: bytes, question: str, route: str = "", history_id: int | None = None,
            generated_at: datetime | None = None) -> int:
        when = generated_at or datetime.now(timezone.utc)
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO reports (created_at, history_id, question, route, filename, size_bytes, pdf) "
                "VALUES (?,?,?,?,?,?,?)",
                (when.strftime("%Y-%m-%d %H:%M:%S"), history_id, question, route, make_filename(when), len(pdf), pdf))
            new_id = cur.lastrowid
            conn.execute("DELETE FROM reports WHERE id NOT IN (SELECT id FROM reports ORDER BY id DESC LIMIT ?)",
                         (self.max_reports,))
        return int(new_id)

    def list(self, limit: int = 100) -> pd.DataFrame:
        with self._connect() as conn:
            rows = conn.execute("SELECT id, created_at, question, route, filename, size_bytes FROM reports "
                                "ORDER BY id DESC LIMIT ?", (int(limit),)).fetchall()
        df = pd.DataFrame([dict(r) for r in rows],
                          columns=["id", "created_at", "question", "route", "filename", "size_bytes"])
        df["size_kb"] = (df["size_bytes"] / 1024).round(0).astype(int)
        return df[LIST_COLUMNS]

    def get(self, report_id: int) -> dict | None:
        with self._connect() as conn:
            row = conn.execute("SELECT id, created_at, question, route, filename, size_bytes, pdf FROM reports "
                               "WHERE id = ?", (int(report_id),)).fetchone()
        return dict(row) if row else None

    def count(self) -> int:
        with self._connect() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM reports").fetchone()[0])

    def delete(self, report_id: int) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM reports WHERE id = ?", (int(report_id),))


def display_frame(df: pd.DataFrame) -> pd.DataFrame:
    """The report list as people should read it."""
    out = df.rename(columns={"id": "#", "created_at": "Time (UTC)", "question": "Question", "route": "Type",
                             "size_kb": "Size (KB)", "filename": "File"}).copy()
    out["Type"] = out["Type"].map({"revenue_change": "Revenue investigation", "sql": "Question to SQL"}).fillna("")
    return out
