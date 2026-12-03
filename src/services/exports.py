"""
src/services/exports.py

Turns results into files people can download: CSV (spreadsheet-safe), Markdown and JSON.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import pandas as pd

from src.analytics.common import to_py

_FORMULA_STARTS = ("=", "+", "-", "@", "\t", "\r")


def _safe_cell(v):
    """Stop spreadsheet programs from running text like '=SUM(...)' as a formula (CSV injection).
    Real negative numbers are left alone; only TEXT that starts with a formula character is neutralised."""
    if isinstance(v, str) and v.startswith(_FORMULA_STARTS):
        return "'" + v
    return v


def dataframe_to_csv(df: pd.DataFrame) -> bytes:
    safe = df.copy()
    for col in safe.columns:
        if safe[col].dtype == object or pd.api.types.is_string_dtype(safe[col]):
            safe[col] = safe[col].map(_safe_cell)
    return safe.to_csv(index=False).encode("utf-8-sig")        # BOM so Excel shows ₹ and names correctly


def insight_to_markdown(question: str, insight_markdown: str, sql: str = "", source: str = "",
                        created_at: str = "") -> bytes:
    stamp = created_at or datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [f"# InsightIQ analysis", "", f"**Question:** {question}", f"**Generated:** {stamp}"]
    if source:
        lines.append(f"**Written by:** {'AI (numbers verified against the data)' if source == 'llm' else 'verified summary built directly from the data'}")
    lines += ["", insight_markdown]
    if sql:
        lines += ["", "## SQL used", "", "```sql", sql, "```"]
    return "\n".join(lines).encode("utf-8")


def entry_to_json(entry: dict) -> bytes:
    keep = {k: entry.get(k) for k in ("id", "created_at", "question", "route", "status", "sql", "row_count",
                                      "elapsed_seconds", "llm_calls", "insight_source", "insight")}
    return json.dumps(to_py(keep), indent=2, ensure_ascii=False).encode("utf-8")
