"""
src/services/data_explorer.py

Read-only look at the database for the Data Explorer page: which tables exist, their columns and keys,
a preview of the rows and per-column statistics. Table names are checked against a fixed allow-list, so
nothing a user types can reach a SQL statement.
"""
from __future__ import annotations

import pandas as pd

from database.connection import get_read_only_connection
from src.sql.schema_provider import TABLE_ORDER
from src.sql.sql_validator import ALLOWED_TABLES

MAX_PREVIEW_ROWS = 500


def _check_table(name: str) -> str:
    if name not in ALLOWED_TABLES:
        raise ValueError(f"Unknown table '{name}'. Choose one of: {', '.join(sorted(ALLOWED_TABLES))}.")
    return name


def list_tables(conn=None) -> pd.DataFrame:
    own = conn is None
    conn = conn or get_read_only_connection()
    try:
        rows = []
        for name in TABLE_ORDER:
            cols = conn.execute(f"PRAGMA table_info('{_check_table(name)}')").fetchall()
            if not cols:
                continue
            rows.append({"table": name, "type": "view" if name == "vw_sales" else "table",
                         "rows": conn.execute(f'SELECT COUNT(*) FROM "{name}"').fetchone()[0],
                         "columns": len(cols)})
        return pd.DataFrame(rows, columns=["table", "type", "rows", "columns"])
    finally:
        if own:
            conn.close()


def table_schema(name: str, conn=None) -> pd.DataFrame:
    """Column name, type, NOT NULL, primary key and foreign-key target for one table."""
    _check_table(name)
    own = conn is None
    conn = conn or get_read_only_connection()
    try:
        cols = conn.execute(f"PRAGMA table_info('{name}')").fetchall()
        fks = {fk[3]: f"{fk[2]}.{fk[4]}" for fk in conn.execute(f"PRAGMA foreign_key_list('{name}')").fetchall()}
        return pd.DataFrame([{"column": c[1], "type": c[2] or "", "not_null": bool(c[3]), "primary_key": bool(c[5]),
                              "references": fks.get(c[1], "")} for c in cols],
                            columns=["column", "type", "not_null", "primary_key", "references"])
    finally:
        if own:
            conn.close()


def preview(name: str, limit: int = 50, conn=None) -> pd.DataFrame:
    _check_table(name)
    limit = max(1, min(int(limit), MAX_PREVIEW_ROWS))
    own = conn is None
    conn = conn or get_read_only_connection()
    try:
        return pd.read_sql_query(f'SELECT * FROM "{name}" LIMIT {limit}', conn)
    finally:
        if own:
            conn.close()


def column_stats(name: str, conn=None) -> pd.DataFrame:
    """Per column: type, non-null, null, distinct values, min, max and (for numbers) mean."""
    _check_table(name)
    own = conn is None
    conn = conn or get_read_only_connection()
    try:
        df = pd.read_sql_query(f'SELECT * FROM "{name}"', conn)
    finally:
        if own:
            conn.close()
    rows = []
    for col in df.columns:
        s = df[col]
        numeric = pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)
        rows.append({
            "column": col, "type": "number" if numeric else "text",
            "non_null": int(s.notna().sum()), "nulls": int(s.isna().sum()), "distinct": int(s.nunique()),
            "min": s.min() if len(s.dropna()) else None, "max": s.max() if len(s.dropna()) else None,
            "mean": float(s.mean()) if numeric and len(s.dropna()) else None})
    out = pd.DataFrame(rows)
    for c in ("min", "max"):
        out[c] = out[c].astype(object).map(lambda v: None if v is None or (isinstance(v, float) and pd.isna(v)) else
                                           (round(v, 2) if isinstance(v, float) else v))
    out["mean"] = out["mean"].round(2)
    return out
