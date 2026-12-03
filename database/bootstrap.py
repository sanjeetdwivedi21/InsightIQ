"""
database/bootstrap.py

Makes sure the business database exists. On your own computer you build it once with
`python -m database.setup_database`; on a hosted app (where the .db file is not in the repository)
this builds it automatically at start-up from the reproducible generator (a few seconds).
"""
from __future__ import annotations

import logging
import sqlite3
from pathlib import Path

from database.connection import _db_path
from database.generate_data import RAW_DIR, write_raw_files
from database.setup_database import TABLES, build_database

logger = logging.getLogger(__name__)


def database_is_ready(db_path: Path) -> bool:
    """True if the file exists and contains the business tables with data."""
    if not db_path.exists():
        return False
    try:
        conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
        try:
            return all(conn.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0] > 0 for t in TABLES)
        finally:
            conn.close()
    except sqlite3.Error:
        return False


def ensure_database(db_path: Path | None = None, raw_dir: Path | None = None) -> bool:
    """Build the database (and the CSV files, if missing) when it is not ready. Returns True if it built one."""
    db_path = Path(db_path) if db_path else _db_path()
    raw_dir = Path(raw_dir) if raw_dir else RAW_DIR
    if database_is_ready(db_path):
        return False
    logger.info("Business database not found; building it at %s", db_path)
    if not all((raw_dir / f"{t}.csv").exists() for t in TABLES):
        write_raw_files(raw_dir)
    build_database(db_path, raw_dir)
    return True
