"""
src/utils/logger.py

Safe logging. Anything that looks like a secret (API keys, bearer tokens, "api_key=...") is replaced with
[REDACTED] before it reaches a log line or an error message shown to a user.
"""
from __future__ import annotations

import logging
import re

_KEYS = [re.compile(p) for p in (r"nvapi-[A-Za-z0-9_\-]{8,}", r"sk-[A-Za-z0-9_\-]{12,}",
                                  r"(?i)bearer\s+[A-Za-z0-9._\-]{12,}", r"AKIA[0-9A-Z]{16}")]
_KEY_VALUE = re.compile(r"(?i)\b(api[_-]?key|secret|token|password)(\s*[=:]\s*)(['\"]?)[^\s'\",;]{6,}")


def redact(text) -> str:
    out = str(text)
    for pattern in _KEYS:
        out = pattern.sub("[REDACTED]", out)
    return _KEY_VALUE.sub(lambda m: f"{m.group(1)}{m.group(2)}[REDACTED]", out)


class RedactingFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.msg, record.args = redact(record.getMessage()), ()
        return True


def setup_logging(level: str = "INFO") -> None:
    """Idempotent: safe to call on every Streamlit rerun."""
    root = logging.getLogger()
    root.setLevel(level)
    if not root.handlers:
        logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for handler in root.handlers:
        if not any(isinstance(f, RedactingFilter) for f in handler.filters):
            handler.addFilter(RedactingFilter())