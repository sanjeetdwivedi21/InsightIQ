"""
src/ai/number_check.py

Finds every number in a piece of text and checks that it appears in the evidence the AI was given.
This is how InsightIQ enforces "never invent numbers": the AI may only quote numbers that the SQL
and analytics layers produced.

Understands: ₹59.77 lakh, ₹1.5 Cr, ₹14,868, 5,78,000, 8.8%, 402, 1.5 (and ignores dates such as
2025-03, "March 2025" and list markers). Values are normalised to base units (rupees) and compared
by absolute value, allowing for rounding to the number of digits shown ("₹5.8 lakh" matches
₹5.78 lakh). It checks that a number EXISTS in the evidence, not that it is attached to the right
label, so it is a safety net and not a full fact-checker.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

SCALES = {"lakh": 1e5, "lakhs": 1e5, "crore": 1e7, "crores": 1e7, "cr": 1e7, "k": 1e3, "l": 1e5}

_NUM = re.compile(
    r"(?<![A-Za-z0-9_])(?P<cur>₹\s?)?"
    r"(?P<num>\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"(?:\s?(?P<unit>lakhs?\b|crores?\b|cr\b|%|percent\b|[LK]\b))?"
    r"(?![A-Za-z])", re.IGNORECASE)
_ISO_DATE = re.compile(r"\b\d{4}-(?:0[1-9]|1[0-2])(?:-\d{2})?\b")
_MONTH_YEAR = re.compile(r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?\s+(?:19|20)\d{2}\b",
                         re.IGNORECASE)
_LIST_MARKER = re.compile(r"(?m)^\s*\d+[.)]\s")
_YEAR = re.compile(r"^(?:19|20)\d{2}$")


@dataclass(frozen=True)
class NumberToken:
    text: str            # as written, e.g. "₹59.77 lakh"
    value: float         # normalised (rupees / percent points / plain count), always >= 0
    decimals: int        # digits after the decimal point as written
    unit: str            # "", "lakh", "crore", "k", "%"
    currency: bool
    is_year: bool = False

    @property
    def tolerance(self) -> float:
        scale = SCALES.get(self.unit, 1.0)
        return 0.5 * 10 ** (-self.decimals) * scale + 1e-9


def _mask(text: str) -> str:
    text = _ISO_DATE.sub(" ", text)
    text = _MONTH_YEAR.sub(" ", text)
    text = _LIST_MARKER.sub(" ", text)
    return text


def extract_numbers(text: str) -> list[NumberToken]:
    out: list[NumberToken] = []
    for m in _NUM.finditer(_mask(text or "")):
        raw = m.group("num")
        unit = (m.group("unit") or "").lower().strip()
        cur = bool(m.group("cur"))
        if unit in ("l", "k") and not cur:            # a bare "5K" or "5 L" is not an amount
            unit = ""
        if unit in ("percent",):
            unit = "%"
        scale = SCALES.get(unit, 1.0)
        decimals = len(raw.split(".")[1]) if "." in raw else 0
        value = float(raw.replace(",", "")) * scale
        out.append(NumberToken(m.group(0).strip(), value, decimals, unit, cur,
                               is_year=bool(_YEAR.match(raw)) and not unit and not cur))
    return out


def collect_numbers(obj) -> list[float]:
    """Every numeric leaf inside nested dicts/lists (used for raw table values)."""
    nums: list[float] = []
    if isinstance(obj, bool) or obj is None:
        return nums
    if isinstance(obj, (int, float)):
        if obj == obj and abs(obj) != float("inf"):
            nums.append(abs(float(obj)))
    elif isinstance(obj, dict):
        for v in obj.values():
            nums += collect_numbers(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            nums += collect_numbers(v)
    return nums


class AllowedNumbers:
    """The set of numbers the AI is allowed to quote."""

    def __init__(self, texts: list[str] | None = None, raw: list[float] | None = None) -> None:
        values: list[float] = []
        self.years: set[int] = set()
        for t in texts or []:
            for tok in extract_numbers(t):
                values.append(tok.value)
                if tok.is_year:
                    self.years.add(int(tok.value))
            for y in re.findall(r"\b((?:19|20)\d{2})\b", t or ""):          # years inside dates
                self.years.add(int(y))
        values += [abs(float(v)) for v in (raw or [])]
        self.values = sorted(set(values))

    def matches(self, tok: NumberToken) -> bool:
        if tok.is_year and int(tok.value) in self.years:
            return True
        tol = tok.tolerance
        # also accept the value expressed in another unit of the same number, e.g. percent vs plain
        return any(abs(v - tok.value) <= max(tol, 1e-9) for v in self.values)


def find_unverified(text: str, allowed: AllowedNumbers) -> list[str]:
    """Numbers written in `text` that are not backed by the evidence (as written, de-duplicated)."""
    bad: list[str] = []
    for tok in extract_numbers(text):
        if not allowed.matches(tok) and tok.text not in bad:
            bad.append(tok.text)
    return bad