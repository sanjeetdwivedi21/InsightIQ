"""
src/visualization/formatting.py

Colours, units and number formatting shared by every chart. Pure Python (no Plotly import),
so it is easy to test.

Colour choices are colour-blind safe (Okabe-Ito): increases are blue and decreases are
vermillion (not red/green).
"""
from __future__ import annotations

import math
import re

import pandas as pd

from src.analytics.common import fmt_money

COLORS = {
    "primary": "#0072B2",      # blue: current period / increases
    "previous": "#9CA3AF",     # grey: comparison period
    "negative": "#D55E00",     # vermillion: decreases
    "positive": "#0072B2",
    "text": "#1F2937",
    "muted": "#6B7280",
    "grid": "#E5E7EB",
    "axis": "#9CA3AF",
}
SERIES_COLORS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#F0E442", "#000000"]
FONT_FAMILY = "Inter, Segoe UI, Arial, sans-serif"

_PERCENT_WORDS = ("pct", "percent", "margin", "share", "rate", "growth")
_MONEY_WORDS = ("revenue", "profit", "sales", "amount", "cost", "price", "aov", "value", "spend",
                "income", "turnover")
_COUNT_WORDS = ("order", "count", "customer", "unit", "quantity", "qty", "number", "items", "days")
_WORD_MAP = {"aov": "AOV", "pct": "%", "mom": "MoM", "yoy": "YoY", "id": "ID", "avg": "Average"}


def infer_unit(column: str) -> str:
    """Guess how to format a column from its name: percent | money | count | number."""
    c = str(column).lower()
    if any(w in c for w in _PERCENT_WORDS):
        return "percent"
    if any(w in c for w in _MONEY_WORDS):
        return "money"
    if any(w in c for w in _COUNT_WORDS):
        return "count"
    return "number"


def prettify(column: str) -> str:
    """order_month -> 'Order month', mom_change_pct -> 'MoM change %'."""
    words = [_WORD_MAP.get(w, w) for w in str(column).split("_") if w]
    text = " ".join(words)
    return text[:1].upper() + text[1:] if text else str(column)


def axis_title(column: str, unit: str) -> str:
    base = prettify(column)
    return {"money": f"{base} (₹)", "percent": f"{base} (%)"}.get(unit, base)


def compact_money(v) -> str:
    """Short money for bar labels and heatmap cells: ₹59.8 L, ₹1.70 Cr, ₹5.2K."""
    if v is None or pd.isna(v):
        return ""
    sign = "-" if v < 0 else ""
    a = abs(float(v))
    if a >= 1e7:
        return f"{sign}₹{a / 1e7:.2f} Cr"
    if a >= 1e5:
        return f"{sign}₹{a / 1e5:.1f} L"
    if a >= 1e3:
        return f"{sign}₹{a / 1e3:.1f}K"
    return f"{sign}₹{a:,.0f}"


def axis_money(v) -> str:
    """Axis tick label: ₹0, ₹20 L, ₹1.5 Cr."""
    v = float(v)
    if v == 0:
        return "₹0"
    sign = "-" if v < 0 else ""
    a = abs(v)
    if a >= 1e7:
        return f"{sign}₹{round(a / 1e7, 2):g} Cr"
    if a >= 1e5:
        return f"{sign}₹{round(a / 1e5, 2):g} L"
    if a >= 1e3:
        return f"{sign}₹{round(a / 1e3, 2):g}K"
    return f"{sign}₹{round(a, 2):g}"


def format_value(v, unit: str) -> str:
    """Full-precision label for tooltips."""
    if v is None or pd.isna(v):
        return "n/a"
    v = float(v)
    if unit == "money":
        return fmt_money(v)
    if unit == "percent":
        return f"{v:.1f}%"
    if unit == "count":
        return f"{v:,.0f}" if abs(v - round(v)) < 1e-9 else f"{v:,.1f}"
    return f"{v:,.0f}" if abs(v - round(v)) < 1e-9 else f"{v:,.2f}"


def short_value(v, unit: str) -> str:
    """Compact label for bars and cells."""
    if v is None or pd.isna(v):
        return ""
    return compact_money(v) if unit == "money" else format_value(v, unit)


def kpi_money(v) -> str:
    """Short, readable money for KPI cards: ₹17.07 Cr, ₹59.77 L, ₹16,758."""
    if v is None or pd.isna(v):
        return "n/a"
    sign = "-" if v < 0 else ""
    a = abs(float(v))
    if a >= 1e7:
        return f"{sign}₹{a / 1e7:.2f} Cr"
    if a >= 1e5:
        return f"{sign}₹{a / 1e5:.2f} L"
    return f"{sign}₹{a:,.0f}"


def nice_step(raw: float) -> float:
    if raw <= 0:
        return 1.0
    mag = 10 ** math.floor(math.log10(raw))
    for m in (1, 2, 2.5, 5, 10):
        if m * mag >= raw:
            return m * mag
    return 10 * mag


def money_ticks(vmin: float, vmax: float, n: int = 5) -> tuple[list[float], list[str]]:
    """Round tick positions that always include zero, labelled in lakh/crore."""
    lo, hi = min(float(vmin), 0.0), max(float(vmax), 0.0)
    if hi == lo:
        hi = lo + 1.0
    step = nice_step((hi - lo) / n)
    start = math.floor(lo / step) * step
    count = int(math.ceil((hi - start) / step - 1e-9)) + 1
    vals = [round(start + i * step, 6) for i in range(count)]
    return vals, [axis_money(v) for v in vals]


def value_axis(unit: str, values, title: str, zero_based: bool = True) -> dict:
    """Layout settings for an axis that shows a measured value (bars always start at zero)."""
    nums = [float(v) for v in values if v is not None and not pd.isna(v)]
    axis = {"title": {"text": title}, "gridcolor": COLORS["grid"], "zeroline": True,
            "zerolinecolor": COLORS["axis"], "automargin": True}
    if zero_based:
        axis["rangemode"] = "tozero"
    if unit == "money" and nums:
        vals, texts = money_ticks(min(nums), max(nums))
        axis["tickvals"], axis["ticktext"] = vals, texts
    elif unit == "percent":
        axis["ticksuffix"] = "%"
    elif unit == "count":
        axis["tickformat"] = ","
    return axis


def make_title(text: str, limit: int = 90) -> str:
    """Turn a question into a chart title: 'Top 10 customers by revenue?' -> 'Top 10 customers by revenue'."""
    t = re.sub(r"\s+", " ", (text or "").strip()).rstrip("?.! ")
    t = t[:1].upper() + t[1:]
    return t if len(t) <= limit else t[: limit - 1].rstrip() + "…"
