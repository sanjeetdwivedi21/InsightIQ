"""
src/visualization/chart_selector.py

Decides WHICH chart suits a question and a result table. Pure Pandas/regex (no Plotly), so the
choices are easy to test.

Rules (first match wins):
  one row                          -> KPI card(s)
  time column + measure            -> line (grouped lines for a small category column;
                                       heatmap for a medium one; bars if only 2-3 time points)
  two category columns + measure   -> heatmap
  category + measure               -> donut (composition questions, 2-6 positive parts that are
                                       not averages/rates), vertical bars (few short labels),
                                       otherwise horizontal bars (rankings, many/long labels)
  two numeric columns, no category -> scatter
  anything else                    -> table (no chart is better than a misleading chart)

Safeguards: no donut for negatives or averages, never two axes for different units, capped bar
counts, duplicate labels are not silently summed.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import pandas as pd

from src.visualization.formatting import infer_unit, make_title, prettify

_ISO_TIME = re.compile(r"^\d{4}-(0[1-9]|1[0-2])(-\d{2})?$")
_COMPOSITION = re.compile(r"\b(share|breakdown|proportion|composition|split|contribut\w*|mix|distribution|"
                          r"percentage of|portion|make up|made up)\b", re.I)
_RANKING = re.compile(r"\b(top|bottom|highest|lowest|best|worst|rank\w*|most|least|largest|smallest|biggest)\b", re.I)
_RELATION = re.compile(r"\b(relationship|correlat\w*|versus|vs\.?|against|related)\b", re.I)
_AVERAGE_LIKE = re.compile(r"(aov|avg|average|mean|rate|margin|ratio|per_|_per|growth|change)", re.I)

MAX_BARS = 20
MAX_CATEGORIES_FOR_VERTICAL = 7
MAX_LABEL_LENGTH = 14
MAX_GROUP_LINES = 8
MAX_HEATMAP_SIDE = 15


@dataclass
class ChartSpec:
    kind: str                                   # kpi | line | bar | hbar | donut | heatmap | scatter | table
    x: str | None = None
    y: list[str] = field(default_factory=list)
    color: str | None = None                    # grouping column for multi-line charts
    title: str = ""
    reason: str = ""
    notes: list[str] = field(default_factory=list)


def classify_columns(df: pd.DataFrame) -> dict[str, str]:
    """column -> 'time' | 'numeric' | 'category'. ID columns count as categories, not measures."""
    kinds: dict[str, str] = {}
    for col in df.columns:
        s = df[col]
        name = str(col).lower()
        if pd.api.types.is_datetime64_any_dtype(s):
            kinds[col] = "time"
        elif pd.api.types.is_bool_dtype(s):
            kinds[col] = "category"
        elif pd.api.types.is_numeric_dtype(s):
            if name == "id" or name.endswith("_id"):
                kinds[col] = "category"
            elif name == "year" and s.dropna().between(1900, 2100).all() and len(s.dropna()):
                kinds[col] = "time"
            else:
                kinds[col] = "numeric"
        else:
            vals = s.dropna().astype(str)
            if len(vals) and vals.str.match(_ISO_TIME).mean() >= 0.9:
                kinds[col] = "time"
            else:
                kinds[col] = "category"
    return kinds


def _pie_ok(series: pd.Series) -> bool:
    v = pd.to_numeric(series, errors="coerce").dropna()
    return len(v) > 0 and (v >= 0).all() and v.sum() > 0


def select_chart(question: str, df: pd.DataFrame) -> ChartSpec:
    if df is None or df.empty or df.shape[1] == 0:
        return ChartSpec("table", reason="There is no data to chart.")
    kinds = classify_columns(df)
    times = [c for c, k in kinds.items() if k == "time"]
    cats = [c for c, k in kinds.items() if k == "category"]
    nums = [c for c, k in kinds.items() if k == "numeric"]
    nums.sort(key=lambda c: 0 if infer_unit(c) == "money" else 1)        # stable: money measures first
    q = question or ""
    n = len(df)
    notes: list[str] = []

    if not nums:
        return ChartSpec("table", reason="There is no numeric column to plot.")

    def spec(kind, x=None, y=None, color=None, reason="", extra_notes=None) -> ChartSpec:
        y = y or []
        title = make_title(q) if q.strip() else _auto_title(kind, x, y, color)
        return ChartSpec(kind, x=x, y=y, color=color, title=title, reason=reason,
                         notes=notes + (extra_notes or []))

    def same_unit_measures(limit: int = 3) -> list[str]:
        unit = infer_unit(nums[0])
        same = [c for c in nums if infer_unit(c) == unit][:limit]
        dropped = [c for c in nums if c not in same]
        if dropped:
            notes.append(f"Only {', '.join(prettify(c) for c in same)} shown on the chart; "
                         f"{', '.join(prettify(c) for c in dropped)} use a different unit (see the table).")
        return same

    # --- a single row: KPI cards
    if n == 1:
        label = (cats + times)[0] if (cats or times) else None
        return spec("kpi", x=label, y=nums[:4], reason="A single row is best shown as a KPI card.")

    # --- over time
    if times:
        t = times[0]
        npts = df[t].nunique()
        groups = [c for c in cats if 2 <= df[c].nunique()]
        if npts < 2:
            return spec("bar", x=cats[0], y=same_unit_measures(), reason="Only one time point; comparing categories instead.") \
                if cats else spec("kpi", x=t, y=nums[:4], reason="Only one time point.")
        if groups:
            g = groups[0]
            k = df[g].nunique()
            if k <= MAX_GROUP_LINES:
                if df.duplicated([t, g]).any():
                    return ChartSpec("table", reason=f"Several rows share the same {prettify(t)} and {prettify(g)}.")
                return spec("line", x=t, y=[nums[0]], color=g,
                            reason=f"A trend over time split into {k} groups: one line per {prettify(g)}.")
            if k <= MAX_HEATMAP_SIDE and npts <= 36 and not df.duplicated([t, g]).any():
                return spec("heatmap", x=t, y=[nums[0]], color=g,
                            reason=f"{k} groups over time are too many lines; a heatmap keeps it readable.")
            return ChartSpec("table", reason=f"Too many groups ({k}) to chart over time.")
        if cats:      # categories exist but are all single-valued; ignore them
            pass
        if df.duplicated([t]).any():
            return ChartSpec("table", reason=f"Several rows share the same {prettify(t)}.")
        measures = same_unit_measures()
        if npts <= 3:
            return spec("bar", x=t, y=measures, reason="Only a few time points: bars compare them more honestly than a line.")
        return spec("line", x=t, y=measures, reason="A measure over time is best shown as a line.")

    # --- a category that is different on every row (customer_id, product_name) labels the rows;
    #     the other columns only describe each row, so it is not a matrix
    row_labels = [c for c in cats if df[c].nunique() == n]
    if row_labels:
        cats = [row_labels[0]]

    # --- two category columns forming a real grid: matrix
    usable = [c for c in cats if df[c].nunique() <= MAX_HEATMAP_SIDE]
    if len(cats) >= 2 and len(usable) >= 2 and n >= 4:
        a, b = usable[0], usable[1]
        cells = df[a].nunique() * df[b].nunique()
        if not df.duplicated([a, b]).any() and n / cells >= 0.5:
            return spec("heatmap", x=b, y=[nums[0]], color=a,
                        reason=f"Two categories ({prettify(a)} and {prettify(b)}) form a matrix: a heatmap.")

    # --- one category
    if cats:
        c = cats[0]
        k = df[c].nunique()
        if df[c].duplicated().any():
            return ChartSpec("table", reason=f"The labels in {prettify(c)} repeat, so the values cannot be charted per label.")
        if _RELATION.search(q) and len(nums) >= 2:
            return spec("scatter", x=nums[0], y=[nums[1]], color=c,
                        reason="The question compares two measures: a scatter plot shows the relationship.")
        measures = same_unit_measures()
        m0 = measures[0]
        if (_COMPOSITION.search(q) and len(measures) == 1 and 2 <= k <= 6 and _pie_ok(df[m0])
                and not _AVERAGE_LIKE.search(str(m0))):
            return spec("donut", x=c, y=[m0], reason=f"Parts of a whole across {k} categories: a donut chart.")
        long_labels = df[c].astype(str).str.len().max() > MAX_LABEL_LENGTH
        if k <= MAX_CATEGORIES_FOR_VERTICAL and not long_labels and not _RANKING.search(q):
            return spec("bar", x=c, y=measures, reason=f"A few categories compared by {prettify(m0)}: vertical bars.")
        if len(measures) > 1:
            notes.append(f"Only {prettify(m0)} is charted; the other measures are in the table.")
        if k > MAX_BARS:
            notes.append(f"Showing the top {MAX_BARS} of {k}.")
        return spec("hbar", x=c, y=[m0], reason="A ranking or many/long labels: horizontal bars sorted by value.")

    # --- numbers only
    if len(nums) == 2 and n >= 3:
        return spec("scatter", x=nums[0], y=[nums[1]], reason="Two numeric columns: a scatter plot.")
    return ChartSpec("table", reason="The result has no clear category, time or pair of numbers to chart.")


def _auto_title(kind: str, x, y, color) -> str:
    m = prettify(y[0]) if y else "Value"
    low = lambda c: prettify(c).lower()                       # noqa: E731
    if kind == "line":
        return f"{m} over time" + (f" by {low(color)}" if color else "")
    if kind == "heatmap":
        return f"{m} by {low(color)} and {low(x)}"
    if kind == "scatter":
        return f"{m} vs {low(x)}" if y else "Relationship"
    if kind == "kpi":
        return m
    return f"{m} by {low(x)}" if x else m