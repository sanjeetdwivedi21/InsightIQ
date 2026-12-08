"""
src/reports/report_builder.py

Collects everything a PDF report needs from one analysis result, using ONLY computed data:
the question, the (already verified) insight, key figures, tables and charts. No new analysis and no AI
call happens here, so nothing in the report can differ from what the dashboard showed.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

import pandas as pd

from src.analytics.common import fmt_pct
from src.reports.static_charts import figure_to_png
from src.services.dashboard_data import build_overview
from src.visualization.formatting import format_value, infer_unit, kpi_money, prettify

MAX_TABLE_ROWS = 20


class ReportError(Exception):
    """A report cannot be made from this result (for example, there is no insight)."""


@dataclass
class ReportData:
    question: str
    generated_at: datetime
    route: str
    insight: object                                   # Insight
    model_label: str = ""
    data_period: str = ""
    kpi_heading: str = ""
    kpis: list = field(default_factory=list)          # [{label, value, delta}]
    facts: list = field(default_factory=list)
    hypotheses: list = field(default_factory=list)
    definitions: list = field(default_factory=list)
    tables: list = field(default_factory=list)        # [{title, columns, rows, note}]
    charts: list = field(default_factory=list)        # [{title, png, caption}]
    sql: str = ""
    warnings: list = field(default_factory=list)

    @property
    def answer_by(self) -> str:
        return ("AI, with every number checked against the data" if self.insight.source == "llm"
                else "a summary built directly from the verified facts")


STANDARD_ASSUMPTIONS = [
    "All amounts are in Indian rupees (₹). 1 lakh = 100,000 and 1 crore (Cr) = 10,000,000.",
    "The data is a synthetic retail dataset generated for this project; it contains no real customers or businesses.",
    "Percent changes compare the figures for the months or groups shown. Associations in the data are not proof of cause.",
]


# --------------------------------------------------------------------------- formatting
def _cell(v, column: str, units: dict | None = None) -> str:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return ""
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        name = str(column).lower()
        if name == "id" or name.endswith("_id"):
            return str(int(v))
        return format_value(v, (units or {}).get(column) or infer_unit(column))
    return str(v)


def _frame_table(title: str, df: pd.DataFrame, rename: dict | None = None, note: str = "",
                 limit: int = MAX_TABLE_ROWS, units: dict | None = None) -> dict:
    """A table of plain strings. `units` says how to format a column when its name does not make it obvious."""
    rename = rename or {}
    shown = df.head(limit)
    rows = [[_cell(v, c, units) for c, v in zip(df.columns, rec)] for rec in shown.itertuples(index=False, name=None)]
    if len(df) > limit:
        note = (note + " " if note else "") + f"Showing the first {limit} of {len(df):,} rows."
    return {"title": title, "columns": [rename.get(c, prettify(c)) for c in df.columns], "rows": rows, "note": note}


# --------------------------------------------------------------------------- KPIs
def _revenue_change_kpis(report) -> tuple[str, list]:
    s = report.summary
    margin_delta = (None if s["margin_pct"] is None or s["prev_margin_pct"] is None
                    else s["margin_pct"] - s["prev_margin_pct"])
    prev = report.compare_to

    def d(pct):
        return f"{fmt_pct(pct)} vs {prev}" if pct is not None else ""

    kpis = [
        {"label": f"Revenue, {report.month}", "value": kpi_money(s["revenue"]), "delta": d(s["change_pct"])},
        {"label": "Profit", "value": kpi_money(s["profit"]), "delta": d(s["profit_change_pct"])},
        {"label": "Completed orders", "value": f"{s['orders']:,}", "delta": d(s["orders_change_pct"])},
        {"label": "Average order value", "value": kpi_money(s["aov"]), "delta": d(s["aov_change_pct"])},
        {"label": "Profit margin", "value": f"{s['margin_pct']:.1f}%" if s["margin_pct"] is not None else "n/a",
         "delta": f"{margin_delta:+.1f} points vs {prev}" if margin_delta is not None else ""},
    ]
    return f"Key figures for {report.month}, compared with {prev}", kpis


def _overall_kpis(sales: pd.DataFrame, orders: pd.DataFrame) -> tuple[str, list]:
    ov = build_overview(sales, orders)
    k, dl = ov.kpis, ov.deltas

    def d(key):
        return fmt_pct(dl[key]) if dl.get(key) is not None else ""

    kpis = [
        {"label": "Total revenue", "value": kpi_money(k["revenue"]), "delta": d("revenue")},
        {"label": "Total profit", "value": kpi_money(k["profit"]), "delta": d("profit")},
        {"label": "Completed orders", "value": f"{k['orders']:,}", "delta": d("orders")},
        {"label": "Customers who bought", "value": f"{k['customers']:,}", "delta": d("customers")},
        {"label": "Average order value", "value": kpi_money(k["aov"]), "delta": d("aov")},
    ]
    change = f" Change shown: {ov.delta_label}." if ov.delta_label else ""
    return (f"Business KPIs, {ov.start} to {ov.end}.{change}", kpis)


# --------------------------------------------------------------------------- tables
def _revenue_change_tables(report) -> list[dict]:
    out = []
    ct = report.category_table
    if len(ct):
        t = ct[["category", "prev_revenue", "revenue", "change", "pct_change", "share_of_decreases_pct"]].copy()
        out.append(_frame_table(
            f"Revenue by category: {report.compare_to} versus {report.month}", t,
            {"prev_revenue": f"{report.compare_to}", "revenue": f"{report.month}", "change": "Change",
             "pct_change": "Change %", "share_of_decreases_pct": "Share of all decreases"},
            units={"change": "money", "pct_change": "percent", "share_of_decreases_pct": "percent"},
            note="Changes add up exactly to the net change in revenue."))
    rt = report.region_table
    if len(rt):
        t = rt[["order_region", "prev_revenue", "revenue", "change", "pct_change"]].copy()
        out.append(_frame_table(f"Revenue by region: {report.compare_to} versus {report.month}", t,
                                {"order_region": "Region", "prev_revenue": f"{report.compare_to}",
                                 "revenue": f"{report.month}", "change": "Change", "pct_change": "Change %"},
                                units={"change": "money", "pct_change": "percent"}))
    rows = [{"group": k, "customers": v["customers"], "revenue_effect": v["revenue_effect"]}
            for k, v in report.customer_buckets.items() if v["customers"]]
    if rows:
        labels = {"lost": "Bought before, not now", "reduced": "Spent less", "new": "New this month",
                  "increased": "Spent more", "flat": "No change"}
        t = pd.DataFrame(rows)
        t["group"] = t["group"].map(labels)
        out.append(_frame_table("Customer groups", t, {"group": "Group", "customers": "Customers",
                                                        "revenue_effect": "Revenue effect"}))
    if report.decomposition:
        d = report.decomposition
        t = pd.DataFrame({"effect": ["Order volume", "Average order value", "Net change"],
                          "amount": [d["volume_effect"], d["aov_effect"], d["total_change"]]})
        out.append(_frame_table("Arithmetic split of the revenue change", t,
                                {"effect": "Effect", "amount": "Amount (₹)"},
                                note="An accounting split of the net change, not proof of cause."))
    return out


# --------------------------------------------------------------------------- main entry
def build_report_data(result, sales: pd.DataFrame, orders: pd.DataFrame,
                      generated_at: datetime | None = None) -> ReportData:
    """Everything the PDF needs, from one AnalysisResult (see services/orchestrator.py)."""
    if result is None or not getattr(result, "ok", False) or getattr(result, "insight", None) is None:
        raise ReportError("A report needs a successful analysis with an insight. Ask a question that returns data first.")
    insight = result.insight
    when = generated_at or datetime.now(timezone.utc)

    try:
        from config.settings import get_settings
        s = get_settings()
        model = f"{s.llm_provider} / {s.llm_model}"
    except Exception:
        model = ""
    months = sorted(sales["order_month"].unique()) if len(sales) else []
    data = ReportData(
        question=result.question, generated_at=when, route=result.route, insight=insight, model_label=model,
        data_period=f"{months[0]} to {months[-1]}" if months else "",
        sql=result.sql or "", definitions=list(result.evidence.definitions) if result.evidence else [])
    if result.evidence is not None:
        data.facts = [f["statement"] for f in result.evidence.facts]
        data.hypotheses = [h["statement"] for h in result.evidence.hypotheses]

    if result.route == "revenue_change" and result.report is not None:
        data.kpi_heading, data.kpis = _revenue_change_kpis(result.report)
        data.tables = _revenue_change_tables(result.report)
    else:
        data.kpi_heading, data.kpis = _overall_kpis(sales, orders)
        if result.dataframe is not None and len(result.dataframe):
            data.tables = [_frame_table("Query result", result.dataframe)]

    for c in result.charts or []:
        if c.figure is None:
            continue
        try:
            data.charts.append({"title": c.title, "png": figure_to_png(c.figure), "caption": c.description})
        except Exception as exc:                          # one broken chart must not stop the whole report
            data.warnings.append(f"The chart '{c.title}' could not be drawn: {exc}")
    return data
