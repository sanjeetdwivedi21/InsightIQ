"""
src/reports/pipeline.py

The two ways a report is made:
  create_report(result, ...)        from a live analysis (the AI Analyst page)
  report_for_history_entry(entry,..) from an earlier question in the history. The data and charts are
                                    recomputed from the database (deterministic, read-only) and the stored
                                    insight text is reused, so NO new AI call is made.
"""
from __future__ import annotations

import re
from datetime import datetime, timezone

import pandas as pd

from src.ai.evidence import evidence_from_query, evidence_from_revenue_report
from src.ai.insight_generator import Insight
from src.analytics.common import AnalyticsError
from src.analytics.revenue_drop import investigate_revenue_change, resolve_month_from_text
from src.reports.report_builder import ReportData, ReportError, build_report_data
from src.reports.report_generator import generate_pdf
from src.reports.report_store import ReportStore, make_filename
from src.services.orchestrator import AnalysisResult
from src.sql.query_executor import QueryExecutionError, QueryTimeoutError, execute_query
from src.sql.sql_validator import SQLValidationError


def create_report(result: AnalysisResult, sales: pd.DataFrame, orders: pd.DataFrame, store: ReportStore | None = None,
                  history_id: int | None = None, generated_at: datetime | None = None) -> tuple[bytes, str, int | None]:
    """Build and (optionally) store the PDF. Returns (pdf bytes, file name, stored report id or None)."""
    when = generated_at or datetime.now(timezone.utc)
    data: ReportData = build_report_data(result, sales, orders, generated_at=when)
    pdf = generate_pdf(data)
    report_id = store.add(pdf, result.question, result.route, history_id, when) if store else None
    return pdf, make_filename(when), report_id


def result_from_history(entry: dict, sales: pd.DataFrame, orders: pd.DataFrame) -> AnalysisResult:
    """Recreate an AnalysisResult for a stored history entry without calling the AI."""
    if not entry or not entry.get("insight"):
        raise ReportError("That history entry has no analysis to turn into a report.")
    insight = Insight.from_dict(entry["insight"])
    question, sql = entry["question"], entry.get("sql") or ""
    base = dict(question=question, route=entry.get("route") or "", status="success", sql=sql, insight=insight,
                llm_calls=int(entry.get("llm_calls") or 0), elapsed_seconds=float(entry.get("elapsed_seconds") or 0.0))
    try:
        if entry.get("route") == "revenue_change":
            from src.visualization.investigation_charts import build_revenue_investigation_charts
            months = re.findall(r"'(\d{4}-\d{2})'", sql)
            if len(months) >= 2:
                prev, month = months[0], months[1]
            else:
                available = sorted(sales["order_month"].unique())
                month = resolve_month_from_text(question, available)
                prev = None
                if month is None:
                    raise ReportError("The month of this analysis could not be determined.")
            report = investigate_revenue_change(sales, orders, month, prev)
            df = execute_query(sql).dataframe if sql else None
            return AnalysisResult(report=report, dataframe=df, charts=build_revenue_investigation_charts(report, sales),
                                  evidence=evidence_from_revenue_report(report, question, sql), **base)
        from src.visualization.chart_generator import build_chart
        df = execute_query(sql).dataframe                         # validated again and run read-only
        return AnalysisResult(dataframe=df, charts=[build_chart(df, question)],
                              evidence=evidence_from_query(question, sql, df), **base)
    except (AnalyticsError, SQLValidationError, QueryExecutionError, QueryTimeoutError) as exc:
        raise ReportError(f"The data for this analysis could not be rebuilt: {exc}") from None


def report_for_history_entry(entry: dict, sales: pd.DataFrame, orders: pd.DataFrame, store: ReportStore | None = None,
                             generated_at: datetime | None = None) -> tuple[bytes, str, int | None]:
    result = result_from_history(entry, sales, orders)
    return create_report(result, sales, orders, store, history_id=entry.get("id"), generated_at=generated_at)
