"""
src/services/orchestrator.py

The single entry point the dashboard will call:  Orchestrator().ask("Why did revenue decrease in March?")

Two routes:
  revenue_change  "why did revenue drop/rise in <month>"  -> Python analytics investigation
                  (+ a read-only SQL query showing the two months) + 8 charts + insight
  sql             everything else -> question -> SQL -> validate -> execute -> auto chart + insight

The pipeline never lets the AI see anything except the evidence pack built from computed results.

Try it:   python -m src.services.orchestrator "Why did revenue decrease in March?"
"""
from __future__ import annotations

import argparse
import logging
import time
from dataclasses import dataclass, field

import pandas as pd

from src.ai.evidence import evidence_from_query, evidence_from_revenue_report
from src.ai.insight_generator import Insight, InsightGenerator
from src.analytics.common import AnalyticsError
from src.analytics.data_access import load_orders, load_sales
from src.analytics.revenue_drop import investigate_revenue_change, is_revenue_change_question, resolve_month_from_text
from src.models import QueryOutcome
from src.services.nl2sql import NL2SQLEngine, clean_question
from src.sql.query_executor import QueryExecutionError, QueryTimeoutError, execute_query
from src.sql.sql_validator import SQLValidationError

logger = logging.getLogger(__name__)

REVENUE_COMPARISON_SQL = (
    "SELECT order_month, ROUND(SUM(revenue), 2) AS revenue, COUNT(DISTINCT order_id) AS orders, "
    "ROUND(SUM(revenue) * 1.0 / COUNT(DISTINCT order_id), 2) AS average_order_value "
    "FROM vw_sales WHERE order_month IN ('{prev}', '{month}') GROUP BY order_month ORDER BY order_month")


@dataclass
class AnalysisResult:
    question: str
    route: str = ""                  # revenue_change | sql
    # success | empty | needs_clarification | cannot_answer | rejected | invalid_question | error
    status: str = "success"
    message: str = ""
    sql: str = ""
    dataframe: pd.DataFrame | None = None
    outcome: QueryOutcome | None = None
    report: object | None = None     # RevenueChangeReport for the revenue_change route
    charts: list = field(default_factory=list)
    insight: Insight | None = None
    llm_calls: int = 0
    warnings: list = field(default_factory=list)
    elapsed_seconds: float = 0.0
    evidence: object | None = None   # EvidencePack the AI was given (shown in the "Findings" tab)

    @property
    def ok(self) -> bool:
        return self.status in ("success", "empty")


@dataclass
class Conversation:
    """Keeps earlier turns so follow-up questions ('and in 2025?') can use the previous SQL."""
    turns: list = field(default_factory=list)

    def history(self) -> list[tuple[str, str]]:
        return [(t.question, t.sql) for t in self.turns[-3:] if t.route == "sql" and t.sql and t.ok]

    def add(self, result: AnalysisResult) -> None:
        self.turns.append(result)


class Orchestrator:
    def __init__(self, engine: NL2SQLEngine | None = None, insights: InsightGenerator | None = None,
                 data_loader=None) -> None:
        self.engine = engine or NL2SQLEngine()
        self.insights = insights or InsightGenerator()
        self._loader = data_loader or (lambda: (load_sales(), load_orders()))
        self._data = None

    def data(self):
        if self._data is None:
            self._data = self._loader()
        return self._data

    def refresh(self) -> None:
        self._data = None

    # ------------------------------------------------------------------ public
    def ask(self, question: str, conversation: Conversation | None = None) -> AnalysisResult:
        question = clean_question(question)
        if not question:
            return AnalysisResult(question, status="invalid_question", message="Please type a question.")
        history = conversation.history() if conversation else None
        started = time.perf_counter()
        if is_revenue_change_question(question):
            result = self._revenue_change(question)
        else:
            result = self._sql(question, history)
        result.elapsed_seconds = time.perf_counter() - started
        if conversation is not None:
            conversation.add(result)
        logger.info("question=%r route=%s status=%s llm_calls=%d", question[:80], result.route, result.status,
                    result.llm_calls)
        return result

    # ------------------------------------------------------------------ revenue-change route
    def _revenue_change(self, question: str) -> AnalysisResult:
        res = AnalysisResult(question, route="revenue_change")
        try:
            sales, orders = self.data()
        except Exception as exc:                       # database missing, etc.
            res.status, res.message = "error", f"The data could not be loaded: {exc}"
            return res
        months = sorted(sales["order_month"].unique())
        month = resolve_month_from_text(question, months)
        if month is None:
            res.status = "needs_clarification"
            res.message = f"Which month do you mean? The data covers {months[0]} to {months[-1]}."
            return res
        try:
            report = investigate_revenue_change(sales, orders, month)
        except AnalyticsError as exc:
            res.status, res.message = "error", str(exc)
            return res
        res.report = report
        res.sql = REVENUE_COMPARISON_SQL.format(prev=report.compare_to, month=report.month)
        try:
            run = execute_query(res.sql)
            res.dataframe = run.dataframe
        except (SQLValidationError, QueryExecutionError, QueryTimeoutError) as exc:
            res.warnings.append(f"The comparison query could not be run: {exc}")
        try:
            from src.visualization.investigation_charts import build_revenue_investigation_charts
            res.charts = build_revenue_investigation_charts(report, sales)
        except Exception as exc:                       # a chart problem must not hide the analysis
            logger.exception("chart building failed")
            res.warnings.append(f"Charts could not be built: {exc}")
        pack = evidence_from_revenue_report(report, question, res.sql)
        res.evidence = pack
        res.insight = self.insights.generate(pack)
        res.llm_calls = res.insight.verification.get("llm_calls", 0)
        return res

    # ------------------------------------------------------------------ SQL route
    def _sql(self, question: str, history) -> AnalysisResult:
        res = AnalysisResult(question, route="sql")
        outcome = self.engine.ask(question, history)
        res.outcome, res.sql, res.llm_calls = outcome, outcome.sql, outcome.llm_calls
        if not outcome.ok:
            res.status, res.message = outcome.status, outcome.message
            return res
        res.dataframe = outcome.dataframe
        res.status, res.message = outcome.status, outcome.message
        if outcome.row_count == 0:
            return res
        try:
            from src.visualization.chart_generator import build_chart
            res.charts = [build_chart(outcome.dataframe, question)]
        except Exception as exc:
            logger.exception("chart building failed")
            res.warnings.append(f"The chart could not be built: {exc}")
        if outcome.truncated:
            res.warnings.append("The result was cut at the row limit, so totals may be incomplete.")
        pack = evidence_from_query(question, outcome.sql, outcome.dataframe)
        res.evidence = pack
        res.insight = self.insights.generate(pack)
        res.llm_calls += res.insight.verification.get("llm_calls", 0)
        return res


# --------------------------------------------------------------------------- command line
def main() -> int:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="Ask InsightIQ a business question")
    parser.add_argument("question", nargs="+", help="your question in plain English")
    args = parser.parse_args()
    result = Orchestrator().ask(" ".join(args.question))

    print(f"Route: {result.route or '-'} | Status: {result.status} | LLM calls: {result.llm_calls}")
    if result.message:
        print(f"Message: {result.message}")
    if result.sql:
        print(f"\nSQL:\n{result.sql}")
    if result.charts:
        print("\nCharts: " + ", ".join(f"{c.id} ({c.kind})" for c in result.charts))
    for w in result.warnings:
        print(f"Warning: {w}")
    if result.insight:
        ins = result.insight
        v = ins.verification
        print(f"\nInsight source: {ins.source} | verified: {v.get('passed')} | AI attempts: {v.get('attempts')}")
        if ins.fallback_reason:
            print(f"Fallback reason: {ins.fallback_reason}")
        for issue in v.get("issues", []):
            print(f"  AI problem: {issue}")
        print("\n" + ins.to_markdown())
    return 0 if result.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
