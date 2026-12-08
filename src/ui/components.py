"""
src/ui/components.py

Reusable pieces of the interface: how one analysis result is displayed, KPI cards and the example questions.
"""
from __future__ import annotations

import pandas as pd
import streamlit as st

from src.analytics.common import fmt_pct
from src.reports.pipeline import create_report
from src.reports.report_builder import ReportError
from src.services.exports import dataframe_to_csv, insight_to_markdown
from src.ui import state
from src.ui.compat import show_plotly, show_table
from src.visualization.formatting import kpi_money

EXAMPLE_QUESTIONS = [
    "Why did revenue decrease in March?",
    "Which product category generated the highest revenue?",
    "Who are our top 10 customers by revenue?",
    "Show monthly revenue for 2025.",
    "What is the average order value by customer segment?",
    "Which region has the lowest sales?",
]

STATUS = {
    "success": ("✅", "Answered"), "empty": ("ℹ️", "No rows returned"),
    "needs_clarification": ("❓", "Needs a bit more detail"), "cannot_answer": ("🚫", "Can't be answered from this data"),
    "rejected": ("🛡️", "Blocked for safety"), "invalid_question": ("⚠️", "Please check the question"),
    "error": ("❌", "Something went wrong"),
}


def kpi_row(kpis: dict, deltas: dict, delta_label: str) -> None:
    """Five headline numbers with the latest month-over-month change."""
    cards = [("Total revenue", kpi_money(kpis["revenue"]), "revenue"),
             ("Total profit", kpi_money(kpis["profit"]), "profit"),
             ("Completed orders", f"{kpis['orders']:,}", "orders"),
             ("Customers who bought", f"{kpis['customers']:,}", "customers"),
             ("Average order value", kpi_money(kpis["aov"]), "aov")]
    help_text = f"Change in the latest month ({delta_label})" if delta_label else None
    for col, (label, value, key) in zip(st.columns(len(cards)), cards):
        with col:
            d = deltas.get(key)
            st.metric(label, value, delta=fmt_pct(d) if d is not None else None, help=help_text)


def render_charts(charts: list, key: str) -> None:
    if not charts:
        st.info("No chart for this result.")
        return
    for c in charts:
        if c.figure is None:
            st.info(f"{c.title}: {c.description}")
            continue
        show_plotly(c.figure, key=f"{key}-{c.id}")
        if c.description:
            st.caption(c.description)


def _answer_tab(result, key: str) -> None:
    ins = result.insight
    if ins is None:
        st.info("The query returned no rows, so there is nothing to explain.")
        return
    st.markdown(ins.to_markdown().replace("## ", "### "))
    if ins.source == "llm":
        st.caption("Written by AI. Every number in this answer was checked against the data.")
    else:
        why = f" ({ins.fallback_reason})" if ins.fallback_reason else ""
        st.caption("Summary built directly from the verified facts." + why)
    st.download_button("Download this analysis (Markdown)",
                       insight_to_markdown(result.question, ins.to_markdown(), result.sql, ins.source),
                       file_name="insightiq_analysis.md", mime="text/markdown", key=f"{key}-dl-md")
    _pdf_section(result, key)


def _pdf_section(result, key: str) -> None:
    """Create a PDF report for this analysis; the file stays downloadable across reruns."""
    session_key = f"{key}-pdf-bytes"
    if st.button("Create PDF report", key=f"{key}-pdf"):
        with st.spinner("Building the PDF report..."):
            try:
                sales, orders = state.orchestrator().data()
                pdf, name, _ = create_report(result, sales, orders, state.report_store())
                st.session_state[session_key] = (pdf, name)
            except ReportError as exc:
                st.warning(str(exc))
            except Exception as exc:                      # unexpected: tell the user, keep the page alive
                st.error(f"The PDF report could not be created: {exc}")
    if session_key in st.session_state:
        pdf, name = st.session_state[session_key]
        st.download_button("Download the PDF report", pdf, file_name=name, mime="application/pdf",
                           key=f"{key}-pdf-dl")
        st.caption("The report is also saved on the Reports page.")


def _data_tab(result, key: str) -> None:
    df = result.dataframe
    if df is None or df.empty:
        st.info("No rows.")
        return
    st.caption(f"{len(df):,} row(s)" + (" (cut at the row limit)" if result.outcome and result.outcome.truncated else ""))
    show_table(df.head(500))
    st.download_button("Download result (CSV)", dataframe_to_csv(df), file_name="insightiq_result.csv",
                       mime="text/csv", key=f"{key}-dl-csv")


def _sql_tab(result) -> None:
    if result.sql:
        st.code(result.sql, language="sql")
    o = result.outcome
    checks = pd.DataFrame([
        {"check": "Route", "value": "Python analytics + SQL" if result.route == "revenue_change" else "Question to SQL"},
        {"check": "Status", "value": result.status},
        {"check": "Rows returned", "value": 0 if result.dataframe is None else len(result.dataframe)},
        {"check": "SQL attempts", "value": o.attempts if o else 1},
        {"check": "Safety checks", "value": "SELECT only, read-only database, time and row limits"},
        {"check": "AI calls", "value": result.llm_calls},
        {"check": "Time (seconds)", "value": round(result.elapsed_seconds, 2)},
    ])
    show_table(checks)


def _findings_tab(result) -> None:
    pack = result.evidence
    if pack is None:
        st.info("No analytical findings for this result.")
        return
    st.markdown("**Facts computed from the data**")
    for f in pack.facts:
        st.markdown(f"- {f['statement']}")
    if pack.hypotheses:
        st.markdown("**Hypotheses (not confirmed)**")
        for h in pack.hypotheses:
            st.markdown(f"- {h['statement']}")
    if pack.limitations:
        st.markdown("**Limitations**")
        for x in pack.limitations:
            st.markdown(f"- {x}")
    v = result.insight.verification if result.insight else {}
    if v:
        with st.expander("How the AI's answer was checked"):
            st.write(f"Passed verification: {v.get('passed')} | AI attempts: {v.get('attempts')} | "
                     f"Answer shown: {'AI-written' if result.insight.source == 'llm' else 'verified summary'}")
            for issue in v.get("issues", []):
                st.warning(issue)
            if v.get("rejected_reply"):
                st.code(v["rejected_reply"], language="json")


def render_result(result, key: str) -> None:
    """Show one AnalysisResult: status line, then Answer / Charts / Data / SQL and checks / Findings."""
    icon, label = STATUS.get(result.status, ("•", result.status))
    st.caption(f"{icon} {label} · {result.elapsed_seconds:.1f}s · {result.llm_calls} AI call(s) · "
               f"route: {result.route or '-'}")
    if result.message:
        (st.info if result.ok else st.warning)(result.message)
    for w in result.warnings:
        st.warning(w)
    if not result.ok:
        if result.sql:
            with st.expander("SQL"):
                st.code(result.sql, language="sql")
        return
    tabs = st.tabs(["Answer", "Charts", "Data", "SQL and checks", "Findings"])
    with tabs[0]:
        _answer_tab(result, key)
    with tabs[1]:
        render_charts(result.charts, key)
    with tabs[2]:
        _data_tab(result, key)
    with tabs[3]:
        _sql_tab(result)
    with tabs[4]:
        _findings_tab(result)
