"""Reports: PDF reports for any earlier analysis, previously created reports, and other download formats."""
import streamlit as st

from src.reports.pipeline import report_for_history_entry
from src.reports.report_builder import ReportError
from src.reports.report_store import display_frame
from src.services.exports import dataframe_to_csv, entry_to_json, insight_to_markdown
from src.ui import state, theme
from src.ui.compat import show_table

theme.apply_page("Reports", "📄")
state.ensure_ready()
store, reports = state.history_store(), state.report_store()

st.title("Reports")
st.caption("A PDF report holds the question, executive summary, key figures, findings, tables, charts, "
           "recommendations, assumptions and limitations, built only from the computed results.")

options = store.reportable(limit=100)
st.subheader("Create a PDF report")
if options.empty:
    st.info("No analyses to turn into a report yet. Ask a question on the AI Analyst page first.")
else:
    show_table(options)
    entry_id = st.selectbox("Analysis", list(options["id"]), key="report-entry",
                            format_func=lambda i: f"#{i}  {options.loc[options['id'] == i, 'question'].iloc[0][:80]}")
    entry = store.get(entry_id)
    st.markdown(f"**Question:** {entry['question']}")
    if st.button("Create PDF report", key="report-create"):
        with st.spinner("Rebuilding the data and charts and writing the PDF (no new AI call)..."):
            try:
                sales, orders = state.orchestrator().data()
                pdf, name, _ = report_for_history_entry(entry, sales, orders, reports)
                st.session_state["reports-page-pdf"] = (pdf, name)
            except ReportError as exc:
                st.warning(str(exc))
            except Exception as exc:
                st.error(f"The PDF report could not be created: {exc}")
    if "reports-page-pdf" in st.session_state:
        pdf, name = st.session_state["reports-page-pdf"]
        st.download_button("Download the PDF report", pdf, file_name=name, mime="application/pdf", key="report-pdf-dl")

    with st.expander("Other formats for this analysis"):
        prev = store.result_preview(entry_id)
        c1, c2, c3 = st.columns(3)
        with c1:
            st.download_button("Analysis (Markdown)",
                               insight_to_markdown(entry["question"], entry["insight_markdown"], entry["sql"],
                                                   entry["insight_source"] or "", entry["created_at"]),
                               file_name=f"insightiq_report_{entry_id}.md", mime="text/markdown", key="report-md")
        with c2:
            if prev is not None:
                st.download_button("Data (CSV)", dataframe_to_csv(prev), file_name=f"insightiq_data_{entry_id}.csv",
                                   mime="text/csv", key="report-csv")
        with c3:
            st.download_button("Everything (JSON)", entry_to_json(entry), file_name=f"insightiq_{entry_id}.json",
                               mime="application/json", key="report-json")

st.divider()
st.subheader("Previous reports")
saved = reports.list(limit=50)
if saved.empty:
    st.info("No PDF reports have been created yet.")
else:
    st.caption(f"{reports.count()} report(s) saved (the newest 30 are kept).")
    show_table(display_frame(saved))
    rid = st.selectbox("Report", list(saved["id"]), key="saved-report",
                       format_func=lambda i: f"#{i}  {saved.loc[saved['id'] == i, 'question'].iloc[0][:80]}")
    rec = reports.get(rid)
    if rec:
        st.download_button("Download this report", rec["pdf"], file_name=rec["filename"], mime="application/pdf",
                           key="saved-dl")
        if st.button("Delete this report", key="saved-delete"):
            reports.delete(rid)
            st.rerun()
