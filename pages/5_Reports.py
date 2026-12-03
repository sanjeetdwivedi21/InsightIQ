"""Reports: export an earlier analysis as Markdown, CSV or JSON."""
import streamlit as st

from src.services.exports import dataframe_to_csv, entry_to_json, insight_to_markdown
from src.ui import state, theme
from src.ui.compat import show_table

theme.apply_page("Reports", "📄")
state.ensure_ready()
store = state.history_store()

st.title("Reports")
st.caption("Pick an earlier analysis and download it. PDF reports are added in the next phase.")

options = store.reportable(limit=100)
if options.empty:
    st.info("No analyses to export yet. Ask a question on the AI Analyst page first.")
    st.stop()

show_table(options)
entry_id = st.selectbox("Analysis to export", list(options["id"]), key="report-entry",
                        format_func=lambda i: f"#{i}  {options.loc[options['id'] == i, 'question'].iloc[0][:80]}")
entry = store.get(entry_id)
st.markdown(f"**Question:** {entry['question']}")
st.markdown(entry["insight_markdown"].replace("## ", "### "))

c1, c2, c3 = st.columns(3)
with c1:
    st.download_button("Download analysis (Markdown)",
                       insight_to_markdown(entry["question"], entry["insight_markdown"], entry["sql"],
                                           entry["insight_source"] or "", entry["created_at"]),
                       file_name=f"insightiq_report_{entry_id}.md", mime="text/markdown", key="report-md")
prev = store.result_preview(entry_id)
with c2:
    if prev is not None:
        st.download_button("Download data (CSV)", dataframe_to_csv(prev), file_name=f"insightiq_data_{entry_id}.csv",
                           mime="text/csv", key="report-csv")
with c3:
    st.download_button("Download everything (JSON)", entry_to_json(entry), file_name=f"insightiq_{entry_id}.json",
                       mime="application/json", key="report-json")
