"""Query History: previous questions with SQL, status, time and a preview of the result."""
import streamlit as st

from src.services.exports import dataframe_to_csv
from src.services.history_store import display_frame
from src.ui import state, theme
from src.ui.compat import show_table

theme.apply_page("Query History", "🕘")
state.ensure_ready()
store = state.history_store()

st.title("Query history")
st.caption("Times are UTC. Only the first 50 rows of each result are kept.")

with st.sidebar:
    st.subheader("Filter")
    status = st.selectbox("Status", ["all", "success", "empty", "cannot_answer", "rejected", "error",
                                     "needs_clarification", "invalid_question"], key="hist-status")
    search = st.text_input("Question contains", key="hist-search")
    st.divider()
    confirm = st.checkbox("I want to delete the whole history", key="hist-confirm")
    if st.button("Delete history", key="hist-delete", disabled=not confirm):
        store.clear()
        st.rerun()

df = store.list(limit=200, status=None if status == "all" else status, search=search or None)
if df.empty:
    st.info("No questions yet. Ask something on the AI Analyst page and it will appear here.")
    st.stop()

st.caption(f"{store.count()} question(s) stored; showing {len(df)}.")
show_table(display_frame(df))
entry_id = st.selectbox("Open an entry", list(df["id"]), key="hist-entry",
                        format_func=lambda i: f"#{i}  {df.loc[df['id'] == i, 'question'].iloc[0][:80]}")
entry = store.get(entry_id)
if entry:
    st.markdown(f"**Question:** {entry['question']}")
    st.caption(f"{entry['created_at']} UTC · route: {entry['route']} · status: {entry['status']} · "
               f"{entry['row_count']} row(s) · {entry['elapsed_seconds']:.1f}s · {entry['llm_calls']} AI call(s)")
    if entry["message"]:
        st.info(entry["message"])
    if entry["sql"]:
        st.code(entry["sql"], language="sql")
    prev = store.result_preview(entry_id)
    if prev is not None:
        st.markdown("**Result (preview)**")
        show_table(prev)
        st.download_button("Download preview (CSV)", dataframe_to_csv(prev), file_name=f"insightiq_{entry_id}.csv",
                           mime="text/csv", key="hist-dl")
    if entry["insight_markdown"]:
        with st.expander("Insight"):
            st.markdown(entry["insight_markdown"].replace("## ", "### "))
