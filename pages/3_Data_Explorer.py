"""Data Explorer: tables, columns, previews and statistics (read-only)."""
import streamlit as st

from src.services.data_explorer import column_stats, list_tables, preview, table_schema
from src.ui import state, theme
from src.ui.compat import show_table

theme.apply_page("Data Explorer", "🗂️")
state.ensure_ready()

st.title("Data explorer")
st.caption("The database is opened read-only. 'vw_sales' is a view that defines revenue once: completed orders, "
           "after discounts.")

tables = list_tables()
show_table(tables)
name = st.selectbox("Choose a table", list(tables["table"]), key="explorer-table")

tab_preview, tab_schema, tab_stats = st.tabs(["Preview", "Columns and keys", "Statistics"])
with tab_preview:
    rows = st.slider("Rows to show", min_value=5, max_value=200, value=25, step=5, key="explorer-rows")
    show_table(preview(name, rows))
with tab_schema:
    show_table(table_schema(name))
with tab_stats:
    st.caption("Computed over every row of the table.")
    show_table(column_stats(name))
