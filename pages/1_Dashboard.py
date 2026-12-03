"""Overview dashboard: KPIs, trends, categories and regions for a chosen period."""
import streamlit as st

from src.analytics.common import AnalyticsError
from src.services.dashboard_data import available_months, build_overview
from src.ui import state, theme
from src.ui.components import kpi_row, render_charts
from src.visualization.overview_charts import build_overview_charts

theme.apply_page("Dashboard", "📊")
state.ensure_ready()

st.title("Business overview")
sales, orders = state.orchestrator().data()
months = available_months(sales)
if not months:
    st.error("There is no sales data to show.")
    st.stop()

with st.sidebar:
    st.subheader("Period")
    start, end = st.select_slider("Months", options=months, value=(months[0], months[-1]), key="dash-period")

try:
    ov = build_overview(sales, orders, start, end)
except AnalyticsError as exc:
    st.warning(str(exc))
    st.stop()

st.caption(f"Completed orders from {ov.start} to {ov.end} ({ov.months} month(s)). Revenue is after discounts; "
           f"cancelled and returned orders are excluded.")
kpi_row(ov.kpis, ov.deltas, ov.delta_label)
if ov.months < 2:
    st.info("Choose at least two months to see trends and month-over-month changes.")

charts = {c.id: c for c in build_overview_charts(ov)}
render_charts([charts["revenue_trend"], charts["aov_trend"]], key="dash-trend")
left, right = st.columns(2)
with left:
    render_charts([charts["category_performance"]], key="dash-cat")
with right:
    render_charts([charts["region_share"]], key="dash-region")
render_charts([charts["region_heatmap"]], key="dash-heat")
