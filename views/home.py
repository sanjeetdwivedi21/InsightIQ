"""Home page (shown first by the router in app.py)."""
import streamlit as st

from src.ui import state, theme

theme.apply_page("Home", "📈")
state.ensure_ready()

st.title("InsightIQ")
st.subheader("An AI business analyst you can talk to")
st.write("Ask a business question in plain English. InsightIQ writes the SQL, runs it safely on a read-only "
         "database, analyses the numbers with Python, draws the right chart and explains what it found. "
         "Every number in the explanation is checked against the data before you see it.")

col1, col2, col3 = st.columns(3)
with col1:
    st.markdown("**1. Ask**\n\nType a question such as *Why did revenue decrease in March?*")
with col2:
    st.markdown("**2. Analyse**\n\nSQL and Python compute the facts. The AI only sees those facts.")
with col3:
    st.markdown("**3. Understand**\n\nCharts, findings, hypotheses clearly marked as unconfirmed, and recommendations.")

st.divider()
st.markdown("**Pages (use the sidebar):** Dashboard, AI Analyst, Data Explorer, Query History, Reports.")
if st.button("Open the AI Analyst", key="home-open-analyst"):
    st.switch_page("pages/2_AI_Analyst.py")

st.caption(f"Model: {state.model_label()}. The data is a synthetic retail dataset (2,200 customers, 120 products, "
           "about 11,600 orders over two years) generated for this project.")
