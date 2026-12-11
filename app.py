"""
app.py - InsightIQ entry point and page router.      Run the whole app with:   streamlit run app.py

Streamlit's st.Page / st.navigation give every page a proper name and icon in the sidebar.
"""
import streamlit as st

from src.utils.logger import setup_logging

setup_logging()

pages = [
    st.Page("views/home.py", title="Home", icon="📈", default=True),
    st.Page("pages/1_Dashboard.py", title="Dashboard", icon="📊"),
    st.Page("pages/2_AI_Analyst.py", title="AI Analyst", icon="💬"),
    st.Page("pages/3_Data_Explorer.py", title="Data Explorer", icon="🗂️"),
    st.Page("pages/4_Query_History.py", title="Query History", icon="🕘"),
    st.Page("pages/5_Reports.py", title="Reports", icon="📄"),
]
st.navigation(pages).run()