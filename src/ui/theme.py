"""src/ui/theme.py - page set-up and a little CSS shared by every page."""
from __future__ import annotations

import streamlit as st

_CSS = """
<style>
.block-container {padding-top: 2rem; padding-bottom: 3rem; max-width: 1300px;}
[data-testid="stMetric"] {background: #F8FAFC; border: 1px solid #E5E7EB; border-radius: 10px; padding: 12px 16px;}
[data-testid="stMetricLabel"] {color: #6B7280;}
h1, h2, h3 {letter-spacing: -0.01em;}
</style>
"""


def apply_page(title: str, icon: str) -> None:
    """Call first on every page (Streamlit requires set_page_config to be the first Streamlit command)."""
    st.set_page_config(page_title=f"{title} | InsightIQ", page_icon=icon, layout="wide")
    st.markdown(_CSS, unsafe_allow_html=True)
