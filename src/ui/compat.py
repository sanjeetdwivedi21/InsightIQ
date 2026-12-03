"""
src/ui/compat.py

The only place that calls Streamlit's chart and table commands, so a change in Streamlit's API
(for example the removal of `use_container_width`) needs a fix in one file, not in every page.
Both commands now fill the available width by default, so no width argument is passed.
"""
from __future__ import annotations

import pandas as pd
import streamlit as st


def show_plotly(fig, key: str) -> None:
    st.plotly_chart(fig, key=key)


def show_table(df: pd.DataFrame, height: int | None = None) -> None:
    if height:
        st.dataframe(df, hide_index=True, height=height)
    else:
        st.dataframe(df, hide_index=True)
