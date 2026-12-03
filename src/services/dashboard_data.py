"""
src/services/dashboard_data.py

Everything the Overview dashboard shows, computed with the analytics engine (no Streamlit, no Plotly):
KPIs for a chosen period, month-over-month changes, monthly trend, category and regional performance.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from src.analytics.business_metrics import kpi_summary, period_metrics
from src.analytics.common import AnalyticsError, check_month, pct_change
from src.analytics.product_analysis import category_performance
from src.analytics.revenue_analysis import monthly_summary, region_performance


@dataclass
class Overview:
    start: str
    end: str
    months: int
    kpis: dict
    deltas: dict                       # revenue/profit/orders/customers/aov: % change, latest month vs the one before
    delta_label: str                   # e.g. "2025-12 vs 2025-11" (empty if the period has one month)
    monthly: pd.DataFrame
    categories: pd.DataFrame
    regions: pd.DataFrame
    sales: pd.DataFrame = field(repr=False, default_factory=pd.DataFrame)      # the filtered sales rows


def available_months(sales: pd.DataFrame) -> list[str]:
    if sales.empty:
        return []
    return list(pd.period_range(sales["order_month"].min(), sales["order_month"].max(), freq="M").astype(str))


def filter_period(sales: pd.DataFrame, orders: pd.DataFrame, start: str, end: str):
    """Rows whose month is between `start` and `end` (inclusive, both YYYY-MM)."""
    start, end = check_month(start), check_month(end)
    if start > end:
        raise AnalyticsError(f"The start month ({start}) is after the end month ({end}).")
    s = sales[(sales["order_month"] >= start) & (sales["order_month"] <= end)]
    o = orders[(orders["order_month"] >= start) & (orders["order_month"] <= end)]
    return s, o


def build_overview(sales: pd.DataFrame, orders: pd.DataFrame, start: str | None = None,
                   end: str | None = None) -> Overview:
    months = available_months(sales)
    if not months:
        raise AnalyticsError("There is no sales data to show.")
    start, end = start or months[0], end or months[-1]
    s, o = filter_period(sales, orders, start, end)
    if s.empty:
        raise AnalyticsError(f"There are no sales between {start} and {end}.")
    kpis = kpi_summary(s, o)
    monthly = monthly_summary(s)

    deltas: dict = {k: None for k in ("revenue", "profit", "orders", "customers", "aov")}
    label = ""
    if len(monthly) >= 2:
        last, prev = monthly.iloc[-1]["month"], monthly.iloc[-2]["month"]
        a, b = period_metrics(s, o, last), period_metrics(s, o, prev)
        deltas = {k: pct_change(a[k], b[k]) for k in deltas}
        label = f"{last} vs {prev}"
    return Overview(start=start, end=end, months=len(monthly), kpis=kpis, deltas=deltas, delta_label=label,
                    monthly=monthly, categories=category_performance(s), regions=region_performance(s), sales=s)
