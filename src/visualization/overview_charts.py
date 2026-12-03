"""
src/visualization/overview_charts.py

Charts for the Overview dashboard, built from an Overview (see services/dashboard_data.py):
  revenue_trend, aov_trend, category_performance, region_share, region_heatmap
"""
from __future__ import annotations

from src.visualization.chart_generator import (ChartError, ChartResult, bar_chart, donut_chart, heatmap_chart,
                                               line_chart)

HEATMAP_MONTHS = 12


def build_overview_charts(ov) -> list[ChartResult]:
    period = f"{ov.start} to {ov.end}"
    charts: list[ChartResult] = []

    def add(cid, kind, title, build, description):
        try:
            charts.append(ChartResult(cid, kind, title, build(title), description))
        except ChartError as exc:                     # e.g. a donut with a single region: skip, do not crash
            charts.append(ChartResult(cid, "table", title, None, f"No chart was drawn: {exc}"))

    add("revenue_trend", "line", f"Revenue and profit by month ({period})",
        lambda t: line_chart(ov.monthly, "month", ["revenue", "profit"], t),
        "Monthly revenue and profit over the selected period.")
    add("aov_trend", "line", "Average order value by month",
        lambda t: line_chart(ov.monthly, "month", ["aov"], t),
        "Average order value (revenue divided by completed orders) for each month.")
    add("category_performance", "bar", "Revenue and profit by category",
        lambda t: bar_chart(ov.categories[["category", "revenue", "profit"]], "category", ["revenue", "profit"], t,
                            sort=False, unit="money"),
        "Revenue and profit for each product category, largest revenue first.")
    add("region_share", "donut", "Share of revenue by region",
        lambda t: donut_chart(ov.regions[["order_region", "revenue"]], "order_region", "revenue", t),
        "How total revenue splits across regions.")

    def heat(title):
        window = list(ov.monthly["month"])[-HEATMAP_MONTHS:]
        sub = ov.sales[ov.sales["order_month"].isin(window)]
        pivot = sub.pivot_table(index="order_region", columns="order_month", values="revenue", aggfunc="sum",
                                fill_value=0.0)
        return heatmap_chart(pivot, title, unit="money", value_name="Revenue", row_title="Region", col_title="Month")

    add("region_heatmap", "heatmap", f"Revenue by region, last {min(HEATMAP_MONTHS, ov.months)} months", heat,
        "Revenue per region and month; the colour scale starts at zero.")
    return charts
