"""


The chart set that accompanies a revenue-change investigation, e.g. "Why did revenue decrease
in March?". Every number comes from the RevenueChangeReport (and the sales table for the trend
and regional heatmap); titles are built from those numbers, nothing is typed in by hand.

Charts:
  1. revenue_trend          monthly revenue, the two compared months highlighted
  2. category_comparison    revenue per category, previous vs current month
  3. category_change        change per category (what moved the total)
  4. customer_contribution  revenue effect of lost / reduced / new / increased customers
  5. aov_comparison         average order value, previous vs current month
  6. revenue_split          order-volume effect vs average-order-value effect (accounting split)
  7. region_comparison      revenue per region, previous vs current month
  8. region_heatmap         region x month revenue for the last months
"""
from __future__ import annotations

import pandas as pd

from src.analytics.common import fmt_pct
from src.analytics.revenue_analysis import monthly_summary
from src.visualization.chart_generator import (ChartError, ChartResult, bar_chart, grouped_comparison_chart,
                                               heatmap_chart, line_chart)
from src.visualization.formatting import COLORS, format_value

BUCKET_LABELS = {"lost": "Bought before, not now", "reduced": "Spent less", "new": "New this month",
                 "increased": "Spent more", "flat": "No change"}
BUCKET_ORDER = ["lost", "reduced", "new", "increased"]


def _result(cid: str, kind: str, title: str, fig, description: str, notes: list[str] | None = None) -> ChartResult:
    return ChartResult(cid, kind, title, fig, description, list(notes or []))


def build_revenue_investigation_charts(report, sales: pd.DataFrame, monthly: pd.DataFrame | None = None,
                                       heatmap_months: int = 6) -> list[ChartResult]:
    s = report.summary
    month, prev = report.month, report.compare_to
    change_txt = fmt_pct(s["change_pct"]) if s["change_pct"] is not None else "n/a"
    charts: list[ChartResult] = []

    # 1. trend ---------------------------------------------------------------------------------
    monthly = monthly if monthly is not None else monthly_summary(sales)
    bad, good = COLORS["negative"], COLORS["positive"]
    highlight = {prev: COLORS["previous"], month: bad if report.direction == "decrease" else good}
    title = f"Monthly revenue ({prev} to {month}: {change_txt})"
    fig = line_chart(monthly, "month", ["revenue"], title, highlight=highlight)
    charts.append(_result("revenue_trend", "line", title, fig,
                          f"Monthly revenue over time. {prev} and {month} are highlighted."))

    # 2. + 3. categories -----------------------------------------------------------------------
    ct = report.category_table
    if len(ct):
        by_prev = ct.sort_values("prev_revenue", ascending=False)
        title = f"Revenue by category: {prev} vs {month}"
        fig = grouped_comparison_chart(by_prev, "category", "prev_revenue", "revenue", prev, month, title)
        charts.append(_result("category_comparison", "bar", title, fig,
                              f"Grouped bars compare each category's revenue in {prev} and {month}."))
        change = ct.sort_values("change")                       # biggest decrease first
        title = f"Change in revenue by category ({prev} to {month})"
        extra = [f"{fmt_pct(p)} vs {prev}" if pd.notna(p) else "no revenue in the earlier month"
                 for p in change["pct_change"]]
        fig = bar_chart(change[["category", "change"]], "category", ["change"], title, orientation="h",
                        diverging=True, sort=False, unit="money", hover_extra=extra,
                        notes=[f"Changes add up to the total change of {format_value(s['change'], 'money')}."])
        charts.append(_result("category_change", "bar", title, fig,
                              "Horizontal bars show how much each category added to or took away from the total."))

    # 4. customer contribution -----------------------------------------------------------------
    b = report.customer_buckets
    rows = [(BUCKET_LABELS[k], b[k]["revenue_effect"], b[k]["customers"]) for k in BUCKET_ORDER if b[k]["customers"]]
    if rows:
        df = pd.DataFrame(rows, columns=["group", "revenue_effect", "customers"])
        title = f"Customer contribution to the change ({prev} to {month})"
        texts = [f"{format_value(v, 'money')} ({int(c)} customers)" for _, v, c in rows]
        fig = bar_chart(df[["group", "revenue_effect"]], "group", ["revenue_effect"], title, orientation="h",
                        diverging=True, sort=False, unit="money", texts=texts,
                        hover_extra=[f"{int(c)} customers" for _, _, c in rows],
                        notes=["Customers who buy in some months and not others is normal; "
                               "look for large, concentrated changes."])
        charts.append(_result("customer_contribution", "bar", title, fig,
                              "Revenue effect of customers who stopped buying, spent less, are new, or spent more."))

    # 5. AOV -----------------------------------------------------------------------------------
    if s["prev_aov"] is not None and s["aov"] is not None:
        aov_pct = fmt_pct(s["aov_change_pct"]) if s["aov_change_pct"] is not None else "n/a"
        title = f"Average order value: {prev} vs {month} ({aov_pct})"
        df = pd.DataFrame({"month": [prev, month], "average_order_value": [s["prev_aov"], s["aov"]]})
        fig = bar_chart(df, "month", ["average_order_value"], title, sort=False, unit="money",
                        point_colors=[COLORS["previous"], COLORS["primary"]])
        charts.append(_result("aov_comparison", "bar", title, fig,
                              f"Average order value in {prev} and {month}."))

    # 6. volume vs AOV split -------------------------------------------------------------------
    d = report.decomposition
    if d:
        title = "Arithmetic split of the revenue change"
        df = pd.DataFrame({"effect": ["Order volume", "Average order value"],
                           "amount": [d["volume_effect"], d["aov_effect"]]})
        fig = bar_chart(df, "effect", ["amount"], title, orientation="h", diverging=True, sort=False, unit="money",
                        notes=["An accounting split of the net change, not proof of cause."])
        charts.append(_result("revenue_split", "bar", title, fig,
                              "How much of the net change is due to the number of orders and how much to order size."))

    # 7. + 8. regions --------------------------------------------------------------------------
    rt = report.region_table
    if len(rt):
        by_prev = rt.sort_values("prev_revenue", ascending=False)
        title = f"Revenue by region: {prev} vs {month}"
        fig = grouped_comparison_chart(by_prev, "order_region", "prev_revenue", "revenue", prev, month, title)
        charts.append(_result("region_comparison", "bar", title, fig,
                              f"Grouped bars compare each region's revenue in {prev} and {month}."))
    window = [m for m in sorted(sales["order_month"].unique()) if m <= month][-heatmap_months:]
    sub = sales[sales["order_month"].isin(window)]
    if not sub.empty:
        pivot = sub.pivot_table(index="order_region", columns="order_month", values="revenue", aggfunc="sum",
                                fill_value=0.0)
        try:
            title = f"Revenue by region, last {len(window)} months"
            fig = heatmap_chart(pivot, title, unit="money", value_name="Revenue", row_title="Region",
                                col_title="Month")
            charts.append(_result("region_heatmap", "heatmap", title, fig,
                                  "Heatmap of revenue per region and month; colour scale starts at zero."))
        except ChartError:
            pass
    return charts