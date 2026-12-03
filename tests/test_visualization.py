"""
tests/test_visualization.py  -  run with:  python -m pytest tests/test_visualization.py -v

Figures are checked through fig.to_dict() (plain nested dictionaries). Requires Plotly and the
database (python -m database.setup_database).
"""
import json
import math

import numpy as np
import pandas as pd

from src.analytics.data_access import load_orders, load_sales
from src.analytics.revenue_analysis import monthly_summary
from src.analytics.revenue_drop import investigate_revenue_change
from src.sql.query_executor import execute_query
from src.visualization import demo
from src.visualization.chart_generator import (ChartError, bar_chart, build_chart, donut_chart, empty_figure,
                                               grouped_comparison_chart, heatmap_chart, kpi_figure, line_chart,
                                               scatter_chart)
from src.visualization.chart_selector import classify_columns, select_chart
from src.visualization.formatting import (axis_money, compact_money, format_value, infer_unit, kpi_money, make_title,
                                          money_ticks, prettify, value_axis)
from src.visualization.investigation_charts import build_revenue_investigation_charts


# ============================================================ helpers
def L(x):
    """Plotly may hand back numpy arrays or tuples; compare as plain lists."""
    return [v.item() if hasattr(v, "item") else v for v in list(x)]


def D(fig):
    return fig.to_dict()


def layout(fig):
    return D(fig)["layout"]


def title_of(fig):
    t = layout(fig).get("title", {})
    return t.get("text", "") if isinstance(t, dict) else t


def note_texts(fig):
    return " ".join(a.get("text", "") for a in layout(fig).get("annotations", []) or [])


def close(a, b, tol=1e-6):
    return abs(a - b) <= tol


# ============================================================ formatting
def test_money_ticks_include_zero_and_cover_the_data():
    vals, texts = money_ticks(0, 6554800)
    assert vals[0] == 0 and vals[-1] >= 6554800 and texts[0] == "₹0" and len(vals) == len(texts)
    steps = {round(b - a, 6) for a, b in zip(vals, vals[1:])}
    assert len(steps) == 1                                           # evenly spaced
    vals, texts = money_ticks(-691432, 184000)
    assert min(vals) <= -691432 and max(vals) >= 184000 and 0 in vals and "-₹8 L" in texts
    assert money_ticks(0, 0)[0][0] == 0                              # all-zero data does not crash


def test_money_labels_and_units():
    assert axis_money(2500000) == "₹25 L" and axis_money(25000000) == "₹2.5 Cr" and axis_money(-4800) == "-₹4.8K"
    assert compact_money(5977000) == "₹59.8 L" and compact_money(170726714) == "₹17.07 Cr"
    assert compact_money(950) == "₹950" and compact_money(None) == ""
    assert format_value(5977000, "money") == "₹59.77 lakh" and format_value(8.84, "percent") == "8.8%"
    assert format_value(10188, "count") == "10,188" and format_value(float("nan"), "money") == "n/a"
    for col, unit in [("revenue", "money"), ("avg_order_value", "money"), ("profit_margin_pct", "percent"),
                      ("orders", "count"), ("customers", "count"), ("items_per_order", "count"), ("foo", "number")]:
        assert infer_unit(col) == unit, col
    assert prettify("order_month") == "Order month" and prettify("mom_change_pct") == "MoM change %"
    assert make_title("Top 10 customers by revenue?") == "Top 10 customers by revenue"
    assert len(make_title("x" * 300)) <= 90


def test_kpi_money_is_short_enough_for_a_card_and_keeps_its_precision():
    assert kpi_money(170726714.3) == "₹17.07 Cr" and kpi_money(45491576.25) == "₹4.55 Cr"
    assert kpi_money(5977000) == "₹59.77 L" and kpi_money(16757.63) == "₹16,758" and kpi_money(950) == "₹950"
    assert kpi_money(-578011) == "-₹5.78 L" and kpi_money(None) == "n/a"
    assert all(len(kpi_money(v)) <= 10 for v in [170726714.3, 5977000, 16757.63, 99999999])


def test_value_axis_is_zero_based_and_unit_aware():
    ax = value_axis("money", [100000, 600000], "Revenue (₹)")
    assert ax["rangemode"] == "tozero" and ax["ticktext"][0] == "₹0"
    assert value_axis("percent", [1, 2], "x")["ticksuffix"] == "%"
    assert "rangemode" not in value_axis("money", [1, 2], "x", zero_based=False)


# ============================================================ column classification and selection
def test_classify_columns():
    df = pd.DataFrame({"order_month": ["2025-01", "2025-02"], "customer_id": [1, 2], "revenue": [1.5, 2.5],
                       "region": ["N", "S"], "d": pd.to_datetime(["2025-01-01", "2025-02-01"]),
                       "flag": [True, False], "year": [2024, 2025]})
    k = classify_columns(df)
    assert k["order_month"] == "time" and k["d"] == "time" and k["year"] == "time"
    assert k["customer_id"] == "category" and k["region"] == "category" and k["flag"] == "category"
    assert k["revenue"] == "numeric"


def _kind(question, df):
    return select_chart(question, df).kind


def test_selection_rules_on_typical_shapes():
    months = [f"2025-{m:02d}" for m in range(1, 7)]
    trend = pd.DataFrame({"order_month": months, "revenue": [5, 6, 7, 6, 8, 9]})
    assert _kind("Show monthly revenue", trend) == "line"
    two_measures = trend.assign(profit=[1, 2, 2, 2, 3, 3])
    s = select_chart("revenue and profit", two_measures)
    assert s.kind == "line" and s.y == ["revenue", "profit"]
    grouped = pd.DataFrame({"order_month": months * 2, "category": ["A"] * 6 + ["B"] * 6, "revenue": range(12)})
    s = select_chart("monthly revenue by category", grouped)
    assert s.kind == "line" and s.color == "category"
    assert _kind("revenue by category", pd.DataFrame({"category": list("ABCD"), "revenue": [4, 3, 2, 1]})) == "bar"
    assert _kind("total", pd.DataFrame({"total_revenue": [123.0]})) == "kpi"
    top = pd.DataFrame({"customer_id": range(10), "revenue": range(10, 0, -1)})
    assert _kind("Top 10 customers by revenue", top) == "hbar"
    parts = pd.DataFrame({"region": list("ABCDE"), "revenue": [5, 4, 3, 2, 1]})
    assert _kind("Share of revenue by region", parts) == "donut"
    matrix = pd.DataFrame({"region": list("ABC") * 3, "category": sorted(list("XYZ") * 3), "revenue": range(9)})
    assert _kind("revenue by region and category", matrix) == "heatmap"
    pairs = pd.DataFrame({"product": list("ABCDEF"), "orders": [1, 2, 3, 4, 5, 6], "revenue": [2, 3, 5, 4, 8, 9]})
    assert _kind("orders versus revenue by product", pairs) == "scatter"
    assert _kind("anything", pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [3.0, 2.0, 5.0]})) == "scatter"


def test_selection_safeguards_prevent_misleading_charts():
    neg = pd.DataFrame({"region": list("ABC"), "change": [-5.0, 3.0, 2.0]})
    assert _kind("share of change by region", neg) != "donut"                 # negative parts
    avg = pd.DataFrame({"segment": list("ABC"), "average_order_value": [10.0, 20.0, 30.0]})
    assert _kind("share of aov by segment", avg) != "donut"                   # averages are not parts of a whole
    one_part = pd.DataFrame({"x": ["A", "B", "C", "D", "E", "F", "G"], "revenue": [1.0] * 7})
    assert _kind("breakdown of revenue", one_part) != "donut"                 # 7 slices is too many
    dup = pd.DataFrame({"category": ["A", "A", "B"], "revenue": [1.0, 2.0, 3.0]})
    assert _kind("revenue by category", dup) == "table"                       # duplicate labels are not summed silently
    many = pd.DataFrame({"order_month": ["2025-01", "2025-02"] * 20, "product": [f"p{i}" for i in range(40)],
                         "revenue": range(40)})
    assert _kind("revenue by product over time", many) == "table"
    mixed = pd.DataFrame({"category": list("ABCD"), "revenue": [4.0, 3.0, 2.0, 1.0], "orders": [9, 8, 7, 6]})
    s = select_chart("revenue and orders by category", mixed)
    assert s.y == ["revenue"] and any("different unit" in n for n in s.notes)    # never two axes
    two_points = pd.DataFrame({"order_month": ["2025-01", "2025-02"], "revenue": [5.0, 6.0]})
    assert _kind("revenue", two_points) == "bar"                              # a 2-point line says little
    assert _kind("x", pd.DataFrame({"a": ["x", "y"]})) == "table"             # nothing numeric
    assert _kind("x", pd.DataFrame()) == "table"
    s = select_chart("revenue by product", pd.DataFrame({"p": [f"product {i}" for i in range(30)],
                                                         "revenue": range(30)}))
    assert s.kind == "hbar" and any("top 20 of 30" in n for n in s.notes)


def test_a_column_that_is_unique_per_row_labels_the_rows_instead_of_forming_a_matrix():
    top = pd.DataFrame({"customer_id": range(1, 11), "first_name": list("ABCDEFGHAB"),
                        "last_name": list("KLMNOPQRST"), "revenue": range(100, 0, -10)})
    s = select_chart("Who are our top 10 customers by revenue?", top)
    assert s.kind == "hbar" and s.x == "customer_id" and s.y == ["revenue"]
    # a label that is different on every row never becomes a matrix axis, even if the grid looks "full"
    labelled = pd.DataFrame({"customer_id": [1, 2, 3, 4], "segment": ["A", "A", "B", "B"], "revenue": [4, 3, 2, 1]})
    s2 = select_chart("revenue by customer", labelled)
    assert s2.kind == "bar" and s2.x == "customer_id"
    # a grid that is only 40% filled is not a matrix: 6 rows over 5 regions x 3 categories = 15 cells
    sparse = pd.DataFrame({"region": ["A", "B", "C", "A", "D", "E"], "category": ["X", "Y", "Z", "Y", "X", "Z"],
                           "revenue": range(6)})
    assert select_chart("revenue by region and category", sparse).kind != "heatmap"
    # a well-filled grid is: 5 of 8 cells = 62%
    mostly = pd.DataFrame({"region": ["A", "A", "B", "C", "D"], "category": ["X", "Y", "X", "X", "Y"],
                           "revenue": [1, 2, 3, 4, 5]})
    assert select_chart("revenue by region and category", mostly).kind == "heatmap"
    grid = pd.DataFrame({"region": list("ABC") * 3, "category": sorted(list("XYZ") * 3), "revenue": range(9)})
    assert select_chart("revenue by region and category", grid).kind == "heatmap"


def test_selection_titles_come_from_the_question_or_the_data():
    df = pd.DataFrame({"category": list("ABC"), "revenue": [3, 2, 1]})
    assert select_chart("Revenue by category?", df).title == "Revenue by category"
    assert select_chart("", df).title == "Revenue by category"


# ============================================================ bar charts
def test_bar_chart_values_order_axis_and_labels():
    df = pd.DataFrame({"category": ["A", "B", "C"], "revenue": [100000.0, 300000.0, 200000.0]})
    fig = bar_chart(df, "category", ["revenue"], "Revenue by category")
    d = D(fig)
    t = d["data"][0]
    assert L(t["x"]) == ["B", "C", "A"] and L(t["y"]) == [300000.0, 200000.0, 100000.0]      # sorted, data intact
    y = d["layout"]["yaxis"]
    assert y["rangemode"] == "tozero" and y["ticktext"][0] == "₹0" and y["title"]["text"] == "Revenue (₹)"
    assert title_of(fig) == "Revenue by category" and d["layout"]["autosize"] is True
    assert "width" not in d["layout"]
    assert L(t["text"]) == ["₹3.0 L", "₹2.0 L", "₹1.0 L"]
    assert "₹3.00 lakh" in L(t["customdata"])[0]


def test_horizontal_bars_put_the_largest_first_and_prefix_ids():
    df = pd.DataFrame({"customer_id": [3, 8, 25], "revenue": [10.0, 30.0, 20.0]})
    d = D(bar_chart(df, "customer_id", ["revenue"], "Top customers", orientation="h"))
    assert L(d["data"][0]["y"]) == ["Customer 8", "Customer 25", "Customer 3"]
    assert d["layout"]["yaxis"]["autorange"] == "reversed" and d["data"][0]["orientation"] == "h"
    assert d["layout"]["xaxis"]["rangemode"] == "tozero"


def test_bar_chart_never_dumps_hundreds_of_bars():
    df = pd.DataFrame({"p": [f"p{i}" for i in range(120)], "revenue": [float(i) for i in range(120)]})
    fig = bar_chart(df, "p", ["revenue"], "Revenue by product", orientation="h")
    assert len(D(fig)["data"][0]["y"]) == 20 and "top 20 of 120" in note_texts(fig).lower()


def test_diverging_bars_colour_negative_and_positive_differently():
    df = pd.DataFrame({"category": ["A", "B"], "change": [-600.0, 300.0]})
    marker = D(bar_chart(df, "category", ["change"], "Change", diverging=True, sort=False, unit="money"))["data"][0]["marker"]
    assert marker["color"][0] != marker["color"][1]
    ax = layout(bar_chart(df, "category", ["change"], "Change", diverging=True, sort=False, unit="money"))["yaxis"]
    assert ax["rangemode"] == "tozero" and min(ax["tickvals"]) <= -600 and max(ax["tickvals"]) >= 300


def test_custom_bar_text_stays_with_its_row_after_sorting():
    df = pd.DataFrame({"k": ["small", "big"], "v": [1.0, 9.0]})
    d = D(bar_chart(df, "k", ["v"], "t", texts=["tiny", "huge"], unit="count"))["data"][0]
    assert L(d["x"]) == ["big", "small"] and L(d["text"]) == ["huge", "tiny"]


def test_grouped_comparison_has_two_named_series_in_two_colours():
    t = pd.DataFrame({"category": ["A", "B"], "prev_revenue": [10.0, 20.0], "revenue": [12.0, 8.0]})
    fig = grouped_comparison_chart(t, "category", "prev_revenue", "revenue", "2025-02", "2025-03", "Compare")
    d = D(fig)
    assert [tr["name"] for tr in d["data"]] == ["2025-02", "2025-03"]
    assert d["data"][0]["marker"]["color"] != d["data"][1]["marker"]["color"]
    assert d["layout"]["barmode"] == "group" and d["layout"]["showlegend"] is True
    assert L(d["data"][1]["y"]) == [12.0, 8.0]


def test_bar_chart_leaves_out_missing_values_and_refuses_empty_data():
    df = pd.DataFrame({"k": ["a", "b", None], "v": [1.0, float("nan"), 3.0]})
    d = D(bar_chart(df, "k", ["v"], "t", unit="count"))["data"][0]
    assert L(d["x"]) == ["a"]
    try:
        bar_chart(pd.DataFrame({"k": ["a"], "v": [float("nan")]}), "k", ["v"], "t")
    except ChartError:
        return
    raise AssertionError("expected ChartError")


# ============================================================ line charts
def test_line_chart_sorts_dates_and_keeps_data_intact():
    df = pd.DataFrame({"month": ["2025-03", "2025-01", "2025-02"], "revenue": [30.0, 10.0, 20.0]})
    fig = line_chart(df, "month", ["revenue"], "Trend")
    t = D(fig)["data"][0]
    assert L(t["y"]) == [10.0, 20.0, 30.0] and len(t["x"]) == 3
    assert pd.Timestamp(L(t["x"])[0]) < pd.Timestamp(L(t["x"])[2])
    assert layout(fig)["xaxis"]["type"] == "date" and layout(fig)["yaxis"]["rangemode"] == "tozero"
    assert layout(fig)["showlegend"] is False


def test_line_chart_shows_gaps_for_missing_values_and_says_so():
    df = pd.DataFrame({"month": ["2025-01", "2025-02", "2025-03"], "revenue": [10.0, float("nan"), 30.0]})
    fig = line_chart(df, "month", ["revenue"], "Trend")
    assert L(D(fig)["data"][0]["y"]) == [10.0, None, 30.0] and D(fig)["data"][0]["connectgaps"] is False
    assert "1 missing value" in note_texts(fig)


def test_line_chart_highlights_the_compared_months():
    df = pd.DataFrame({"month": ["2025-01", "2025-02", "2025-03"], "revenue": [10.0, 20.0, 15.0]})
    m = D(line_chart(df, "month", ["revenue"], "T", highlight={"2025-02": "#111111", "2025-03": "#222222"}))["data"][0]["marker"]
    assert L(m["color"])[1:] == ["#111111", "#222222"] and L(m["size"])[0] < L(m["size"])[1]


def test_line_chart_groups_become_separate_named_lines():
    df = pd.DataFrame({"month": ["2025-01", "2025-02"] * 2, "category": ["A", "A", "B", "B"],
                       "revenue": [1.0, 2.0, 3.0, 4.0]})
    fig = line_chart(df, "month", ["revenue"], "T", color="category")
    d = D(fig)
    assert [t["name"] for t in d["data"]] == ["A", "B"] and d["layout"]["showlegend"] is True
    assert d["layout"]["hovermode"] == "x unified"


# ============================================================ donut, heatmap, scatter, kpi, empty
def test_donut_shows_parts_and_total():
    df = pd.DataFrame({"region": ["A", "B", "C"], "revenue": [50.0, 30.0, 20.0]})
    fig = donut_chart(df, "region", "revenue", "Share")
    t = D(fig)["data"][0]
    assert L(t["values"]) == [50.0, 30.0, 20.0] and t["hole"] > 0 and "Total" in note_texts(fig)


def test_donut_refuses_negative_or_single_slice_data():
    for bad in [pd.DataFrame({"r": ["A", "B"], "v": [5.0, -1.0]}), pd.DataFrame({"r": ["A"], "v": [5.0]})]:
        try:
            donut_chart(bad, "r", "v", "x")
        except ChartError:
            continue
        raise AssertionError("expected ChartError")


def test_heatmap_scale_starts_at_zero_and_keeps_every_cell():
    p = pd.DataFrame([[100000.0, 250000.0], [50000.0, float("nan")]], index=["North", "South"], columns=["Jan", "Feb"])
    fig = heatmap_chart(p, "Revenue by region")
    t = D(fig)["data"][0]
    assert t["zmin"] == 0 and L(t["y"]) == ["North", "South"] and sorted(L(t["x"])) == ["Feb", "Jan"]
    flat = [v for row in t["z"] for v in L(row) if v is not None and not (isinstance(v, float) and math.isnan(v))]
    assert sorted(flat) == [50000.0, 100000.0, 250000.0]
    try:
        heatmap_chart(pd.DataFrame({"a": [1.0, 2.0]}), "x")
    except ChartError:
        return
    raise AssertionError("a 2 x 1 table must not become a heatmap")


def test_scatter_adds_trend_line_and_correlation_warning():
    df = pd.DataFrame({"orders": [1.0, 2.0, 3.0, 4.0, 5.0], "revenue": [10.0, 20.0, 30.0, 40.0, 50.0]})
    fig = scatter_chart(df, "orders", "revenue", "Orders vs revenue")
    d = D(fig)
    assert len(d["data"]) == 2 and d["data"][1]["mode"] == "lines"
    text = note_texts(fig)
    assert "r = 1.00" in text and "not cause" in text
    assert "rangemode" not in d["layout"]["xaxis"]                           # zero baseline is for bars, not scatter
    few = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [2.0, 1.0, 4.0]})
    assert len(D(scatter_chart(few, "a", "b", "t"))["data"]) == 1               # 3 points: no trend line claimed
    try:
        scatter_chart(few.head(2), "a", "b", "t")
    except ChartError:
        return
    raise AssertionError("expected ChartError")


def test_kpi_cards_show_formatted_values_and_deltas():
    fig = kpi_figure([dict(label="Revenue", value=5977000.0, unit="money", delta_pct=-8.8),
                      dict(label="Orders", value=402.0, unit="count", delta_pct=5.0)])
    text = note_texts(fig)
    assert "₹59.77 lakh" in text and "402" in text and "▼ 8.8%" in text and "▲ 5.0%" in text
    assert len(D(fig)["data"]) == 0


def test_empty_figure_says_there_is_no_data():
    assert "No data" in note_texts(empty_figure())


# ============================================================ build_chart
def test_build_chart_end_to_end_and_fallbacks():
    df = pd.DataFrame({"category": list("ABC"), "revenue": [3.0, 2.0, 1.0]})
    r = build_chart(df, "Revenue by category?")
    assert r.kind == "bar" and r.figure is not None and r.title == "Revenue by category" and r.description
    assert build_chart(pd.DataFrame(), "x").kind == "empty"
    assert build_chart(None, "x").kind == "empty"
    t = build_chart(pd.DataFrame({"category": ["A", "A"], "revenue": [1.0, 2.0]}), "revenue by category")
    assert t.kind == "table" and t.figure is None and t.description
    k = build_chart(pd.DataFrame({"total_revenue": [170726714.3]}), "What is our total revenue?")
    assert k.kind == "kpi" and "₹17.07 crore" in note_texts(k.figure)


def test_every_figure_is_responsive_and_json_serializable():
    months = [f"2025-{m:02d}" for m in range(1, 7)]
    frames = [pd.DataFrame({"order_month": months, "revenue": [5.0, 6, 7, 6, 8, 9]}),
              pd.DataFrame({"category": list("ABCD"), "revenue": [4.0, 3, 2, 1]}),
              pd.DataFrame({"region": list("ABC"), "revenue": [5.0, 3, 2]}),
              pd.DataFrame({"a": [1.0, 2, 3, 4, 5], "b": [2.0, 1, 4, 3, 6]})]
    for df, q in zip(frames, ["monthly revenue", "revenue by category", "share of revenue by region", "x"]):
        r = build_chart(df, q)
        assert r.figure is not None
        lay = layout(r.figure)
        assert lay.get("autosize") is True and "width" not in lay
        json.dumps(D(r.figure), default=str)


# ============================================================ real data: investigation charts
def _march():
    sales, orders = load_sales(), load_orders()
    return sales, investigate_revenue_change(sales, orders, "2025-03")


def test_investigation_produces_all_eight_charts_with_data_from_the_report():
    sales, r = _march()
    charts = {c.id: c for c in build_revenue_investigation_charts(r, sales)}
    assert list(charts) == ["revenue_trend", "category_comparison", "category_change", "customer_contribution",
                            "aov_comparison", "revenue_split", "region_comparison", "region_heatmap"]
    assert all(c.figure is not None and c.title and c.description for c in charts.values())

    ms = monthly_summary(sales)
    trend = D(charts["revenue_trend"].figure)["data"][0]
    assert len(trend["y"]) == 24 and close(sum(L(trend["y"])), ms["revenue"].sum(), 1e-3)
    assert "-8.8%" in charts["revenue_trend"].title

    comp = D(charts["category_comparison"].figure)["data"]
    ct = r.category_table
    assert close(sum(L(comp[0]["y"])), ct["prev_revenue"].sum(), 1e-3) and close(sum(L(comp[1]["y"])), ct["revenue"].sum(), 1e-3)

    change = D(charts["category_change"].figure)["data"][0]
    assert close(sum(L(change["x"])), r.summary["change"], 1e-3)               # bars add up to the net change
    assert L(change["y"])[0] == "Electronics"                                  # biggest decrease first

    cust = D(charts["customer_contribution"].figure)["data"][0]
    assert close(sum(L(cust["x"])), sum(v["revenue_effect"] for k, v in r.customer_buckets.items()
                                        if k != "flat"), 1e-3)

    aov = D(charts["aov_comparison"].figure)["data"][0]
    assert close(L(aov["y"])[0], r.summary["prev_aov"], 1e-6) and close(L(aov["y"])[1], r.summary["aov"], 1e-6)
    assert "-7.5%" in charts["aov_comparison"].title

    split = D(charts["revenue_split"].figure)["data"][0]
    assert close(sum(L(split["x"])), r.summary["change"], 1e-3)
    assert "not proof of cause" in note_texts(charts["revenue_split"].figure)

    heat = D(charts["region_heatmap"].figure)["data"][0]
    window = [m for m in sorted(sales["order_month"].unique()) if m <= "2025-03"][-6:]
    expected = sales[sales["order_month"].isin(window)]["revenue"].sum()
    got = sum(v for row in heat["z"] for v in L(row) if v is not None)
    assert close(got, expected, 1e-3) and heat["zmin"] == 0 and len(heat["x"]) == 6
    json.dumps([D(c.figure) for c in charts.values()], default=str)


def test_investigation_charts_for_an_increase_use_the_same_honest_framing():
    sales, orders = load_sales(), load_orders()
    r = investigate_revenue_change(sales, orders, "2025-05")
    charts = {c.id: c for c in build_revenue_investigation_charts(r, sales)}
    assert "+12.9%" in charts["revenue_trend"].title and "+7.6%" in charts["aov_comparison"].title
    change = D(charts["category_change"].figure)["data"][0]
    assert L(change["y"])[0] == r.category_table.iloc[0]["category"]
    assert close(sum(L(change["x"])), r.summary["change"], 1e-3)


def test_investigation_charts_do_not_hardcode_numbers():
    sales, r = _march()
    other = investigate_revenue_change(sales, load_orders(), "2024-11")
    a = {c.id: c.title for c in build_revenue_investigation_charts(r, sales)}
    b = {c.id: c.title for c in build_revenue_investigation_charts(other, sales)}
    assert a["revenue_trend"] != b["revenue_trend"] and a["aov_comparison"] != b["aov_comparison"]
    assert "2024-10" in b["category_comparison"] and "2024-11" in b["category_comparison"]


# ============================================================ real data: automatic selection
def test_sample_questions_get_the_expected_chart_types():
    expected = {"What is our total revenue?": "kpi", "Show monthly revenue": "line",
                "Monthly revenue by category": "line", "Revenue by category": "bar",
                "Top 10 customers by revenue": "hbar", "Share of revenue by region": "donut",
                "Revenue by region and category": "heatmap", "Orders versus revenue by product": "scatter",
                "What is the average order value by segment?": "bar"}
    results = {q: res for q, _, res in demo.build_samples()}
    assert set(results) == set(expected)
    for q, kind in expected.items():
        assert results[q].kind == kind, (q, results[q].kind)
        assert results[q].figure is not None


def test_chart_values_match_the_sql_result_they_came_from():
    df = execute_query("SELECT category, SUM(revenue) AS revenue FROM vw_sales GROUP BY category").dataframe
    d = D(build_chart(df, "Revenue by category").figure)["data"][0]
    assert close(sum(L(d["y"])), df["revenue"].sum(), 1e-3)
    assert sorted(L(d["x"])) == sorted(df["category"])
    top = execute_query("SELECT customer_id, SUM(revenue) AS revenue FROM vw_sales GROUP BY customer_id "
                        "ORDER BY revenue DESC LIMIT 10").dataframe
    t = D(build_chart(top, "Top 10 customers by revenue").figure)["data"][0]
    assert close(sum(L(t["x"])), top["revenue"].sum(), 1e-3) and L(t["y"])[0].startswith("Customer ")


def test_demo_page_is_written(tmp_path=None):
    import tempfile
    from pathlib import Path
    out = Path(tmp_path) if tmp_path else Path(tempfile.mkdtemp())
    sales, r = _march()
    charts = build_revenue_investigation_charts(r, sales)
    page = demo.write_page(out / "p.html", "Title <b>", [(c, "") for c in charts], "intro")
    text = page.read_text(encoding="utf-8")
    assert text.startswith("<!doctype html>") and "Title &lt;b&gt;" in text and text.count("<section>") == 8
