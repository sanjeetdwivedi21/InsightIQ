"""
tests/test_dashboard_services.py  -  run with:  python -m pytest tests/test_dashboard_services.py -v

The logic behind the dashboard pages (no Streamlit needed): overview numbers, data explorer, query history,
exports, database bootstrap and the overview charts. Requires Plotly and the database.
"""
import io
import json
import tempfile
from pathlib import Path

import pandas as pd

from database.bootstrap import database_is_ready, ensure_database
from database.connection import get_read_only_connection
from src.ai.insight_generator import InsightGenerator
from src.ai.sql_generator import SQLGenerator
from src.analytics.common import AnalyticsError, pct_change
from src.analytics.data_access import load_orders, load_sales
from src.analytics.revenue_analysis import monthly_summary
from src.services.dashboard_data import available_months, build_overview, filter_period
from src.services.data_explorer import column_stats, list_tables, preview, table_schema
from src.services.exports import dataframe_to_csv, entry_to_json, insight_to_markdown
from src.services.history_store import HistoryStore, display_frame
from src.services.nl2sql import NL2SQLEngine
from src.services.orchestrator import AnalysisResult, Orchestrator
from src.visualization.overview_charts import build_overview_charts
from tests.test_insights import SmartLLM, _fenced


def sql_scalar(sql):
    conn = get_read_only_connection()
    try:
        return conn.execute(sql).fetchone()[0]
    finally:
        conn.close()


def L(x):
    return [v.item() if hasattr(v, "item") else v for v in list(x)]


def make_orchestrator():
    llm = SmartLLM({"Revenue by category": _fenced("SELECT category, SUM(revenue) AS revenue FROM vw_sales "
                                                   "GROUP BY category"),
                    "Find a missing order": _fenced("SELECT * FROM orders WHERE order_id = -1")})
    return Orchestrator(engine=NL2SQLEngine(SQLGenerator(llm=llm, schema_text="S")), insights=InsightGenerator(llm=llm))


def new_store(**kw):
    return HistoryStore(Path(tempfile.mkdtemp()) / "app.db", **kw)


# ====================================================================== dashboard data
def test_overview_totals_match_plain_sql():
    sales, orders = load_sales(), load_orders()
    ov = build_overview(sales, orders)
    assert (ov.start, ov.end, ov.months) == ("2024-01", "2025-12", 24)
    assert abs(ov.kpis["revenue"] - sql_scalar("SELECT SUM(revenue) FROM vw_sales")) < 1
    assert abs(ov.kpis["profit"] - sql_scalar("SELECT SUM(profit) FROM vw_sales")) < 1
    assert ov.kpis["orders"] == sql_scalar("SELECT COUNT(DISTINCT order_id) FROM vw_sales")
    assert ov.kpis["customers"] == sql_scalar("SELECT COUNT(DISTINCT customer_id) FROM vw_sales")
    assert abs(ov.kpis["aov"] - ov.kpis["revenue"] / ov.kpis["orders"]) < 1e-6
    assert abs(ov.categories["revenue"].sum() - ov.kpis["revenue"]) < 1 and len(ov.regions) == 5


def test_overview_month_over_month_deltas():
    sales, orders = load_sales(), load_orders()
    ov = build_overview(sales, orders)
    ms = monthly_summary(sales).set_index("month")
    assert ov.delta_label == "2025-12 vs 2025-11"
    assert abs(ov.deltas["revenue"] - pct_change(ms.loc["2025-12", "revenue"], ms.loc["2025-11", "revenue"])) < 1e-9
    assert abs(ov.deltas["orders"] - pct_change(ms.loc["2025-12", "orders"], ms.loc["2025-11", "orders"])) < 1e-9
    assert set(ov.deltas) == {"revenue", "profit", "orders", "customers", "aov"}


def test_overview_respects_the_chosen_period():
    sales, orders = load_sales(), load_orders()
    ov = build_overview(sales, orders, "2025-01", "2025-03")
    assert ov.months == 3 and ov.delta_label == "2025-03 vs 2025-02"
    expected = sql_scalar("SELECT SUM(revenue) FROM vw_sales WHERE order_month BETWEEN '2025-01' AND '2025-03'")
    assert abs(ov.kpis["revenue"] - expected) < 1
    assert abs(ov.deltas["revenue"] + 8.8) < 0.1                      # March 2025 vs February 2025 (the planted drop)
    one = build_overview(sales, orders, "2025-05", "2025-05")
    assert one.months == 1 and one.delta_label == "" and all(v is None for v in one.deltas.values())


def test_overview_rejects_bad_periods():
    sales, orders = load_sales(), load_orders()
    for start, end in [("2025-06", "2025-01"), ("March", "2025-01"), ("2030-01", "2030-06")]:
        try:
            build_overview(sales, orders, start, end)
        except AnalyticsError as exc:
            assert str(exc)
            continue
        raise AssertionError((start, end))
    try:
        build_overview(sales, orders, "2025-06", "2025-01")
    except AnalyticsError as exc:
        assert "after the end month" in str(exc)                         # the reason is given, not a vague failure
    assert available_months(sales)[0] == "2024-01" and len(available_months(sales)) == 24
    assert available_months(sales.head(0)) == []
    s, o = filter_period(sales, orders, "2024-01", "2024-01")
    assert set(s["order_month"]) == {"2024-01"} and set(o["order_month"]) == {"2024-01"}


# ====================================================================== overview charts
def test_overview_charts_use_the_overview_numbers():
    ov = build_overview(load_sales(), load_orders())
    charts = {c.id: c for c in build_overview_charts(ov)}
    assert list(charts) == ["revenue_trend", "aov_trend", "category_performance", "region_share", "region_heatmap"]
    assert all(c.figure is not None for c in charts.values())
    trend = charts["revenue_trend"].figure.to_dict()["data"]
    assert [t["name"] for t in trend] == ["Revenue", "Profit"]
    assert abs(sum(L(trend[0]["y"])) - ov.kpis["revenue"]) < 1 and abs(sum(L(trend[1]["y"])) - ov.kpis["profit"]) < 1
    cat = charts["category_performance"].figure.to_dict()["data"]
    assert abs(sum(L(cat[0]["y"])) - ov.kpis["revenue"]) < 1 and len(cat) == 2
    donut = charts["region_share"].figure.to_dict()["data"][0]
    assert abs(sum(L(donut["values"])) - ov.kpis["revenue"]) < 1
    heat = charts["region_heatmap"].figure.to_dict()["data"][0]
    assert len(L(heat["x"])) == 12 and heat["zmin"] == 0
    json.dumps([c.figure.to_dict() for c in charts.values()], default=str)


def test_overview_charts_survive_a_one_month_period():
    ov = build_overview(load_sales(), load_orders(), "2025-05", "2025-05")
    charts = {c.id: c for c in build_overview_charts(ov)}
    assert charts["region_heatmap"].figure is None and charts["region_heatmap"].kind == "table"
    assert charts["revenue_trend"].figure is not None


# ====================================================================== data explorer
def test_table_list_counts_match_the_database():
    t = list_tables().set_index("table")
    assert list(t.index) == ["customers", "products", "orders", "order_items", "payments", "vw_sales"]
    for name in ["customers", "products", "orders", "order_items", "payments", "vw_sales"]:
        assert t.loc[name, "rows"] == sql_scalar(f"SELECT COUNT(*) FROM {name}"), name
    assert t.loc["vw_sales", "type"] == "view" and t.loc["orders", "type"] == "table"


def test_schema_shows_keys_and_references():
    s = table_schema("orders").set_index("column")
    assert bool(s.loc["order_id", "primary_key"]) and s.loc["customer_id", "references"] == "customers.customer_id"
    assert bool(s.loc["status", "not_null"])
    assert table_schema("order_items").set_index("column").loc["product_id", "references"] == "products.product_id"


def test_preview_is_limited_and_table_names_cannot_be_abused():
    assert len(preview("orders", 10)) == 10 and len(preview("orders", 100000)) == 500 and len(preview("orders", 0)) == 1
    before = sql_scalar("SELECT COUNT(*) FROM orders")
    for bad in ["orders; DROP TABLE orders", "sqlite_master", "nope", "orders --", '"orders"']:
        for fn in (preview, table_schema, column_stats):
            try:
                fn(bad)
            except ValueError:
                continue
            raise AssertionError((fn.__name__, bad))
    assert sql_scalar("SELECT COUNT(*) FROM orders") == before


def test_column_statistics_are_correct():
    st_ = column_stats("products").set_index("column")
    assert st_.loc["category", "distinct"] == 6 and st_.loc["category", "type"] == "text"
    assert (st_["non_null"] + st_["nulls"] == 120).all()
    price = st_.loc["unit_price"]
    assert abs(price["mean"] - sql_scalar("SELECT AVG(unit_price) FROM products")) < 0.01
    assert price["min"] == sql_scalar("SELECT MIN(unit_price) FROM products")
    assert column_stats("customers").set_index("column").loc["city", "nulls"] == 0      # missing cities were filled


# ====================================================================== history store
def test_history_records_what_the_pipeline_did():
    orch, store = make_orchestrator(), new_store()
    r = orch.ask("Revenue by category")
    entry_id = store.add(r)
    e = store.get(entry_id)
    assert e["question"] == "Revenue by category" and e["status"] == "success" and e["route"] == "sql"
    assert e["sql"] == r.sql and e["row_count"] == 6 and e["llm_calls"] == 2 and e["elapsed_seconds"] > 0
    assert e["insight_source"] == "llm" and e["insight_verified"] == 1
    assert "## Executive summary" in e["insight_markdown"] and e["insight"]["source"] == "llm"
    assert e["created_at"].count("-") == 2 and e["warnings"] == []
    prev = store.result_preview(entry_id)
    assert list(prev.columns) == ["category", "revenue"] and len(prev) == 6
    assert abs(prev["revenue"].sum() - r.dataframe["revenue"].sum()) < 1e-6


def test_history_lists_newest_first_and_filters_safely():
    orch, store = make_orchestrator(), new_store()
    ids = [store.add(orch.ask("Revenue by category")), store.add(orch.ask("Find a missing order")),
           store.add(AnalysisResult("Delete all orders", status="rejected", message="blocked", sql="DELETE FROM orders"))]
    df = store.list()
    assert list(df["id"]) == ids[::-1] and list(df["status"]) == ["rejected", "empty", "success"]
    assert list(store.list(status="empty")["question"]) == ["Find a missing order"]
    assert list(store.list(search="category")["id"]) == [ids[0]]
    assert store.list(search="'; DROP TABLE query_history; --").empty and store.count() == 3
    assert len(store.list(limit=2)) == 2
    assert list(store.reportable()["id"]) == [ids[0]]                          # only successful analyses with insight
    assert store.get(99999) is None and store.result_preview(ids[2]) is None


def test_history_survives_a_restart_and_can_be_cleared():
    store = new_store()
    store.add(make_orchestrator().ask("Revenue by category"))
    again = HistoryStore(store.path)
    assert again.count() == 1 and again.list().iloc[0]["question"] == "Revenue by category"
    again.clear()
    assert HistoryStore(store.path).count() == 0


def test_history_keeps_only_the_newest_entries_and_a_small_preview():
    store = new_store(max_rows=3)
    big = AnalysisResult("big", dataframe=pd.DataFrame({"n": range(5000), "text": ["₹ ünïcode"] * 5000}))
    ids = [store.add(AnalysisResult(f"q{i}", status="success")) for i in range(4)] + [store.add(big)]
    assert store.count() == 3 and list(store.list()["id"]) == ids[:1:-1]
    prev = store.result_preview(ids[-1])
    assert len(prev) == 50 and prev.iloc[0]["text"] == "₹ ünïcode" and store.get(ids[-1])["row_count"] == 5000


def test_history_list_is_shown_with_readable_headings_and_rounded_seconds():
    orch, store = make_orchestrator(), new_store()
    store.add(orch.ask("Revenue by category"))
    store.add(AnalysisResult("Delete all orders", status="rejected", message="blocked", elapsed_seconds=0.04567))
    shown = display_frame(store.list())
    assert list(shown.columns) == ["#", "Time (UTC)", "Question", "Route", "Status", "Rows", "Seconds", "AI calls",
                                   "Answer by"]
    assert list(shown["Answer by"]) == ["", "AI"] and all(float(v) == round(float(v), 1) for v in shown["Seconds"])
    assert shown.iloc[0]["Seconds"] == 0.0                                  # 0.04567 s shows as 0.0
    assert display_frame(pd.DataFrame({"elapsed_seconds": [17.9022, 0.96]}))["Seconds"].tolist() == [17.9, 1.0]
    assert list(display_frame(pd.DataFrame({"insight_source": ["template", "llm", None],
                                            "elapsed_seconds": [1.234, 2.0, 0.0]}))["Answer by"]) == \
        ["verified summary", "AI", ""]


# ====================================================================== exports
def test_csv_export_is_spreadsheet_safe_and_round_trips():
    df = pd.DataFrame({"name": ["Aarav", "=HYPERLINK(\"x\")", "+1", "@cmd", "-text"], "value": [1.5, -2.0, 3.0, 4.0, 5.0]})
    raw = dataframe_to_csv(df)
    assert raw.startswith(b"\xef\xbb\xbf")                                      # BOM so Excel reads UTF-8
    back = pd.read_csv(io.BytesIO(raw))
    assert list(back["name"]) == ["Aarav", "'=HYPERLINK(\"x\")", "'+1", "'@cmd", "'-text"]
    assert list(back["value"]) == [1.5, -2.0, 3.0, 4.0, 5.0]                    # real numbers (even negative) untouched
    assert dataframe_to_csv(pd.DataFrame({"a": []})).decode("utf-8-sig").strip() == "a"


def test_markdown_and_json_exports_carry_the_context():
    md = insight_to_markdown("Why?", "## Executive summary\nText.", "SELECT 1", "llm", "2026-01-01 10:00:00").decode()
    assert "**Question:** Why?" in md and "```sql\nSELECT 1\n```" in md and "numbers verified" in md
    assert "built directly from the data" in insight_to_markdown("Q", "x", "", "template").decode()
    store = new_store()
    entry = store.get(store.add(make_orchestrator().ask("Revenue by category")))
    data = json.loads(entry_to_json(entry))
    assert data["question"] == "Revenue by category" and data["insight"]["source"] == "llm" and "result_json" not in data


# ====================================================================== database bootstrap
def test_bootstrap_builds_a_missing_database_with_identical_data_and_is_idempotent():
    d = Path(tempfile.mkdtemp())
    db, raw = d / "x.db", d / "raw"
    assert not database_is_ready(db)
    assert ensure_database(db, raw) is True and database_is_ready(db)
    assert ensure_database(db, raw) is False
    import sqlite3
    conn = sqlite3.connect(db)
    try:
        assert conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0] == 11643
        assert abs(conn.execute("SELECT SUM(revenue) FROM vw_sales").fetchone()[0] - 170726714.3) < 0.01
    finally:
        conn.close()
    db.write_bytes(b"this is not a database")                                   # a broken file is rebuilt, not trusted
    assert not database_is_ready(db) and ensure_database(db, raw) is True and database_is_ready(db)


# ====================================================================== orchestrator additions
def test_results_carry_timing_and_the_evidence_the_ai_saw():
    orch = make_orchestrator()
    r = orch.ask("Revenue by category")
    assert r.elapsed_seconds > 0 and r.evidence is not None and r.evidence.scope == "query_result"
    assert r.evidence.question == "Revenue by category" and r.evidence.facts
    m = orch.ask("Why did revenue decrease in March?")
    assert m.elapsed_seconds > 0 and m.evidence.scope == "revenue_change" and m.evidence.hypotheses
