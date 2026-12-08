"""
tests/test_reports.py  -  run with:  python -m pytest tests/test_reports.py -v

PDF reports: fonts (the ₹ sign), chart images, the data a report is built from, the ReportLab document, the
report store and the history-to-report pipeline. Tests that read the text back out of the PDF need the
`pypdf` package (pip install pypdf); they are skipped quietly if it is missing.
"""
import io
import re
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from reportlab.platypus import Paragraph

import src.reports.report_builder as report_builder
from src.ai.evidence import EvidencePack
from src.ai.insight_generator import Insight, InsightGenerator, build_template_insight
from src.ai.sql_generator import SQLGenerator
from src.analytics.common import fmt_pct
from src.reports import fonts
from src.reports.pipeline import create_report, report_for_history_entry, result_from_history
from src.reports.report_builder import ReportError, _cell, build_report_data
from src.reports.report_generator import build_story, esc, generate_pdf
from src.reports.report_store import ReportStore, display_frame, make_filename
from src.reports.static_charts import figure_to_png
from src.services.history_store import HistoryStore
from src.services.nl2sql import NL2SQLEngine
from src.services.orchestrator import AnalysisResult, Orchestrator
from src.sql.query_executor import execute_query
from src.visualization.chart_generator import (bar_chart, build_chart, donut_chart, empty_figure, heatmap_chart,
                                               kpi_figure, line_chart, scatter_chart)
from src.visualization.formatting import kpi_money
from tests.test_insights import SmartLLM, _fenced

WHEN = datetime(2026, 12, 5, 19, 42, tzinfo=timezone.utc)
SQL = {"Revenue by category": _fenced("SELECT category, SUM(revenue) AS revenue FROM vw_sales GROUP BY category"),
       "Who are our top 10 customers by revenue?": _fenced(
           "SELECT customer_id, SUM(revenue) AS revenue FROM vw_sales GROUP BY customer_id ORDER BY revenue DESC LIMIT 10")}
_CACHE = {}


def orchestrator():
    if "orch" not in _CACHE:
        llm = SmartLLM(SQL)
        _CACHE["orch"] = Orchestrator(engine=NL2SQLEngine(SQLGenerator(llm=llm, schema_text="S")),
                                      insights=InsightGenerator(llm=llm))
    return _CACHE["orch"]


def result(question):
    if question not in _CACHE:
        _CACHE[question] = orchestrator().ask(question)
    return _CACHE[question]


def data_frames():
    return orchestrator().data()


def pdf_text(pdf: bytes):
    """All text in the PDF with every space removed (so wrapping does not matter), or None without pypdf."""
    try:
        import pypdf
    except ImportError:
        return None
    reader = pypdf.PdfReader(io.BytesIO(pdf))
    return re.sub(r"\s+", "", "".join(page.extract_text() for page in reader.pages))


def squash(text: str) -> str:
    return re.sub(r"\s+", "", text)


def tmp_path(name: str) -> Path:
    return Path(tempfile.mkdtemp()) / name


# ====================================================================== fonts
def test_fonts_support_the_rupee_sign():
    f = fonts.setup_fonts()
    assert f["rupee"] is True and f["regular"] == "InsightIQ" and f["bold"] == "InsightIQ-Bold"
    assert fonts.pdf_safe("₹59.77 lakh ▲ 5%") == "₹59.77 lakh ▲ 5%"


def test_fallback_fonts_never_print_a_black_box():
    saved = dict(fonts._state)
    try:
        fonts._state.clear()
        fonts._state.update(regular="Helvetica", bold="Helvetica-Bold", italic="Helvetica-Oblique", mono="Courier",
                            rupee=False)
        assert fonts.pdf_safe("₹5 ▲ 3% · ▼") == "Rs 5 up  3% - down "
    finally:
        fonts._state.clear()
        fonts._state.update(saved)


# ====================================================================== static charts
def png_info(png: bytes):
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    img = Image.open(io.BytesIO(png)).convert("L")
    return img.size, float(np.asarray(img).std())


def test_every_investigation_chart_becomes_a_real_image():
    r = result("Why did revenue decrease in March?")
    assert len(r.charts) == 8
    for c in r.charts:
        (w, h), spread = png_info(figure_to_png(c.figure))
        assert w >= 900 and 200 <= h <= 1300 and spread > 10, (c.id, w, h, spread)


def test_every_chart_type_renders():
    months = [f"2025-{m:02d}" for m in range(1, 7)]
    frames = [
        (pd.DataFrame({"total_revenue": [170726714.3]}), "What is our total revenue?"),
        (pd.DataFrame({"order_month": months, "revenue": [5e6, 6e6, 7e6, 6e6, 8e6, 9e6]}), "monthly revenue"),
        (pd.DataFrame({"order_month": months * 2, "category": ["A"] * 6 + ["B"] * 6, "revenue": np.arange(12) * 1e5}),
         "monthly revenue by category"),
        (pd.DataFrame({"category": list("ABCD"), "revenue": [4e5, 3e5, 2e5, 1e5]}), "revenue by category"),
        (pd.DataFrame({"customer_id": range(1, 11), "revenue": np.arange(10, 0, -1) * 1e5}), "Top 10 customers"),
        (pd.DataFrame({"region": list("ABCDE"), "revenue": [5e6, 4e6, 3e6, 2e6, 1e6]}), "share of revenue by region"),
        (pd.DataFrame({"region": list("ABC") * 3, "category": sorted(list("XYZ") * 3), "revenue": np.arange(9) * 1e5}),
         "revenue by region and category"),
        (pd.DataFrame({"orders": [1.0, 2, 3, 4, 5, 6], "revenue": [2e5, 3e5, 5e5, 4e5, 8e5, 9e5]}), "orders versus revenue"),
    ]
    kinds = set()
    for df, q in frames:
        res = build_chart(df, q)
        assert res.figure is not None, q
        png_info(figure_to_png(res.figure))
        kinds.add(res.kind)
    assert kinds == {"kpi", "line", "bar", "hbar", "donut", "heatmap", "scatter"}


def test_gaps_empty_figures_and_cards_render():
    gap = pd.DataFrame({"month": ["2025-01", "2025-02", "2025-03"], "revenue": [1e6, float("nan"), 3e6]})
    for fig in (line_chart(gap, "month", ["revenue"], "Gap"), empty_figure("No data"),
                kpi_figure([dict(label="Revenue", value=5977000.0, unit="money", delta_pct=-8.8),
                            dict(label="Orders", value=402.0, unit="count", delta_pct=5.0)], title="Cards")):
        png_info(figure_to_png(fig))


def test_the_translator_accepts_plain_dicts_and_numpy_arrays():
    fig = {"data": [{"type": "bar", "x": np.array(["a", "b"]), "y": np.array([1.0, 3.0]), "orientation": "v",
                     "marker": {"color": ("#0072B2", "#D55E00")}, "text": ["₹1", "₹3"], "textposition": "outside"}],
           "layout": {"title": {"text": "Plain dict"}, "xaxis": {"type": "category"},
                      "yaxis": {"rangemode": "tozero", "tickvals": [0, 2, 4], "ticktext": ["₹0", "₹2", "₹4"],
                                "title": {"text": "Revenue (₹)"}}}}
    png_info(figure_to_png(fig))


# ====================================================================== report data
def test_revenue_report_data_uses_the_computed_numbers():
    sales, orders = data_frames()
    r = result("Why did revenue decrease in March?")
    d = build_report_data(r, sales, orders, WHEN)
    s = r.report.summary
    assert d.question == "Why did revenue decrease in March?" and d.generated_at == WHEN and d.route == "revenue_change"
    k = {x["label"]: x for x in d.kpis}
    assert k["Revenue, 2025-03"]["value"] == kpi_money(s["revenue"]) == "₹59.77 L"
    assert k["Revenue, 2025-03"]["delta"] == f"{fmt_pct(s['change_pct'])} vs 2025-02" == "-8.8% vs 2025-02"
    assert k["Completed orders"]["value"] == "402" and k["Average order value"]["value"] == "₹14,868"
    assert "2025-03" in d.kpi_heading and "2025-02" in d.kpi_heading
    titles = [t["title"] for t in d.tables]
    assert titles[0].startswith("Revenue by category") and "Customer groups" in titles
    cat = d.tables[0]
    assert cat["rows"][0][0] == "Electronics" and cat["rows"][0][3] == "-₹6.91 lakh" and cat["rows"][0][4] == "-23.7%"
    assert all(not re.fullmatch(r"-?[\d,]+\.\d\d", c) for row in cat["rows"] for c in row)      # no raw decimals
    assert len(d.charts) == 8 and all(c["png"][:4] == b"\x89PNG" for c in d.charts)
    assert d.data_period == "2024-01 to 2025-12" and d.facts and d.hypotheses and d.definitions
    assert d.insight is r.insight and d.sql == r.sql


def test_query_report_data_has_overall_kpis_and_a_trimmed_table():
    sales, orders = data_frames()
    d = build_report_data(result("Revenue by category"), sales, orders, WHEN)
    k = {x["label"]: x["value"] for x in d.kpis}
    assert k["Total revenue"] == "₹17.07 Cr" and k["Total profit"] == "₹4.55 Cr" and k["Completed orders"] == "10,188"
    assert "2024-01 to 2025-12" in d.kpi_heading and "2025-12 vs 2025-11" in d.kpi_heading
    assert all("(" not in x["delta"] for x in d.kpis)                           # the month pair is said once, in the heading
    assert d.tables[0]["title"] == "Query result" and len(d.tables[0]["rows"]) == 6

    big = AnalysisResult("Many rows", route="sql", status="success", dataframe=pd.DataFrame({"n": range(45)}),
                         insight=result("Revenue by category").insight, sql="SELECT 1")
    t = build_report_data(big, sales, orders, WHEN).tables[0]
    assert len(t["rows"]) == 20 and "first 20 of 45 rows" in t["note"]


def test_cell_formatting():
    assert _cell(9, "customer_id") == "9" and _cell(9.0, "customer_id") == "9"
    assert _cell(5977000.0, "revenue") == "₹59.77 lakh" and _cell(23.7, "pct_change") == "23.7%"
    assert _cell(-691431.25, "change", {"change": "money"}) == "-₹6.91 lakh" and _cell(402, "orders") == "402"
    assert _cell(None, "x") == "" and _cell(float("nan"), "x") == "" and _cell("Electronics", "category") == "Electronics"


def test_a_report_needs_a_successful_analysis_with_an_insight():
    sales, orders = data_frames()
    ok = result("Revenue by category")
    for bad in [None, AnalysisResult("q", status="error"), AnalysisResult("q", status="empty"),
                AnalysisResult("q", status="success", insight=None)]:
        try:
            build_report_data(bad, sales, orders)
        except ReportError as exc:
            assert "insight" in str(exc) or "analysis" in str(exc)
            continue
        raise AssertionError(bad)
    assert build_report_data(ok, sales, orders).insight is ok.insight


def test_one_broken_chart_does_not_stop_the_report():
    sales, orders = data_frames()
    original = report_builder.figure_to_png
    report_builder.figure_to_png = lambda fig: (_ for _ in ()).throw(RuntimeError("no pixels"))
    try:
        d = build_report_data(result("Revenue by category"), sales, orders, WHEN)
    finally:
        report_builder.figure_to_png = original
    assert d.charts == [] and any("no pixels" in w for w in d.warnings)
    assert generate_pdf(d)[:5] == b"%PDF-"


# ====================================================================== the document
HEADINGS_FULL = ["Executive summary", "Key figures", "Key findings", "Analytical breakdown", "Visualizations",
                 "Business interpretation", "Possible reasons (hypotheses, not confirmed)", "Recommendations",
                 "Confidence and limitations", "Assumptions and definitions", "Appendix"]


def headings(data):
    return [p.getPlainText() for p in build_story(data) if isinstance(p, Paragraph) and p.style.name == "h1"]


def march_data():
    """The March report with a full insight (hypotheses and recommendations), so every section is present."""
    sales, orders = data_frames()
    r = result("Why did revenue decrease in March?")
    d = build_report_data(r, sales, orders, WHEN)
    d.insight = build_template_insight(r.evidence, "The AI was not used for this test.")
    return d


def test_the_report_has_every_required_section_in_order():
    assert headings(march_data()) == HEADINGS_FULL
    sales, orders = data_frames()
    plain = build_report_data(result("Revenue by category"), sales, orders, WHEN)
    plain.insight = build_template_insight(plain_pack(plain))                      # no hypotheses, no charts of interest
    h = headings(plain)
    assert "Possible reasons (hypotheses, not confirmed)" not in h and h[0] == "Executive summary" and h[-1] == "Appendix"


def plain_pack(data):
    return EvidencePack("query_result", data.question, data.sql, [{"id": "result_overview", "statement": "6 rows."},
                                                                  {"id": "top_item", "statement": "A is highest."}],
                        [], {}, [], ["Descriptive only."], {})


def test_the_pdf_contains_the_insight_the_facts_and_the_date():
    data = march_data()
    pdf = generate_pdf(data)
    assert pdf[:5] == b"%PDF-" and pdf.rstrip()[-5:] == b"%%EOF"
    text = pdf_text(pdf)
    if text is None:
        return
    ins = data.insight
    must = [data.question, ins.executive_summary, "Generated05Dec2026,19:42UTC", "InsightIQanalysisreport",
            "Confidence:" + ins.confidence["level"].upper()]
    must += [i["text"] for i in ins.key_findings] + [i["action"] for i in ins.recommendations]
    must += [i["text"] for i in ins.possible_reasons] + ins.limitations + data.facts[:3]
    for piece in must:
        assert squash(piece) in text, piece[:60]
    assert "Toconfirm:" in text and squash("(hypotheses, not confirmed)") in text
    assert text.index(squash("Facts computed from the data")) > text.index(squash("Recommendations"))
    assert "₹59.77" in text and "₹65.55" in text                                        # the rupee sign survives


def test_no_section_heading_is_left_alone_at_the_bottom_of_a_page():
    d = march_data()
    pdf = generate_pdf(d)
    try:
        import pypdf
    except ImportError:
        return
    marker = squash("InsightIQ  |  AI Business Analyst")                 # the running header is written after the body
    titles = [squash(h) for h in HEADINGS_FULL] + [squash(t["title"]) for t in d.tables]
    for i, page in enumerate(pypdf.PdfReader(io.BytesIO(pdf)).pages, 1):
        body = squash(page.extract_text())
        body = body[:body.index(marker)] if marker in body else body
        assert not any(body.endswith(t) for t in titles), f"page {i} ends with a heading"


def test_pages_are_numbered_and_the_pdf_has_metadata():
    pdf = generate_pdf(march_data())
    try:
        import pypdf
    except ImportError:
        return
    reader = pypdf.PdfReader(io.BytesIO(pdf))
    n = len(reader.pages)
    assert n >= 5
    assert reader.metadata.title.startswith("InsightIQ report: Why did revenue decrease in March?")
    assert reader.metadata.author == "InsightIQ"
    for i, page in enumerate(reader.pages, 1):
        assert squash(f"Page {i} of {n}") in squash(page.extract_text()), i


def test_hostile_and_unusual_text_cannot_break_or_inject_into_the_pdf():
    sales, orders = data_frames()
    evil = "<b>bold</b> & <script>alert(1)</script> ₹ é 🙂 कर {{x}} %(y)s"
    r = result("Revenue by category")
    d = build_report_data(r, sales, orders, WHEN)
    d.question = evil
    d.insight = Insight.from_dict(dict(r.insight.to_dict(), executive_summary=evil))
    story_text = " ".join(p.getPlainText() for p in build_story(d) if isinstance(p, Paragraph))
    assert "<b>bold</b>" in story_text and "<script>alert(1)</script>" in story_text      # shown as text, not obeyed
    assert esc("a < b & c") == "a &lt; b &amp; c"
    assert generate_pdf(d)[:5] == b"%PDF-"


def test_very_long_content_still_makes_a_valid_multi_page_report():
    sales, orders = data_frames()
    r = result("Revenue by category")
    d = build_report_data(r, sales, orders, WHEN)
    d.question = "Why " * 125
    findings = [{"text": f"Finding {i}: " + "word " * 40, "evidence": []} for i in range(60)]
    d.insight = Insight.from_dict(dict(r.insight.to_dict(), key_findings=findings,
                                       executive_summary="x" * 3000 + " " + "y" * 200))
    d.sql = "SELECT " + ", ".join(f"col_{i}" for i in range(200)) + " FROM vw_sales"
    pdf = generate_pdf(d)
    assert pdf[:5] == b"%PDF-"
    try:
        import pypdf
    except ImportError:
        return
    assert len(pypdf.PdfReader(io.BytesIO(pdf)).pages) >= 4


def test_report_generation_is_fast_enough_for_a_button_click():
    started = time.time()
    generate_pdf(march_data())
    assert time.time() - started < 20


# ====================================================================== report store
def test_report_store_keeps_the_exact_pdf_and_lists_it():
    store = ReportStore(tmp_path("app.db"))
    pdf = b"%PDF-1.4 fake " + bytes(range(256))
    rid = store.add(pdf, "Why did revenue decrease in March?", "revenue_change", history_id=7, generated_at=WHEN)
    rec = store.get(rid)
    assert rec["pdf"] == pdf and rec["filename"] == "insightiq_report_20261205_194200.pdf" == make_filename(WHEN)
    assert rec["size_bytes"] == len(pdf) and rec["created_at"] == "2026-12-05 19:42:00"
    df = store.list()
    assert list(df.columns) == ["id", "created_at", "question", "route", "size_kb", "filename"] and len(df) == 1
    shown = display_frame(df)
    assert list(shown["Type"]) == ["Revenue investigation"] and "Size (KB)" in shown.columns
    assert store.get(999) is None


def test_report_store_keeps_only_the_newest_reports_and_survives_restarts():
    path = tmp_path("app.db")
    store = ReportStore(path, max_reports=3)
    ids = [store.add(b"%PDF-" + bytes([i]), f"q{i}", "sql") for i in range(5)]
    assert store.count() == 3 and list(store.list()["id"]) == ids[:1:-1] and store.get(ids[0]) is None
    again = ReportStore(path)
    assert again.count() == 3
    again.delete(ids[-1])
    assert again.count() == 2 and ReportStore(path).get(ids[-1]) is None


def test_reports_and_history_can_share_one_app_database():
    path = tmp_path("app.db")
    history, reports = HistoryStore(path), ReportStore(path)
    history.add(result("Revenue by category"))
    reports.add(b"%PDF-x", "q", "sql")
    assert history.count() == 1 and reports.count() == 1
    history.clear()
    assert reports.count() == 1


# ====================================================================== pipeline
def test_create_report_builds_stores_and_returns_the_same_pdf():
    sales, orders = data_frames()
    store = ReportStore(tmp_path("app.db"))
    pdf, name, rid = create_report(result("Revenue by category"), sales, orders, store, generated_at=WHEN)
    assert pdf[:5] == b"%PDF-" and name == "insightiq_report_20261205_194200.pdf"
    assert store.get(rid)["pdf"] == pdf and store.get(rid)["question"] == "Revenue by category"
    pdf2, _, rid2 = create_report(result("Revenue by category"), sales, orders, None, generated_at=WHEN)
    assert rid2 is None and pdf2[:5] == b"%PDF-"


def history_entry(question):
    store = HistoryStore(tmp_path("app.db"))
    return store.get(store.add(orchestrator().ask(question)))


def test_a_history_entry_rebuilds_into_the_same_report_without_the_ai():
    sales, orders = data_frames()
    for question in ["Why did revenue decrease in March?", "Revenue by category",
                     "Who are our top 10 customers by revenue?"]:
        entry = history_entry(question)
        rebuilt = result_from_history(entry, sales, orders)                      # takes no AI: there is none to call
        live = orchestrator().ask(question)
        a, b = build_report_data(rebuilt, sales, orders, WHEN), build_report_data(live, sales, orders, WHEN)
        assert rebuilt.insight.to_dict() == Insight.from_dict(entry["insight"]).to_dict()
        assert a.kpis == b.kpis and a.tables == b.tables and len(a.charts) == len(b.charts) and a.facts == b.facts
        assert rebuilt.route == entry["route"] and rebuilt.sql == entry["sql"]
        store = ReportStore(tmp_path("r.db"))
        pdf, name, rid = report_for_history_entry(entry, sales, orders, store, generated_at=WHEN)
        assert pdf[:5] == b"%PDF-" and store.get(rid)["pdf"] == pdf


def test_rebuilding_refuses_incomplete_or_tampered_entries():
    sales, orders = data_frames()
    good = history_entry("Revenue by category")
    before = execute_query("SELECT COUNT(*) AS n FROM orders").dataframe["n"].iloc[0]
    cases = {
        "no insight": dict(good, insight=None),
        "write statement": dict(good, sql="DELETE FROM orders"),
        "stacked statement": dict(good, sql="SELECT 1; DROP TABLE orders"),
        "unknown table": dict(good, sql="SELECT * FROM secrets"),
        "revenue route without a month": dict(good, route="revenue_change", sql="", question="Why did revenue drop?"),
    }
    for label, entry in cases.items():
        try:
            result_from_history(entry, sales, orders)
        except ReportError as exc:
            assert str(exc), label
            continue
        raise AssertionError(label)
    assert execute_query("SELECT COUNT(*) AS n FROM orders").dataframe["n"].iloc[0] == before
    fallback = dict(history_entry("Why did revenue decrease in March?"), sql="")           # month from the question
    assert result_from_history(fallback, sales, orders).report.month == "2025-03"


def test_insight_round_trips_through_a_dictionary():
    ins = result("Why did revenue decrease in March?").insight
    again = Insight.from_dict(ins.to_dict())
    assert again.to_dict() == ins.to_dict() and Insight.from_dict({**ins.to_dict(), "junk": 1}).question == ins.question
