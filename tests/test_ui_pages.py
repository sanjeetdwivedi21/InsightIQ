"""
tests/test_ui_pages.py  -  run with:  python -m pytest tests/test_ui_pages.py -v

Runs each Streamlit page headlessly with Streamlit's own AppTest and checks that nothing crashes and that
the main pieces appear. A scripted fake AI is plugged in, so no API calls are made. Skipped automatically if
Streamlit is not installed.
"""
import os
import tempfile
from pathlib import Path

import pytest

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest

from src.ai.insight_generator import InsightGenerator  # noqa: E402
from src.ai.sql_generator import SQLGenerator  # noqa: E402
from src.reports.report_store import ReportStore  # noqa: E402
from src.services.history_store import HistoryStore  # noqa: E402
from src.services.nl2sql import NL2SQLEngine  # noqa: E402
from src.services.orchestrator import Orchestrator  # noqa: E402
from tests.test_insights import SmartLLM, _fenced  # noqa: E402

BASE = Path(__file__).resolve().parent.parent
SQL = {"Revenue by category": _fenced("SELECT category, SUM(revenue) AS revenue FROM vw_sales GROUP BY category"),
       "Delete all orders": "DELETE FROM orders"}


def make_app(page: str, store: HistoryStore | None = None, reports: ReportStore | None = None):
    llm = SmartLLM(SQL)
    orch = Orchestrator(engine=NL2SQLEngine(SQLGenerator(llm=llm, schema_text="S")), insights=InsightGenerator(llm=llm))
    at = AppTest.from_file(str(BASE / page), default_timeout=120)
    at.session_state["_orchestrator_override"] = orch
    at.session_state["_history_override"] = store or HistoryStore(Path(tempfile.mkdtemp()) / "app.db")
    at.session_state["_report_override"] = reports or ReportStore(Path(tempfile.mkdtemp()) / "reports.db")
    return at, orch


def texts(elements) -> str:
    return " ".join(str(e.value) for e in elements)


def test_home_page_runs():
    at, _ = make_app("views/home.py")
    at.run()
    assert not at.exception
    assert "InsightIQ" in texts(at.title)


def test_the_router_in_app_py_starts_on_the_home_page():
    at, _ = make_app("app.py")
    at.run()
    assert not at.exception
    assert "InsightIQ" in texts(at.title)


def test_dashboard_shows_the_five_headline_numbers():
    at, _ = make_app("pages/1_Dashboard.py")
    at.run()
    assert not at.exception
    assert len(at.metric) == 5
    values = {m.label: m.value for m in at.metric}
    assert values["Total revenue"] == "₹17.07 Cr" and values["Completed orders"] == "10,188"
    assert values["Total profit"] == "₹4.55 Cr" and values["Average order value"] == "₹16,758"
    assert len(at.markdown) > 0 and len(at.sidebar.select_slider) == 1


def test_data_explorer_lists_tables_and_switches_table():
    at, _ = make_app("pages/3_Data_Explorer.py")
    at.run()
    assert not at.exception and len(at.dataframe) >= 2
    at.selectbox[0].select("order_items").run()
    assert not at.exception and len(at.dataframe) >= 2


def test_ai_analyst_answers_a_question_and_stores_it():
    store = HistoryStore(Path(tempfile.mkdtemp()) / "app.db")
    at, _ = make_app("pages/2_AI_Analyst.py", store)
    at.run()
    assert not at.exception and len(at.chat_message) == 0
    at.chat_input[0].set_value("Revenue by category").run()
    assert not at.exception
    assert len(at.chat_message) == 2 and len(at.tabs) >= 1 and len(at.dataframe) >= 1
    assert store.count() == 1 and store.list().iloc[0]["status"] == "success"
    at.chat_input[0].set_value("Delete all orders").run()                    # blocked, but the page keeps working
    assert not at.exception and len(at.chat_message) == 4
    assert [s for s in store.list()["status"]] == ["rejected", "success"]


def test_example_button_asks_the_revenue_question():
    store = HistoryStore(Path(tempfile.mkdtemp()) / "app.db")
    at, _ = make_app("pages/2_AI_Analyst.py", store)
    at.run()
    at.sidebar.button[0].click().run()
    assert not at.exception and store.count() == 1
    assert store.list().iloc[0]["route"] == "revenue_change"


def test_question_limit_protects_the_api_quota():
    old = os.environ.get("MAX_QUESTIONS_PER_SESSION")
    os.environ["MAX_QUESTIONS_PER_SESSION"] = "1"
    try:
        store = HistoryStore(Path(tempfile.mkdtemp()) / "app.db")
        at, _ = make_app("pages/2_AI_Analyst.py", store)
        at.run()
        at.chat_input[0].set_value("Revenue by category").run()
        at.chat_input[0].set_value("Revenue by category").run()
        assert not at.exception and store.count() == 1
        assert "limit" in texts(at.warning).lower()
    finally:
        if old is None:
            os.environ.pop("MAX_QUESTIONS_PER_SESSION", None)
        else:
            os.environ["MAX_QUESTIONS_PER_SESSION"] = old


def test_history_and_reports_pages_with_no_data_and_with_data():
    store = HistoryStore(Path(tempfile.mkdtemp()) / "app.db")
    for page in ("pages/4_Query_History.py", "pages/5_Reports.py"):
        at, _ = make_app(page, store)
        at.run()
        assert not at.exception and "No" in texts(at.info)
    _, orch = make_app("app.py", store)
    store.add(orch.ask("Revenue by category"))
    at, _ = make_app("pages/4_Query_History.py", store)
    at.run()
    assert not at.exception and len(at.dataframe) >= 1 and len(at.code) >= 1
    at, _ = make_app("pages/5_Reports.py", store)
    at.run()
    assert not at.exception and len(at.download_button) == 3


def labels(at) -> list[str]:
    return [b.label for b in at.download_button]


def test_ai_analyst_creates_a_pdf_report_that_stays_downloadable():
    reports = ReportStore(Path(tempfile.mkdtemp()) / "reports.db")
    at, _ = make_app("pages/2_AI_Analyst.py", reports=reports)
    at.run()
    at.chat_input[0].set_value("Revenue by category").run()
    assert "Download the PDF report" not in labels(at)
    at.button("turn-0-pdf").click().run()
    assert not at.exception and reports.count() == 1
    assert reports.get(1)["pdf"][:5] == b"%PDF-" and "Download the PDF report" in labels(at)
    at.chat_input[0].set_value("Revenue by category").run()                 # still there after another rerun
    assert not at.exception and "Download the PDF report" in labels(at)


def test_reports_page_makes_a_pdf_for_an_earlier_analysis_and_lists_it():
    store = HistoryStore(Path(tempfile.mkdtemp()) / "app.db")
    reports = ReportStore(Path(tempfile.mkdtemp()) / "reports.db")
    _, orch = make_app("app.py", store, reports)
    store.add(orch.ask("Revenue by category"))
    at, _ = make_app("pages/5_Reports.py", store, reports)
    at.run()
    assert not at.exception and "No PDF reports have been created yet." in texts(at.info)
    at.button("report-create").click().run()
    assert not at.exception and reports.count() == 1
    assert "Download the PDF report" in labels(at) and "Download this report" in labels(at)
    at.button("saved-delete").click().run()
    assert not at.exception and reports.count() == 0
