"""
tests/test_insights.py  -  run with:  python -m pytest tests/test_insights.py -v

Offline: a scripted fake LLM is used, so no API calls are made. The real model is measured with
python -m tests.live_insight_eval
"""
import json

import pandas as pd

from src.ai.evidence import EvidencePack, evidence_from_query, evidence_from_revenue_report
from src.ai.insight_generator import (CAUSAL_RE, InsightFormatError, InsightGenerator, build_template_insight,
                                      parse_insight_json, verify_insight)
from src.ai.llm_client import LLMError
from src.ai.number_check import AllowedNumbers, extract_numbers, find_unverified
from src.ai.sql_generator import SQLGenerator
from src.analytics.data_access import load_orders, load_sales
from src.analytics.revenue_drop import investigate_revenue_change
from src.services.nl2sql import NL2SQLEngine
from src.services.orchestrator import Conversation, Orchestrator
from src.sql.query_executor import execute_query
from tests import live_insight_eval


# ====================================================================== helpers
def _fenced(sql):
    return f"```sql\n{sql}\n```"


def _evidence_from_prompt(message: str) -> dict:
    return json.loads(message[message.index("{"): message.rindex("}") + 1])


def good_reply(ev: dict, **override) -> str:
    """What a well-behaved model would answer: it only repeats the evidence."""
    facts = ev["facts"]
    data = {
        "executive_summary": facts[0]["statement"],
        "key_findings": [{"text": f["statement"], "evidence": [f["id"]]} for f in facts[:3]],
        "performance_breakdown": [],
        "business_interpretation": "The facts above describe what changed.",
        "possible_reasons": [],
        "recommendations": [{"action": "Track this measure every month.", "based_on": [facts[0]["id"]]}],
        "confidence": {"level": "medium", "reasons": ["The numbers come from the database."]},
        "limitations": ["This is an observational comparison."],
    }
    data.update(override)
    return json.dumps(data)


class ScriptedLLM:
    """Returns the given replies in order (a reply may be a callable(system, messages) or an exception)."""

    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []

    def generate(self, system, messages, temperature=0.0, max_tokens=4096):
        self.calls.append({"system": system, "messages": messages})
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r(system, messages) if callable(r) else r


class SmartLLM:
    """Answers SQL requests from a lookup table and insight requests with a well-behaved reply."""

    def __init__(self, sql_by_question):
        self.sql_by_question, self.calls = sql_by_question, []

    def generate(self, system, messages, temperature=0.0, max_tokens=4096):
        self.calls.append({"system": system, "messages": messages})
        if "SQL engine" in system:
            return self.sql_by_question[messages[-1]["content"].replace("Question: ", "", 1)]
        return good_reply(_evidence_from_prompt(messages[0]["content"]))


_DATA = {}


def data():
    if not _DATA:
        _DATA["sales"], _DATA["orders"] = load_sales(), load_orders()
    return _DATA["sales"], _DATA["orders"]


def march_pack(question="Why did revenue decrease in March?"):
    sales, orders = data()
    return evidence_from_revenue_report(investigate_revenue_change(sales, orders, "2025-03"), question,
                                        "SELECT 1")


def ev_of(pack):
    return json.loads(pack.prompt_json())


def generator(*replies, repairs=1):
    llm = ScriptedLLM(*replies)
    return InsightGenerator(llm=llm, max_repairs=repairs), llm


# ====================================================================== number checking
def test_extract_numbers_reads_indian_money_percent_and_counts():
    toks = {t.text: t for t in extract_numbers(
        "Revenue fell 8.8% (₹65.55 lakh to ₹59.77 lakh), AOV ₹14,868, 402 orders, ₹1.5 Cr, 5,78,000 rupees")}
    assert toks["8.8%"].value == 8.8 and toks["₹59.77 lakh"].value == 5977000
    assert toks["₹14,868"].value == 14868 and toks["402"].value == 402
    assert toks["₹1.5 Cr"].value == 15000000 and toks["5,78,000"].value == 578000


def test_dates_list_markers_and_word_fragments_are_not_numbers():
    text = "From 2025-02 to 2025-03 and in March 2025.\n1. First\n2) Second. Q1 and 3rd place."
    assert [t.text for t in extract_numbers(text)] == []


def test_matching_allows_rounding_but_not_invention():
    allowed = AllowedNumbers(["Revenue fell 8.8% (₹65.55 lakh to ₹59.77 lakh); 402 orders in 2025-03"],
                             raw=[8.84, 5977000.0])
    for ok in ["8.8%", "8.84%", "9%", "₹59.77 lakh", "₹59.8 lakh", "₹60 lakh", "402 orders", "₹65.55 lakh",
               "in 2025", "-8.8%"]:
        assert find_unverified(ok, allowed) == [], ok
    for bad in ["12%", "₹61 lakh", "403 orders", "₹99.9 lakh", "in 2023", "2,500 customers"]:
        assert find_unverified(bad, allowed) != [], bad


def test_checker_ignores_the_evidence_ids_and_judges_every_number():
    allowed = AllowedNumbers(["402 orders"])
    assert find_unverified("402 orders, then 7 and 7 and 9", allowed) == ["7", "9"]       # de-duplicated, in order


# ====================================================================== evidence pack
def test_evidence_pack_contains_facts_hypotheses_tables_but_not_meta():
    pack = march_pack()
    d = pack.prompt_dict()
    assert "meta" not in d and set(d) >= {"question", "facts", "hypotheses_not_confirmed", "tables", "definitions",
                                           "limitations", "sql"}
    ids = pack.fact_ids()
    for needed in ["revenue_change", "volume_vs_aov", "category_changes", "customer_buckets", "high_value_customers"]:
        assert needed in ids
    assert {h["id"] for h in pack.hypotheses} <= {"category_reasons", "aov_reasons", "high_value_reasons"}
    assert set(ids).isdisjoint({h["id"] for h in pack.hypotheses})
    assert len(pack.prompt_json()) < 12000
    sent = json.loads(pack.prompt_json())                       # what the AI actually receives
    assert sent["facts"][0]["id"] == "revenue_change"
    sent_fact_ids = {f["id"] for f in sent["facts"]}
    sent_hyp_ids = {h["id"] for h in sent["hypotheses_not_confirmed"]}
    assert sent_hyp_ids and sent_fact_ids.isdisjoint(sent_hyp_ids)       # hypotheses never arrive as facts
    assert all("not confirmed" in h["statement"].lower() or "cannot be established" in h["statement"].lower()
               or "may reflect" in h["statement"].lower() for h in sent["hypotheses_not_confirmed"])


def test_evidence_numbers_are_exactly_what_the_ai_may_quote():
    pack = march_pack()
    allowed = pack.allowed_numbers()
    for ok in ["₹59.77 lakh", "8.8%", "402 orders", "408", "Electronics", "23.7%", "57 customers", "top 5%"]:
        assert find_unverified(ok, allowed) == [], ok
    for bad in ["₹77.7 lakh", "10 customers", "77%"]:
        assert find_unverified(bad, allowed) != [], bad


def test_query_result_evidence_has_descriptive_facts_and_a_table():
    df = pd.DataFrame({"category": ["A", "B", "C"], "revenue": [600000.0, 300000.0, 100000.0]})
    pack = evidence_from_query("Revenue by category", "SELECT ...", df)
    st = {f["id"]: f["statement"] for f in pack.facts}
    assert "3 row(s)" in st["result_overview"] and st["top_item"] == "A is highest with ₹6.00 lakh."
    assert "60.0%" in st["total_and_share"] and len(pack.tables["result"]) == 3
    # averages are never "totalled"
    avg = evidence_from_query("aov by segment", "S", pd.DataFrame({"segment": ["x", "y"],
                                                                   "average_order_value": [10.0, 20.0]}))
    assert "total_and_share" not in avg.fact_ids()
    one = evidence_from_query("total", "S", pd.DataFrame({"total_revenue": [170726714.3]}))
    assert one.facts[1]["statement"] == "Total revenue is ₹17.07 crore."
    labelled = evidence_from_query("best category", "S", pd.DataFrame({"category": ["Electronics"],
                                                                       "revenue": [76792681.65]}))
    assert labelled.facts[1]["statement"] == "For Electronics, revenue is ₹7.68 crore."


def test_row_labels_in_facts_read_naturally():
    top = pd.DataFrame({"customer_id": [9, 10, 3], "revenue": [9457000.0, 5686000.0, 5244000.0]})
    st = {f["id"]: f["statement"] for f in evidence_from_query("Top customers", "S", top).facts}
    assert st["top_item"] == "Customer 9 is highest with ₹94.57 lakh."
    assert st["bottom_item"] == "Customer 3 is lowest with ₹52.44 lakh."
    assert "Customer 9 accounts for" in st["total_and_share"] and "9.0" not in " ".join(st.values())
    floaty = pd.DataFrame({"customer_id": [9.0, 10.0, 3.0], "revenue": [9457000.0, 5686000.0, 5244000.0]})
    assert evidence_from_query("Top customers", "S", floaty).facts[1]["statement"] == "Customer 9 is highest with ₹94.57 lakh."
    one = evidence_from_query("best", "S", pd.DataFrame({"customer_id": [9], "revenue": [9457000.0]}))
    assert one.facts[1]["statement"] == "For Customer 9, revenue is ₹94.57 lakh."
    trend = evidence_from_query("trend", "S", pd.DataFrame({"order_month": ["2025-01", "2025-02", "2025-03"],
                                                            "revenue": [1e6, 2e6, 1.5e6]}))
    assert "in 2025-01" in trend.facts[1]["statement"] and "in 2025-02" in trend.facts[2]["statement"]


# ====================================================================== parsing and verification
def test_parse_accepts_fenced_json_and_surrounding_prose():
    reply = good_reply(ev_of(march_pack()))
    for wrapped in [reply, f"```json\n{reply}\n```", f"Here is the analysis:\n{reply}\nHope this helps."]:
        ins = parse_insight_json(wrapped, "q")
        assert ins.executive_summary and ins.key_findings and ins.confidence["level"] == "medium"


def test_parse_rejects_bad_structures_with_actionable_messages():
    ev = ev_of(march_pack())
    cases = {"not json at all": "JSON", "{broken": "JSON", good_reply(ev, executive_summary=""): "executive_summary",
             good_reply(ev, key_findings=[]): "key_findings",
             good_reply(ev, confidence={"level": "certain", "reasons": []}): "confidence.level"}
    for text, expect in cases.items():
        try:
            parse_insight_json(text, "q")
        except InsightFormatError as exc:
            assert expect in str(exc), (text[:30], str(exc))
            continue
        raise AssertionError(f"accepted: {text[:40]}")


def test_verification_flags_each_kind_of_problem():
    pack = march_pack()
    ev = ev_of(pack)
    first = ev["facts"][0]["id"]

    def issues(**override):
        return verify_insight(parse_insight_json(good_reply(ev, **override), "q"), pack)

    assert issues() == []
    assert any("₹99.9 lakh" in i for i in issues(executive_summary="Revenue fell by ₹99.9 lakh."))
    assert any("because" in i for i in issues(business_interpretation="Sales fell because of Electronics."))
    assert any("nope" in i for i in issues(key_findings=[{"text": "A finding.", "evidence": ["nope"]}]))
    assert any("based_on" in i for i in issues(recommendations=[{"action": "Do something.", "based_on": []}]))
    assert any("recommendation" in i for i in issues(recommendations=[]))
    assert any("2031" in i for i in issues(business_interpretation="This will matter in 2031."))
    # hypotheses and limitations may talk about causes; facts may not
    ok = issues(possible_reasons=[{"text": "It may be because of pricing.", "evidence": [first],
                                   "to_confirm": "Price history"}],
                limitations=["Data cannot show what caused the change."])
    assert ok == []


def test_disclaimers_about_causes_are_allowed_but_claims_are_not():
    pack = march_pack()
    ev = ev_of(pack)

    def issues(**override):
        return verify_insight(parse_insight_json(good_reply(ev, **override), "q"), pack)

    for fine in ["The data cannot show what caused the change.", "Whether this caused the decline cannot be established.",
                 "The database does not explain what causes the drop.", "There is no evidence about why it fell."]:
        assert issues(business_interpretation=fine) == [], fine
    for claim in ["Electronics caused the decline.", "Sales fell because customers left.",
                  "The drop was driven by discounts."]:
        found = issues(business_interpretation=claim)
        assert found and claim[:20] in found[0], claim            # the problem names the offending sentence
    # a disclaimer in one sentence does not excuse a claim in the next
    mixed = issues(business_interpretation="The data cannot show the full picture. Sales fell because of Electronics.")
    assert mixed and "Sales fell because of Electronics." in mixed[0]


def test_unverified_number_messages_show_the_sentence_they_came_from():
    pack = march_pack()
    ev = ev_of(pack)
    msg = verify_insight(parse_insight_json(good_reply(ev, business_interpretation="Looking ahead to 2026, "
                                                       "revenue should recover."), "q"), pack)[0]
    assert "2026" in msg and "Looking ahead" in msg


def test_rejected_ai_reply_is_kept_for_debugging():
    pack = march_pack()
    bad = good_reply(ev_of(pack), executive_summary="Revenue fell by ₹99.9 lakh.")
    gen, _ = generator(bad, bad)
    ins = gen.generate(pack)
    assert ins.source == "template" and "99.9 lakh" in ins.verification["rejected_reply"]


def test_causal_wording_pattern():
    for w in ["because", "caused by", "due to", "led to", "resulted in", "driven by", "thanks to"]:
        assert CAUSAL_RE.search(f"Sales fell {w} Electronics")
    for w in ["coincides with", "accounts for 91% of the decrease", "not proof of cause", "within the range"]:
        assert not CAUSAL_RE.search(w)


# ====================================================================== generator: repair and fallback
def test_good_answer_is_accepted_on_the_first_try():
    pack = march_pack()
    gen, llm = generator(lambda s, m: good_reply(_evidence_from_prompt(m[0]["content"])))
    ins = gen.generate(pack)
    assert ins.source == "llm" and ins.verification["passed"] and ins.verification["llm_calls"] == 1
    assert len(llm.calls) == 1 and "EVIDENCE" in llm.calls[0]["messages"][0]["content"]
    assert "JSON" in llm.calls[0]["system"] and ins.fallback_reason == ""


def test_invented_number_is_repaired_once():
    pack = march_pack()
    ev = ev_of(pack)
    bad = good_reply(ev, executive_summary="Revenue fell by ₹99.9 lakh.")
    gen, llm = generator(bad, good_reply(ev))
    ins = gen.generate(pack)
    assert ins.source == "llm" and ins.verification["attempts"] == 2 and len(llm.calls) == 2
    repair_msg = llm.calls[1]["messages"][-1]["content"]
    assert "₹99.9 lakh" in repair_msg and llm.calls[1]["messages"][-2]["content"] == bad
    assert "₹99.9" not in ins.to_markdown()


def test_persistent_invention_falls_back_to_a_verified_summary():
    pack = march_pack()
    ev = ev_of(pack)
    bad = good_reply(ev, executive_summary="Revenue fell by ₹99.9 lakh.")
    gen, llm = generator(bad, bad)
    ins = gen.generate(pack)
    assert ins.source == "template" and len(llm.calls) == 2 and ins.fallback_reason
    assert ins.verification["passed"] is True and ins.verification["template_problems"] == []
    assert any("₹99.9 lakh" in i for i in ins.verification["issues"])
    assert "₹99.9" not in ins.to_markdown() and "₹59.77 lakh" in ins.to_markdown()


def test_causal_claim_unknown_ids_and_bad_json_are_all_repairable():
    pack = march_pack()
    ev = ev_of(pack)
    good = good_reply(ev)
    for bad in [good_reply(ev, business_interpretation="Revenue fell because customers left."),
                good_reply(ev, key_findings=[{"text": "A finding.", "evidence": ["made_up"]}]),
                "I cannot produce JSON, sorry.",
                good_reply(ev, confidence={"level": "sure", "reasons": []})]:
        gen, llm = generator(bad, good)
        ins = gen.generate(pack)
        assert ins.source == "llm" and ins.verification["attempts"] == 2, bad[:50]
    gen, llm = generator("nonsense", "still nonsense")
    ins = gen.generate(pack)
    assert ins.source == "template" and any("Format problem" in i for i in ins.verification["issues"])


def test_llm_outage_still_returns_a_correct_insight():
    pack = march_pack()
    gen, llm = generator(LLMError("LLM error (429): rate limit"))
    ins = gen.generate(pack)
    assert ins.source == "template" and "unavailable" in ins.fallback_reason.lower()
    assert ins.verification["llm_calls"] == 0 and ins.verification["passed"] is True
    assert ins.executive_summary.startswith("Revenue decreased by 8.8%")


def test_repairs_can_be_disabled():
    pack = march_pack()
    bad = good_reply(ev_of(pack), executive_summary="Revenue fell by ₹99.9 lakh.")
    gen, llm = generator(bad, repairs=0)
    assert gen.generate(pack).source == "template" and len(llm.calls) == 1


# ====================================================================== deterministic fallback
def test_template_insight_passes_verification_for_every_month():
    sales, orders = data()
    months = sorted(sales["order_month"].unique())[1:]
    assert len(months) == 23
    for month in months:
        report = investigate_revenue_change(sales, orders, month)
        pack = evidence_from_revenue_report(report, f"Why did revenue change in {month}?")
        ins = build_template_insight(pack)
        assert verify_insight(ins, pack) == [], month
        assert ins.source == "template" and ins.recommendations and ins.key_findings
        assert all(h["evidence"][0] in {x["id"] for x in pack.hypotheses} for h in ins.possible_reasons)


def test_template_insight_does_not_confirm_a_wrong_premise():
    sales, orders = data()
    up = evidence_from_revenue_report(investigate_revenue_change(sales, orders, "2025-05"),
                                      "Why did revenue decrease in May?")
    assert build_template_insight(up).executive_summary.startswith("Revenue did not decrease: it increased.")
    down = evidence_from_revenue_report(investigate_revenue_change(sales, orders, "2025-03"),
                                        "Why did revenue increase in March?")
    assert build_template_insight(down).executive_summary.startswith("Revenue did not increase: it decreased.")


def test_template_insight_tells_the_march_story_with_honest_confidence():
    ins = build_template_insight(march_pack())
    text = ins.to_markdown()
    assert "Electronics" in ins.business_interpretation and "sustained trend" in ins.business_interpretation
    assert "within the usual range of monthly fluctuation" in ins.executive_summary
    assert ins.confidence["level"] in ("low", "medium") and ins.confidence["level"] != "high"
    for heading in ["Executive summary", "Key findings", "Performance breakdown", "Business interpretation",
                    "Possible reasons (hypotheses, not confirmed)", "Recommendations",
                    "Confidence and data limitations"]:
        assert f"## {heading}" in text
    assert all(r["based_on"] for r in ins.recommendations)
    assert not CAUSAL_RE.search(" ".join(f["text"] for f in ins.key_findings))


def test_template_insight_for_ordinary_query_results():
    for q, sql in [("Revenue by category", "SELECT category, SUM(revenue) AS revenue FROM vw_sales GROUP BY category"),
                   ("Monthly revenue", "SELECT order_month, SUM(revenue) AS revenue FROM vw_sales GROUP BY order_month"),
                   ("Total revenue", "SELECT SUM(revenue) AS total_revenue FROM vw_sales"),
                   ("Top customers", "SELECT customer_id, SUM(revenue) AS revenue FROM vw_sales GROUP BY customer_id "
                                     "ORDER BY 2 DESC LIMIT 10")]:
        df = execute_query(sql).dataframe
        pack = evidence_from_query(q, sql, df)
        ins = build_template_insight(pack)
        assert verify_insight(ins, pack) == [], q
        assert ins.confidence["level"] == "high" and ins.possible_reasons == []


# ====================================================================== orchestrator
class NoSQLEngine:
    def ask(self, *a, **k):
        raise AssertionError("the SQL engine must not be used for a revenue-change question")


def test_revenue_question_uses_analytics_not_the_sql_engine():
    llm = ScriptedLLM(lambda s, m: good_reply(_evidence_from_prompt(m[0]["content"])))
    orch = Orchestrator(engine=NoSQLEngine(), insights=InsightGenerator(llm=llm))
    r = orch.ask("Why did revenue decrease in March?")
    assert r.route == "revenue_change" and r.status == "success" and r.ok
    assert r.report.month == "2025-03" and len(r.charts) == 8
    assert "'2025-02', '2025-03'" in r.sql and list(r.dataframe["order_month"]) == ["2025-02", "2025-03"]
    assert abs(r.dataframe["revenue"].iloc[1] - r.report.summary["revenue"]) < 0.01      # SQL agrees with analytics
    assert r.insight.source == "llm" and r.llm_calls == 1 and len(llm.calls) == 1


def test_revenue_question_without_a_known_month_asks_for_one():
    orch = Orchestrator(engine=NoSQLEngine(), insights=InsightGenerator(llm=ScriptedLLM()))
    for q in ["Why did revenue drop?", "Why did revenue decrease in June 2030?"]:
        r = orch.ask(q)
        assert r.status == "needs_clarification" and "2024-01" in r.message and r.insight is None and not r.ok


def test_sql_route_end_to_end():
    sql = "SELECT category, SUM(revenue) AS revenue FROM vw_sales GROUP BY category"
    llm = SmartLLM({"Revenue by category": _fenced(sql)})
    orch = Orchestrator(engine=NL2SQLEngine(SQLGenerator(llm=llm, schema_text="S")),
                        insights=InsightGenerator(llm=llm))
    r = orch.ask("Revenue by category")
    assert r.route == "sql" and r.status == "success" and r.dataframe.shape == (6, 2)
    assert [c.kind for c in r.charts] == ["bar"] and r.insight.source == "llm"
    assert r.llm_calls == 2 and "Electronics" in r.insight.to_markdown()


def test_blocked_and_unanswerable_questions_get_no_insight():
    llm = SmartLLM({"Delete all orders": "DELETE FROM orders", "What is the weather?": "CANNOT_ANSWER: not in data"})
    orch = Orchestrator(engine=NL2SQLEngine(SQLGenerator(llm=llm, schema_text="S")),
                        insights=InsightGenerator(llm=llm))
    r = orch.ask("Delete all orders")
    assert r.status == "rejected" and r.insight is None and not r.charts and not r.ok
    r = orch.ask("What is the weather?")
    assert r.status == "cannot_answer" and r.insight is None and r.llm_calls == 1
    assert orch.ask("   ").status == "invalid_question"
    assert execute_query("SELECT COUNT(*) AS n FROM orders").dataframe["n"].iloc[0] == 11643


def test_empty_result_has_no_chart_or_insight():
    llm = SmartLLM({"Find a missing order": _fenced("SELECT * FROM orders WHERE order_id = -1")})
    orch = Orchestrator(engine=NL2SQLEngine(SQLGenerator(llm=llm, schema_text="S")),
                        insights=InsightGenerator(llm=llm))
    r = orch.ask("Find a missing order")
    assert r.status == "empty" and r.ok and r.insight is None and r.charts == []


def test_insight_outage_does_not_hide_the_data():
    sql = "SELECT category, SUM(revenue) AS revenue FROM vw_sales GROUP BY category"
    sql_llm = SmartLLM({"Revenue by category": _fenced(sql)})
    down = ScriptedLLM(LLMError("LLM error (503): unavailable"))
    orch = Orchestrator(engine=NL2SQLEngine(SQLGenerator(llm=sql_llm, schema_text="S")),
                        insights=InsightGenerator(llm=down))
    r = orch.ask("Revenue by category")
    assert r.status == "success" and r.dataframe is not None and r.charts
    assert r.insight.source == "template" and "unavailable" in r.insight.fallback_reason.lower()


def test_chart_failure_is_reported_but_does_not_hide_the_insight():
    import src.visualization.chart_generator as cg
    sql = "SELECT category, SUM(revenue) AS revenue FROM vw_sales GROUP BY category"
    llm = SmartLLM({"Revenue by category": _fenced(sql)})
    orch = Orchestrator(engine=NL2SQLEngine(SQLGenerator(llm=llm, schema_text="S")),
                        insights=InsightGenerator(llm=llm))
    original = cg.build_chart
    cg.build_chart = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom"))
    try:
        r = orch.ask("Revenue by category")
    finally:
        cg.build_chart = original
    assert r.status == "success" and r.insight is not None and r.charts == []
    assert any("chart" in w.lower() and "boom" in w for w in r.warnings)


def test_follow_up_questions_receive_the_previous_sql():
    s1 = "SELECT COUNT(*) AS orders FROM orders"
    s2 = "SELECT COUNT(*) AS orders FROM orders WHERE order_date >= '2025-01-01'"
    llm = SmartLLM({"How many orders?": _fenced(s1), "And in 2025?": _fenced(s2)})
    orch = Orchestrator(engine=NL2SQLEngine(SQLGenerator(llm=llm, schema_text="S")),
                        insights=InsightGenerator(llm=llm))
    convo = Conversation()
    orch.ask("How many orders?", convo)
    orch.ask("And in 2025?", convo)
    sql_calls = [c for c in llm.calls if "SQL engine" in c["system"]]
    second = sql_calls[1]["messages"]
    assert second[0]["content"] == "Question: How many orders?" and s1 in second[1]["content"]
    assert second[-1]["content"] == "Question: And in 2025?" and len(convo.turns) == 2
    assert convo.history() == [("How many orders?", s1), ("And in 2025?", s2)]


def test_revenue_route_does_not_pollute_sql_follow_up_history():
    llm = ScriptedLLM(lambda s, m: good_reply(_evidence_from_prompt(m[0]["content"])))
    orch = Orchestrator(engine=NoSQLEngine(), insights=InsightGenerator(llm=llm))
    convo = Conversation()
    orch.ask("Why did revenue decrease in March?", convo)
    assert convo.history() == [] and len(convo.turns) == 1


# ====================================================================== live-evaluation harness (offline check)
def test_insight_eval_harness_scores_a_well_behaved_model():
    sql = {
        "Which product category generated the highest revenue?": _fenced(
            "SELECT category, SUM(revenue) AS revenue FROM vw_sales GROUP BY category ORDER BY revenue DESC LIMIT 1"),
        "Who are our top 10 customers by revenue?": _fenced(
            "SELECT customer_id, SUM(revenue) AS revenue FROM vw_sales GROUP BY customer_id ORDER BY revenue DESC LIMIT 10"),
        "Show monthly revenue for 2025.": _fenced(
            "SELECT order_month, SUM(revenue) AS revenue FROM vw_sales WHERE order_month LIKE '2025-%' "
            "GROUP BY order_month ORDER BY order_month"),
        "What is the average order value by customer segment?": _fenced(
            "SELECT segment, SUM(revenue) * 1.0 / COUNT(DISTINCT order_id) AS average_order_value FROM vw_sales "
            "GROUP BY segment"),
        "What is the weather in Delhi today?": "CANNOT_ANSWER: not in the database",
    }
    llm = SmartLLM(sql)
    orch = Orchestrator(engine=NL2SQLEngine(SQLGenerator(llm=llm, schema_text="S")), insights=InsightGenerator(llm=llm))
    results = live_insight_eval.run_eval(orch, verbose=False)
    failed = [(r["id"], r["reason"]) for r in results if not r["passed"]]
    # question 2 needs the word "increase": a model that only echoes facts does say "increased" in the headline
    assert failed == [], failed
    text = live_insight_eval.summarize(results)
    assert "verified: 7/7" in text and "first try: 7" in text and "Fell back to the verified summary: 0/7" in text
    assert next(r for r in results if r["id"] == 4)["charts"] == ["kpi"]
    wrong_premise = next(r for r in results if r["id"] == 2)
    assert wrong_premise["source"] == "llm" and wrong_premise["route"] == "revenue_change"
    assert next(r for r in results if r["id"] == 8)["status"] == "cannot_answer"
