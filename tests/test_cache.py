"""
tests/test_cache.py  -  run with:  python -m pytest tests/test_cache.py -v

The answer cache: it must save AI calls, but never serve an unchecked, stale or tampered answer.
"""
import json
import os
import tempfile
import time
from pathlib import Path

import pandas as pd

from src.ai.cache import AnswerCache
from src.ai.evidence import evidence_from_query
from src.ai.insight_generator import Insight, InsightGenerator
from src.ai.sql_generator import SQLGenerator
from src.services.nl2sql import NL2SQLEngine
from src.services.orchestrator import Orchestrator
from tests.test_insights import ScriptedLLM, SmartLLM, _evidence_from_prompt, _fenced, good_reply

SQL = _fenced("SELECT category, SUM(revenue) AS revenue FROM vw_sales GROUP BY category")


def new_cache(**kw):
    return AnswerCache(Path(tempfile.mkdtemp()) / "app.db", **kw)


def pack(question="Revenue by category"):
    df = pd.DataFrame({"category": ["A", "B", "C"], "revenue": [600000.0, 300000.0, 100000.0]})
    return evidence_from_query(question, "SELECT 1", df)


def reply(m):
    return good_reply(_evidence_from_prompt(m[0]["content"]))


def echo(system, messages):
    return reply(messages)


# ====================================================================== the cache itself
def test_cache_stores_by_kind_expires_and_keeps_only_the_newest():
    c = new_cache(ttl_seconds=0.2, max_rows=3)
    k = AnswerCache.key("a", "b")
    assert k == AnswerCache.key("a", "b") and k != AnswerCache.key("a", "c") and k != AnswerCache.key("ab", "")
    c.put("sql", k, "SELECT 1")
    assert c.get("sql", k) == "SELECT 1" and c.get("insight", k) is None          # kinds never mix
    time.sleep(0.3)
    assert c.get("sql", k) is None                                                  # expired
    c2 = new_cache(max_rows=3)
    for i in range(5):
        c2.put("sql", f"k{i}", f"v{i}")
        time.sleep(0.01)
    assert c2.count() == 3 and c2.get("sql", "k0") is None and c2.get("sql", "k4") == "v4"
    assert AnswerCache(c2.path).count() == 3                                        # survives a restart
    c2.clear()
    assert c2.count() == 0


def test_cache_is_off_unless_switched_on():
    old = os.environ.get("LLM_CACHE")
    try:
        os.environ.pop("LLM_CACHE", None)
        assert AnswerCache.from_env() is None and InsightGenerator(llm=ScriptedLLM()).cache is None
        os.environ["LLM_CACHE"] = "off"
        assert AnswerCache.from_env() is None
        os.environ["LLM_CACHE"] = "ON"
        assert isinstance(AnswerCache.from_env(), AnswerCache)
    finally:
        if old is None:
            os.environ.pop("LLM_CACHE", None)
        else:
            os.environ["LLM_CACHE"] = old


# ====================================================================== insight cache
def test_a_verified_insight_is_reused_without_an_ai_call():
    cache, p = new_cache(), pack()
    llm = ScriptedLLM(echo)                                   # only ONE reply: a second AI call would fail
    gen = InsightGenerator(llm=llm, cache=cache)
    first = gen.generate(p)
    again = gen.generate(p)
    assert len(llm.calls) == 1 and first.verification["llm_calls"] == 1
    assert again.source == "llm" and again.verification == {"passed": True, "issues": [], "attempts": 0,
                                                            "llm_calls": 0, "cached": True}
    assert again.executive_summary == first.executive_summary and again.recommendations == first.recommendations


def test_a_different_question_or_data_is_a_cache_miss():
    cache = new_cache()
    llm = ScriptedLLM(echo, echo)
    gen = InsightGenerator(llm=llm, cache=cache)
    gen.generate(pack("Revenue by category"))
    gen.generate(pack("Which category is biggest?"))
    assert len(llm.calls) == 2 and cache.count() == 2


def test_a_tampered_cache_entry_is_rejected_and_the_ai_is_asked_again():
    cache, p = new_cache(), pack()
    forged = Insight.from_dict(dict(InsightGenerator(llm=ScriptedLLM(echo), cache=None).generate(p).to_dict(),
                                    executive_summary="Revenue is exactly ₹99.9 lakh."))
    key = AnswerCache.key(__import__("src.ai.prompts", fromlist=["x"]).INSIGHT_SYSTEM_PROMPT, p.prompt_json())
    cache.put("insight", key, json.dumps(forged.to_dict()))
    llm = ScriptedLLM(echo)
    result = InsightGenerator(llm=llm, cache=cache).generate(p)
    assert len(llm.calls) == 1 and "99.9" not in result.to_markdown()
    cache.put("insight", key, "this is not json")                                    # garbage is ignored too
    llm2 = ScriptedLLM(echo)
    assert InsightGenerator(llm=llm2, cache=cache).generate(p).source == "llm" and len(llm2.calls) == 1


def test_fallback_summaries_are_never_cached():
    cache, p = new_cache(), pack()
    bad = good_reply(json.loads(p.prompt_json()), executive_summary="Revenue is ₹99.9 lakh.")
    result = InsightGenerator(llm=ScriptedLLM(bad, bad), cache=cache).generate(p)
    assert result.source == "template" and cache.count() == 0


def test_without_a_cache_every_call_goes_to_the_ai():
    p, llm = pack(), ScriptedLLM(echo, echo)
    gen = InsightGenerator(llm=llm, cache=None)
    gen.generate(p)
    gen.generate(p)
    assert len(llm.calls) == 2


# ====================================================================== SQL cache
def engine(llm, cache):
    return NL2SQLEngine(SQLGenerator(llm=llm, schema_text="S"), cache=cache)


def sql_calls(llm):
    return [c for c in llm.calls if "SQL engine" in c["system"]]


def test_sql_that_worked_is_reused_without_an_ai_call():
    llm, cache = SmartLLM({"Revenue by category": SQL}), new_cache()
    eng = engine(llm, cache)
    first, second = eng.ask("Revenue by category"), eng.ask("Revenue by category")
    assert len(sql_calls(llm)) == 1 and first.llm_calls == 1 and second.llm_calls == 0
    assert second.status == "success" and second.attempts == 1 and second.sql == first.sql
    assert second.dataframe.equals(first.dataframe) and cache.count() == 1


def test_only_the_repaired_sql_is_cached_not_the_broken_one():
    bad = _fenced("SELECT nope FROM orders")
    llm, cache = ScriptedLLM(bad, SQL), new_cache()
    eng = engine(llm, cache)
    assert eng.ask("Revenue by category").attempts == 2
    again = eng.ask("Revenue by category")                                         # no replies left: must be a cache hit
    assert again.status == "success" and again.llm_calls == 0 and "nope" not in again.sql


def test_blocked_or_failing_sql_is_never_cached():
    cache = new_cache()
    assert engine(ScriptedLLM("DELETE FROM orders"), cache).ask("Delete all orders").status == "rejected"
    assert engine(ScriptedLLM(_fenced("SELECT x FROM orders"), _fenced("SELECT y FROM orders")), cache) \
        .ask("Broken question").status == "error"
    assert cache.count() == 0


def test_a_stale_cached_sql_falls_back_to_the_ai_and_is_replaced():
    llm, cache = SmartLLM({"Revenue by category": SQL}), new_cache()
    eng = engine(llm, cache)
    cache.put("sql", eng._cache_key("Revenue by category", None), "SELECT * FROM table_that_was_dropped")
    out = eng.ask("Revenue by category")
    assert out.status == "success" and out.llm_calls == 1
    assert eng.ask("Revenue by category").llm_calls == 0                           # the fresh SQL replaced the stale one


def test_a_follow_up_with_different_history_does_not_reuse_the_wrong_sql():
    eng = engine(SmartLLM({"And in 2025?": SQL}), new_cache())
    assert eng._cache_key("And in 2025?", [("q", "SELECT 1")]) != eng._cache_key("And in 2025?", [("q", "SELECT 2")])
    assert eng._cache_key("And in 2025?", None) != eng._cache_key("And in 2025?", [("q", "SELECT 1")])
    assert eng._cache_key("Revenue", None) == eng._cache_key("REVENUE", None)


def test_the_whole_pipeline_needs_no_ai_call_the_second_time():
    llm, cache = SmartLLM({"Revenue by category": SQL}), new_cache()
    orch = Orchestrator(engine=engine(llm, cache), insights=InsightGenerator(llm=llm, cache=cache))
    first, second = orch.ask("Revenue by category"), orch.ask("Revenue by category")
    assert first.llm_calls == 2 and second.llm_calls == 0 and len(llm.calls) == 2
    assert second.status == "success" and second.insight.verification["cached"] is True
    assert second.insight.executive_summary == first.insight.executive_summary