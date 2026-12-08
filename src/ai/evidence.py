"""
src/ai/evidence.py

Builds the EVIDENCE PACK: the only information the AI is allowed to use when writing insights.
It holds the question, the SQL, the facts (already-worded statements computed by Python), the
hypotheses, small data tables, definitions and limitations. The set of numbers in the pack is
exactly the set of numbers the AI may quote (see number_check.py).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

import pandas as pd

from src.ai.number_check import AllowedNumbers, collect_numbers
from src.analytics.common import fmt_money, fmt_pct, pct_change, to_py
from src.visualization.chart_selector import classify_columns
from src.visualization.formatting import format_value, infer_unit, prettify

_AVERAGE_LIKE = re.compile(r"(aov|avg|average|mean|rate|margin|ratio|per_|_per|growth|change|pct|percent)", re.I)
REVENUE_DEFINITION = ("Revenue means Completed orders after discounts; cancelled and returned orders are excluded. "
                      "Average order value (AOV) is revenue divided by the number of completed orders.")


@dataclass
class EvidencePack:
    scope: str                                   # revenue_change | query_result
    question: str
    sql: str = ""
    facts: list = field(default_factory=list)            # [{id, statement}]
    hypotheses: list = field(default_factory=list)       # [{id, statement}] - NOT confirmed
    tables: dict = field(default_factory=dict)           # name -> list of row dicts
    definitions: list = field(default_factory=list)
    limitations: list = field(default_factory=list)
    meta: dict = field(default_factory=dict)             # used by the deterministic fallback, NOT sent to the AI

    def fact_ids(self) -> list[str]:
        return [f["id"] for f in self.facts]

    def evidence_ids(self) -> list[str]:
        return self.fact_ids() + [h["id"] for h in self.hypotheses]

    def prompt_dict(self) -> dict:
        return {
            "question": self.question, "scope": self.scope, "sql": self.sql,
            "facts": self.facts, "hypotheses_not_confirmed": self.hypotheses,
            "tables": self.tables, "definitions": self.definitions, "limitations": self.limitations,
        }

    def prompt_json(self) -> str:
        return json.dumps(self.prompt_dict(), ensure_ascii=False, indent=1, default=str)

    def allowed_numbers(self) -> AllowedNumbers:
        texts = [self.question, self.sql] + [f["statement"] for f in self.facts] \
            + [h["statement"] for h in self.hypotheses] + self.definitions + self.limitations
        return AllowedNumbers(texts, raw=collect_numbers(self.tables))


# --------------------------------------------------------------------------- helpers
def _rows(df: pd.DataFrame, columns: list[str], n: int, ndigits: int = 2) -> list[dict]:
    out = []
    for rec in df[columns].head(n).to_dict("records"):
        row = {}
        for k, v in rec.items():
            v = to_py(v)
            row[k] = round(v, ndigits) if isinstance(v, float) else v
        out.append(row)
    return out


def _fact(fid: str, statement: str) -> dict:
    return {"id": fid, "statement": statement}


# --------------------------------------------------------------------------- revenue-change report
def evidence_from_revenue_report(report, question: str = "", sql: str = "") -> EvidencePack:
    s = report.summary
    hv = report.high_value
    facts = [_fact(f["id"], f["statement"]) for f in report.facts]
    hyps = [_fact(h["id"], h["statement"]) for h in report.hypotheses]
    tables: dict = {
        "summary": [{k: (round(v, 2) if isinstance(v, float) else v) for k, v in s.items() if v is not None}],
    }
    ct = report.category_table
    if len(ct):
        tables["category_change"] = _rows(ct, ["category", "prev_revenue", "revenue", "change", "pct_change",
                                               "share_of_decreases_pct", "share_of_increases_pct"], 8)
    rt = report.region_table
    if len(rt):
        tables["region_change"] = _rows(rt, ["order_region", "prev_revenue", "revenue", "change", "pct_change"], 8)
    tables["customer_groups"] = [
        {"group": k, "customers": v["customers"], "revenue_effect": round(v["revenue_effect"], 2)}
        for k, v in report.customer_buckets.items() if v["customers"]]
    if report.decomposition:
        tables["volume_vs_aov_split"] = [{k: round(v, 2) for k, v in report.decomposition.items() if v is not None}]
    definitions = [REVENUE_DEFINITION,
                   f"A high-value customer is one in the top {hv['top_pct'] * 100:.0f}% by revenue over the "
                   f"{hv['window_months']} months before {report.month}."]

    top_cat = ct.iloc[0] if len(ct) else None
    risers = ct[ct["change"] > 0].sort_values("change", ascending=False) if len(ct) else ct
    persistence = report.context.get("decline_persistence", {})
    streak = 0
    if top_cat is not None and top_cat["change"] < 0:
        streak = persistence.get(top_cat["category"], {}).get("decline_streak_months", 0)
    cal = hv.get("calibration")
    meta = {
        "month": report.month, "compare_to": report.compare_to, "direction": report.direction,
        "z": report.context.get("change_in_standard_deviations"),
        "top_category": None if top_cat is None else top_cat["category"],
        "top_category_change": None if top_cat is None else float(top_cat["change"]),
        "top_category_share_of_decreases": None if top_cat is None else float(top_cat["share_of_decreases_pct"]),
        "top_category_streak": streak,
        "top_riser": None if not len(risers) else risers.iloc[0]["category"],
        "aov_share_pct": None if not report.decomposition else report.decomposition["aov_share_pct"],
        "hv_z": None if not cal else cal["cohort_z"],
        "hv_sharply_reduced": hv["sharply_reduced"],
        "hypothesis_ids": [h["id"] for h in report.hypotheses],
    }
    return EvidencePack("revenue_change", question, sql, facts, hyps, tables, definitions,
                        list(report.limitations), meta)


# --------------------------------------------------------------------------- generic query result
def summarize_result(df: pd.DataFrame) -> list[dict]:
    """Plain descriptive facts about a result table, computed in Python."""
    n = len(df)
    facts = [_fact("result_overview",
                   f"The query returned {n} row(s) with columns: {', '.join(str(c) for c in df.columns)}.")]
    if n == 0:
        return facts
    kinds = classify_columns(df)
    times = [c for c, k in kinds.items() if k == "time"]
    cats = [c for c, k in kinds.items() if k == "category"]
    nums = [c for c, k in kinds.items() if k == "numeric"]
    if not nums:
        return facts
    nums.sort(key=lambda c: 0 if infer_unit(c) == "money" else 1)

    if n == 1:
        label_cols = cats + times
        who = f"For {', '.join(_lab(df[c].iloc[0], c) for c in label_cols[:2])}, " if label_cols else ""
        for c in nums[:4]:
            value = format_value(float(df[c].iloc[0]), infer_unit(c))
            facts.append(_fact(f"value_{c}", f"{who}{prettify(c).lower()} is {value}." if who
                               else f"{prettify(c)} is {value}."))
        return facts

    m = nums[0]
    unit = infer_unit(m)
    vals = pd.to_numeric(df[m], errors="coerce")
    if times and df[times[0]].nunique() >= 2:
        t = times[0]
        d = df.assign(_v=vals).dropna(subset=["_v"]).sort_values(t)
        if len(d) >= 2:
            d = d.reset_index(drop=True)
            first_v, last_v = float(d["_v"].iloc[0]), float(d["_v"].iloc[-1])
            change = pct_change(last_v, first_v)
            facts.append(_fact("trend_overview",
                               f"{prettify(m)} went from {format_value(first_v, unit)} in {_lab(d[t].iloc[0], t)} to "
                               f"{format_value(last_v, unit)} in {_lab(d[t].iloc[-1], t)}"
                               + (f" ({fmt_pct(change)})." if change is not None else ".")))
            hi_i, lo_i = int(d["_v"].idxmax()), int(d["_v"].idxmin())
            facts.append(_fact("trend_extremes",
                               f"The highest {prettify(m).lower()} was {format_value(float(d['_v'].iloc[hi_i]), unit)} "
                               f"in {_lab(d[t].iloc[hi_i], t)} and the lowest was "
                               f"{format_value(float(d['_v'].iloc[lo_i]), unit)} in {_lab(d[t].iloc[lo_i], t)}."))
    elif cats:
        c = cats[0]
        d = df.assign(_v=vals).dropna(subset=["_v"]).sort_values("_v", ascending=False).reset_index(drop=True)
        if len(d):
            top_label, bottom_label = _lab(d[c].iloc[0], c), _lab(d[c].iloc[-1], c)
            top_val, bottom_val = float(d["_v"].iloc[0]), float(d["_v"].iloc[-1])
            facts.append(_fact("top_item", f"{top_label} is highest with {format_value(top_val, unit)}."))
            if len(d) > 1:
                facts.append(_fact("bottom_item", f"{bottom_label} is lowest with {format_value(bottom_val, unit)}."))
            additive = not _AVERAGE_LIKE.search(m) and (d["_v"] >= 0).all() and d["_v"].sum() > 0
            if additive and len(d) > 1:
                total = float(d["_v"].sum())
                facts.append(_fact("total_and_share",
                                   f"The {len(d)} rows total {format_value(total, unit)}; {top_label} accounts for "
                                   f"{top_val / total * 100:.1f}% of it."))
    return facts


def _lab(v, column: str = "") -> str:
    """How a row label reads in a sentence: 'Customer 9' for an id column, 'Mar 2025' for a date, never '9.0'."""
    if isinstance(v, pd.Timestamp):
        return v.strftime("%b %Y")
    if isinstance(v, float) and v == int(v):
        v = int(v)
    name = str(column).lower()
    if name.endswith("_id") and name != "id":
        return f"{prettify(name[:-3])} {v}"
    return str(v)


def evidence_from_query(question: str, sql: str, df: pd.DataFrame, max_rows: int = 20) -> EvidencePack:
    facts = summarize_result(df)
    cols = list(df.columns)
    if len(df) > max_rows:
        facts[0]["statement"] += f" Only the first {max_rows} rows are included as a table."
    tables = {"result": _rows(df, cols, max_rows)} if len(df) else {}
    limitations = ["This is a descriptive summary of the query result. It does not explain why the numbers are "
                   "what they are.",
                   "The AI only sees the rows listed in the table, not the whole database."]
    return EvidencePack("query_result", question, sql, facts, [], tables, [REVENUE_DEFINITION], limitations,
                        {"columns": cols, "rows": len(df)})
