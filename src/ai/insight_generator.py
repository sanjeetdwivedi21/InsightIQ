"""
src/ai/insight_generator.py

Turns an EVIDENCE PACK into a business insight with seven sections:
  1 Executive summary   2 Key findings   3 Performance breakdown   4 Business interpretation
  5 Possible reasons (hypotheses)   6 Recommendations   7 Confidence and limitations

The AI writes the wording, but its answer is CHECKED before anyone sees it:
  * every number must appear in the evidence (number_check.py)
  * no causal wording outside the hypotheses section
  * every cited evidence id must exist, and every recommendation must cite at least one
If the check fails, the AI gets one chance to repair its answer. If it still fails (or the AI is
unavailable) a deterministic insight is built directly from the verified facts, so the user always
receives something correct. `Insight.source` says which one you got ("llm" or "template").
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field

from src.ai.cache import AnswerCache
from src.ai.evidence import EvidencePack
from src.ai.number_check import find_unverified
from src.ai.prompts import INSIGHT_REPAIR_PROMPT, INSIGHT_SYSTEM_PROMPT

logger = logging.getLogger(__name__)

CAUSAL_RE = re.compile(r"\b(because|caused|causes|causing|due to|led to|leading to|resulted in|results in|"
                       r"driven by|thanks to|as a result of|owing to|attributable to)\b", re.IGNORECASE)
# A sentence that DISCLAIMS knowledge of causes ("the data cannot show what caused...") is honest, not a causal claim.
DISCLAIMER_RE = re.compile(
    r"\b(cannot|can't|can not|unable to|whether|no (?:data|evidence)|not (?:proven|established|confirmed|known)|"
    r"(?:does|do|did) not (?:show|establish|prove|explain|tell|identify|confirm)|"
    r"(?:doesn't|don't|didn't) (?:show|establish|prove|explain|tell|identify|confirm))\b", re.IGNORECASE)
_SENTENCES = re.compile(r"(?<=[.!?])\s+")
LEVELS = {"high", "medium", "low"}
SECTION_TITLES = [
    ("executive_summary", "Executive summary"), ("key_findings", "Key findings"),
    ("performance_breakdown", "Performance breakdown"), ("business_interpretation", "Business interpretation"),
    ("possible_reasons", "Possible reasons (hypotheses, not confirmed)"), ("recommendations", "Recommendations"),
    ("confidence", "Confidence and data limitations"),
]


class InsightFormatError(Exception):
    """The AI's answer is not the JSON structure we asked for."""


@dataclass
class Insight:
    question: str
    executive_summary: str
    key_findings: list = field(default_factory=list)            # [{text, evidence}]
    performance_breakdown: list = field(default_factory=list)   # [{text, evidence}]
    business_interpretation: str = ""
    possible_reasons: list = field(default_factory=list)        # [{text, evidence, to_confirm}]
    recommendations: list = field(default_factory=list)         # [{action, based_on}]
    confidence: dict = field(default_factory=dict)              # {level, reasons}
    limitations: list = field(default_factory=list)
    source: str = "llm"                                         # llm | template
    verification: dict = field(default_factory=dict)            # {passed, issues, attempts, llm_calls}
    fallback_reason: str = ""

    def to_dict(self) -> dict:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}

    @classmethod
    def from_dict(cls, d: dict) -> "Insight":
        """Rebuild an Insight from to_dict() output (for example from the history database)."""
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})

    def to_markdown(self) -> str:
        out = [f"## Executive summary\n{self.executive_summary}\n"]
        out.append("## Key findings\n" + ("\n".join(f"- {i['text']}" for i in self.key_findings) or "- None"))
        out.append("\n## Performance breakdown\n" + ("\n".join(f"- {i['text']}" for i in self.performance_breakdown)
                                                    or "- None"))
        out.append(f"\n## Business interpretation\n{self.business_interpretation or 'None'}")
        out.append("\n## Possible reasons (hypotheses, not confirmed)\n" + (
            "\n".join(f"- {i['text']}" + (f" _To confirm: {i['to_confirm']}_" if i.get("to_confirm") else "")
                      for i in self.possible_reasons) or "- None identified from the available data"))
        out.append("\n## Recommendations\n" + ("\n".join(f"- {i['action']}" for i in self.recommendations) or "- None"))
        c = self.confidence
        out.append(f"\n## Confidence and data limitations\n**Confidence: {c.get('level', 'n/a')}.** "
                   + " ".join(c.get("reasons", [])))
        out.append("\n".join(f"- {x}" for x in self.limitations))
        return "\n".join(out)


# --------------------------------------------------------------------------- parsing
def _extract_json(text: str) -> dict:
    t = (text or "").strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t, flags=re.IGNORECASE).strip()
    start, end = t.find("{"), t.rfind("}")
    if start == -1 or end <= start:
        raise InsightFormatError("The answer was not a JSON object.")
    try:
        data = json.loads(t[start:end + 1])
    except json.JSONDecodeError as exc:
        raise InsightFormatError(f"The answer was not valid JSON ({exc.msg}).") from None
    if not isinstance(data, dict):
        raise InsightFormatError("The answer was not a JSON object.")
    return data


def _items(value, text_key: str, extra: list[str]) -> list[dict]:
    out = []
    for it in value if isinstance(value, list) else []:
        if isinstance(it, str):
            it = {text_key: it}
        if not isinstance(it, dict) or not str(it.get(text_key, "")).strip():
            continue
        row = {text_key: str(it[text_key]).strip()}
        for k in extra:
            v = it.get(k, [] if k in ("evidence", "based_on") else "")
            row[k] = [str(x) for x in v] if k in ("evidence", "based_on") and isinstance(v, list) else \
                ([] if k in ("evidence", "based_on") else str(v))
        out.append(row)
    return out


def parse_insight_json(text: str, question: str) -> Insight:
    """Parse and normalise the AI's reply. Raises InsightFormatError with a message the AI can act on."""
    d = _extract_json(text)
    summary = str(d.get("executive_summary", "")).strip()
    if not summary:
        raise InsightFormatError('"executive_summary" is missing or empty.')
    findings = _items(d.get("key_findings"), "text", ["evidence"])
    if not findings:
        raise InsightFormatError('"key_findings" must contain at least one finding.')
    conf = d.get("confidence") if isinstance(d.get("confidence"), dict) else {}
    level = str(conf.get("level", "")).strip().lower()
    if level not in LEVELS:
        raise InsightFormatError('"confidence.level" must be "high", "medium" or "low".')
    return Insight(
        question=question, executive_summary=summary, key_findings=findings,
        performance_breakdown=_items(d.get("performance_breakdown"), "text", ["evidence"]),
        business_interpretation=str(d.get("business_interpretation", "")).strip(),
        possible_reasons=_items(d.get("possible_reasons"), "text", ["evidence", "to_confirm"]),
        recommendations=_items(d.get("recommendations"), "action", ["based_on"]),
        confidence={"level": level, "reasons": [str(x) for x in conf.get("reasons", []) if str(x).strip()]},
        limitations=[str(x).strip() for x in d.get("limitations", []) if str(x).strip()]
        if isinstance(d.get("limitations"), list) else [])


# --------------------------------------------------------------------------- verification
def _texts(ins: Insight) -> list[tuple[str, str]]:
    """(section, text) for every piece of prose, used for the number check."""
    out = [("executive_summary", ins.executive_summary), ("business_interpretation", ins.business_interpretation)]
    out += [("key_findings", i["text"]) for i in ins.key_findings]
    out += [("performance_breakdown", i["text"]) for i in ins.performance_breakdown]
    for i in ins.possible_reasons:
        out += [("possible_reasons", i["text"]), ("possible_reasons", i.get("to_confirm", ""))]
    out += [("recommendations", i["action"]) for i in ins.recommendations]
    out += [("confidence", r) for r in ins.confidence.get("reasons", [])]
    out += [("limitations", x) for x in ins.limitations]
    return out


def _context(token: str, texts: list[tuple[str, str]]) -> str:
    for _, text in texts:
        for sent in _SENTENCES.split(text):
            if token in sent:
                return sent.strip()[:110]
    return ""


def causal_hits(text: str) -> list[tuple[str, str]]:
    """(causal word, sentence) pairs, ignoring sentences that disclaim knowledge of causes."""
    hits = []
    for sent in _SENTENCES.split(text or ""):
        m = CAUSAL_RE.search(sent)
        if m and not DISCLAIMER_RE.search(sent):
            hits.append((m.group(0).lower(), sent.strip()[:140]))
    return hits


def verify_insight(ins: Insight, pack: EvidencePack) -> list[str]:
    """Return a list of problems (empty list = the insight passes every check)."""
    issues: list[str] = []
    allowed = pack.allowed_numbers()
    texts = _texts(ins)
    bad_numbers: list[str] = []
    for _, text in texts:
        for n in find_unverified(text, allowed):
            if n not in bad_numbers:
                bad_numbers.append(n)
    if bad_numbers:
        shown = [f'{n} (in: "{_context(n, texts)}")' for n in bad_numbers]
        issues.append("These numbers are not in the evidence: " + "; ".join(shown) +
                      ". Remove them or describe them in words.")

    causal = []
    for section, text in texts:
        if section in ("possible_reasons", "limitations"):
            continue
        causal += causal_hits(text)
    if causal:
        shown = [f"'{w}' in: \"{sent}\"" for w, sent in causal[:3]]
        issues.append("Causal wording used outside possible_reasons: " + "; ".join(shown) +
                      ". State facts without claiming a cause.")

    valid_ids = set(pack.evidence_ids())
    cited = [e for it in ins.key_findings + ins.performance_breakdown + ins.possible_reasons for e in it["evidence"]]
    cited += [e for it in ins.recommendations for e in it["based_on"]]
    unknown = sorted({e for e in cited if e not in valid_ids})
    if unknown:
        issues.append("Unknown evidence ids: " + ", ".join(unknown) + ". Use only ids from the evidence.")
    uncited = [i["action"][:60] for i in ins.recommendations if not i["based_on"]]
    if uncited:
        issues.append("Recommendations without 'based_on' evidence: " + "; ".join(uncited))
    if not ins.recommendations:
        issues.append("At least one recommendation is required.")
    return issues


# --------------------------------------------------------------------------- deterministic fallback
def _item(text: str, *ids: str) -> dict:
    return {"text": text, "evidence": list(ids)}


def build_template_insight(pack: EvidencePack, reason: str = "") -> Insight:
    """An insight written directly from the verified facts (no AI). Always passes verification."""
    f = {x["id"]: x["statement"] for x in pack.facts}
    hyp = {x["id"]: x["statement"] for x in pack.hypotheses}
    m = pack.meta
    present = lambda *ids: [i for i in ids if i in f]                   # noqa: E731

    if pack.scope == "revenue_change":
        parts = [f["revenue_change"]]
        q = pack.question.lower()
        if m.get("direction") == "increase" and re.search(r"decreas|drop|declin|fell|fall|down|dip", q):
            parts.insert(0, "Revenue did not decrease: it increased.")
        if m.get("direction") == "decrease" and re.search(r"increas|rise|rose|grow|jump|surge|spike", q):
            parts.insert(0, "Revenue did not increase: it decreased.")
        z = m.get("z")
        if z is not None and abs(z) < 1:
            parts.append("The overall change is within the usual range of monthly fluctuation.")
        key_ids = present("volume_vs_aov", "category_changes", "category_persistence", "normal_variation",
                          "high_value_customers")
        breakdown_ids = present("region_changes", "customer_buckets", "order_status", "seasonality_reference")
        interp = []
        cat, share, streak = m.get("top_category"), m.get("top_category_share_of_decreases"), m.get("top_category_streak", 0)
        if m.get("direction") == "decrease" and cat and (share or 0) >= 40:
            interp.append(f"Most of the decrease sits in one category, {cat}, so it is more concentrated than a broad "
                          f"slowdown.")
            if streak >= 3:
                interp.append(f"{cat} has fallen for several months in a row, which points to a sustained trend "
                              f"rather than a one-month dip.")
        if m.get("direction") == "increase" and m.get("top_riser"):
            interp.append(f"The increase is led by {m['top_riser']}.")
        if m.get("aov_share_pct") is not None and abs(m["aov_share_pct"]) >= 50:
            interp.append("Most of the change comes from the size of orders rather than the number of orders.")
        if z is not None and abs(z) < 1:
            interp.append("On its own this change is not unusual for this business.")
        reasons = [{"text": hyp[h], "evidence": [h], "to_confirm": _TO_CONFIRM.get(h, "Data that is not in this database")}
                   for h in hyp]
        recs = []
        if "category_reasons" in hyp and cat:
            recs.append({"action": f"Review {cat}: check pricing, stock availability and demand for the period, using "
                                   f"sources outside this database.",
                         "based_on": present("category_changes", "category_persistence")})
        if "high_value_reasons" in hyp:
            recs.append({"action": "Contact the high-value customers with the largest drops to learn whether their "
                                   "buying has changed.", "based_on": present("high_value_customers")})
        if "aov_reasons" in hyp or (m.get("aov_share_pct") is not None and abs(m["aov_share_pct"]) >= 50):
            recs.append({"action": "Look at basket size, item prices and discounts to see which of them lines up with "
                                   "the movement in average order value.", "based_on": present("volume_vs_aov")})
        if z is not None and abs(z) < 1:
            recs.append({"action": "Wait for one or two more months of data before treating this as a trend, since "
                                   "the change is within normal monthly variation.",
                         "based_on": present("normal_variation")})
        if not recs:
            recs.append({"action": "Track this measure every month and compare it with the same month last year.",
                         "based_on": present("revenue_change")})
        reasons_conf = ["The numbers come directly from the database.", "The data cannot show why the changes happened."]
        level = "medium"
        if z is not None and abs(z) < 1:
            reasons_conf.append("The overall change is within normal month-to-month variation.")
            level = "low" if streak < 3 else "medium"
        if streak >= 3:
            reasons_conf.append("One category shows a multi-month pattern, which is stronger evidence than a single month.")
        return Insight(
            question=pack.question, executive_summary=" ".join(parts),
            key_findings=[_item(f[i], i) for i in key_ids] or [_item(f["revenue_change"], "revenue_change")],
            performance_breakdown=[_item(f[i], i) for i in breakdown_ids],
            business_interpretation=" ".join(interp) or "The facts above describe what changed between the two months.",
            possible_reasons=reasons, recommendations=recs,
            confidence={"level": level, "reasons": reasons_conf}, limitations=list(pack.limitations),
            source="template", fallback_reason=reason)

    # query_result scope
    ids = [i for i in pack.fact_ids() if i != "result_overview"] or ["result_overview"]
    head = " ".join(f[i] for i in ids[:2])
    return Insight(
        question=pack.question, executive_summary=head,
        key_findings=[_item(f[i], i) for i in ids],
        performance_breakdown=[],
        business_interpretation="This is a descriptive summary of the result; it does not explain why the numbers "
                                "are what they are.",
        possible_reasons=[],
        recommendations=[{"action": "Break this result down further (for example by month, region or category) to see "
                                    "whether the pattern holds.", "based_on": [ids[0]]}],
        confidence={"level": "high", "reasons": ["The numbers come directly from the query result.",
                                                 "No explanation of why the numbers are what they are is attempted."]},
        limitations=list(pack.limitations), source="template", fallback_reason=reason)


_TO_CONFIRM = {
    "category_reasons": "Price history, stock levels and demand data for that category",
    "aov_reasons": "Basket-level detail and discount history over time",
    "high_value_reasons": "Account notes or customer feedback explaining reduced orders",
}


# --------------------------------------------------------------------------- generator
_UNSET = object()


class InsightGenerator:
    def __init__(self, llm=None, max_repairs: int = 1, max_tokens: int = 6000, cache=_UNSET) -> None:
        self._llm = llm
        self.cache = AnswerCache.from_env() if cache is _UNSET else cache
        self.max_repairs = max_repairs
        self.max_tokens = max_tokens

    @property
    def llm(self):
        if self._llm is None:
            from src.ai.llm_client import LLMClient
            self._llm = LLMClient()
        return self._llm

    def generate(self, pack: EvidencePack) -> Insight:
        from src.ai.llm_client import LLMError

        ckey = AnswerCache.key(INSIGHT_SYSTEM_PROMPT, pack.prompt_json()) if self.cache is not None else None
        if ckey:
            hit = self.cache.get("insight", ckey)
            if hit:
                try:
                    cached = Insight.from_dict(json.loads(hit))
                    if not verify_insight(cached, pack):          # a cached answer is checked again before use
                        cached.source = "llm"
                        cached.verification = {"passed": True, "issues": [], "attempts": 0, "llm_calls": 0, "cached": True}
                        return cached
                except (ValueError, TypeError, KeyError):
                    pass

        messages = [{"role": "user", "content": "EVIDENCE (the only information you may use):\n"
                     + pack.prompt_json() + "\n\nWrite the analysis now, as one JSON object."}]
        issues: list[str] = []
        calls = 0
        reply = ""
        for attempt in range(1, self.max_repairs + 2):
            try:
                reply = self.llm.generate(INSIGHT_SYSTEM_PROMPT, messages, temperature=0.0, max_tokens=self.max_tokens)
                calls += 1
            except LLMError as exc:
                return self._fallback(pack, f"AI unavailable: {exc}", [str(exc)], attempt, calls)
            try:
                insight = parse_insight_json(reply, pack.question)
                issues = verify_insight(insight, pack)
            except InsightFormatError as exc:
                insight, issues = None, [f"Format problem: {exc}"]
            if insight is not None and not issues:
                insight.source = "llm"
                insight.verification = {"passed": True, "issues": [], "attempts": attempt, "llm_calls": calls}
                if ckey:
                    self.cache.put("insight", ckey, json.dumps(insight.to_dict(), default=str))
                return insight
            logger.info("insight attempt %d failed verification: %s", attempt, "; ".join(issues)[:300])
            messages += [{"role": "assistant", "content": reply},
                         {"role": "user", "content": INSIGHT_REPAIR_PROMPT.format(
                             problems="\n".join(f"- {i}" for i in issues))}]
        return self._fallback(pack, "The AI's answer did not pass verification, so a verified summary built "
                                    "directly from the facts is shown instead.", issues, self.max_repairs + 1, calls,
                              reply)

    @staticmethod
    def _fallback(pack: EvidencePack, reason: str, issues: list[str], attempts: int, calls: int,
                  last_reply: str = "") -> Insight:
        insight = build_template_insight(pack, reason)
        problems = verify_insight(insight, pack)
        insight.verification = {"passed": not problems, "issues": issues, "attempts": attempts, "llm_calls": calls,
                                "template_problems": problems, "rejected_reply": (last_reply or "")[:4000]}
        return insight