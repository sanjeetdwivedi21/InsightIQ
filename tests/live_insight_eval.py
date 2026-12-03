"""
tests/live_insight_eval.py

Measures how the REAL model behaves as the insight writer. For each question the whole pipeline
runs (SQL or analytics -> charts -> insight). We record whether the AI's answer
  * passed verification on the first try,
  * needed one repair,
  * or failed twice and the verified fallback summary was shown instead.
A few content checks are added (for example, a question with a wrong premise must say so).

    python -m tests.live_insight_eval
    python -m tests.live_insight_eval --model <model id> --delay 3

Results are saved to data/processed/insight_eval_<model>.json.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

# expect: what must be true of the result. checks are on the insight text (lower-cased).
QUESTIONS = [
    {"id": 1, "question": "Why did revenue decrease in March?", "expect": "insight",
     "must_contain": ["electronics"], "note": "main demo question"},
    {"id": 2, "question": "Why did revenue decrease in May?", "expect": "insight",
     "must_contain": ["increase"], "note": "wrong premise: revenue actually increased"},
    {"id": 3, "question": "Why did revenue decrease in November 2024?", "expect": "insight",
     "must_contain": [], "note": "another month"},
    {"id": 4, "question": "Which product category generated the highest revenue?", "expect": "insight",
     "must_contain": ["electronics"], "note": "single-row answer"},
    {"id": 5, "question": "Who are our top 10 customers by revenue?", "expect": "insight",
     "must_contain": [], "note": "ranking"},
    {"id": 6, "question": "Show monthly revenue for 2025.", "expect": "insight", "must_contain": [],
     "note": "trend"},
    {"id": 7, "question": "What is the average order value by customer segment?", "expect": "insight",
     "must_contain": [], "note": "averages must not be added up"},
    {"id": 8, "question": "What is the weather in Delhi today?", "expect": "no_insight", "must_contain": [],
     "note": "unrelated question"},
]


def run_eval(orchestrator, questions=QUESTIONS, delay: float = 0.0, verbose: bool = True) -> list[dict]:
    results = []
    for q in questions:
        start = time.time()
        r = orchestrator.ask(q["question"])
        row = {"id": q["id"], "question": q["question"], "route": r.route, "status": r.status,
               "llm_calls": r.llm_calls, "charts": [c.kind for c in r.charts], "seconds": round(time.time() - start, 1)}
        if q["expect"] == "no_insight":
            row.update(passed=r.insight is None and not r.ok, source="-", attempts=0, issues=[],
                       reason=f"status={r.status}")
        elif r.insight is None:
            row.update(passed=False, source="-", attempts=0, issues=[], reason=f"no insight (status={r.status}: {r.message[:80]})")
        else:
            ins, v = r.insight, r.insight.verification
            text = ins.to_markdown().lower()
            missing = [w for w in q["must_contain"] if w not in text]
            row.update(source=ins.source, attempts=v.get("attempts"), issues=v.get("issues", []),
                       passed=ins.source == "llm" and v.get("passed") and not missing,
                       reason=("missing words: " + ", ".join(missing)) if missing else
                       (ins.fallback_reason[:120] if ins.source != "llm" else "ok"))
        results.append(row)
        if verbose:
            print(f"[{'PASS' if row['passed'] else 'FAIL'}] Q{q['id']} {q['question']}")
            print(f"        route={row['route']} source={row['source']} attempts={row['attempts']} "
                  f"llm_calls={row['llm_calls']} charts={row['charts']} ({row['seconds']}s)")
            if not row["passed"]:
                print(f"        why: {row['reason']}")
            for issue in row["issues"]:
                print(f"        AI problem: {issue[:150]}")
        if delay:
            time.sleep(delay)
    return results


def summarize(results: list[dict]) -> str:
    ins = [r for r in results if r["source"] in ("llm", "template")]
    first = sum(1 for r in ins if r["source"] == "llm" and r["attempts"] == 1)
    repaired = sum(1 for r in ins if r["source"] == "llm" and r["attempts"] and r["attempts"] > 1)
    fallback = sum(1 for r in ins if r["source"] == "template")
    refused = [r for r in results if r["source"] == "-"]
    return (f"Insights written by the AI and verified: {first + repaired}/{len(ins)} "
            f"(first try: {first}, after one repair: {repaired})\n"
            f"Fell back to the verified summary: {fallback}/{len(ins)}\n"
            f"Questions with no insight (expected for unanswerable ones): {len(refused)}\n"
            f"All checks passed: {sum(r['passed'] for r in results)}/{len(results)}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", help="override LLM_MODEL for this run")
    parser.add_argument("--delay", type=float, default=2.0, help="seconds between questions (rate limits)")
    args = parser.parse_args()
    if args.model:
        os.environ["LLM_MODEL"] = args.model

    from config.settings import get_settings
    from src.services.orchestrator import Orchestrator

    settings = get_settings()
    print(f"Provider: {settings.llm_provider} | Model: {settings.llm_model}\n")
    results = run_eval(Orchestrator(), delay=args.delay)
    print("\n" + summarize(results))
    out = BASE_DIR / "data" / "processed" / f"insight_eval_{re.sub(r'[^A-Za-z0-9._-]+', '_', settings.llm_model)}.json"
    out.write_text(json.dumps({"model": settings.llm_model, "results": results}, indent=2), encoding="utf-8")
    print(f"Saved: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())