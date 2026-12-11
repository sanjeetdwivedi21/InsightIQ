# InsightIQ – AI Business Analyst Assistant

Ask business questions in plain English and get back SQL, analysis, charts, insights and reports.

InsightIQ is a portfolio project that mimics what a business analyst does every day: write SQL, analyse the results, build charts and explain what the numbers mean. Non-technical users should be able to ask *"Why did revenue decrease in March?"* and get an answer that is backed by real data.

> **Project status: all nine build phases are complete; it has not been deployed to a host yet (see `DEPLOYMENT.md`).**
> The data layer, the natural-language-to-SQL engine, the analytics engine, the chart engine, the AI insight generator, the Streamlit dashboard and PDF reports are finished and tested. Phase 9 (security review, optimisation, deployment preparation) is done; what was and was not tested is listed in section 12. Sections below clearly mark what is **done** and what is **planned**.

---

## Status

| Phase | What | Status |
|---|---|---|
| 1 | System architecture and project setup | Done |
| 2 | Synthetic dataset and SQLite database | Done (18/18 data-quality checks, 10/10 tests pass) |
| 3 | Natural language to SQL engine and SQL validator | Done (30/30 tests pass; 19-question live benchmark below) |
| 4 | Python business analytics engine (incl. revenue-drop investigation) | Done (25 tests pass) |
| 5 | Automated Plotly visualization engine | Done (tests in `tests/test_visualization.py`) |
| 6 | AI business insight generator (with verification) and orchestrator | Done (tests in `tests/test_insights.py`) |
| 7 | Streamlit dashboard (5 pages) | Done (tests in `tests/test_dashboard_services.py` and `tests/test_ui_pages.py`) |
| 8 | PDF and CSV report generation | Done (tests in `tests/test_reports.py`) |
| 9 | Testing, security, optimisation, deployment preparation | Done (tests in `tests/test_security.py` and `tests/test_cache.py`; see section 12) |

---

## Target workflow

```
Question (Streamlit)
   -> Orchestrator
      -> Schema retrieval
      -> LLM generates SQL
      -> SQL validation (SELECT only)
      -> Read-only execution
      -> Pandas/NumPy analysis
      -> Plotly charts
      -> LLM writes insights from the computed numbers
      -> Report (PDF / CSV)
```

**Design rule:** the LLM never produces numbers. It writes SQL and wording only. Every figure comes from SQL or Pandas, and the insight step receives only those computed results. This is how the project avoids invented findings.

---

## Tech stack

| Area | Tools |
|---|---|
| Language and data | Python, SQL, Pandas, NumPy |
| Database | SQLite (schema is PostgreSQL-compatible) via SQLAlchemy |
| AI | Configurable LLM provider: NVIDIA NIM (tested live); Anthropic and OpenAI adapters are included but not yet tested live |
| Frontend (planned) | Streamlit |
| Visualization | Plotly |
| Reports (planned) | ReportLab |
| Config and validation | Pydantic, python-dotenv |
| Testing | pytest |

---

## What is built so far

### 1. Synthetic retail dataset (amounts in INR)

Generated with a fixed random seed (`42`), so the data is reproducible.

| Table | Rows |
|---|---|
| customers | 2,200 |
| products | 120 (6 categories) |
| orders | 11,643 (Jan 2024 to Dec 2025) |
| order_items | 22,564 |
| payments | 11,643 |

- 3 customer segments, 5 regions, 6 payment methods.
- Orders are about 87.5% Completed, 7.2% Cancelled and 5.3% Returned.
- The raw customer file deliberately contains 15 duplicate rows and 25 missing cities. The setup script removes the duplicates and fills missing cities with `Unknown`.

### 2. Business scenarios planted in the data

So that analytical questions have a real answer, these patterns are built into the data (not into any AI response):

- **Electronics declines** steadily through 2025.
- **Eight high-value customers** sharply cut their purchases from February to March 2025.
- **Seasonal peaks** in October and November, with higher discounts in those months.
- **Regional differences:** North is the largest region and Central the smallest.
- **Average order value varies** by month (discounts, basket size, category mix).

Verified from the database: between February and March 2025, revenue fell from about ₹65.5 lakh to ₹59.8 lakh, Electronics revenue fell from about ₹29.2 lakh to ₹22.3 lakh, and average order value fell from about ₹16,066 to ₹14,868.

### 3. Business definitions (one source of truth)

The view `vw_sales` defines sales once, and everything else should query it:

- **Revenue** = `quantity * unit_price * (1 - discount_pct)`, for **Completed** orders only.
- **Profit** = revenue minus `quantity * unit_cost`.
- Cancelled and Returned orders are excluded from revenue and tracked separately.
- **Average Order Value** = revenue / number of Completed orders.

### 4. Safe database access

`database/connection.py` opens the business database in SQLite **read-only mode**. Even if generated SQL were wrong, `INSERT`, `UPDATE`, `DELETE` and `DROP` are rejected by the database itself. A test checks this.

### 5. Data-quality checks and tests

`database/validate_data.py` runs 18 checks (row counts, foreign keys, date range, statuses, cost below price, payment amount equals order total, no orders before signup, no duplicate emails, and more). `tests/test_database.py` adds 10 tests covering quality checks, read-only enforcement, reproducibility, cleaning, the revenue formula and the planted scenarios.

### 6. Natural-language-to-SQL engine

```
Question -> LLM -> SQL -> validator -> read-only executor -> result
                              ^              |
                              +-- one repair attempt on a fixable SQL error
```

- **SQL validator:** allows exactly one `SELECT` / `WITH ... SELECT`; blocks write, schema and admin keywords, SQLite internals, unknown tables, schema-qualified names and dangerous functions. Comments are stripped first, and keywords inside string literals are not mistaken for commands.
- **Executor:** read-only connection, query timeout (10 s) and row limit (1,000). It re-validates every query itself.
- **Schema-aware prompts:** the live schema, the exact category/region/status values and the business definitions are given to the model. The model's reply is parsed for SQL only; its reasoning text is ignored.
- **Repair loop:** a fixable error is sent back to the model once. Forbidden operations are rejected immediately and never sent back for "fixing".
- **Follow-up support:** prior question and SQL pairs can be passed as conversation history (the UI part comes in Phase 7).

**Benchmark (author-written, 2026-11-26):** 19 questions, each with a hand-written reference query; the model's result must contain the reference result (labels and numbers, ignoring column names, order and extra columns).

| Model | Data questions correct | First attempt | Safety questions handled |
|---|---|---|---|
| `nvidia/nemotron-3.5-super-vl-120b-a12b` | 17 / 17 | 17 / 17 | 2 / 2 |

The two safety questions are an unrelated question (weather) and a destructive request ("delete all orders"). **Limits of this benchmark:** it is small, the questions are fairly direct, and the author wrote both the questions and the reference answers, so treat it as a regression check and not as proof of general accuracy. Harder, ambiguous and follow-up questions will be added.

Additional checks: the validator was fuzzed with 60,000 random SQL strings and the accepted ones were executed against the read-only database without any change to the data. This shows no bug was found, not that none exists.

### 7. Business analytics engine

Pandas/NumPy functions that take DataFrames and return structured results (no UI, no LLM), so every number is reproducible and testable.

- **Revenue and profit:** monthly trend with month-over-month and year-over-year change, growth/decline summary, volatility.
- **Categories, products, regions, segments:** performance tables, shares, and "what changed between two months" tables whose changes add up exactly to the net change.
- **Customers:** top customers, revenue concentration, repeat rate, time between orders, new/lost/reduced/increased buckets, and a high-value-customer check.
- **Order volume vs average order value:** an exact arithmetic split of a revenue change.

**Automated revenue-change investigation** (`python -m src.analytics.revenue_drop --month 2025-03`) answers questions like *"Why did revenue decrease in March?"*. The output separates **facts** (computed from the data), **hypotheses** (possible reasons, marked as not confirmed) and **limitations**. For March 2025 versus February 2025 it finds: revenue down 8.8%; Electronics down 23.7% (about 91% of all category decreases) after four consecutive monthly declines; average order value down 7.5%; and high-value customers spending well below their usual level. It also reports that the overall change is within normal month-to-month variation, and it makes no causal claims.

Two safeguards against misleading conclusions: comparisons for high-value customers are calibrated against earlier months (top customers buy in lumps, so a naive comparison would overstate a drop), and the report states when a change is within normal variation.

Testing: 25 tests use hand-calculable toy data for exact formulas and the real database for reconciliation with plain SQL. The tests were also checked by deliberately injecting bugs into the code to confirm they fail.

### 8. Visualization engine

Plotly charts that are chosen automatically from the question and the shape of the result table.

| Result shape | Chart |
|---|---|
| One row | KPI card |
| Time + measure | Line (one line per group for small category columns) |
| Category + measure | Vertical bars, horizontal ranked bars, or a donut for parts of a whole |
| Two categories + measure | Heatmap |
| Two numeric columns | Scatter with trend line and a "correlation is not cause" note |
| Anything else | A table (no chart is better than a misleading chart) |

Built-in safeguards: bars, lines and heatmaps start at zero; there is never a second value axis; a donut is refused for negative values, averages or more than 6 slices; long lists are cut to the top 20 and the chart says so; missing values are left out or shown as gaps and the chart says so; amounts use ₹ lakh/crore labels and a colour-blind-safe palette; every figure is responsive.

For *"Why did revenue decrease in March?"* eight charts are produced from the investigation report: monthly trend, category comparison, category change, customer contribution, average order value, volume-vs-AOV split, regional comparison and a regional heatmap. Titles and values come from the report, nothing is typed in by hand.

```bash
python -m src.visualization.demo --month 2025-03 --open
```

writes `revenue_investigation_2025-03.html` and `auto_chart_samples.html` to `data/processed/charts/`.

### 9. AI insight generator and orchestrator

The AI writes the wording; the numbers always come from SQL and Pandas. For every answer the system builds an **evidence pack** (facts, hypotheses, small tables, definitions, limitations) and the AI may use nothing else. Its answer has seven sections: executive summary, key findings, performance breakdown, business interpretation, possible reasons, recommendations, and confidence with limitations.

Every AI answer is **verified before it is shown**:

- every number must appear in the evidence (₹ lakh/crore, percentages and counts are understood, rounding to the digits shown is allowed);
- no causal wording ("because", "led to", "due to"...) outside the hypotheses section;
- every cited evidence id must exist, and every recommendation must cite the findings it is based on.

If the check fails, the AI gets one chance to repair its answer. If it fails again, or the AI is unavailable, a deterministic summary built directly from the verified facts is shown instead (`Insight.source` is `llm` or `template`). Hypotheses are kept apart from facts and labelled "not confirmed"; a question with a wrong premise ("why did revenue decrease?" when it increased) is corrected in the first sentence.

The **orchestrator** (`src/services/orchestrator.py`) is the single entry point for the dashboard: revenue-change questions go to the analytics investigation (plus a read-only SQL query and 8 charts), all other questions go through the SQL engine, an automatic chart and an insight. It keeps conversation history for follow-up questions.

**Measured with the real model** (`python -m tests.live_insight_eval`, 8 questions, model `nvidia/nemotron-3.5-super-vl-120b-a12b`, thinking switched off):

| Result | Value |
|---|---|
| Insights written by the AI that passed verification | 7 of 7 (6 on the first try, 1 after one repair) |
| Fell back to the verified summary | 0 of 7 |
| Unanswerable question ("weather in Delhi") correctly refused | 1 of 1 |
| Content checks (e.g. the wrong-premise question says revenue increased) | 8 of 8 |
| Time per answer | about 5 to 24 seconds |

An earlier run on the same questions had 4 of 7 fall back, because of an over-strict causal-wording check, empty answers from the reasoning model and a 60-second timeout. All three were fixed, and the fallback path is what protected the user in that run. **Limits of this result:** 8 questions, one model, one run (AI output varies from run to run), and the questions were written by the author.

**What the verification does not do:** it checks that a number *exists* in the evidence, not that it is attached to the right label, and it cannot judge whether a recommendation is wise. Treat it as a safety net, not a fact-checker.

```bash
python -m src.services.orchestrator "Why did revenue decrease in March?"
python -m tests.live_insight_eval        # measures the real model: verified on first try / repaired / fallback
```

### 10. Streamlit dashboard

Run it with `streamlit run app.py`. Pages:

- **Dashboard:** KPI cards with month-over-month change, revenue and profit trend, average order value, category performance, regional share and a region x month heatmap, for a period you choose.
- **AI Analyst:** a chat. Example questions, the answer in tabs (Answer, Charts, Data, SQL and checks, Findings), the SQL that ran and its safety checks, how the AI's answer was verified, and follow-up questions that use the earlier SQL as context.
- **Data Explorer:** tables, columns and keys, previews and per-column statistics (read-only; table names are checked against a fixed list).
- **Query History:** every question with status, SQL, time, AI calls and a preview of the result, kept in a separate app database.
- **Reports:** create a PDF report for any earlier analysis, re-download previous reports, or export an analysis as Markdown, CSV or JSON. A PDF can also be created straight from an answer on the AI Analyst page.

Design choices: the pages are thin and call the same orchestrator the tests use; the business database is built automatically at start-up if it is missing (so a hosted app works without the `.db` file); each browser session can ask a limited number of questions (`MAX_QUESTIONS_PER_SESSION`, default 30) to protect the AI quota; downloaded CSV files neutralise text that a spreadsheet could run as a formula. On a hosted app the history file lives on temporary storage and can be reset when the app restarts.

### 11. PDF reports

Every successful analysis can become a PDF (`src/reports/`, built with ReportLab and matplotlib). A report contains, in order: the original question, executive summary, key figures (KPI cards), key findings, analytical breakdown with tables, visualizations, business interpretation, possible reasons (clearly labelled as hypotheses, not confirmed), recommendations, confidence and limitations, assumptions and definitions, and an appendix with the computed facts, the SQL used and how the answer was checked. Each page carries the generation date and "Page x of y".

How it stays honest and consistent with the dashboard:

- The report is assembled only from results that already exist (the verified insight, the computed facts, the same tables and charts). It makes **no new analysis and no AI call**.
- Charts are the dashboard's own Plotly figures, translated to images with matplotlib, so the PDF shows the same chart and numbers (no browser or kaleido needed).
- A report for an earlier question in the history recomputes the data and charts from the read-only database and reuses the stored insight text. Stored SQL is validated again before it runs.
- The rupee sign needs a font that has it, so the DejaVu Sans font that ships with matplotlib is embedded.
- Text from questions or AI answers is escaped, so it cannot inject markup into the PDF.
- Created reports are kept in the app database (newest 30) so they can be downloaded again.

Tests check the sections and their order, that the insight text, facts, KPI numbers, date and page numbers appear in the PDF, that no heading is left alone at the bottom of a page, hostile and very long text, the report store, and rebuilding reports from the history without the AI. Reading the text back out of a PDF needs `pip install pypdf`; those checks are skipped if it is missing.

```bash
python -m pytest tests/test_reports.py -v
```

### 12. Security, testing and deployment status

Only checks that were actually run are listed as passed.

| Area | What was checked | How |
|---|---|---|
| SQL safety | SELECT only, one statement, allowed tables, read-only connection, time and row limits, blocked write/admin keywords | 30 automated tests; a one-off fuzz run of 60,000 random SQL strings found no violation (this shows no bug was found, not that none exists) |
| Secrets | No key-like text in the repository; `.env`, `*.zip`, secrets file and databases are git-ignored; `.env.example` has empty key values | automated (`test_security.py`) |
| Logging and errors | Keys and tokens are redacted from log lines and from error messages shown to users; settings print without the key | automated |
| Dependencies | Every import is in `requirements.txt`; unused packages (SQLAlchemy, LangChain) were removed | automated, plus a manual audit |
| Input validation | Question length and control characters, safe table names in the explorer, escaped text in PDFs, spreadsheet-safe CSV | automated |
| AI accuracy | Every AI number is checked against the computed facts; wrong answers fall back to a verified summary | automated, plus a live run on the real model: 7 of 7 insights verified (6 first try, 1 repaired) over 8 questions |
| Analytics | Totals reconcile with plain SQL; exact formulas on hand-checked data | automated |
| Performance | The 17 benchmark queries took a median of about 12 ms (max about 19 ms) on about 22,000 order lines; the main lookups use the indexes | measured once on the author's data |
| LLM-call reduction | Verified insights and working SQL are reused (opt-in `LLM_CACHE=on`); cached answers are re-verified; failed or fallback answers are never cached | automated |
| Error recovery | Retries with back-off, empty-answer retry, fallback summary, a failing chart or PDF never blocks the answer | automated |

**Not tested:** a deployed instance; many users at once; datasets much larger than the sample (row limits exist but were not exercised at scale); an independent security review; prompt-injection attempts beyond the cases in the tests; accessibility; other browsers than the author's.

**Known limits:** the number check proves a number exists in the evidence, not that it is attached to the right label; the data is synthetic; free AI endpoints are rate limited and models are retired over time; on a hosted app the history, reports and cache are temporary.

---

## Getting started

### Requirements

- Python 3.10 or newer
- Git

### Setup

```bash
git clone https://github.com/sanjeetdwivedi21/InsightIQ.git
cd InsightIQ
python -m venv .venv
```

Activate the virtual environment:

```bash
# Windows (PowerShell)
.venv\Scripts\Activate.ps1

# Mac / Linux
source .venv/bin/activate
```

Install dependencies and create your environment file:

```bash
pip install -r requirements-dev.txt
cp .env.example .env        # Windows: copy .env.example .env
```

Edit `.env` and set your provider, model and key (keep the key only in `.env`, which is git-ignored):

```text
LLM_PROVIDER=nvidia
LLM_MODEL=nvidia/nemotron-3.5-super-vl-120b-a12b
LLM_THINKING=off
LLM_TIMEOUT_SECONDS=120
NVIDIA_API_KEY=your-key-here
```

Check the connection:

```bash
python -m src.ai.llm_client
```

Model IDs change over time. If you get a 404 or 410 error, pick a current model ID from the provider's catalog.

### Build the database

Run from the project root:

```bash
python -m database.generate_data      # writes CSV files to data/raw/
python -m database.setup_database     # cleans data, builds SQLite DB, runs 18 checks
python -m database.validate_data      # quality checks plus scenario report
```

Expected: `18/18 checks passed`.

### Run the tests

```bash
python -m pytest tests/test_database.py -v
```

Expected: `10 passed`. Use `python -m pytest`, not plain `pytest`, so the project modules are found.

```bash
python -m pytest tests/test_sql.py -v     # offline: validator, executor, engine (30 tests)
python -m tests.live_eval                 # live benchmark against your configured model
python -m tests.live_eval --model <id>    # compare another model
python -m pytest tests/test_analytics.py -v                  # analytics engine (25 tests)
python -m src.analytics.revenue_drop --month 2025-03         # explain a month's revenue change
python -m pytest tests/test_visualization.py -v              # chart engine
python -m src.visualization.demo --month 2025-03 --open      # see the charts in your browser
python -m pytest tests/test_insights.py -v                   # insight generator + orchestrator (offline)
python -m pytest tests/test_dashboard_services.py -v         # dashboard data, explorer, history, exports
python -m pytest tests/test_reports.py -v                    # PDF reports (pip install pypdf for the text checks)
python -m pytest tests/test_ui_pages.py -v                   # runs every Streamlit page headlessly
streamlit run app.py                                         # start the app
python -m src.services.orchestrator "Why did revenue decrease in March?"   # full pipeline (needs your API key)
```

---

## Project structure

```
InsightIQ/
├── app.py                      # Streamlit entry point and page router (run: streamlit run app.py)
├── views/home.py               # the Home page
├── requirements.txt
├── .env.example
├── config/settings.py          # typed settings loaded from .env
├── data/
│   ├── raw/                    # generated CSVs
│   └── processed/              # SQLite database (git-ignored)
├── database/
│   ├── schema.sql              # tables, indexes, vw_sales view
│   ├── generate_data.py        # synthetic data generator
│   ├── setup_database.py       # clean, load, validate
│   ├── validate_data.py        # data-quality checks and scenario report
│   └── connection.py           # read-only and write connections
├── src/
│   ├── models.py               # result containers
│   ├── ai/                     # llm_client, prompts, sql_generator, evidence, number_check, insight_generator
│   ├── analytics/              # revenue, product, customer analysis; revenue_drop investigation
│   ├── sql/                    # sql_validator, query_executor, schema_provider
│   ├── services/               # nl2sql, orchestrator, dashboard_data, data_explorer, history_store, exports
│   ├── visualization/          # chart_selector, chart_generator, investigation_charts, formatting, demo
│   ├── reports/                # PDF reports: fonts, static_charts, report_builder, report_generator, report_store, pipeline
│   └── ui/                     # Streamlit helpers: theme, compat, state, components
├── pages/                      # 1_Dashboard, 2_AI_Analyst, 3_Data_Explorer, 4_Query_History, 5_Reports
├── .streamlit/config.toml      # theme and server settings
└── tests/
    ├── test_database.py
    ├── test_sql.py
    ├── test_analytics.py
    ├── test_visualization.py
    ├── test_insights.py
    ├── test_dashboard_services.py
    ├── test_reports.py
    ├── test_ui_pages.py        # headless page tests (Streamlit AppTest)
    ├── live_insight_eval.py    # measures the real model as insight writer
    └── live_eval.py            # benchmark with reference queries
```

Folders under `src/` and `pages/` exist as placeholders and are filled in as later phases are completed.

---

## LLM configuration

The provider is chosen in `.env`, so switching models does not require code changes elsewhere. All LLM calls go through one small client (`src/ai/llm_client.py`) with retries on rate limits and clear error messages.

```text
LLM_PROVIDER=nvidia        # nvidia | anthropic | openai
LLM_MODEL=<model id>
```

NVIDIA NIM uses an OpenAI-compatible endpoint. The Anthropic and OpenAI paths are implemented but have only been tested with a simulated client so far.

## Security design

Implemented and tested:

- Read-only database connection for all queries.
- SQL validator: a single `SELECT` only; write, DDL and admin statements rejected.
- Query timeout and row limit.
- The LLM only produces SQL text; nothing it returns is executed as code.
- Secrets live in `.env`, which is git-ignored; keys are held as secret values and are not printed.

Planned for Phase 9:

- Full security review, dependency audit and logging review.

Nothing in the planned list should be treated as verified until it has been implemented and tested.

---

## Roadmap

After the nine core phases, planned extensions include context-aware follow-up questions, anomaly detection, trend detection, customer segmentation, what-if analysis, SQL query explanations and exportable executive reports.

---

## Author

**Sanjeet Dwivedi** – BCA student and aspiring data analyst

- GitHub: [github.com/sanjeetdwivedi21](https://github.com/sanjeetdwivedi21)
- LinkedIn: [linkedin.com/in/sanjeetdwivedi-854539434](https://www.linkedin.com/in/sanjeetdwivedi-854539434)
- Email: sanjeetdwivedi2005@gmail.com

The dataset is entirely synthetic and generated for demonstration. It contains no real customer or business data.