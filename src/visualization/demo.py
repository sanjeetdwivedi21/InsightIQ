"""

Writes HTML pages you can open in a browser to SEE the charts:
  - revenue_investigation_<month>.html : the 8 charts for "Why did revenue change in <month>?"
  - auto_chart_samples.html            : sample questions whose chart type is chosen automatically

    python -m src.visualization.demo --month 2025-03
    python -m src.visualization.demo --month 2025-03 --open

(The pages load Plotly's JavaScript from the internet, so they need a connection to display.)
"""
from __future__ import annotations

import argparse
import html
import webbrowser
from pathlib import Path

from src.analytics.common import AnalyticsError
from src.analytics.data_access import load_orders, load_sales
from src.analytics.revenue_drop import investigate_revenue_change
from src.sql.query_executor import execute_query
from src.visualization.chart_generator import ChartResult, build_chart
from src.visualization.investigation_charts import build_revenue_investigation_charts

BASE_DIR = Path(__file__).resolve().parent.parent.parent
DEFAULT_OUT = BASE_DIR / "data" / "processed" / "charts"

SAMPLES = [
    ("What is our total revenue?",
     "SELECT ROUND(SUM(revenue), 2) AS total_revenue FROM vw_sales"),
    ("Show monthly revenue",
     "SELECT order_month, SUM(revenue) AS revenue FROM vw_sales GROUP BY order_month ORDER BY order_month"),
    ("Monthly revenue by category",
     "SELECT order_month, category, SUM(revenue) AS revenue FROM vw_sales GROUP BY order_month, category"),
    ("Revenue by category",
     "SELECT category, SUM(revenue) AS revenue FROM vw_sales GROUP BY category"),
    ("Top 10 customers by revenue",
     "SELECT customer_id, SUM(revenue) AS revenue FROM vw_sales GROUP BY customer_id ORDER BY revenue DESC LIMIT 10"),
    ("Share of revenue by region",
     "SELECT order_region, SUM(revenue) AS revenue FROM vw_sales GROUP BY order_region"),
    ("Revenue by region and category",
     "SELECT order_region, category, SUM(revenue) AS revenue FROM vw_sales GROUP BY order_region, category"),
    ("Orders versus revenue by product",
     "SELECT product_name, COUNT(DISTINCT order_id) AS orders, SUM(revenue) AS revenue "
     "FROM vw_sales GROUP BY product_id"),
    ("What is the average order value by segment?",
     "SELECT segment, SUM(revenue) * 1.0 / COUNT(DISTINCT order_id) AS average_order_value "
     "FROM vw_sales GROUP BY segment"),
]

_CSS = ("body{font-family:Inter,Segoe UI,Arial,sans-serif;max-width:1000px;margin:24px auto;padding:0 16px;"
        "color:#1F2937}section{margin:0 0 36px}.caption{color:#6B7280;font-size:13px;margin:4px 0 0}"
        "h1{font-size:24px}h2{font-size:18px}")


def figure_html(fig, first: bool) -> str:
    """Embed one figure; the first one loads the Plotly script, the rest reuse it."""
    return fig.to_html(full_html=False, include_plotlyjs="cdn" if first else False, config={"responsive": True})


def write_page(path: Path, heading: str, results: list[tuple[ChartResult, str]], intro: str = "") -> Path:
    parts = [f"<h1>{html.escape(heading)}</h1>"]
    if intro:
        parts.append(f"<p class='caption'>{html.escape(intro)}</p>")
    first = True
    for result, extra in results:
        parts.append("<section>")
        if result.figure is None:
            parts.append(f"<h2>{html.escape(result.title)}</h2><p>No chart: {html.escape(result.description)}</p>")
        else:
            parts.append(figure_html(result.figure, first))
            first = False
            parts.append(f"<p class='caption'>{html.escape(result.description)}</p>")
        if extra:
            parts.append(f"<p class='caption'>{html.escape(extra)}</p>")
        parts.append("</section>")
    doc = (f"<!doctype html><html><head><meta charset='utf-8'><meta name='viewport' "
           f"content='width=device-width, initial-scale=1'><title>{html.escape(heading)}</title>"
           f"<style>{_CSS}</style></head><body>{''.join(parts)}</body></html>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(doc, encoding="utf-8")
    return path


def build_samples() -> list[tuple[str, str, ChartResult]]:
    out = []
    for question, sql in SAMPLES:
        df = execute_query(sql).dataframe
        out.append((question, sql, build_chart(df, question)))
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Write chart demo pages")
    parser.add_argument("--month", default="2025-03", help="month to explain (YYYY-MM)")
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="output folder")
    parser.add_argument("--open", action="store_true", help="open the pages in your browser")
    args = parser.parse_args()
    out = Path(args.out)

    sales, orders = load_sales(), load_orders()
    try:
        report = investigate_revenue_change(sales, orders, args.month)
    except AnalyticsError as exc:
        print(f"Error: {exc}")
        return 1
    charts = build_revenue_investigation_charts(report, sales)
    page1 = write_page(out / f"revenue_investigation_{args.month}.html",
                       f"Revenue change {report.compare_to} to {report.month}",
                       [(c, "") for c in charts], report.facts[0]["statement"])
    samples = build_samples()
    page2 = write_page(out / "auto_chart_samples.html", "Automatic chart selection",
                       [(r, f"Question: {q}. Chart chosen: {r.kind}. Why: {r.description}") for q, _, r in samples],
                       "Each chart type below was chosen automatically from the question and the shape of the result.")
    for c in charts:
        print(f"[{c.kind:7}] {c.id}")
    print(f"\nWrote:\n  {page1}\n  {page2}")
    if args.open:
        webbrowser.open(page1.as_uri())
        webbrowser.open(page2.as_uri())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())