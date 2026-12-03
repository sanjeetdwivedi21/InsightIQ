"""
src/visualization/chart_generator.py

Builds Plotly figures. Every figure is configured through plain nested dictionaries
(update_layout(xaxis=dict(...))) so the structure can be inspected with fig.to_dict().

Honesty rules built in:
  * bars, lines of measured values and heatmaps start at ZERO
  * one value axis only (never a second axis for another unit)
  * donut charts only for positive parts of a whole (2-6 slices)
  * long lists are cut to the top 20 and the chart says so
  * missing values are left out (or shown as gaps in lines) and the chart says so
  * correlations carry a "not causation" reminder
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.visualization.chart_selector import MAX_BARS, ChartSpec, select_chart
from src.visualization.formatting import (COLORS, FONT_FAMILY, SERIES_COLORS, axis_title, format_value,
                                          infer_unit, make_title, money_ticks, prettify, short_value, value_axis)


class ChartError(Exception):
    """The data cannot be charted honestly (the caller falls back to a table)."""


@dataclass
class ChartResult:
    id: str
    kind: str
    title: str
    figure: object | None                 # plotly Figure, or None when a table is the better answer
    description: str = ""                 # plain-language summary of what the chart shows (accessibility)
    notes: list = field(default_factory=list)
    spec: ChartSpec | None = None


# --------------------------------------------------------------------------- layout helpers
def _note_annotation(text: str) -> dict:
    return dict(text=text, xref="paper", yref="paper", x=0, y=-0.28, xanchor="left", yanchor="top",
                showarrow=False, align="left", font=dict(size=11, color=COLORS["muted"]))


def _layout(title: str, height: int = 420, legend: bool = False, note: str | None = None) -> dict:
    layout = dict(
        title=dict(text=title, x=0, xanchor="left", font=dict(size=16)),
        template="plotly_white", autosize=True, height=height,
        font=dict(family=FONT_FAMILY, size=13, color=COLORS["text"]),
        margin=dict(l=70, r=30, t=70, b=80 + (40 if note else 0)),
        hoverlabel=dict(bgcolor="white", font=dict(size=13)),
        showlegend=legend, plot_bgcolor="white", paper_bgcolor="white",
        annotations=[_note_annotation(note)] if note else [],
    )
    if legend:
        layout["legend"] = dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0)
    return layout


def _join_notes(notes: list[str] | None) -> str | None:
    notes = [n for n in (notes or []) if n]
    return " ".join(notes) if notes else None


def _label(v) -> str:
    return v.strftime("%b %Y") if isinstance(v, pd.Timestamp) else str(v)


def _labels(df: pd.DataFrame, col: str) -> list[str]:
    """Category labels as text; ID columns become 'Customer 3' instead of a bare number."""
    name = str(col).lower()
    if name.endswith("_id") and name != "id":
        prefix = prettify(name[:-3])
        return [f"{prefix} {v}" for v in df[col]]
    return [_label(v) for v in df[col]]


def _numeric(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    d = df.copy()
    for c in cols:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    return d


# --------------------------------------------------------------------------- empty and KPI
def empty_figure(message: str = "No data to display", height: int = 220) -> go.Figure:
    fig = go.Figure()
    fig.update_layout(
        template="plotly_white", height=height, autosize=True,
        xaxis=dict(visible=False), yaxis=dict(visible=False),
        font=dict(family=FONT_FAMILY, size=14, color=COLORS["muted"]),
        annotations=[dict(text=message, x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False)])
    return fig


def kpi_figure(items: list[dict], title: str | None = None, height: int = 190) -> go.Figure:
    """KPI cards (1-4). Each item: {label, value, unit, delta_pct (optional), subtitle (optional)}."""
    items = items[:4]
    if not items:
        return empty_figure()
    n = len(items)
    annotations = []
    for i, it in enumerate(items):
        x = (i + 0.5) / n
        unit = it.get("unit", "number")
        annotations.append(dict(text=it["label"], x=x, y=0.85, xref="paper", yref="paper", showarrow=False,
                                font=dict(size=13, color=COLORS["muted"])))
        annotations.append(dict(text=f"<b>{format_value(it['value'], unit)}</b>", x=x, y=0.5, xref="paper",
                                yref="paper", showarrow=False, font=dict(size=34, color=COLORS["text"])))
        delta = it.get("delta_pct")
        if delta is not None and not pd.isna(delta):
            up = delta >= 0
            annotations.append(dict(
                text=f"{'▲' if up else '▼'} {abs(delta):.1f}%", x=x, y=0.15, xref="paper", yref="paper",
                showarrow=False, font=dict(size=14, color=COLORS["positive"] if up else COLORS["negative"])))
        elif it.get("subtitle"):
            annotations.append(dict(text=str(it["subtitle"]), x=x, y=0.15, xref="paper", yref="paper",
                                    showarrow=False, font=dict(size=13, color=COLORS["muted"])))
    layout = dict(template="plotly_white", height=height, autosize=True,
                  margin=dict(l=20, r=20, t=50 if title else 20, b=20),
                  xaxis=dict(visible=False), yaxis=dict(visible=False), font=dict(family=FONT_FAMILY),
                  annotations=annotations)
    if title:
        layout["title"] = dict(text=title, x=0, xanchor="left", font=dict(size=16))
    fig = go.Figure()
    fig.update_layout(**layout)
    return fig


# --------------------------------------------------------------------------- line
def line_chart(df: pd.DataFrame, x: str, y: list[str], title: str, color: str | None = None,
               highlight: dict | None = None, notes: list[str] | None = None, height: int = 420) -> go.Figure:
    """Trend over time. `highlight` maps a month ('2025-03') to a colour to emphasise that point."""
    d = _numeric(df, y)
    d[x] = pd.to_datetime(d[x], errors="coerce")
    d = d.dropna(subset=[x]).sort_values(x)
    if d.empty:
        raise ChartError("No valid dates to plot.")
    if color:
        series = [(str(name), g, y[0]) for name, g in d.groupby(color, sort=False)]
    else:
        series = [(prettify(c), d, c) for c in y]
    unit = infer_unit(y[0])
    mode = "lines+markers" if d[x].nunique() <= 36 else "lines"
    hl = {pd.Timestamp(k): v for k, v in (highlight or {}).items()}
    traces, all_vals, missing = [], [], 0
    for i, (name, g, col) in enumerate(series):
        base = SERIES_COLORS[i % len(SERIES_COLORS)]
        vals = pd.to_numeric(g[col], errors="coerce")
        missing += int(vals.isna().sum())
        all_vals += [v for v in vals if pd.notna(v)]
        marker = dict(size=7, color=base)
        if hl and len(series) == 1:
            marker = dict(size=[12 if t in hl else 6 for t in g[x]], color=[hl.get(t, base) for t in g[x]])
        traces.append(go.Scatter(
            x=list(g[x]), y=[None if pd.isna(v) else float(v) for v in vals], mode=mode, name=name,
            line=dict(color=base, width=2.5), marker=marker, connectgaps=False,
            customdata=[format_value(v, unit) if pd.notna(v) else "n/a" for v in vals],
            hovertemplate="%{x|%b %Y}<br>" + name + ": %{customdata}<extra></extra>"))
    all_notes = list(notes or []) + ([f"{missing} missing value(s) are shown as gaps."] if missing else [])
    fig = go.Figure(data=traces)
    layout = _layout(title, height, legend=len(series) > 1, note=_join_notes(all_notes))
    layout["hovermode"] = "x unified" if len(series) > 1 else "closest"
    layout["xaxis"] = dict(type="date", tickformat="%b %Y", hoverformat="%B %Y", showgrid=False, automargin=True,
                           title=dict(text=prettify(x)))
    layout["yaxis"] = value_axis(unit, all_vals, axis_title(y[0], unit))
    fig.update_layout(**layout)
    return fig


# --------------------------------------------------------------------------- bars
def bar_chart(df: pd.DataFrame, x: str, y: list[str], title: str, orientation: str = "v",
              names: list[str] | None = None, colors: list[str] | None = None, diverging: bool = False,
              sort: bool = True, max_bars: int = MAX_BARS, notes: list[str] | None = None,
              texts: list[str] | None = None, hover_extra: list[str] | None = None,
              point_colors: list[str] | None = None,
              unit: str | None = None, height: int | None = None) -> go.Figure:
    """Bars (vertical or horizontal), one or more series, always zero-based.
    diverging=True colours negative bars vermillion and positive bars blue (for 'change' charts)."""
    d = _numeric(df, y).reset_index(drop=True)
    if texts is not None:
        d["__text"] = list(texts)
    if hover_extra is not None:
        d["__extra"] = list(hover_extra)
    if point_colors is not None:
        d["__color"] = list(point_colors)
    d = d[d[x].notna() & d[y].notna().any(axis=1)]
    if d.empty:
        raise ChartError("Nothing to plot after removing missing values.")
    if sort and len(y) == 1:
        d = d.sort_values(y[0], ascending=False)
    total = len(d)
    all_notes = list(notes or [])
    if total > max_bars:
        d = d.head(max_bars)
        all_notes.append(f"Showing the top {max_bars} of {total}.")
    custom_texts = d["__text"].tolist() if "__text" in d else None
    extra = d["__extra"].tolist() if "__extra" in d else None
    bar_colors = d["__color"].tolist() if "__color" in d else None
    unit = unit or infer_unit(y[0])
    labels = _labels(d, x)
    horizontal = orientation == "h"
    show_text = len(d) * len(y) <= 24
    traces, all_vals = [], []
    for j, col in enumerate(y):
        vals = [None if pd.isna(v) else float(v) for v in d[col]]
        all_vals += [v for v in vals if v is not None]
        name = (names[j] if names else prettify(col))
        if bar_colors and j == 0:
            marker_color = bar_colors
        elif colors:
            marker_color = colors[j % len(colors)]
        elif diverging:
            marker_color = [COLORS["negative"] if (v or 0) < 0 else COLORS["positive"] for v in vals]
        else:
            marker_color = SERIES_COLORS[j % len(SERIES_COLORS)] if len(y) > 1 else COLORS["primary"]
        hover = [format_value(v, unit) + (f"<br>{extra[i]}" if extra and i < len(extra) else "")
                 for i, v in enumerate(vals)]
        label_text = custom_texts if (custom_texts and j == 0) else [short_value(v, unit) for v in vals]
        kwargs = dict(name=name, orientation="h" if horizontal else "v", marker=dict(color=marker_color),
                      text=label_text if show_text else None, textposition="outside" if show_text else "none",
                      cliponaxis=False, customdata=hover,
                      hovertemplate=("%{y}" if horizontal else "%{x}") + "<br>" + name + ": %{customdata}<extra></extra>")
        if horizontal:
            traces.append(go.Bar(x=vals, y=labels, **kwargs))
        else:
            traces.append(go.Bar(x=labels, y=vals, **kwargs))
    height = height or (max(320, 38 * len(d) + 160) if horizontal else 420)
    fig = go.Figure(data=traces)
    layout = _layout(title, height, legend=len(y) > 1, note=_join_notes(all_notes))
    layout["barmode"] = "group"
    layout["bargap"] = 0.3
    value = value_axis(unit, all_vals, axis_title(y[0], unit) if len(y) == 1 else _unit_title(unit))
    category = dict(type="category", showgrid=False, automargin=True, title=dict(text=prettify(x)))
    if horizontal:
        category["autorange"] = "reversed"                     # first (largest) item on top
        layout["xaxis"], layout["yaxis"] = value, category
    else:
        long_labels = max((len(s) for s in labels), default=0) > 10
        category["tickangle"] = -30 if long_labels else 0
        layout["xaxis"], layout["yaxis"] = category, value
    fig.update_layout(**layout)
    return fig


def _unit_title(unit: str) -> str:
    return {"money": "Amount (₹)", "percent": "Percent (%)", "count": "Count"}.get(unit, "Value")


def grouped_comparison_chart(table: pd.DataFrame, key: str, prev_col: str, cur_col: str, prev_label: str,
                             cur_label: str, title: str, unit: str = "money", orientation: str = "v",
                             notes: list[str] | None = None) -> go.Figure:
    """Two periods side by side for each group (previous in grey, current in blue)."""
    d = table[[key, prev_col, cur_col]].copy()
    return bar_chart(d, x=key, y=[prev_col, cur_col], title=title, names=[prev_label, cur_label],
                     colors=[COLORS["previous"], COLORS["primary"]], sort=False, unit=unit,
                     orientation=orientation, notes=notes)


# --------------------------------------------------------------------------- donut
def donut_chart(df: pd.DataFrame, label: str, value: str, title: str, notes: list[str] | None = None,
                height: int = 420) -> go.Figure:
    d = _numeric(df, [value])
    d = d[d[label].notna() & d[value].notna()].sort_values(value, ascending=False)
    if len(d) < 2 or len(d) > 8:
        raise ChartError("A donut chart needs between 2 and 8 parts.")
    if (d[value] < 0).any() or d[value].sum() <= 0:
        raise ChartError("A donut chart cannot show negative or empty values.")
    unit = infer_unit(value)
    labels = _labels(d, label)
    vals = [float(v) for v in d[value]]
    fig = go.Figure(data=[go.Pie(
        labels=labels, values=vals, hole=0.55, sort=False, direction="clockwise", textinfo="percent",
        marker=dict(colors=SERIES_COLORS[:len(vals)]), customdata=[format_value(v, unit) for v in vals],
        hovertemplate="%{label}<br>" + prettify(value) + ": %{customdata} (%{percent})<extra></extra>")])
    layout = _layout(title, height, legend=True, note=_join_notes(notes))
    layout["legend"] = dict(orientation="v", yanchor="middle", y=0.5, xanchor="left", x=1.02)
    layout["annotations"] = list(layout["annotations"]) + [dict(
        text=f"Total<br><b>{format_value(sum(vals), unit)}</b>", x=0.5, y=0.5, xref="paper", yref="paper",
        showarrow=False, font=dict(size=14))]
    fig.update_layout(**layout)
    return fig


# --------------------------------------------------------------------------- heatmap
def heatmap_chart(pivot: pd.DataFrame, title: str, unit: str = "money", value_name: str = "Revenue",
                  row_title: str = "", col_title: str = "", notes: list[str] | None = None) -> go.Figure:
    """Rows x columns matrix. The colour scale starts at zero so colours are comparable."""
    p = pivot.apply(pd.to_numeric, errors="coerce")
    if p.shape[0] < 2 or p.shape[1] < 2:
        raise ChartError("A heatmap needs at least a 2 x 2 table.")
    p = p.sort_index(axis=1)
    z = [[None if pd.isna(v) else float(v) for v in row] for row in p.to_numpy()]
    text = [[short_value(v, unit) if v is not None else "" for v in row] for row in z]
    flat = [v for row in z for v in row if v is not None]
    colorbar = dict(title=dict(text=value_name))
    if unit == "money" and flat:
        vals, texts = money_ticks(0, max(flat))
        colorbar["tickvals"], colorbar["ticktext"] = vals, texts
    show_text = p.shape[0] * p.shape[1] <= 80
    fig = go.Figure(data=[go.Heatmap(
        z=z, x=[_label(c) for c in p.columns], y=[_label(r) for r in p.index], colorscale="Blues", zmin=0,
        text=text, texttemplate="%{text}" if show_text else None, xgap=2, ygap=2, colorbar=colorbar,
        hovertemplate="%{y}<br>%{x}: %{text}<extra></extra>")])
    height = max(320, 44 * p.shape[0] + 170)
    layout = _layout(title, height, note=_join_notes(notes))
    layout["xaxis"] = dict(type="category", showgrid=False, automargin=True, title=dict(text=col_title))
    layout["yaxis"] = dict(type="category", autorange="reversed", showgrid=False, automargin=True,
                           title=dict(text=row_title))
    fig.update_layout(**layout)
    return fig


# --------------------------------------------------------------------------- scatter
def scatter_chart(df: pd.DataFrame, x: str, y: str, title: str, label: str | None = None,
                  notes: list[str] | None = None, height: int = 440) -> go.Figure:
    d = _numeric(df, [x, y])
    before = len(d)
    d = d.dropna(subset=[x, y])
    if len(d) < 3:
        raise ChartError("A scatter plot needs at least 3 complete points.")
    all_notes = list(notes or [])
    if len(d) < before:
        all_notes.append(f"{before - len(d)} row(s) with missing values were left out.")
    ux, uy = infer_unit(x), infer_unit(y)
    hover = [f"{prettify(x)}: {format_value(a, ux)}<br>{prettify(y)}: {format_value(b, uy)}"
             for a, b in zip(d[x], d[y])]
    names = _labels(d, label) if label else None
    traces = [go.Scatter(x=[float(v) for v in d[x]], y=[float(v) for v in d[y]], mode="markers", name="Points",
                         text=names, customdata=hover, marker=dict(size=9, opacity=0.75, color=COLORS["primary"]),
                         hovertemplate=("%{text}<br>" if names else "") + "%{customdata}<extra></extra>")]
    if len(d) >= 5 and d[x].std() > 0 and d[y].std() > 0:
        slope, intercept = np.polyfit(d[x].to_numpy(float), d[y].to_numpy(float), 1)
        xs = [float(d[x].min()), float(d[x].max())]
        traces.append(go.Scatter(x=xs, y=[float(slope * v + intercept) for v in xs], mode="lines", name="Trend line",
                                 line=dict(color=COLORS["muted"], dash="dash", width=2), hoverinfo="skip"))
        r = float(np.corrcoef(d[x].to_numpy(float), d[y].to_numpy(float))[0, 1])
        all_notes.append(f"Correlation r = {r:.2f}. A correlation shows association, not cause.")
    fig = go.Figure(data=traces)
    layout = _layout(title, height, legend=len(traces) > 1, note=_join_notes(all_notes))
    layout["xaxis"] = value_axis(ux, d[x], axis_title(x, ux), zero_based=False)
    layout["yaxis"] = value_axis(uy, d[y], axis_title(y, uy), zero_based=False)
    layout["hovermode"] = "closest"
    fig.update_layout(**layout)
    return fig


# --------------------------------------------------------------------------- automatic chart
def build_chart(df: pd.DataFrame | None, question: str = "", spec: ChartSpec | None = None,
                title: str | None = None) -> ChartResult:
    """Pick the right chart for a result table and build it. Falls back to 'table' (figure=None)
    when no honest chart exists, and to an 'empty' figure when there is no data."""
    if df is None or len(df) == 0:
        return ChartResult("empty", "empty", "No data", empty_figure(), "The query returned no rows.",
                           ["No rows to chart."])
    spec = spec or select_chart(question, df)
    ttl = title or spec.title or make_title(question) or "Chart"
    if spec.kind == "table":
        return ChartResult("table", "table", ttl, None, spec.reason, list(spec.notes), spec)
    notes = list(spec.notes)
    try:
        if spec.kind == "kpi":
            row = df.iloc[0]
            items = [dict(label=prettify(c), value=float(row[c]), unit=infer_unit(c),
                          subtitle=str(row[spec.x]) if spec.x else None) for c in spec.y]
            fig = kpi_figure(items, title=None if len(items) == 1 and not question else ttl)
        elif spec.kind == "line":
            fig = line_chart(df, spec.x, spec.y, ttl, color=spec.color, notes=notes)
        elif spec.kind in ("bar", "hbar"):
            fig = bar_chart(df, spec.x, spec.y, ttl, orientation="h" if spec.kind == "hbar" else "v", notes=notes)
        elif spec.kind == "donut":
            fig = donut_chart(df, spec.x, spec.y[0], ttl, notes=notes)
        elif spec.kind == "heatmap":
            row_col, col_col = (spec.color, spec.x)
            pivot = df.pivot(index=row_col, columns=col_col, values=spec.y[0])
            fig = heatmap_chart(pivot, ttl, unit=infer_unit(spec.y[0]), value_name=prettify(spec.y[0]),
                                row_title=prettify(row_col), col_title=prettify(col_col), notes=notes)
        elif spec.kind == "scatter":
            fig = scatter_chart(df, spec.x, spec.y[0], ttl, label=spec.color, notes=notes)
        else:
            raise ChartError(f"Unknown chart kind {spec.kind}")
    except ChartError as exc:
        return ChartResult("table", "table", ttl, None, f"No chart was drawn: {exc}", notes + [str(exc)], spec)
    return ChartResult(spec.kind, spec.kind, ttl, fig, spec.reason, notes, spec)