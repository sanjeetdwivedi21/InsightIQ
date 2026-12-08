"""
src/reports/static_charts.py

Turns one of InsightIQ's Plotly figures into a PNG for the PDF report, using matplotlib. Because it reads the
figure the dashboard already built (fig.to_dict()), the PDF shows the same chart, the same numbers and the
same honesty rules (zero-based bars, ₹ lakh/crore labels, notes) without needing a browser or kaleido.

Handles the figure types InsightIQ builds: bars (vertical, horizontal, grouped, per-bar colours), lines and
scatter (with highlighted points and gaps), donuts, heatmaps and annotation-only cards (KPI / empty).
"""
from __future__ import annotations

import io
import re
import textwrap

import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter

TEXT, MUTED, GRID, AXIS = "#1F2937", "#6B7280", "#E5E7EB", "#9CA3AF"
DEFAULT_COLORS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#F0E442", "#000000"]


# --------------------------------------------------------------------------- small helpers
def _plain(text) -> str:
    text = re.sub(r"<br\s*/?>", "\n", str(text or ""))
    return re.sub(r"<[^>]+>", "", text)


def _items(x) -> list:
    if x is None:
        return []
    return [v.item() if hasattr(v, "item") else v for v in list(x)]


def _num(v) -> float:
    try:
        return np.nan if v is None else float(v)
    except (TypeError, ValueError):
        return np.nan


def _title(layout: dict) -> str:
    t = layout.get("title")
    return _plain(t.get("text", "") if isinstance(t, dict) else (t or ""))


def _notes_and_labels(layout: dict) -> tuple[list[str], list[dict]]:
    """Annotations below the plot area are notes; the rest are labels placed on the chart."""
    notes, labels = [], []
    for a in layout.get("annotations") or []:
        text = _plain(a.get("text", ""))
        if not text:
            continue
        if a.get("xref") == "paper" and a.get("yref") == "paper" and (a.get("y") is not None and a["y"] < 0):
            notes.append(text)
        else:
            labels.append(dict(a, text=text))
    return notes, labels


def _axis_title(axis: dict) -> str:
    t = (axis or {}).get("title")
    return _plain(t.get("text", "") if isinstance(t, dict) else (t or ""))


def _style_axis(ax, which: str, axis: dict, values: list[float] | None = None) -> None:
    """Apply tick labels, suffixes and zero-based range from a Plotly axis dict."""
    axis = axis or {}
    a = ax.xaxis if which == "x" else ax.yaxis
    vals, texts = axis.get("tickvals"), axis.get("ticktext")
    if vals is not None and texts is not None:
        (ax.set_xticks if which == "x" else ax.set_yticks)(_items(vals))
        (ax.set_xticklabels if which == "x" else ax.set_yticklabels)([_plain(t) for t in _items(texts)])
    elif axis.get("ticksuffix"):
        suffix = axis["ticksuffix"]
        a.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}{suffix}"))
    elif axis.get("tickformat") == ",":
        a.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:,.0f}"))
    if axis.get("rangemode") == "tozero":
        lim = ax.get_xlim() if which == "x" else ax.get_ylim()
        new = (min(0, lim[0]), max(0, lim[1]))
        (ax.set_xlim if which == "x" else ax.set_ylim)(*new)
        if vals is not None:
            v = _items(vals)
            new = (min(new[0], min(v)), max(new[1], max(v)))
            (ax.set_xlim if which == "x" else ax.set_ylim)(*new)
    title = _axis_title(axis)
    if title:
        (ax.set_xlabel if which == "x" else ax.set_ylabel)(title, fontsize=7.5, color=MUTED)
    a.set_tick_params(labelsize=7.5, colors=MUTED)


def _finish(fig: Figure, ax, title: str, notes: list[str], legend: bool, dpi: int) -> bytes:
    if ax is not None:
        ax.set_title(title, loc="left", fontsize=10, fontweight="bold", color=TEXT, pad=20 if legend else 8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(AXIS)
    elif title:
        fig.suptitle(title, x=0.01, ha="left", fontsize=10, fontweight="bold", color=TEXT)
    note_text = "\n".join(textwrap.fill(n, 120) for n in notes)
    bottom = 0.03 + 0.045 * (note_text.count("\n") + 1) if note_text else 0.0
    fig.tight_layout(rect=(0, bottom, 1, 0.97 if ax is None else 1))
    if note_text:
        fig.text(0.01, 0.012, note_text, fontsize=6.5, color=MUTED, va="bottom", ha="left")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor="white")
    return buf.getvalue()


def _new_figure(width_in: float, layout: dict) -> Figure:
    height = layout.get("height") or 420
    return Figure(figsize=(width_in, float(min(max(height / 105.0, 1.6), 7.5))), facecolor="white")


# --------------------------------------------------------------------------- renderers
def _cards(fig: Figure, layout: dict, labels: list[dict]) -> None:
    for a in labels:
        size = (a.get("font") or {}).get("size", 13)
        color = (a.get("font") or {}).get("color", TEXT)
        bold = "<b>" in str(a.get("text", ""))
        fig.text(float(a.get("x", 0.5)), float(a.get("y", 0.5)), a["text"], ha="center", va="center",
                 fontsize=max(7, size * 0.55), color=color, fontweight="bold" if bold else "normal")


def _bars(fig: Figure, data: list[dict], layout: dict, labels: list[dict]):
    ax = fig.add_subplot(111)
    bars = [t for t in data if t.get("type") == "bar"]
    horizontal = bars[0].get("orientation") == "h"
    cat_key, val_key = ("y", "x") if horizontal else ("x", "y")
    cats = [_plain(c) for c in _items(bars[0].get(cat_key))]
    pos = np.arange(len(cats))
    n = len(bars)
    width = 0.8 / n
    values_seen: list[float] = []
    for i, t in enumerate(bars):
        vals = [_num(v) for v in _items(t.get(val_key))]
        values_seen += [v for v in vals if not np.isnan(v)]
        color = (t.get("marker") or {}).get("color") or DEFAULT_COLORS[i % len(DEFAULT_COLORS)]
        colors = _items(color) if not isinstance(color, str) else color
        off = (i - (n - 1) / 2) * width
        kw = dict(color=colors, label=t.get("name"), edgecolor="none")
        if horizontal:
            ax.barh(pos + off, vals, height=width * 0.9, **kw)
        else:
            ax.bar(pos + off, vals, width=width * 0.9, **kw)
        texts = _items(t.get("text"))
        if texts and t.get("textposition") not in ("none", None):
            for p, v, s in zip(pos + off, vals, texts):
                if np.isnan(v) or not s:
                    continue
                if horizontal:
                    # labels sit at the bar end for positive bars and just right of the zero line for negative
                    # bars, so they can never run into the category names on the left
                    ax.annotate(_plain(s), (v if v >= 0 else 0, p), xytext=(3, 0), textcoords="offset points",
                                ha="left", va="center", fontsize=6.5, color=TEXT)
                else:
                    ax.annotate(_plain(s), (p, v), xytext=(0, 3 if v >= 0 else -9), textcoords="offset points",
                                ha="center", fontsize=6.5, color=TEXT)
    cat_axis, val_axis = (layout.get("yaxis"), layout.get("xaxis")) if horizontal else (layout.get("xaxis"), layout.get("yaxis"))
    if horizontal:
        ax.set_yticks(pos)
        ax.set_yticklabels(cats, fontsize=7.5)
        if (cat_axis or {}).get("autorange") == "reversed":
            ax.invert_yaxis()
        ax.axvline(0, color=AXIS, lw=0.8)
        ax.xaxis.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        longest = max((len(_plain(s)) for t in bars for s in _items(t.get("text"))), default=0)
        ax.margins(x=min(0.5, 0.14 + 0.006 * longest))           # room at the right end for value labels
    else:
        ax.set_xticks(pos)
        long_labels = max((len(c) for c in cats), default=0) > 10
        ax.set_xticklabels(cats, fontsize=7.5, rotation=30 if long_labels else 0, ha="right" if long_labels else "center")
        ax.axhline(0, color=AXIS, lw=0.8)
        ax.yaxis.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.margins(y=0.15)
    _style_axis(ax, "x" if horizontal else "y", val_axis, values_seen)
    ax.set_ylabel(_axis_title(cat_axis), fontsize=7.5, color=MUTED) if horizontal else ax.set_xlabel(
        _axis_title(cat_axis), fontsize=7.5, color=MUTED)
    return ax, n > 1


def _lines(fig: Figure, data: list[dict], layout: dict):
    ax = fig.add_subplot(111)
    traces = [t for t in data if t.get("type") == "scatter"]
    xaxis, yaxis = layout.get("xaxis") or {}, layout.get("yaxis") or {}
    is_date = xaxis.get("type") == "date"
    named = 0
    yvals: list[float] = []
    for i, t in enumerate(traces):
        raw_x = _items(t.get("x"))
        x = mdates.date2num(pd.to_datetime(raw_x).to_pydatetime()) if is_date else np.array([_num(v) for v in raw_x])
        y = np.array([_num(v) for v in _items(t.get("y"))])
        yvals += [v for v in y if not np.isnan(v)]
        line = t.get("line") or {}
        marker = t.get("marker") or {}
        color = line.get("color") or (marker.get("color") if isinstance(marker.get("color"), str) else None) \
            or DEFAULT_COLORS[i % len(DEFAULT_COLORS)]
        mode = t.get("mode", "lines")
        name = t.get("name")
        if "lines" in mode:
            ax.plot(x, y, color=color, lw=1.8, ls="--" if line.get("dash") == "dash" else "-",
                    label=name if name and t.get("hoverinfo") != "skip" or name == "Trend line" else None)
        if "markers" in mode:
            sizes, colors = marker.get("size"), marker.get("color")
            if sizes is None:
                size_arr = np.full(len(x), 6.0)
            elif isinstance(sizes, (int, float)):                 # one size for every point
                size_arr = np.full(len(x), float(sizes))
            else:
                size_arr = np.array([float(v) for v in _items(sizes)])
            col_arr = _items(colors) if colors is not None and not isinstance(colors, str) else (colors or color)
            ax.scatter(x, y, s=(size_arr * 0.75) ** 2, c=col_arr, zorder=3, edgecolors="white", linewidths=0.5,
                       alpha=0.9 if "lines" not in mode else 1.0,
                       label=None if "lines" in mode else name)
        named += 1 if name else 0
    if is_date:
        ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=4, maxticks=8))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.margins(y=0.12)
    _style_axis(ax, "y", yaxis, yvals)
    _style_axis(ax, "x", dict(xaxis, tickvals=None, ticktext=None) if is_date else xaxis)
    return ax, bool(layout.get("showlegend")) and named > 1


def _donut(fig: Figure, data: list[dict], layout: dict, labels: list[dict]):
    t = next(t for t in data if t.get("type") == "pie")
    values = [_num(v) for v in _items(t.get("values"))]
    names = [_plain(s) for s in _items(t.get("labels"))]
    colors = (t.get("marker") or {}).get("colors") or DEFAULT_COLORS
    hole = float(t.get("hole") or 0.5)
    ax = fig.add_subplot(111)
    wedges, _txt, autotexts = ax.pie(values, colors=_items(colors)[:len(values)], startangle=90, counterclock=False,
                                     wedgeprops=dict(width=1 - hole, edgecolor="white"),
                                     autopct=lambda p: f"{p:.0f}%" if p >= 4 else "", pctdistance=1 - (1 - hole) / 2,
                                     textprops=dict(fontsize=7, color="white"))
    custom = [_plain(s) for s in _items(t.get("customdata"))]
    entries = [f"{n}: {c}" if c else n for n, c in zip(names, custom or [""] * len(names))]
    ax.legend(wedges, entries, loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False, fontsize=7.5)
    for a in labels:
        ax.text(0, 0, a["text"], ha="center", va="center", fontsize=8.5, fontweight="bold", color=TEXT)
    ax.set_aspect("equal")
    return ax


def _heatmap(fig: Figure, data: list[dict], layout: dict):
    t = next(t for t in data if t.get("type") == "heatmap")
    z = np.array([[_num(v) for v in _items(row)] for row in _items(t.get("z"))], dtype=float)
    xs, ys = [_plain(s) for s in _items(t.get("x"))], [_plain(s) for s in _items(t.get("y"))]
    ax = fig.add_subplot(111)
    zmin = t.get("zmin")
    vmax = float(np.nanmax(z)) if z.size and not np.all(np.isnan(z)) else 1.0
    im = ax.imshow(z, cmap="Blues", aspect="auto", vmin=0 if zmin is None else zmin, vmax=vmax)
    ax.set_xticks(range(len(xs)))
    ax.set_xticklabels(xs, fontsize=7, rotation=30, ha="right")
    ax.set_yticks(range(len(ys)))
    ax.set_yticklabels(ys, fontsize=7.5)
    texts = _items(t.get("text"))
    if texts and t.get("texttemplate"):
        for r, row in enumerate(texts):
            for c, s in enumerate(_items(row)):
                if s:
                    v = z[r, c]
                    ax.text(c, r, _plain(s), ha="center", va="center", fontsize=6,
                            color="white" if (not np.isnan(v) and v > 0.55 * vmax) else TEXT)
    cb_spec = t.get("colorbar") or {}
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    if cb_spec.get("tickvals") is not None and cb_spec.get("ticktext") is not None:
        lo, hi = (0 if zmin is None else zmin), vmax                   # only ticks inside the colour range
        keep = [(v, _plain(s)) for v, s in zip(_items(cb_spec["tickvals"]), _items(cb_spec["ticktext"]))
                if lo - 1e-9 <= v <= hi + 1e-9]
        if keep:
            cb.set_ticks([v for v, _ in keep])
            cb.set_ticklabels([s for _, s in keep])
    cb.ax.tick_params(labelsize=6.5, colors=MUTED)
    cb.outline.set_visible(False)
    for axis_key, setter in (("xaxis", ax.set_xlabel), ("yaxis", ax.set_ylabel)):
        title = _axis_title(layout.get(axis_key))
        if title:
            setter(title, fontsize=7.5, color=MUTED)
    ax.tick_params(length=0)
    return ax


# --------------------------------------------------------------------------- public
def figure_to_png(fig, width_in: float = 6.8, dpi: int = 170) -> bytes:
    """PNG bytes for a Plotly figure (or the dict from fig.to_dict()) built by InsightIQ."""
    d = fig if isinstance(fig, dict) else fig.to_dict()
    data, layout = d.get("data") or [], d.get("layout") or {}
    notes, labels = _notes_and_labels(layout)
    mpl = _new_figure(width_in, layout)
    types = {t.get("type") for t in data}
    legend = False
    if not data:
        _cards(mpl, layout, labels)
        ax = None
    elif "pie" in types:
        ax = _donut(mpl, data, layout, labels)
        legend = False
    elif "heatmap" in types:
        ax = _heatmap(mpl, data, layout)
    elif "bar" in types:
        ax, legend = _bars(mpl, data, layout, labels)
    else:
        ax, legend = _lines(mpl, data, layout)
    if legend and ax is not None:
        ax.legend(frameon=False, fontsize=7.5, loc="lower left", bbox_to_anchor=(0, 1.0),
                  ncol=min(4, len(ax.get_legend_handles_labels()[0]) or 1))
    return _finish(mpl, ax, _title(layout), notes, legend, dpi)
