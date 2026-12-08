"""
src/reports/report_generator.py

Builds the PDF with ReportLab from a ReportData. Sections, in order:
  Question, Executive summary, Key figures, Key findings, Analytical breakdown (text + tables),
  Visualizations, Business interpretation, Possible reasons (hypotheses, not confirmed), Recommendations,
  Confidence and limitations, Assumptions and definitions, Appendix (facts computed from the data, SQL,
  how the answer was checked). Every page carries the generation date and "Page x of y".
"""
from __future__ import annotations

import io
import re
import textwrap
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas
from reportlab.platypus import (CondPageBreak, HRFlowable, Image, KeepTogether, Paragraph, Preformatted,
                                SimpleDocTemplate, Spacer, Table, TableStyle)

from src.reports.fonts import pdf_safe, setup_fonts
from src.reports.report_builder import ReportData

INK, MUTED, RULE, BLUE, VERMILLION, SOFT = "#1F2937", "#6B7280", "#D1D5DB", "#0072B2", "#D55E00", "#F3F4F6"
PAGE_W, PAGE_H = A4
MARGIN_X, MARGIN_TOP, MARGIN_BOTTOM = 18 * mm, 20 * mm, 18 * mm
FRAME_W = PAGE_W - 2 * MARGIN_X


def esc(text) -> str:
    """Escape text for ReportLab's mini-markup and make it printable with the available fonts."""
    return escape(pdf_safe(str(text if text is not None else "")))


def _styles() -> dict[str, ParagraphStyle]:
    f = setup_fonts()
    base = dict(fontName=f["regular"], textColor=colors.HexColor(INK))
    return {
        "title": ParagraphStyle("title", fontName=f["bold"], fontSize=20, leading=24, textColor=colors.HexColor(INK),
                                spaceAfter=2),
        "subtitle": ParagraphStyle("subtitle", fontSize=9, leading=12, textColor=colors.HexColor(MUTED),
                                   fontName=f["regular"]),
        "h1": ParagraphStyle("h1", fontName=f["bold"], fontSize=12.5, leading=16, textColor=colors.HexColor(BLUE),
                             spaceBefore=12, spaceAfter=2, keepWithNext=1),
        "h2": ParagraphStyle("h2", fontName=f["bold"], fontSize=9.5, leading=12, textColor=colors.HexColor(INK),
                             spaceBefore=6, spaceAfter=3, keepWithNext=1),
        "body": ParagraphStyle("body", fontSize=9.5, leading=13.5, spaceAfter=4, **base),
        "question": ParagraphStyle("question", fontName=f["bold"], fontSize=12, leading=16,
                                   textColor=colors.HexColor(INK)),
        "bullet": ParagraphStyle("bullet", fontSize=9.5, leading=13.5, leftIndent=13, bulletIndent=3, spaceAfter=3,
                                 **base),
        "numbered": ParagraphStyle("numbered", fontSize=9.5, leading=13.5, leftIndent=16, firstLineIndent=-16,
                                   spaceAfter=3, **base),
        "caption": ParagraphStyle("caption", fontSize=7.5, leading=10, textColor=colors.HexColor(MUTED),
                                  fontName=f["italic"], spaceAfter=8),
        "small": ParagraphStyle("small", fontSize=8, leading=11, textColor=colors.HexColor(MUTED),
                                fontName=f["regular"], spaceAfter=3),
        "hyp": ParagraphStyle("hyp", fontSize=9.5, leading=13.5, leftIndent=13, bulletIndent=3, spaceAfter=1,
                              fontName=f["italic"], textColor=colors.HexColor(INK)),
        "cell": ParagraphStyle("cell", fontSize=7.8, leading=10, fontName=f["regular"], textColor=colors.HexColor(INK)),
        "cell_r": ParagraphStyle("cell_r", fontSize=7.8, leading=10, fontName=f["regular"], alignment=TA_RIGHT,
                                 textColor=colors.HexColor(INK)),
        "cell_h": ParagraphStyle("cell_h", fontSize=7.8, leading=10, fontName=f["bold"], textColor=colors.HexColor(INK)),
        "cell_hr": ParagraphStyle("cell_hr", fontSize=7.8, leading=10, fontName=f["bold"], alignment=TA_RIGHT,
                                  textColor=colors.HexColor(INK)),
        "kpi_label": ParagraphStyle("kpi_label", fontSize=7.5, leading=9.5, textColor=colors.HexColor(MUTED),
                                    fontName=f["regular"]),
        "kpi_value": ParagraphStyle("kpi_value", fontSize=15, leading=18, fontName=f["bold"],
                                    textColor=colors.HexColor(INK)),
        "kpi_delta": ParagraphStyle("kpi_delta", fontSize=7.5, leading=9.5, fontName=f["regular"]),
        "code": ParagraphStyle("code", fontName=f["mono"], fontSize=7, leading=9, textColor=colors.HexColor(INK),
                               backColor=colors.HexColor(SOFT), borderPadding=5, spaceAfter=6),
    }


_NUMERIC = re.compile(r"^[-+]?₹?[\d,]+(\.\d+)?\s?(lakh|crore|Cr|L|K|%)?$|^$")


# --------------------------------------------------------------------------- building blocks
def _heading(text: str, st: dict) -> list:
    rule = HRFlowable(width="100%", thickness=0.6, color=colors.HexColor(RULE), spaceAfter=5)
    rule.keepWithNext = 1          # the rule stays with the text below it, so a heading is never left alone
    return [Paragraph(esc(text), st["h1"]), rule]


def _bullets(items: list[str], st: dict, style: str = "bullet") -> list:
    return [Paragraph(esc(t), st[style], bulletText="•") for t in items if str(t).strip()]


def _kpi_boxes(kpis: list[dict], st: dict) -> Table:
    cells = []
    for k in kpis:
        delta = str(k.get("delta") or "")
        color = VERMILLION if delta.startswith("-") else (BLUE if delta.startswith("+") else MUTED)
        cells.append([Paragraph(esc(k["label"]), st["kpi_label"]), Paragraph(esc(k["value"]), st["kpi_value"]),
                      Paragraph(f'<font color="{color}">{esc(delta) or "&nbsp;"}</font>', st["kpi_delta"])])
    n = len(cells)
    t = Table([cells], colWidths=[FRAME_W / n] * n)
    t.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor(RULE)),
                           ("INNERGRID", (0, 0), (-1, -1), 0.6, colors.HexColor(RULE)),
                           ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F8FAFC")),
                           ("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 6),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 6), ("LEFTPADDING", (0, 0), (-1, -1), 7)]))
    return t


def _data_table(spec: dict, st: dict) -> list:
    cols, rows = spec["columns"], spec["rows"]
    right = [bool(rows) and all(_NUMERIC.match(str(r[i])) for r in rows) for i in range(len(cols))]
    head = [Paragraph(esc(c), st["cell_hr" if right[i] else "cell_h"]) for i, c in enumerate(cols)]
    body = [[Paragraph(esc(v), st["cell_r" if right[i] else "cell"]) for i, v in enumerate(r)] for r in rows]
    widths = [max(len(c), *(len(str(r[i])) for r in rows)) if rows else len(c) for i, c in enumerate(cols)]
    widths = [min(max(w, 6), 34) for w in widths]
    total = sum(widths)
    t = Table([head] + body, colWidths=[FRAME_W * w / total for w in widths], repeatRows=1)
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(SOFT)),
                           ("LINEBELOW", (0, 0), (-1, 0), 0.6, colors.HexColor(RULE)),
                           ("LINEBELOW", (0, 1), (-1, -1), 0.3, colors.HexColor("#E5E7EB")),
                           ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 3),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 3), ("LEFTPADDING", (0, 0), (-1, -1), 4),
                           ("RIGHTPADDING", (0, 0), (-1, -1), 4)]))
    block = [Paragraph(esc(spec["title"]), st["h2"]), t]
    if spec.get("note"):
        block.append(Paragraph(esc(spec["note"]), st["caption"]))
    else:
        block.append(Spacer(1, 6))
    return block


def _chart(spec: dict, st: dict) -> KeepTogether:
    w, h = ImageReader(io.BytesIO(spec["png"])).getSize()
    width = FRAME_W
    height = width * h / w
    max_h = 10.5 * 28.3465                                  # keep tall charts on one page
    if height > max_h:
        width, height = width * max_h / height, max_h
    img = Image(io.BytesIO(spec["png"]), width=width, height=height)
    parts = [img]
    if spec.get("caption"):
        parts.append(Paragraph(esc(spec["caption"]), st["caption"]))
    return KeepTogether(parts)


def _wrapped_sql(sql: str) -> str:
    return "\n".join(textwrap.fill(line, 105, break_long_words=True, subsequent_indent="    ")
                     for line in sql.splitlines() or [""])


# --------------------------------------------------------------------------- the story
def build_story(data: ReportData) -> list:
    """The report as a list of ReportLab flowables (also used by the tests to inspect the content)."""
    st = _styles()
    ins = data.insight
    story: list = []

    story += [Paragraph("InsightIQ analysis report", st["title"]),
              Paragraph(esc(f"Generated {data.generated_at:%d %b %Y, %H:%M} UTC  |  Data: {data.data_period}"
                            f"  |  Written by {data.answer_by}"), st["subtitle"]), Spacer(1, 8)]
    box = Table([[Paragraph("<font size=7.5 color='%s'>QUESTION</font><br/>%s" % (MUTED, esc(data.question)),
                            st["question"])]], colWidths=[FRAME_W])
    box.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#EFF6FF")),
                             ("LINEBEFORE", (0, 0), (0, -1), 3, colors.HexColor(BLUE)),
                             ("LEFTPADDING", (0, 0), (-1, -1), 10), ("TOPPADDING", (0, 0), (-1, -1), 8),
                             ("BOTTOMPADDING", (0, 0), (-1, -1), 8)]))
    story += [box]

    story += _heading("Executive summary", st) + [Paragraph(esc(ins.executive_summary), st["body"])]
    if data.kpis:
        story += _heading("Key figures", st) + [Paragraph(esc(data.kpi_heading), st["small"]),
                                                _kpi_boxes(data.kpis, st)]
    story += _heading("Key findings", st) + _bullets([i["text"] for i in ins.key_findings], st)

    story += _heading("Analytical breakdown", st)
    story += _bullets([i["text"] for i in ins.performance_breakdown], st)
    for spec in data.tables:
        story += _data_table(spec, st)

    if data.charts:
        story += [CondPageBreak(9 * 28.3465)] + _heading("Visualizations", st)
        story += [_chart(c, st) for c in data.charts]
    for w in data.warnings:
        story.append(Paragraph(esc(w), st["small"]))

    if ins.business_interpretation:
        story += _heading("Business interpretation", st) + [Paragraph(esc(ins.business_interpretation), st["body"])]

    if ins.possible_reasons:
        story += _heading("Possible reasons (hypotheses, not confirmed)", st)
        story.append(Paragraph(esc("These are ideas worth checking. The data in this report cannot confirm them."),
                               st["small"]))
        for r in ins.possible_reasons:
            story.append(Paragraph(esc(r["text"]), st["hyp"], bulletText="•"))
            if r.get("to_confirm"):
                story.append(Paragraph(esc("To confirm: " + r["to_confirm"]),
                                       ParagraphStyle("to_confirm", parent=st["small"], leftIndent=13, spaceAfter=5)))

    story += _heading("Recommendations", st)
    for i, rec in enumerate(ins.recommendations, 1):
        story.append(Paragraph(f"<b>{i}.</b>&nbsp; {esc(rec['action'])}", st["numbered"]))

    conf = ins.confidence or {}
    level = str(conf.get("level", "n/a")).upper()
    story += _heading("Confidence and limitations", st)
    story.append(Paragraph(f"<b>Confidence: {esc(level)}</b>", st["body"]))
    story += _bullets(conf.get("reasons", []), st)
    story.append(Paragraph("<b>Limitations</b>", st["h2"]))
    story += _bullets(ins.limitations, st)

    story += _heading("Assumptions and definitions", st)
    from src.reports.report_builder import STANDARD_ASSUMPTIONS
    story += _bullets(list(data.definitions) + STANDARD_ASSUMPTIONS, st)

    story += [CondPageBreak(7 * 28.3465)] + _heading("Appendix", st)
    if data.facts:
        story.append(Paragraph("Facts computed from the data (the information the AI was given)", st["h2"]))
        story += _bullets(data.facts, st)
    if data.sql:
        story.append(Paragraph("SQL used", st["h2"]))
        story.append(Preformatted(pdf_safe(_wrapped_sql(data.sql)), st["code"]))
    v = ins.verification or {}
    story.append(Paragraph("How the answer was checked", st["h2"]))
    checks = [f"Written by: {data.answer_by}.",
              "Every number in the AI's text was compared with the computed facts before this report was made; "
              "causal wording was not allowed outside the hypotheses; every recommendation cites its findings.",
              f"AI attempts: {v.get('attempts', 'n/a')}. Verification passed: {v.get('passed', 'n/a')}."]
    if ins.fallback_reason:
        checks.append("Fallback reason: " + ins.fallback_reason)
    if data.model_label:
        checks.append(f"Model: {data.model_label}.")
    story += _bullets(checks, st)
    return story


# --------------------------------------------------------------------------- page furniture
class _NumberedCanvas(canvas.Canvas):
    """Adds 'Page x of y' and a running header/footer once the total page count is known."""

    def __init__(self, *args, footer_text: str = "", **kwargs):
        super().__init__(*args, **kwargs)
        self._pages: list = []
        self._footer_text = footer_text

    def showPage(self):
        self._pages.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        total = len(self._pages)
        f = setup_fonts()
        for state in self._pages:
            self.__dict__.update(state)
            self.setFont(f["regular"], 7.5)
            self.setFillColor(colors.HexColor(MUTED))
            self.drawString(MARGIN_X, PAGE_H - 12 * mm, "InsightIQ  |  AI Business Analyst")
            self.setStrokeColor(colors.HexColor(RULE))
            self.line(MARGIN_X, PAGE_H - 13.5 * mm, PAGE_W - MARGIN_X, PAGE_H - 13.5 * mm)
            self.line(MARGIN_X, 13 * mm, PAGE_W - MARGIN_X, 13 * mm)
            self.drawString(MARGIN_X, 9 * mm, self._footer_text)
            self.drawRightString(PAGE_W - MARGIN_X, 9 * mm, f"Page {self._pageNumber} of {total}")
            super().showPage()
        super().save()


def generate_pdf(data: ReportData) -> bytes:
    """Render the report and return the PDF as bytes (ready for download or storage)."""
    setup_fonts()
    buf = io.BytesIO()
    title = f"InsightIQ report: {data.question}"[:120]
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=MARGIN_X, rightMargin=MARGIN_X, topMargin=MARGIN_TOP,
                            bottomMargin=MARGIN_BOTTOM, title=pdf_safe(title), author="InsightIQ",
                            subject="AI-generated business analysis", creator="InsightIQ")
    footer = pdf_safe(f"Generated {data.generated_at:%d %b %Y, %H:%M} UTC  |  synthetic demonstration data")
    doc.build(build_story(data), canvasmaker=lambda *a, **k: _NumberedCanvas(*a, footer_text=footer, **k))
    return buf.getvalue()
