"""
src/reports/fonts.py

PDF fonts. ReportLab's built-in fonts cannot draw the rupee sign (₹), so the DejaVu Sans family that
ships inside matplotlib is registered instead (matplotlib is already a project dependency). If those files
cannot be found, the built-in fonts are used and ₹ is written as "Rs" so nothing prints as a black box.
"""
from __future__ import annotations

from pathlib import Path

from reportlab.lib.fonts import addMapping
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

_FILES = {"InsightIQ": "DejaVuSans.ttf", "InsightIQ-Bold": "DejaVuSans-Bold.ttf",
          "InsightIQ-Italic": "DejaVuSans-Oblique.ttf", "InsightIQ-BoldItalic": "DejaVuSans-BoldOblique.ttf",
          "InsightIQ-Mono": "DejaVuSansMono.ttf"}

_state: dict = {}


def _font_dir() -> Path | None:
    try:
        import matplotlib
        d = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
        return d if (d / "DejaVuSans.ttf").exists() else None
    except Exception:
        return None


def setup_fonts() -> dict:
    """Register the fonts once. Returns {'regular','bold','italic','mono','rupee'}."""
    if _state:
        return _state
    d = _font_dir()
    if d and all((d / f).exists() for f in _FILES.values()):
        for name, f in _FILES.items():
            pdfmetrics.registerFont(TTFont(name, str(d / f)))
        addMapping("InsightIQ", 0, 0, "InsightIQ")
        addMapping("InsightIQ", 1, 0, "InsightIQ-Bold")
        addMapping("InsightIQ", 0, 1, "InsightIQ-Italic")
        addMapping("InsightIQ", 1, 1, "InsightIQ-BoldItalic")
        _state.update(regular="InsightIQ", bold="InsightIQ-Bold", italic="InsightIQ-Italic",
                      mono="InsightIQ-Mono", rupee=True)
    else:
        _state.update(regular="Helvetica", bold="Helvetica-Bold", italic="Helvetica-Oblique",
                      mono="Courier", rupee=False)
    return _state


def pdf_safe(text: str) -> str:
    """Make text printable with the available fonts (only matters when the fallback fonts are in use)."""
    if setup_fonts()["rupee"]:
        return text
    return (text.replace("₹", "Rs ").replace("▲", "up ").replace("▼", "down ").replace("·", "-")
            .replace("→", "to").replace("−", "-"))
