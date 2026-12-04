"""Colour palette and QSS stylesheet for the SK event display."""

from __future__ import annotations

import colorsys
import re

_DARK = dict(
    BG="#0c0e13", SURFACE="#13161d", BORDER="#252a36",
    TEXT="#c8cdd8", MUTED="#6b7280", BRIGHT="#e8ecf4",
)
_LIGHT = dict(
    BG="#f1f5f9", SURFACE="#ffffff", BORDER="#cbd5e1",
    TEXT="#334155", MUTED="#64748b", BRIGHT="#0f172a",
)

C_CHARGE  = "#38bdf8"   # cyan  – charge / PE
C_TIME    = "#a78bfa"   # violet – time / animation
C_EVENT   = "#fb923c"   # amber  – event number / vertex
C_INFO    = "#2dd4bf"   # teal   – secondary info

PDG_SYMBOL: dict[int, str] = {
    13: "μ⁻", -13: "μ⁺",
    11: "e⁻", -11: "e⁺",
    22: "γ",
    111: "π⁰", 211: "π⁺", -211: "π⁻",
    2212: "p", 2112: "n",
    321: "K⁺", -321: "K⁻",
    12: "νₑ", -12: "ν̄ₑ", 14: "νμ", -14: "ν̄μ",
}

# RGBA float (0-1) for direction arrows, keyed by PDG code
_PDG_COLOR: dict[int, tuple] = {
    13:   (1.00, 0.35, 0.35, 0.90),   # μ⁻   red
    -13:  (1.00, 0.55, 0.35, 0.90),   # μ⁺   orange-red
    11:   (0.35, 1.00, 0.35, 0.90),   # e⁻   green
    -11:  (0.60, 1.00, 0.40, 0.90),   # e⁺   light green
    22:   (1.00, 1.00, 0.30, 0.90),   # γ    yellow
    111:  (0.65, 0.35, 1.00, 0.90),   # π⁰   violet
    211:  (0.35, 0.65, 1.00, 0.90),   # π⁺   blue
    -211: (0.35, 0.85, 1.00, 0.90),   # π⁻   light blue
    2212: (0.18, 0.83, 0.75, 0.90),   # p    teal
    2112: (1.00, 0.70, 0.35, 0.90),   # n    orange
    321:  (0.90, 0.40, 0.90, 0.90),   # K⁺   magenta
    -321: (0.70, 0.30, 0.90, 0.90),   # K⁻   purple
}
_PDG_COLOR_DEFAULT = (0.85, 0.85, 0.85, 0.80)

_NEUT_MODES: dict[int, str] = {
    1: "CCQE", 2: "CC MEC",
    11: "CC 1π⁺", 12: "CC 1π⁰", 13: "CC 1π⁻",
    16: "CC coh-π",
    21: "CC multi-π", 22: "CC η", 23: "CC K",
    26: "CC DIS",
    31: "NC 1π⁰", 32: "NC 1π⁺", 33: "NC 1π⁻", 34: "NC η",
    36: "NC coh-π",
    41: "NC multi-π",
    46: "NC DIS",
    51: "NC el(p)", 52: "NC el(n)",
}


def pdg_sym(pdg: int) -> str:
    return PDG_SYMBOL.get(int(pdg), f"PDG {int(pdg)}")


def _darken(rgba: tuple) -> tuple:
    """Light-mode variant of a dark-mode colour: same hue, lightness capped, more saturated."""
    r, g, b, a = rgba
    h, l, s = colorsys.rgb_to_hls(r, g, b)
    r, g, b = colorsys.hls_to_rgb(h, min(l, 0.42), min(1.0, s * 1.1 + 0.1))
    return (r, g, b, max(a, 0.95))


def pdg_color(pdg: int) -> tuple:
    """RGBA float (0-1) tuple for GL rendering (follows the current theme)."""
    c = _PDG_COLOR.get(int(pdg), _PDG_COLOR_DEFAULT)
    return c if _STATE["dark"] else _darken(c)


def pdg_color_hex(pdg: int) -> str:
    """CSS hex colour string for HTML rendering."""
    r, g, b, _ = _PDG_COLOR.get(int(pdg), _PDG_COLOR_DEFAULT)   # dark hex; remap() themes it
    return f"#{int(r*255):02x}{int(g*255):02x}{int(b*255):02x}"


def neut_mode_name(mode: int) -> str:
    m = abs(int(mode))
    return _NEUT_MODES.get(m, f"mode {m}")


def make_qss(p: dict) -> str:
    BG, SU, BO, TX, MU, BR = (
        p["BG"], p["SURFACE"], p["BORDER"],
        p["TEXT"], p["MUTED"], p["BRIGHT"],
    )
    return f"""
QWidget      {{ background:{BG}; color:{TX};
               font-family:"Menlo","Monaco","Courier New",monospace; font-size:12px; }}
QMainWindow  {{ background:{BG}; }}
QSplitter::handle            {{ background:{BO}; }}
QSplitter::handle:horizontal {{ width:3px; }}
QPushButton  {{ background:{SU}; color:{TX}; border:1px solid {BO};
               border-radius:5px; padding:5px 12px; text-align:left; }}
QPushButton:hover   {{ background:{BO}; color:{BR}; }}
QPushButton:pressed {{ background:{BG}; }}
QPushButton:disabled{{ color:{MU}; }}
QLabel       {{ color:{TX}; background:transparent; }}
QTextEdit    {{ background:{SU}; color:{TX}; border:1px solid {BO}; border-radius:4px; }}
QSpinBox     {{ background:{SU}; color:{TX}; border:1px solid {BO};
               border-radius:4px; padding:2px 4px; }}
QSpinBox::up-button, QSpinBox::down-button {{ width:0; border:none; }}
QScrollArea  {{ border:none; }}
QScrollBar:vertical   {{ background:{BG}; width:8px; }}
QScrollBar::handle:vertical   {{ background:{BO}; border-radius:4px; min-height:20px; }}
QStatusBar   {{ background:{SU}; color:{MU}; border-top:1px solid {BO}; }}
"""


# ── detector / plot colours per theme (RGBA 0-255) ───────────────────────────
# 2D: detector fill + outline, unlit PMTs, PMTs not yet lit during the animation,
# the ring around the selected PMT, the axes and titles. 3D: wireframe, unlit PMTs.
PLOT = {
    True: dict(
        DET_FILL=(18, 18, 26, 255), DET_EDGE=(110, 110, 130, 160),
        NOHIT=(28, 28, 36, 100), UNSEEN=(60, 60, 70, 60),
        SELECT=(255, 255, 255, 230), AXIS="#9ca3af", TITLE="#e8ecf4",
        WIRE=(0.42, 0.42, 0.52, 0.55),
        DIM3D=(0.11, 0.11, 0.14, 0.40), GREY3D=(0.24, 0.24, 0.28, 0.24),
        GL_BLEND="additive",
    ),
    False: dict(
        DET_FILL=(226, 232, 240, 255), DET_EDGE=(100, 116, 139, 200),
        NOHIT=(148, 163, 184, 110), UNSEEN=(203, 213, 225, 120),
        SELECT=(15, 23, 42, 230), AXIS="#334155", TITLE="#1f2937",
        WIRE=(0.39, 0.45, 0.55, 0.70),
        DIM3D=(0.58, 0.64, 0.72, 0.45), GREY3D=(0.80, 0.84, 0.88, 0.40),
        GL_BLEND="translucent",   # additive blending washes everything out on a light background
    ),
}


# ── inline colours: dark hex → light hex ─────────────────────────────────────
# Widgets set inline style sheets and HTML with the dark palette's hex codes; in light
# mode every such code goes through remap(). The accents get a darker shade, readable
# on white.
_DARK_TO_LIGHT: dict[str, str] = {
    "#0c0e13": "#f1f5f9",   # BG
    "#13161d": "#ffffff",   # SURFACE (bars, section headers)
    "#252a36": "#cbd5e1",   # BORDER
    "#c8cdd8": "#334155",   # TEXT
    "#e8ecf4": "#0f172a",   # BRIGHT
    "#6b7280": "#64748b",   # MUTED
    "#9ca3af": "#475569",
    C_CHARGE:  "#0284c7",
    C_TIME:    "#7c3aed",
    C_EVENT:   "#ea580c",
    C_INFO:    "#0d9488",
    "#4ade80": "#16a34a",
    "#f59e0b": "#b45309",
    "#facc15": "#a16207",
}
for _c in list(_PDG_COLOR.values()) + [_PDG_COLOR_DEFAULT]:
    _src = "#" + "".join(f"{int(v * 255):02x}" for v in _c[:3])
    _dst = "#" + "".join(f"{int(v * 255):02x}" for v in _darken(_c)[:3])
    _DARK_TO_LIGHT.setdefault(_src, _dst)

_HEX = re.compile(r"#[0-9a-fA-F]{6}\b")
_STATE = {"dark": True}


def is_dark() -> bool:
    return _STATE["dark"]


def remap(text: str) -> str:
    """Translate the dark palette's hex codes in a style sheet / HTML string to the current theme."""
    if _STATE["dark"] or not text:
        return text
    return _HEX.sub(lambda m: _DARK_TO_LIGHT.get(m.group(0).lower(), m.group(0)), text)


def install_theming() -> None:
    """Route every QWidget.setStyleSheet / QTextEdit.setHtml through remap().

    The original (dark) string is kept on the widget so set_dark() can re-apply it
    in the other theme. Call once, before any widget is built."""
    from PyQt6.QtWidgets import QTextEdit, QWidget
    if getattr(QWidget, "_themed", False):
        return
    orig_qss, orig_html = QWidget.setStyleSheet, QTextEdit.setHtml

    def set_style_sheet(self, qss):
        self._dark_qss = qss
        orig_qss(self, remap(qss))

    def set_html(self, html):
        self._dark_html = html
        orig_html(self, remap(html))

    QWidget.setStyleSheet = set_style_sheet
    QTextEdit.setHtml = set_html
    QWidget._themed = True
    QWidget._orig_qss, QTextEdit._orig_html = orig_qss, orig_html


def set_dark(dark: bool, root=None) -> None:
    """Switch the theme: app style sheet, then every inline style / HTML under `root`."""
    from PyQt6.QtWidgets import QApplication, QTextEdit, QWidget
    _STATE["dark"] = dark
    app = QApplication.instance()
    if app is not None:
        app.setStyleSheet(make_qss(_DARK if dark else _LIGHT))
    if root is None:
        return
    for w in [root, *root.findChildren(QWidget)]:
        if hasattr(w, "_dark_qss"):
            QWidget._orig_qss(w, remap(w._dark_qss))
        if isinstance(w, QTextEdit) and hasattr(w, "_dark_html"):
            QTextEdit._orig_html(w, remap(w._dark_html))


# ── sequential colour maps offered by the "Cmap" button (label, pyqtgraph name) ──
# The fiTQun Δ −lnL map always keeps its diverging map (CET-D1).
CMAPS: list[tuple[str, str]] = [
    ("viridis", "viridis"), ("plasma", "plasma"), ("inferno", "inferno"),
    ("magma", "magma"), ("cividis", "cividis"), ("turbo", "turbo"), ("fire", "CET-L3"),
]
_CMAP_CACHE: dict = {}


def colormap(name: str):
    """pyqtgraph ColorMap by pyqtgraph name, cached."""
    import pyqtgraph as pg
    if name not in _CMAP_CACHE:
        _CMAP_CACHE[name] = pg.colormap.get(name)
    return _CMAP_CACHE[name]
