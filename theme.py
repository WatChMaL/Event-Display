"""Colour palette and QSS stylesheet for the SK event display."""

from __future__ import annotations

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


def pdg_color(pdg: int) -> tuple:
    """RGBA float (0-1) tuple for GL rendering."""
    return _PDG_COLOR.get(int(pdg), _PDG_COLOR_DEFAULT)


def pdg_color_hex(pdg: int) -> str:
    """CSS hex colour string for HTML rendering."""
    r, g, b, _ = pdg_color(pdg)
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
