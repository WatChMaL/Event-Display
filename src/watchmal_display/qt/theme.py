"""Light and dark palettes, and the application style sheet built from them.

Widgets do not carry inline colours: they get an ``objectName`` (``sectionBar``,
``sectionTitle``, ``navBar``, ``muted``, ``accent-<name>``) and the app style sheet colours them,
or, for HTML, they read :func:`pal` when they render and re-render on a theme change. The
previous design monkey-patched ``QWidget.setStyleSheet`` / ``QTextEdit.setHtml`` to rewrite dark
hex codes into light ones at runtime; it is gone.
"""

from __future__ import annotations

PALETTES: dict[bool, dict] = {
    True: dict(
        BG="#0c0e13", SURFACE="#13161d", BORDER="#252a36", TEXT="#c8cdd8", MUTED="#6b7280",
        BRIGHT="#e8ecf4", ACCENT_BG="#1d2a44", ACCENT_BORDER="#5b7bc4",
        CHARGE="#38bdf8", TIME="#a78bfa", EVENT="#fb923c", INFO="#2dd4bf", WARN="#f59e0b",
        GOOD="#4ade80",
        # plots (RGBA 0-255 for 2D, 0-1 for 3D)
        DET_FILL=(18, 18, 26, 255), DET_EDGE=(110, 110, 130, 160), NOHIT=(52, 56, 66, 150),
        UNSEEN=(60, 60, 70, 60), SELECT=(255, 255, 255, 230), AXIS="#9ca3af", TITLE="#e8ecf4",
        VERTEX=(251, 146, 60), DIRECTION=(45, 212, 191), NEUTRINO=(160, 100, 255),
        WIRE=(0.42, 0.42, 0.52, 0.55), DIM3D=(0.20, 0.20, 0.25, 0.45),
        GREY3D=(0.24, 0.24, 0.28, 0.24), GL_BLEND="additive",
    ),
    False: dict(
        BG="#f1f5f9", SURFACE="#ffffff", BORDER="#cbd5e1", TEXT="#334155", MUTED="#64748b",
        BRIGHT="#0f172a", ACCENT_BG="#dce6f8", ACCENT_BORDER="#5b7bc4",
        CHARGE="#0284c7", TIME="#7c3aed", EVENT="#ea580c", INFO="#0d9488", WARN="#b45309",
        GOOD="#16a34a",
        DET_FILL=(226, 232, 240, 255), DET_EDGE=(100, 116, 139, 200), NOHIT=(148, 163, 184, 140),
        UNSEEN=(203, 213, 225, 120), SELECT=(15, 23, 42, 230), AXIS="#334155", TITLE="#1f2937",
        VERTEX=(234, 88, 12), DIRECTION=(13, 148, 136), NEUTRINO=(124, 58, 237),
        WIRE=(0.39, 0.45, 0.55, 0.70), DIM3D=(0.58, 0.64, 0.72, 0.45),
        GREY3D=(0.80, 0.84, 0.88, 0.40),
        GL_BLEND="translucent",   # additive blending washes everything out on white
    ),
}

_STATE = {"dark": True}

# sequential colour maps offered by the "Cmap" button (label, pyqtgraph name)
CMAPS: list[tuple[str, str]] = [
    ("viridis", "viridis"), ("plasma", "plasma"), ("inferno", "inferno"), ("magma", "magma"),
    ("cividis", "cividis"), ("turbo", "turbo"), ("fire", "CET-L3"),
]
DIVERGING = "CET-D1"
_CMAP_CACHE: dict = {}


def is_dark() -> bool:
    return _STATE["dark"]


def pal(dark: bool | None = None) -> dict:
    """The palette of the current theme (or of ``dark`` when given)."""
    return PALETTES[_STATE["dark"] if dark is None else dark]


def colormap(name: str):
    """pyqtgraph ColorMap by name, cached."""
    import pyqtgraph as pg
    if name not in _CMAP_CACHE:
        _CMAP_CACHE[name] = pg.colormap.get(name)
    return _CMAP_CACHE[name]


def make_qss(p: dict) -> str:
    accents = "\n".join(f"#accent-{k.lower()} {{ color:{p[k]}; }}"
                        for k in ("CHARGE", "TIME", "EVENT", "INFO", "WARN", "GOOD"))
    return f"""
QWidget      {{ background:{p['BG']}; color:{p['TEXT']};
               font-family:"Menlo","Monaco","Courier New",monospace; font-size:12px; }}
QSplitter::handle {{ background:{p['BORDER']}; }}
QPushButton  {{ background:{p['SURFACE']}; color:{p['TEXT']}; border:1px solid {p['BORDER']};
               border-radius:5px; padding:5px 10px; }}
QPushButton:hover    {{ border-color:{p['MUTED']}; color:{p['BRIGHT']}; }}
QPushButton:checked  {{ background:{p['ACCENT_BG']}; border-color:{p['ACCENT_BORDER']};
                       color:{p['BRIGHT']}; }}
QPushButton:disabled {{ color:{p['MUTED']}; background:{p['BG']}; }}
QToolButton  {{ color:{p['MUTED']}; font-weight:bold; border:none; background:transparent; }}
QLabel       {{ background:transparent; }}
QTextEdit    {{ background:transparent; border:none; font-size:11px; }}
QSpinBox, QDoubleSpinBox, QComboBox {{ background:{p['SURFACE']}; color:{p['TEXT']};
               border:1px solid {p['BORDER']}; border-radius:4px; padding:2px 4px; }}
QScrollArea  {{ border:none; }}
QScrollBar:vertical {{ background:{p['BG']}; width:8px; }}
QScrollBar::handle:vertical {{ background:{p['BORDER']}; border-radius:4px; min-height:20px; }}
QStatusBar   {{ background:{p['SURFACE']}; color:{p['MUTED']}; border-top:1px solid {p['BORDER']}; }}
QDockWidget  {{ color:{p['TEXT']}; }}
#navBar, #sectionBar {{ background:{p['SURFACE']}; border-bottom:1px solid {p['BORDER']}; }}
#sectionTitle {{ color:{p['BRIGHT']}; font-weight:bold; padding:6px 0 6px 8px; }}
#eventLabel  {{ color:{p['EVENT']}; font-weight:bold; }}
#muted       {{ color:{p['MUTED']}; }}
{accents}
"""


def set_dark(dark: bool) -> None:
    """Switch the theme of the application style sheet; widgets re-render their own HTML."""
    from PyQt6.QtWidgets import QApplication
    _STATE["dark"] = dark
    app = QApplication.instance()
    if app is not None:
        app.setStyleSheet(make_qss(pal()))
