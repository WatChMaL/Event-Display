"""
Main application window.

Layout:
  ┌─────────────────────────────────────────────────────────────────┐
  │ NavBar:  [← Prev]  Event 3 / 47  [Next →]   Event#: [___] [Go] │
  ├────────────────────────────────────┬────────────────────────────┤
  │                                    │                            │
  │   EventDisplayWidget               │   ScalePanel (charge max)  │
  │   (2D unfolded cylinder)           │   InfoPanel                │
  │                                    │   (event / PMT info)       │
  │   (or 3D, or side-by-side panels)  │   right-hand menu (H):     │
  │                                    │   Display / Tools / Panels │
  │                                    │   / Échelle charge / info  │
  ├────────────────────────────────────┴────────────────────────────┤
  │ StatusBar                                                        │
  └─────────────────────────────────────────────────────────────────┘

Keyboard shortcuts:
  ← / → / P / N   navigate events
  C / T            charge / time mode
  1 … 4            VaT CLS attention of layer 1 … 4 (files with vat_<task>_attn)
  5 … 8            fiTQun maps: predicted charge, -lnL, -lnL(mu) - (-lnL(e)), Fisher (files with fq_*)
  A                cycle the VaT network shown (p → dir → vtx)
  L                toggle log scale
  F                toggle fixed charge scale
  V                toggle vertex overlay
  M                side-by-side panels (charge / time / attention of any layer)
  H                hide / show the right-hand menu
  X                hide / show the axes (z, unwrapped φ·R)
  Space            toggle animation
  Esc              clear PMT selection
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QKeySequence, QShortcut
from PyQt6.QtWidgets import (
    QApplication, QDockWidget, QHBoxLayout, QLabel, QMainWindow,
    QPushButton, QScrollArea, QSpinBox, QSplitter, QStackedWidget,
    QStatusBar, QVBoxLayout, QWidget,
)

from .display import EventDisplayWidget
from .side_panel import Collapsible, button_grid
from .multi_panel import MultiPanelWidget
from .display_3d import EventDisplay3DWidget
from .histograms import HistogramPanel
from .info_panel import InfoPanel
from .reader import SKDETSIMReader
from .scale import n_saturated, suggested_max
from .scale_panel import ScalePanel
from .theme import C_CHARGE, C_EVENT, C_INFO, C_TIME, CMAPS, set_dark


class MainWindow(QMainWindow):

    def __init__(self, reader: SKDETSIMReader) -> None:
        super().__init__()
        self.setWindowTitle(f"SK Event Display — {reader.path.name}")

        self._reader       = reader
        self._geom         = reader._geom
        self._current      = 0
        self._color_mode   = "charge"
        self._cache: dict  = {}
        self._dark         = True
        self._log_on       = False
        self._show_vertex  = True
        # VaT CLS attention (GhostHunter files carrying vat_<task>_attn); empty otherwise
        self._attn_tasks   = list(getattr(reader, "attn_tasks", []) or [])
        self._attn_layers  = int(getattr(reader, "attn_n_layers", 0) or 0)
        self._attn_task    = self._attn_tasks[0] if self._attn_tasks else None
        # fiTQun per-PMT maps (fq_pmtdump): every PMT fiTQun considers, hit or not
        self._fq           = bool(getattr(reader, "fq_available", False))

        # Animation
        self._timer = QTimer(self)
        self._timer.setInterval(40)   # 25 fps
        self._timer.timeout.connect(self._anim_step)
        self._anim_frame        = 0
        self._anim_total_frames = 200
        self._anim_frame_times: Optional[np.ndarray] = None
        self._anim_charge: Optional[np.ndarray] = None
        self._anim_time:   Optional[np.ndarray] = None
        self._anim_vmin    = 0.0
        self._anim_vmax    = 1.0
        self._anim_mode    = "charge"

        self._display    = EventDisplayWidget()
        self._display_3d = EventDisplay3DWidget()
        self._view_3d    = False
        self._view_multi = False
        self._multi      = MultiPanelWidget(self._attn_tasks, self._attn_layers, fq=self._fq)
        self._multi.pmtClicked.connect(self._on_pmt_clicked)
        self._multi.activeChanged.connect(self._on_multi_active)
        self._info       = InfoPanel()
        self._scale      = ScalePanel(show_title=False)
        self._scale.changed.connect(self._on_scale_changed)
        self._display.pmtClicked.connect(self._on_pmt_clicked)

        # Histograms (detachable bottom dock, hidden by default)
        self._hist        = HistogramPanel()
        self._show_q_hist = False
        self._show_t_hist = False
        self._q_log       = False

        self._build_ui()
        self._shortcuts()

        self._display.set_geometry(self._geom)
        self._display_3d.set_geometry(self._geom)
        self._multi.set_geometry(self._geom)
        self._hist.set_theme(self._dark)
        self.load_event(0)

    # ── UI ────────────────────────────────────────────────────────────────────

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        root.addWidget(self._build_navbar())

        self._stack = QStackedWidget()
        self._stack.addWidget(self._display)     # index 0 = 2D
        self._stack.addWidget(self._display_3d)  # index 1 = 3D
        self._stack.addWidget(self._multi)       # index 2 = side-by-side 2D panels

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setHandleWidth(3)
        splitter.addWidget(self._stack)
        self._build_togglebar()            # creates the option buttons (no bottom bar any more)
        inner = QWidget()
        column = QVBoxLayout(inner)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(0)
        self._sec_display = Collapsible("Display", button_grid(self._display_btns, 3))
        self._sec_tools   = Collapsible("Tools", button_grid(self._tool_btns, 3))
        self._sec_panels  = Collapsible("Panels (Multi)", self._multi.controls())
        self._sec_panels.setVisible(False)
        self._sec_scale   = Collapsible("Échelle charge", self._scale)
        for sec in (self._sec_display, self._sec_tools, self._sec_panels, self._sec_scale):
            column.addWidget(sec)
        column.addWidget(self._info, 1)
        self._right = QScrollArea()
        self._right.setWidgetResizable(True)
        self._right.setFrameShape(QScrollArea.Shape.NoFrame)
        self._right.setWidget(inner)
        self._right.setMinimumWidth(320)
        splitter.addWidget(self._right)
        splitter.setSizes([1100, 380])
        root.addWidget(splitter, 1)

        self._status = QStatusBar()
        self.setStatusBar(self._status)

        # Detachable histogram dock (hidden until toggled on). Movable + floatable
        # so it can pop out to its own window; no close button → toggles own its
        # visibility (avoids button/dock desync).
        self._hist_dock = QDockWidget("Charge / Time histograms", self)
        self._hist_dock.setObjectName("hist_dock")
        self._hist_dock.setFeatures(
            QDockWidget.DockWidgetFeature.DockWidgetMovable
            | QDockWidget.DockWidgetFeature.DockWidgetFloatable
        )
        self._hist_dock.setAllowedAreas(
            Qt.DockWidgetArea.BottomDockWidgetArea | Qt.DockWidgetArea.TopDockWidgetArea
        )
        self._hist_dock.setWidget(self._hist)
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, self._hist_dock)
        self._hist_dock.hide()

    def _build_navbar(self) -> QWidget:
        bar = QWidget()
        bar.setStyleSheet("background:#13161d; border-bottom:1px solid #252a36;")
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(8, 6, 8, 6)
        lay.setSpacing(6)

        self._btn_prev = QPushButton("← Prev")
        self._btn_next = QPushButton("Next →")
        for b in (self._btn_prev, self._btn_next):
            b.setFixedHeight(28)

        self._nav_lbl = QLabel(self._nav_text())
        self._nav_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._nav_lbl.setStyleSheet(
            f"color:{C_EVENT}; font-weight:bold; min-width:140px;")

        lbl_ev = QLabel("Event #:")
        lbl_ev.setStyleSheet("color:#6b7280;")
        self._spin = QSpinBox()
        self._spin.setRange(0, max(0, self._reader.n_events - 1))
        self._spin.setValue(0)
        self._spin.setFixedWidth(70)
        self._btn_go = QPushButton("Go")
        self._btn_go.setFixedHeight(28)

        self._btn_prev.clicked.connect(self._prev)
        self._btn_next.clicked.connect(self._next)
        self._btn_go.clicked.connect(lambda: self.load_event(self._spin.value()))

        lay.addWidget(self._btn_prev)
        lay.addWidget(self._nav_lbl)
        lay.addWidget(self._btn_next)
        lay.addWidget(QLabel("|"))
        lay.addWidget(lbl_ev)
        lay.addWidget(self._spin)
        lay.addWidget(self._btn_go)
        lay.addStretch()
        self._btn_menu = QPushButton("Menu  ▸")
        self._btn_menu.setToolTip("Hide / show the right-hand menu (H)")
        self._btn_menu.clicked.connect(self._toggle_menu)
        lay.addWidget(self._btn_menu)
        return bar

    def _build_togglebar(self) -> QWidget:
        bar = QWidget()
        bar.setStyleSheet("background:#13161d; border-top:1px solid #252a36;")
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(8, 5, 8, 5)
        lay.setSpacing(6)

        self._btn_charge  = QPushButton("Charge  ✓")
        self._btn_charge.setStyleSheet(f"color:{C_CHARGE};")
        self._btn_time    = QPushButton("Time  ✗")
        self._btn_time.setStyleSheet("color:#6b7280;")
        self._btn_log     = QPushButton("Log  ✗")
        self._btn_log.setStyleSheet("color:#6b7280;")
        self._btn_attn = [QPushButton(f"Attn L{l + 1}  ✗") for l in range(self._attn_layers)]
        for l, b in enumerate(self._btn_attn):
            b.setStyleSheet("color:#6b7280;")
            b.setToolTip(f"CLS attention of transformer block {l + 1}, head average, "
                         "relative to uniform (1 = 1/n_hits)")
            b.clicked.connect(lambda _=False, l=l: self._set_mode(f"attn{l + 1}"))
        self._btn_net = QPushButton(f"Net: {self._attn_task}") if self._attn_tasks else None
        if self._btn_net is not None:
            self._btn_net.setStyleSheet(f"color:{C_INFO};")
            self._btn_net.setToolTip("VaT network whose attention is shown, and parameter of the "
                                     "fiTQun Fisher map: " + ", ".join(self._attn_tasks))
            self._btn_net.clicked.connect(self._cycle_net)
        fq_specs = [
            ("fqmu",   "fq μ pred", "fiTQun predicted charge of every PMT (true-particle hypothesis)"),
            ("fqnll",  "fq −lnL",   "−ln L of every PMT for the true-particle hypothesis "
                                    "(charge or no-hit + time terms; the sum is the fit's −ln L)"),
            ("fqdnll", "fq Δ μ−e",  "−ln L(μ) − (−ln L(e)) per PMT: > 0 favours e; sums to the e/μ PID"),
            ("fqfish", "fq Fisher", "Fisher information of every PMT on the Net parameter (p, dir, vtx), "
                                    "(∂ℓ/∂θ)² at the best fit, divided by its mean"),
        ]
        self._btn_fq: dict[str, QPushButton] = {}
        if self._fq:
            for mode, label, tip in fq_specs:
                b = QPushButton(f"{label}  ✗")
                b.setStyleSheet("color:#6b7280;")
                b.setToolTip(tip)
                b._label = label
                b.clicked.connect(lambda _=False, m=mode: self._set_mode(m))
                self._btn_fq[mode] = b
        self._btn_run     = QPushButton("▶  Run event")
        self._btn_run.setStyleSheet("color:#6b7280;")
        self._btn_vertex  = QPushButton("Vertex  ✓")
        self._btn_vertex.setStyleSheet(f"color:{C_EVENT};")
        self._btn_view    = QPushButton("3D view")
        self._btn_view.setStyleSheet("color:#6b7280;")
        self._btn_multi   = QPushButton("Multi  ✗")
        self._btn_multi.setStyleSheet("color:#6b7280;")
        self._btn_multi.setToolTip("Side-by-side 2D panels of the same event, one content per "
                                   "panel (default: charge | attention L1 | attention L4)")
        self._btn_multi.clicked.connect(self._toggle_multi)
        src = self._reader._pmt_source
        self._btn_source  = QPushButton(f"PMT: {src}")
        self._btn_source.setStyleSheet(f"color:{C_INFO};")
        self._btn_qhist   = QPushButton("Q hist  ✗")
        self._btn_qhist.setStyleSheet("color:#6b7280;")
        self._btn_thist   = QPushButton("T hist  ✗")
        self._btn_thist.setStyleSheet("color:#6b7280;")
        self._btn_qlog    = QPushButton("Q log-y  ✗")
        self._btn_qlog.setStyleSheet("color:#6b7280;")
        self._btn_theme   = QPushButton("☀  Light mode")
        self._btn_theme.setStyleSheet("color:#facc15;")

        self._btn_charge.clicked.connect(lambda: self._set_mode("charge"))
        self._btn_time.clicked.connect(lambda: self._set_mode("time"))
        self._btn_log.clicked.connect(self._toggle_log)
        self._btn_run.clicked.connect(self._toggle_run)
        self._btn_vertex.clicked.connect(self._toggle_vertex)
        self._btn_view.clicked.connect(self._toggle_view)
        self._btn_source.clicked.connect(self._toggle_pmt_source)
        self._btn_qhist.clicked.connect(self._toggle_q_hist)
        self._btn_thist.clicked.connect(self._toggle_t_hist)
        self._btn_qlog.clicked.connect(self._toggle_q_log)
        self._btn_theme.clicked.connect(self._toggle_theme)

        self._btn_axes = QPushButton("Axes  ✓")
        self._btn_axes.setStyleSheet(f"color:{C_INFO};")
        self._btn_axes.setToolTip("Show / hide the z and unwrapped φ·R axes (X)")
        self._btn_axes.clicked.connect(self._toggle_axes)
        self._btn_unhit = QPushButton("Unhit  ✓")
        self._btn_unhit.setStyleSheet(f"color:{C_INFO};")
        self._btn_unhit.setToolTip("Show / hide the PMTs without a hit (U); "
                                   "fiTQun maps are unaffected")
        self._btn_unhit.clicked.connect(self._toggle_unhit)
        self._cmap_i = 0
        self._btn_cmap = QPushButton(f"Cmap: {CMAPS[0][0]}")
        self._btn_cmap.setStyleSheet(f"color:{C_INFO};")
        self._btn_cmap.setToolTip("Colour map, cycles " + " → ".join(l for l, _ in CMAPS)
                                  + " (G); the fiTQun Δ μ−e map keeps its diverging map")
        self._btn_cmap.clicked.connect(self._cycle_cmap)
        # The options live in the right-hand menu, in two sections: what is drawn ...
        self._display_btns = [self._btn_charge, self._btn_time, self._btn_log,
                              *self._btn_attn,
                              *([self._btn_net] if self._btn_net is not None else []),
                              *self._btn_fq.values(),
                              self._btn_axes, self._btn_unhit, self._btn_cmap]
        # ... and the tools around it (Run event … Q log-y), plus the theme
        self._tool_btns = [self._btn_run, self._btn_vertex, self._btn_view, self._btn_multi,
                           self._btn_source, self._btn_qhist, self._btn_thist, self._btn_qlog,
                           self._btn_theme]
        return bar

    def _shortcuts(self) -> None:
        pairs = [
            (Qt.Key.Key_Left,  self._prev),
            (Qt.Key.Key_Right, self._next),
            (Qt.Key.Key_Escape, self._info.clear_pmt_info),
            (Qt.Key.Key_Space, self._toggle_run),
        ]
        for key, fn in pairs:
            QShortcut(QKeySequence(key), self).activated.connect(fn)
        for ch, fn in [
            ("P", self._prev),
            ("N", self._next),
            ("C", lambda: self._set_mode("charge")),
            ("T", lambda: self._set_mode("time")),
            ("L", self._toggle_log),
            ("V", self._toggle_vertex),
            ("M", self._toggle_multi),
            ("H", self._toggle_menu),
            ("X", self._toggle_axes),
            ("U", self._toggle_unhit),
            ("G", self._cycle_cmap),
            ("F", self._scale.toggle),
            *[(str(l + 1), (lambda l=l: self._set_mode(f"attn{l + 1}")))
              for l in range(self._attn_layers)],
            *([("A", self._cycle_net)] if self._attn_tasks else []),
            *[(str(5 + k), (lambda m=m: self._set_mode(m))) for k, m in enumerate(self._btn_fq)],
        ]:
            QShortcut(QKeySequence(ch), self).activated.connect(fn)

    # ── navigation ────────────────────────────────────────────────────────────

    def _prev(self) -> None:
        self._stop_animation()
        if self._current > 0:
            self.load_event(self._current - 1)

    def _next(self) -> None:
        self._stop_animation()
        if self._current < self._reader.n_events - 1:
            self.load_event(self._current + 1)

    def _nav_text(self) -> str:
        return f"Event  {self._current + 1}  /  {self._reader.n_events}"

    def _update_nav(self) -> None:
        self._nav_lbl.setText(self._nav_text())
        self._btn_prev.setEnabled(self._current > 0)
        self._btn_next.setEnabled(self._current < self._reader.n_events - 1)

    # ── color mode ────────────────────────────────────────────────────────────

    def _set_mode(self, mode: str) -> None:
        if self._view_multi:
            # Multi: the button sets the content of the ACTIVE panel (the one marked ▶)
            self._multi.set_active_key(self._key_for(mode))
            return
        if mode == self._color_mode:
            return
        self._color_mode = mode
        self._stop_animation()
        self._refresh_mode_buttons(mode)
        self._render()

    def _fq_hyp(self) -> str:
        ev = self._cache.get(self._current)
        return (ev["meta"].get("fq_fit") or {}).get("hyp", "e") if ev else "e"

    def _key_for(self, mode: str) -> str:
        if mode.startswith("attn"):
            return f"attn:{self._attn_task}:{mode[len('attn'):]}"
        if mode == "fqmu":
            return "fq:mu"
        if mode == "fqnll":
            return f"fq:nll_{self._fq_hyp()}"
        if mode == "fqdnll":
            return "fq:dnll"
        if mode == "fqfish":
            return f"fq:fish_{self._attn_task or 'p'}"
        return mode

    def _on_multi_active(self, key: str) -> None:
        """Buttons follow the active panel of the Multi view (its content and its network)."""
        if key.startswith("attn:"):
            _, task, layer = key.split(":")
            self._attn_task = task
            self._btn_net.setText(f"Net: {task}")
            mode = f"attn{layer}"
        elif key.startswith("fq:"):
            name = key[3:]
            mode = {"mu": "fqmu", "dnll": "fqdnll"}.get(name, "fqnll" if name.startswith("nll") else "fqfish")
            if name.startswith("fish_") and name[5:] in self._attn_tasks:
                self._attn_task = name[5:]
                self._btn_net.setText(f"Net: {self._attn_task}")
        else:
            mode = key
        self._color_mode = mode
        self._refresh_mode_buttons(mode)
        self._update_status()

    def _refresh_mode_buttons(self, mode: str) -> None:
        on = lambda b, label, col: (b.setText(f"{label}  ✓"), b.setStyleSheet(f"color:{col};"))
        off = lambda b, label: (b.setText(f"{label}  ✗"), b.setStyleSheet("color:#6b7280;"))
        (on if mode == "charge" else lambda b, l, c: off(b, l))(self._btn_charge, "Charge", C_CHARGE)
        (on if mode == "time" else lambda b, l, c: off(b, l))(self._btn_time, "Time", C_TIME)
        for l, b in enumerate(self._btn_attn):
            (on if mode == f"attn{l + 1}" else lambda b, x, c: off(b, x))(b, f"Attn L{l + 1}", C_INFO)
        for m, b in self._btn_fq.items():
            (on if mode == m else lambda b, x, c: off(b, x))(b, b._label, C_INFO)

    def _cycle_net(self) -> None:
        """Next VaT network (p -> dir -> vtx) for the attention modes."""
        if not self._attn_tasks:
            return
        self._stop_animation()
        k = (self._attn_tasks.index(self._attn_task) + 1) % len(self._attn_tasks)
        self._attn_task = self._attn_tasks[k]
        self._btn_net.setText(f"Net: {self._attn_task}")
        if self._view_multi:
            self._multi.set_net(self._attn_task)   # every attention panel, layers kept
            self._update_status()
            return
        self._render()
        self._update_status()

    def _mode_values(self, ev: dict) -> tuple[np.ndarray, str]:
        """(array passed as `charge` to the display, display mode) for the current mode.

        Attention modes hand the display the per-PMT attention ratio in place of the charge,
        with mode "attn"; the time array is still the event's (animation, validity).
        """
        return self._values_for(ev, self._key_for(self._color_mode))

    @staticmethod
    def _values_for(ev: dict, key: str) -> tuple[np.ndarray, str]:
        """key = charge | time | attn:<task>:<layer 1-based> -> (array, display mode)."""
        if key.startswith("attn:"):
            _, task, layer = key.split(":")
            return ev["attn"][task][int(layer) - 1], "attn"
        if key.startswith("fq:"):
            name = key[3:]
            mode = {"mu": "fqmu", "dnll": "fqdnll"}.get(
                name, "fqnll" if name.startswith("nll") else "fqfish")
            return ev["fq"][name], mode
        return ev["charge"], key

    # ── log scale ─────────────────────────────────────────────────────────────

    def _toggle_log(self) -> None:
        self._log_on = not self._log_on
        on = self._log_on
        self._btn_log.setText(f"Log  {'✓' if on else '✗'}")
        self._btn_log.setStyleSheet(f"color:{C_INFO};" if on else "color:#6b7280;")
        self._display.set_log_scale(on)
        self._display_3d.set_log_scale(on)
        self._multi.set_log_scale(on)
        self._render()

    # ── fixed charge scale ───────────────────────────────────────────────────

    def _on_scale_changed(self) -> None:
        self._stop_animation()
        vmax = self._scale.fixed_max()
        self._display.set_charge_max(vmax)
        self._display_3d.set_charge_max(vmax)
        self._multi.set_charge_max(vmax)
        self._render()

    def _hit_charges(self, ev: dict) -> np.ndarray:
        q = ev["charge"][self._geom.tube_ids]
        return q[q > 0]

    def _update_saturated(self, ev: dict) -> None:
        vmax = self._scale.fixed_max()
        shown = vmax is not None and self._color_mode == "charge"
        self._scale.set_saturated(
            n_saturated(self._hit_charges(ev), vmax) if shown else None)

    # ── vertex overlay ────────────────────────────────────────────────────────

    def _toggle_vertex(self) -> None:
        self._show_vertex = not self._show_vertex
        on = self._show_vertex
        self._btn_vertex.setText(f"Vertex  {'✓' if on else '✗'}")
        self._btn_vertex.setStyleSheet(f"color:{C_EVENT};" if on else "color:#6b7280;")
        self._update_vertex_overlay()

    def _update_vertex_overlay(self) -> None:
        if self._cache.get(self._current) is None:
            return
        if self._view_multi:
            self._multi.set_overlay(self._apply_overlay)
        else:
            self._apply_overlay(self._active_display)

    def _apply_overlay(self, display) -> None:
        ev = self._cache.get(self._current)
        if ev is None:
            return
        meta = ev["meta"]
        v = meta["vertex"]
        primaries = meta.get("primaries", None)

        if primaries:
            # New ML format: vertex star only, per-primary arrows handled below
            display.set_vertex(
                float(v[0]), float(v[1]), float(v[2]),
                show=self._show_vertex,
            )
            display.set_primaries(primaries, v, show=self._show_vertex)
        else:
            d = meta["direction"]
            display.set_vertex(
                float(v[0]), float(v[1]), float(v[2]),
                float(d[0]), float(d[1]), float(d[2]),
                show=self._show_vertex,
            )
            display.set_primaries([], v, show=False)

        nu_dir = meta.get("nu_dir")
        if nu_dir is not None and np.linalg.norm(nu_dir) > 1e-6:
            display.set_neutrino_dir(
                float(v[0]), float(v[1]), float(v[2]),
                float(nu_dir[0]), float(nu_dir[1]), float(nu_dir[2]),
                show=self._show_vertex,
            )
        else:
            display.set_neutrino_dir(0, 0, 0, 0, 0, 1, show=False)

    # ── theme ─────────────────────────────────────────────────────────────────

    def _toggle_theme(self) -> None:
        self._dark = not self._dark
        set_dark(self._dark, self)        # app QSS + every inline style sheet / HTML box
        self._display.set_theme(self._dark)
        self._display_3d.set_theme(self._dark)
        self._multi.set_theme(self._dark)
        self._hist.set_theme(self._dark)
        if self._dark:
            self._btn_theme.setText("☀  Light mode")
            self._btn_theme.setStyleSheet("color:#facc15;")
        else:
            self._btn_theme.setText("🌙  Dark mode")
            self._btn_theme.setStyleSheet("color:#6b7280;")
        # redraw: hit PMT colours, vertex / primaries (particle colours follow the theme)
        if self._current is not None and self._current in self._cache:
            self._update_vertex_overlay()
            self._render()

    # ── 2D / 3D view toggle ───────────────────────────────────────────────────

    @property
    def _active_display(self):
        return self._display_3d if self._view_3d else self._display

    def _toggle_view(self) -> None:
        self._stop_animation()
        if self._view_multi:
            self._toggle_multi()
        self._view_3d = not self._view_3d
        self._stack.setCurrentIndex(1 if self._view_3d else 0)
        self._btn_view.setText("2D view" if self._view_3d else "3D view")
        self._btn_view.setStyleSheet(
            f"color:{C_INFO};" if self._view_3d else "color:#6b7280;")
        self._render()
        self._update_vertex_overlay()

    def _toggle_menu(self) -> None:
        on = not self._right.isVisible()
        self._right.setVisible(on)
        self._btn_menu.setText("Menu  ▸" if on else "Menu  ◂")

    def _cycle_cmap(self) -> None:
        self._cmap_i = (self._cmap_i + 1) % len(CMAPS)
        label, name = CMAPS[self._cmap_i]
        self._btn_cmap.setText(f"Cmap: {label}")
        for d in (self._display, self._display_3d, self._multi):
            d.set_colormap(name)
        self._render()

    def _toggle_unhit(self) -> None:
        on = self._btn_unhit.text().endswith("✗")
        self._btn_unhit.setText(f"Unhit  {'✓' if on else '✗'}")
        self._btn_unhit.setStyleSheet(f"color:{C_INFO};" if on else "color:#6b7280;")
        self._display.set_unhit_visible(on)
        self._display_3d.set_unhit_visible(on)
        self._multi.set_unhit_visible(on)
        self._render()

    def _toggle_axes(self) -> None:
        on = self._btn_axes.text().endswith("✗")
        self._btn_axes.setText(f"Axes  {'✓' if on else '✗'}")
        self._btn_axes.setStyleSheet(f"color:{C_INFO};" if on else "color:#6b7280;")
        self._display.set_axes_visible(on)
        self._multi.set_axes_visible(on)

    def _toggle_multi(self) -> None:
        """Side-by-side 2D panels <-> single view (2D or 3D, whichever was on)."""
        self._stop_animation()
        self._view_multi = not self._view_multi
        self._stack.setCurrentIndex(2 if self._view_multi else (1 if self._view_3d else 0))
        on = self._view_multi
        self._btn_multi.setText(f"Multi  {'✓' if on else '✗'}")
        self._btn_multi.setStyleSheet(f"color:{C_INFO};" if on else "color:#6b7280;")
        self._sec_panels.setVisible(on)
        if on:
            self._on_multi_active(self._multi.active_key())
        self._render()
        self._update_vertex_overlay()

    # ── PMT source toggle ─────────────────────────────────────────────────────

    def _toggle_pmt_source(self) -> None:
        current = self._reader._pmt_source
        new_src = "sktqz" if current == "skam" else "skam"
        if not self._reader.set_pmt_source(new_src):
            self._status.showMessage(
                f"Branches for '{new_src}' not found in this file.", 3000)
            return
        self._btn_source.setText(f"PMT: {new_src}")
        self._cache.clear()
        self.load_event(self._current)

    # ── histograms ────────────────────────────────────────────────────────────

    def _toggle_q_hist(self) -> None:
        self._show_q_hist = not self._show_q_hist
        on = self._show_q_hist
        self._btn_qhist.setText(f"Q hist  {'✓' if on else '✗'}")
        self._btn_qhist.setStyleSheet(f"color:{C_CHARGE};" if on else "color:#6b7280;")
        self._hist.set_hist_visible("charge", on)
        self._apply_hist_dock()

    def _toggle_t_hist(self) -> None:
        self._show_t_hist = not self._show_t_hist
        on = self._show_t_hist
        self._btn_thist.setText(f"T hist  {'✓' if on else '✗'}")
        self._btn_thist.setStyleSheet(f"color:{C_TIME};" if on else "color:#6b7280;")
        self._hist.set_hist_visible("time", on)
        self._apply_hist_dock()

    def _toggle_q_log(self) -> None:
        self._q_log = not self._q_log
        on = self._q_log
        self._btn_qlog.setText(f"Q log-y  {'✓' if on else '✗'}")
        self._btn_qlog.setStyleSheet(f"color:{C_INFO};" if on else "color:#6b7280;")
        self._hist.set_charge_log_y(on)

    def _apply_hist_dock(self) -> None:
        """Dock is visible iff at least one histogram is on; refresh data on show."""
        want = self._show_q_hist or self._show_t_hist
        if want and not self._hist_dock.isVisible():
            self._hist_dock.show()
        elif not want and self._hist_dock.isVisible():
            self._hist_dock.hide()
        if want:
            self._update_histograms()

    def _update_histograms(self) -> None:
        if not (self._show_q_hist or self._show_t_hist):
            return
        ev = self._cache.get(self._current)
        if ev is None:
            return
        self._hist.set_event(ev["charge"], ev["time"], self._geom.tube_ids)

    # ── load / render ─────────────────────────────────────────────────────────

    def load_event(self, idx: int) -> None:
        if idx not in self._cache:
            self._cache[idx] = self._reader.load_event(idx)
        self._current = idx

        self._spin.blockSignals(True)
        self._spin.setValue(idx)
        self._spin.blockSignals(False)

        ev   = self._cache[idx]
        meta = ev["meta"]
        self._info.set_event(idx, meta, self._geom.n_pmts)
        self._info.clear_pmt_info()
        self._display.set_selected_pmt(-1)
        self._multi.set_selected_pmt(-1)
        self._update_nav()
        self._scale.set_event_max(suggested_max(self._hit_charges(ev)))
        self._update_vertex_overlay()
        self._render()
        self._update_histograms()
        self._update_status()

    def _render(self) -> None:
        ev = self._cache.get(self._current)
        if ev is None:
            return
        if self._view_multi:
            self._multi.set_event(ev, self._values_for)
        else:
            values, mode = self._mode_values(ev)
            self._active_display.set_event(values, ev["time"], mode=mode)
        self._update_saturated(ev)

    def _update_status(self, extra: str = "") -> None:
        ev   = self._cache.get(self._current)
        meta = ev["meta"] if ev else {}
        nhit     = meta.get("nhits", "?")
        nu_energy = meta.get("nu_energy", float("nan"))
        energy    = meta.get("energy",    float("nan"))
        e_val     = nu_energy if np.isfinite(nu_energy) else energy
        msg = (
            f"{self._reader.path.name}"
            f"  ·  event {self._current}/{self._reader.n_events - 1}"
            f"  ·  {nhit} hit PMTs"
            + (f"  ·  VaT {self._attn_task} CLS attention, layer {self._color_mode[4:]}"
               if self._color_mode.startswith("attn") else "")
            + (f"  ·  fiTQun {self._key_for(self._color_mode)[3:]}, all PMTs"
               if self._color_mode.startswith("fq") else "")
        )
        if np.isfinite(e_val):
            msg += f"  ·  {e_val:.1f} MeV"
        if extra:
            msg += f"  ·  {extra}"
        self._status.showMessage(msg)

    # ── PMT click ─────────────────────────────────────────────────────────────

    def _on_pmt_clicked(self, tube_id: int) -> None:
        if self._view_multi:
            self._multi.set_selected_pmt(tube_id)
        elif not self._view_3d:
            self._display.set_selected_pmt(tube_id)
        if tube_id < 0:
            self._info.clear_pmt_info()
            return
        ev = self._cache.get(self._current)
        if ev is None:
            return
        charge = float(ev["charge"][tube_id])
        time   = float(ev["time"][tube_id])
        pos_3d = self._geom.positions[tube_id]
        extra = []
        for task in self._attn_tasks:
            a = ev["attn"][task][:, tube_id]
            extra.append((f"attn {task} L1-{a.size}", " ".join(f"{x:.2f}" for x in a)))
        fq = ev.get("fq") or {}
        if fq:
            v = {k: float(a[tube_id]) for k, a in fq.items()}
            extra += [("fq μ pred", f"{v['mu']:.3g} p.e."),
                      ("fq −lnL e / μ", f"{v['nll_e']:.3f} / {v['nll_mu']:.3f}"),
                      ("fq Fisher p/dir/vtx", f"{v['fish_p']:.2f} / {v['fish_dir']:.2f} / {v['fish_vtx']:.2f}")]
        self._info.show_pmt_info(tube_id, charge, time, pos_3d, extra=extra)

    # ── animation ─────────────────────────────────────────────────────────────

    def _toggle_run(self) -> None:
        if self._timer.isActive():
            self._stop_animation()
        else:
            self._start_animation()

    def _start_animation(self) -> None:
        if self._view_multi:
            self._status.showMessage("Animation runs in the single view (leave Multi with M).")
            return
        if self._color_mode.startswith("fq"):
            self._status.showMessage("No animation of the fiTQun maps (they include unhit PMTs).")
            return
        ev = self._cache.get(self._current)
        if ev is None:
            return
        charge, time = ev["charge"], ev["time"]
        ids = self._geom.tube_ids
        hit = (charge[ids] > 0) & np.isfinite(time[ids])
        if not hit.any():
            self._status.showMessage("No hit PMTs to animate.")
            return

        t_hits = np.sort(time[ids][hit])
        quantiles = np.linspace(0.0, 1.0, self._anim_total_frames)
        self._anim_frame_times = np.quantile(t_hits, quantiles)

        values, self._anim_mode = self._mode_values(ev)
        v = time[ids][hit] if self._anim_mode == "time" else values[ids][hit]
        self._anim_vmin    = float(v.min())
        self._anim_vmax    = float(v.max())
        if self._anim_mode == "attn":            # same robust range as the static map
            self._anim_vmin, self._anim_vmax = (float(x) for x in np.percentile(v[v > 0], [1.0, 99.0]))
        self._anim_charge  = values
        self._anim_time    = time
        self._anim_frame   = 0

        self._set_controls_enabled(False)
        self._btn_run.setText("■  Stop")
        self._btn_run.setStyleSheet(f"color:{C_EVENT};")
        self._btn_run.setEnabled(True)
        self._timer.start()
        self._anim_step()

    def _anim_step(self) -> None:
        if self._anim_frame_times is None:
            self._stop_animation()
            return
        t_cursor = float(self._anim_frame_times[self._anim_frame])
        self._active_display.set_event_at_time(
            self._anim_charge, self._anim_time, t_cursor,
            mode=self._anim_mode,
            vmin=self._anim_vmin, vmax=self._anim_vmax,
        )
        ids  = self._geom.tube_ids
        seen = int(np.count_nonzero(
            (self._anim_charge[ids] > 0)
            & np.isfinite(self._anim_time[ids])
            & (self._anim_time[ids] <= t_cursor)
        ))
        self._update_status(
            f"[anim] t={t_cursor:.1f} ns  {seen} PMTs"
            f"  frame {self._anim_frame + 1}/{self._anim_total_frames}"
        )
        self._anim_frame += 1
        if self._anim_frame >= self._anim_total_frames:
            self._finish_animation()

    def _finish_animation(self) -> None:
        self._timer.stop()
        self._anim_frame_times = None
        self._btn_run.setText("▶  Run event")
        self._btn_run.setStyleSheet("color:#6b7280;")
        self._set_controls_enabled(True)
        self._render()

    def _stop_animation(self) -> None:
        if not self._timer.isActive():
            return
        self._finish_animation()

    def _set_controls_enabled(self, enabled: bool) -> None:
        for w in (self._btn_prev, self._btn_next, self._spin, self._btn_go,
                  self._btn_charge, self._btn_time, self._btn_log,
                  self._btn_vertex, self._btn_view, *self._btn_attn, *self._btn_fq.values(),
                  *([self._btn_net] if self._btn_net is not None else [])):
            w.setEnabled(enabled)
