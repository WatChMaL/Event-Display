"""
Main window.

  ┌──────────────────────────────────────────────────────────────────────┐
  │ ← Prev   Event 3 / 47   Next →   | Event # [__] Go           Menu ▸ │
  ├─────────────────────────────────────────────┬────────────────────────┤
  │  view: 2D | 3D | Panels | Rings             │  Display / View / Tools│
  │                                             │  Panels or Ring panels │
  │                                             │  Charge scale          │
  │                                             │  Event / Particles /   │
  │                                             │  Rings / PMT           │
  ├─────────────────────────────────────────────┴────────────────────────┤
  │ status                                                               │
  └──────────────────────────────────────────────────────────────────────┘

Views: ``2d`` (unrolled cylinder or CNN image), ``3d``, ``panels`` (1-6 panels, one content
each) and ``rings`` (one panel per sub-event of a multi-ring event, shared colour scale).

Keys: ←/→ P/N events · C/T charge/time · L log · F fixed charge scale · V overlay ·
W 3D · M panels · R rings · 1-4 rings view all/true/reco/custom · I projection ·
X axes · U unhit · G colour map · D dark/light · H menu · Space animation · Esc clear PMT.
Double-click a ring panel: show it alone / back.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QKeySequence, QShortcut
from PyQt6.QtWidgets import (QButtonGroup, QComboBox, QDockWidget, QGridLayout, QHBoxLayout,
                             QLabel, QMainWindow, QPushButton, QScrollArea, QSpinBox, QSplitter,
                             QStackedWidget, QStatusBar, QVBoxLayout, QWidget)

from .. import layout
from ..event import Event
from ..overlay import Overlay, overlay_from_meta, Arrow, ARROW_LENGTH
from ..scale import displayed, n_saturated, prepare, shared_levels, suggested_max
from .histograms import HistogramPanel
from .info_panel import InfoPanel
from .multi_panel import PanelGrid
from .rings_view import RingsView
from .scale_panel import ScalePanel
from .side_panel import Collapsible, button, button_grid, toggle
from .theme import CMAPS, set_dark
from .view2d import View2D
from .view3d import View3D

VIEWS = ("2d", "3d", "panels", "rings")
MAX_PANELS = 6
_CACHE_SIZE = 32


class MainWindow(QMainWindow):

    def __init__(self, reader, view: str | None = None, rings_view: str = "all",
                 projection: str | None = None, dark: bool = True) -> None:
        super().__init__()
        self.reader = reader
        self.geom = reader.geometry
        self.setWindowTitle(f"WatChMaL event display — {reader.path.name}")
        self._cache: dict[int, Event] = {}
        self._current = 0
        self._quantity = "charge"
        self._log = False
        self._overlay_on = True
        self._axes = True
        self._unhit = True
        self._dark = dark
        self._cmap_i = 0
        self._projection = projection or ("cnn" if "cnn" in self.geom.projections else "unrolled")
        self._panel_keys = ["charge", "time"]
        self._active = 1
        self._rings_view = rings_view
        self._rings_hidden: set = set()
        self._rings_prev_view = rings_view
        self._rings_keys: list[tuple] = []
        self._selected_row = -1

        self._timer = QTimer(self)
        self._timer.setInterval(40)
        self._timer.timeout.connect(self._anim_step)
        self._anim: Optional[dict] = None

        self._view2d = View2D()
        self._view3d = View3D()
        self._grid = PanelGrid()
        self._rings = RingsView()
        for w in (self._view2d, self._grid, self._rings):
            w.pmtClicked.connect(self._on_pmt_clicked)
        self._grid.panelClicked.connect(self._on_panel_clicked)
        self._rings.panelDoubleClicked.connect(self._on_panel_double_clicked)
        self._rings_pos: list[tuple[int, int]] = []
        self._info = InfoPanel()
        self._scale = ScalePanel()
        self._scale.changed.connect(self._on_scale_changed)
        self._hist = HistogramPanel()

        first = self._load(0)
        self._has_rings = bool(first.sub_events)
        self._map_names = list(first.maps)
        self._view = view or ("rings" if self._has_rings else "2d")
        if self._view == "rings" and not self._has_rings:
            print("[viewer] no sub-events in this file: 'rings' view unavailable, using 2d")
            self._view = "2d"
        if self._has_rings:            # the multi-ring display's defaults: log scale, plasma
            self._log = True
            self._cmap_i = [n for _, n in CMAPS].index("plasma")

        self._build_ui()
        self._shortcuts()
        for v in (self._view2d, self._view3d, self._grid, self._rings):
            v.set_theme(self._dark)
            v.set_colormap(CMAPS[self._cmap_i][1])
        self._view2d.set_geometry(self.geom, self._projection)
        self._view3d.set_geometry(self.geom)
        self._grid.set_geometry(self.geom, self._projection)
        self._rings.set_geometry(self.geom, self._projection)
        self._hist.set_theme(self._dark)
        self._set_view(self._view)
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
        for w in (self._view2d, self._view3d, self._grid, self._rings):
            self._stack.addWidget(w)

        p = self
        self.btn_charge = toggle("Charge", lambda: p.set_quantity("charge"), True, "C")
        self.btn_time = toggle("Time", lambda: p.set_quantity("time"), tip="T")
        self.btn_log = toggle("Log", self.toggle_log, self._log, tip="L: log scale")
        self.btn_axes = toggle("Axes", self.toggle_axes, True, "X: show / hide the axes")
        self.btn_unhit = toggle("Unhit", self.toggle_unhit, True,
                                "U: show / hide the PMTs without a hit (they stay clickable)")
        self.btn_cmap = button(f"Cmap: {CMAPS[self._cmap_i][0]}", self.cycle_cmap, "G: next colour map")
        self.btn_proj = button(f"Proj: {self._projection}", self.cycle_projection,
                               "I: unrolled cylinder / CNN image (needs --mapping)")
        self.btn_proj.setEnabled(len(self.geom.projections) > 1)
        display = [self.btn_charge, self.btn_time, self.btn_log, self.btn_axes, self.btn_unhit,
                   self.btn_cmap, self.btn_proj]
        self.map_combo = None
        if self._map_names:
            self.map_combo = QComboBox()
            self.map_combo.addItem("Map…", None)
            for n in self._map_names:
                self.map_combo.addItem(n, f"map:{n}")
            self.map_combo.activated.connect(
                lambda i: self.map_combo.itemData(i) and self.set_quantity(self.map_combo.itemData(i)))
            display.append(self.map_combo)

        self._view_group = QButtonGroup(self)
        self.btn_view = {}
        for name, label, key in (("2d", "2D", ""), ("3d", "3D", "W"), ("panels", "Panels", "M"),
                                 ("rings", "Rings", "R")):
            b = toggle(label, lambda n=name: self._set_view(n), tip=key)
            self._view_group.addButton(b)
            self.btn_view[name] = b
        self.btn_view["rings"].setEnabled(self._has_rings)

        self.btn_run = toggle("▶ Run", self.toggle_run, tip="Space: animate the hits in time order")
        self.btn_overlay = toggle("Overlay", self.toggle_overlay, True,
                                  "V: vertex, directions, primaries")
        self.btn_qhist = toggle("Q hist", lambda: self._toggle_hist("charge"))
        self.btn_thist = toggle("T hist", lambda: self._toggle_hist("time"))
        self.btn_qlog = toggle("Q log-y", self._toggle_qlog)
        self.btn_theme = button("Light mode", self.toggle_theme, "D")
        tools = [self.btn_run, self.btn_overlay, self.btn_qhist, self.btn_thist, self.btn_qlog,
                 self.btn_theme]
        sources = getattr(self.reader, "pmt_sources", [])
        if len(sources) > 1:
            self.btn_source = button(f"PMT: {self.reader.pmt_source}", self._toggle_pmt_source)
            tools.append(self.btn_source)

        # Panels section (free panels)
        self._panels_box = QWidget()
        pv = QVBoxLayout(self._panels_box)
        pv.setContentsMargins(6, 4, 6, 6)
        bar = QHBoxLayout()
        self.btn_add = button("+ panel", self._add_panel)
        self.btn_del = button("− panel", self._remove_panel)
        bar.addWidget(self.btn_add)
        bar.addWidget(self.btn_del)
        bar.addStretch()
        pv.addLayout(bar)
        self._combo_lay = QVBoxLayout()
        pv.addLayout(self._combo_lay)
        self._combos: list[QComboBox] = []

        # Ring panels section
        self._rings_box = QWidget()
        rv = QVBoxLayout(self._rings_box)
        rv.setContentsMargins(6, 4, 6, 6)
        self._rings_group = QButtonGroup(self)
        self.btn_rings = {}
        row = QHBoxLayout()
        for k, v in enumerate(layout.VIEWS):
            b = toggle(f"{v.capitalize()} {k + 1}", lambda v=v: self.set_rings_view(v))
            self._rings_group.addButton(b)
            self.btn_rings[v] = b
            row.addWidget(b)
        rv.addLayout(row)
        self._custom_box = QWidget()
        self._custom_lay = QGridLayout(self._custom_box)      # wraps: 3 toggles per row
        self._custom_lay.setHorizontalSpacing(4)
        self._custom_lay.setVerticalSpacing(4)
        self._custom_lay.setContentsMargins(0, 0, 0, 0)
        rv.addWidget(self._custom_box)
        hint = QLabel("double-click a panel: alone / back")
        hint.setObjectName("muted")
        rv.addWidget(hint)

        inner = QWidget()
        col = QVBoxLayout(inner)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(0)
        self._sec_panels = Collapsible("Panels", self._panels_box)
        self._sec_rings = Collapsible("Ring panels", self._rings_box)
        for sec in (Collapsible("Display", button_grid(display, 3)),
                    Collapsible("View", button_grid(list(self.btn_view.values()), 4)),
                    Collapsible("Tools", button_grid(tools, 3)),
                    self._sec_panels, self._sec_rings, Collapsible("Charge scale", self._scale)):
            col.addWidget(sec)
        col.addWidget(self._info, 1)
        self._right = QScrollArea()
        self._right.setWidgetResizable(True)
        self._right.setWidget(inner)
        self._right.setMinimumWidth(340)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(self._stack)
        splitter.addWidget(self._right)
        splitter.setSizes([1100, 380])
        root.addWidget(splitter, 1)
        self._status = QStatusBar()
        self.setStatusBar(self._status)

        self._hist_dock = QDockWidget("Charge / time histograms", self)
        self._hist_dock.setFeatures(QDockWidget.DockWidgetFeature.DockWidgetMovable
                                    | QDockWidget.DockWidgetFeature.DockWidgetFloatable)
        self._hist_dock.setWidget(self._hist)
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, self._hist_dock)
        self._hist_dock.hide()
        for k in self._panel_keys:
            self._add_combo(k)

    def _build_navbar(self) -> QWidget:
        bar = QWidget()
        bar.setObjectName("navBar")
        bar.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(8, 6, 8, 6)
        self.btn_prev = button("← Prev", self.prev_event)
        self.btn_next = button("Next →", self.next_event)
        self._nav = QLabel()
        self._nav.setObjectName("eventLabel")
        self._nav.setMinimumWidth(160)
        self._nav.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.spin = QSpinBox()
        self.spin.setRange(0, max(0, self.reader.n_events - 1))
        self.spin.setFixedWidth(80)
        go = button("Go", lambda: self.load_event(self.spin.value()))
        lbl = QLabel("Event #")
        lbl.setObjectName("muted")
        for w in (self.btn_prev, self._nav, self.btn_next, lbl, self.spin, go):
            lay.addWidget(w)
        lay.addStretch()
        self.btn_menu = button("Menu ▸", self.toggle_menu, "H")
        lay.addWidget(self.btn_menu)
        return bar

    def _shortcuts(self) -> None:
        keys = [(Qt.Key.Key_Left, self.prev_event), (Qt.Key.Key_Right, self.next_event),
                (Qt.Key.Key_Escape, self._clear_pmt), (Qt.Key.Key_Space, self.toggle_run)]
        for key, fn in keys:
            QShortcut(QKeySequence(key), self).activated.connect(fn)
        for ch, fn in [("P", self.prev_event), ("N", self.next_event),
                       ("C", lambda: self.set_quantity("charge")),
                       ("T", lambda: self.set_quantity("time")), ("L", self.toggle_log),
                       ("F", self._scale.toggle), ("V", self.toggle_overlay),
                       ("W", lambda: self._set_view("2d" if self._view == "3d" else "3d")),
                       ("M", lambda: self._set_view("2d" if self._view == "panels" else "panels")),
                       ("R", lambda: self._set_view("2d" if self._view == "rings" else "rings")),
                       ("I", self.cycle_projection), ("X", self.toggle_axes),
                       ("U", self.toggle_unhit), ("G", self.cycle_cmap), ("D", self.toggle_theme),
                       ("H", self.toggle_menu), ("Z", self.reset_zoom),
                       *[(str(k + 1), (lambda v=v: self.set_rings_view(v)))
                         for k, v in enumerate(layout.VIEWS)]]:
            QShortcut(QKeySequence(ch), self).activated.connect(fn)

    # ── events ────────────────────────────────────────────────────────────────

    def _load(self, idx: int) -> Event:
        if idx not in self._cache:
            if len(self._cache) >= _CACHE_SIZE:
                self._cache.pop(next(iter(self._cache)))
            self._cache[idx] = self.reader.load_event(idx)
        return self._cache[idx]

    @property
    def current_event(self) -> Event:
        return self._load(self._current)

    def load_event(self, idx: int) -> None:
        self._stop_animation()
        idx = int(np.clip(idx, 0, self.reader.n_events - 1))
        ev = self._load(idx)
        self._current = idx
        self.spin.blockSignals(True)
        self.spin.setValue(idx)
        self.spin.blockSignals(False)
        self._nav.setText(f"Event  {idx}  /  {self.reader.n_events - 1}")
        self.btn_prev.setEnabled(idx > 0)
        self.btn_next.setEnabled(idx < self.reader.n_events - 1)
        self._info.set_event(idx, ev.meta, self.geom.n_pmts)
        self._clear_pmt()
        self._scale.set_event_max(suggested_max(self._hit_charges(ev)))
        if self._quantity.startswith("map:") and self._quantity[4:] not in ev.maps:
            self._quantity = "charge"
        if self._view == "rings":
            self._rebuild_custom_bar()
            self._layout_rings()
        self._render()
        self._update_hist()
        self._update_status()

    def prev_event(self) -> None:
        if self._current > 0:
            self.load_event(self._current - 1)

    def next_event(self) -> None:
        if self._current < self.reader.n_events - 1:
            self.load_event(self._current + 1)

    def _hit_charges(self, ev: Event) -> np.ndarray:
        q = ev.charge[self.geom.tube_ids]
        return q[q > 0]

    # ── views ─────────────────────────────────────────────────────────────────

    def _set_view(self, name: str) -> None:
        if name == "rings" and not self._has_rings:
            self._status.showMessage("No ring panels: this file has no sub-events.", 3000)
            name = "2d"
        self._stop_animation()
        self._view = name
        self.btn_view[name].setChecked(True)
        self._stack.setCurrentWidget({"2d": self._view2d, "3d": self._view3d, "rings": self._rings}.get(name, self._grid))
        self._sec_panels.setVisible(name == "panels")
        self._sec_rings.setVisible(name == "rings")
        if name == "panels":
            self._grid.set_positions(layout.manual_grid(len(self._panel_keys)))
        elif name == "rings" and self._cache:
            self._rebuild_custom_bar()
            self._layout_rings()
        if self._cache:
            self._render()
            self._update_status()

    def _layout_rings(self) -> None:
        ev = self.current_event
        keys = [s.key for s in ev.sub_events]
        n_true = sum(k[0] == "true" for k in keys)
        n_reco = sum(k[0] == "reco" for k in keys)
        pos = layout.panel_grid(n_true, ev.ring_match, n_reco)
        vis = layout.visible_keys(keys, self._rings_view, self._rings_hidden)
        cpos = layout.compact(pos, vis)
        self._rings_keys = vis
        self._rings_pos = [cpos[k] for k in vis]
        self.btn_rings[self._rings_view].setChecked(True)
        self._custom_box.setVisible(self._rings_view == "custom")

    def set_rings_view(self, view: str) -> None:
        if self._view != "rings":
            return
        if view == "true" and not any(s.group == "true" for s in self.current_event.sub_events):
            self._status.showMessage("No true particles: pass --truth (the WCSim file).", 3000)
            return
        self._rings_view = view
        self._layout_rings()
        self._render()

    def _rebuild_custom_bar(self) -> None:
        while self._custom_lay.count():
            w = self._custom_lay.takeAt(0).widget()
            if w is not None:
                w.deleteLater()
        for i, s in enumerate(self.current_event.sub_events):
            b = toggle(s.short, checked=s.key not in self._rings_hidden)
            b.setMinimumWidth(0)
            b.clicked.connect(lambda on, k=s.key: self._toggle_sub(k, on))
            self._custom_lay.addWidget(b, i // 3, i % 3)

    def _toggle_sub(self, key: tuple, on: bool) -> None:
        (self._rings_hidden.discard if on else self._rings_hidden.add)(key)
        self._layout_rings()
        self._render()

    def _on_panel_double_clicked(self, i: int) -> None:
        if self._view != "rings" or i >= len(self._rings_keys):
            return
        if len(self._rings_keys) == 1:            # already alone: back
            self._rings_hidden = set()
            self._rings_view = self._rings_prev_view
        else:
            self._rings_prev_view = self._rings_view
            key = self._rings_keys[i]
            self._rings_hidden = {s.key for s in self.current_event.sub_events} - {key}
            self._rings_view = "custom"
        self._rebuild_custom_bar()
        self._layout_rings()
        self._render()

    # ── free panels ───────────────────────────────────────────────────────────

    def _content_options(self) -> list[tuple[str, str]]:
        return [("Charge", "charge"), ("Time", "time")] + [(n, f"map:{n}") for n in self._map_names]

    def _add_combo(self, key: str) -> None:
        combo = QComboBox()
        for label, k in self._content_options():
            combo.addItem(label, k)
        combo.setCurrentIndex(max(0, combo.findData(key)))
        combo.currentIndexChanged.connect(lambda _i, c=combo: self._on_combo(c))
        self._combos.append(combo)
        self._combo_lay.addWidget(combo)

    def _on_combo(self, combo: QComboBox) -> None:
        i = self._combos.index(combo)
        self._panel_keys[i] = combo.currentData()
        self._active = i
        self._render()

    def _add_panel(self) -> None:
        if len(self._panel_keys) < MAX_PANELS:
            self._panel_keys.append("charge")
            self._add_combo("charge")
            self._set_view("panels")

    def _remove_panel(self) -> None:
        if len(self._panel_keys) > 1:
            self._panel_keys.pop()
            self._combos.pop().deleteLater()
            self._active = min(self._active, len(self._panel_keys) - 1)
            self._set_view("panels")

    def _on_panel_clicked(self, i: int) -> None:
        if self._view == "panels" and i != self._active:
            self._active = i
            self._render()

    # ── rendering ─────────────────────────────────────────────────────────────

    def _drawn(self, charge, time, quantity, ev: Event, levels=None):
        pmap = ev.maps.get(quantity[4:]) if quantity.startswith("map:") else None
        return prepare(charge, time, self.geom.tube_ids, quantity, self._log,
                       self._scale.fixed_max(), pmap, levels)

    def _overlay(self, ev: Event, key: tuple | None = None) -> Optional[Overlay]:
        if not self._overlay_on:
            return None
        ov = overlay_from_meta(ev.meta)
        if key is None or key[0] == "event" or ov.vertex is None:
            return ov
        if key[0] == "reco":
            return Overlay(ov.vertex, [a for i, a in enumerate(ov.arrows) if i == key[1]])
        parents = ev.meta.get("true_parents") or []
        d = parents[key[1]].get("direction") if key[1] < len(parents) else None
        if d is not None and np.all(np.isfinite(d)) and np.linalg.norm(d) > 0:
            return Overlay(ov.vertex, [Arrow(ov.vertex, d / np.linalg.norm(d), ARROW_LENGTH,
                                             "primary", parents[key[1]]["pdg"])])
        return Overlay(ov.vertex, [])

    def _render(self) -> None:
        ev = self.current_event
        q = self._quantity
        if self._view in ("2d", "3d"):
            v = self._view2d if self._view == "2d" else self._view3d
            v.draw(self._drawn(ev.charge, ev.time, q, ev))
            v.set_overlay(self._overlay(ev))
        elif self._view == "panels":
            labels = dict((k, l) for l, k in self._content_options())
            for i, (v, key) in enumerate(zip(self._grid.views(), self._panel_keys)):
                if key.startswith("map:") and key[4:] not in ev.maps:
                    key = "charge"
                v.draw(self._drawn(ev.charge, ev.time, key, ev))
                v.set_title(("▶  " if i == self._active else "") + labels.get(key, key))
                v.set_overlay(self._overlay(ev))
        else:
            q = q if q in ("charge", "time") else "charge"
            subs = [ev.sub_event(k) for k in self._rings_keys]
            levels = None
            if not (q == "charge" and self._scale.fixed_max() is not None):
                levels = shared_levels([displayed(s.charge, s.time, self.geom.tube_ids, q,
                                                  self._log)[:2] for s in subs])
            self._rings.show_panels(
                [(pos, "<br>".join(s.title), self._drawn(s.charge, s.time, q, ev, levels),
                  self._overlay(ev, s.key)) for pos, s in zip(self._rings_pos, subs)],
                self._selected_row)
        fixed = self._scale.fixed_max()
        self._scale.set_saturated(n_saturated(self._hit_charges(ev), fixed)
                                  if fixed is not None and q == "charge" else None)
        self.btn_charge.setChecked(q == "charge")
        self.btn_time.setChecked(q == "time")

    def _update_status(self, extra: str = "") -> None:
        ev = self.current_event
        e = ev.meta.get("nu_energy", float("nan"))
        e = e if np.isfinite(e) else ev.meta.get("energy", float("nan"))
        msg = (f"{self.reader.path.name}  ·  {self.reader.format}  ·  event {self._current}/"
               f"{self.reader.n_events - 1}  ·  {ev.meta.get('nhits', ev.n_hit)} hits  ·  "
               f"{self._quantity}  ·  view {self._view}")
        if np.isfinite(e):
            msg += f"  ·  E_tot {e:.1f} MeV"
        if extra:
            msg += f"  ·  {extra}"
        self._status.showMessage(msg)

    # ── controls ──────────────────────────────────────────────────────────────

    def set_quantity(self, q: str) -> None:
        self._stop_animation()
        if self._view == "panels":
            self._panel_keys[self._active] = q
            c = self._combos[self._active]
            c.blockSignals(True)
            c.setCurrentIndex(max(0, c.findData(q)))
            c.blockSignals(False)
        self._quantity = q
        self._render()
        self._update_status()

    def reset_zoom(self) -> None:
        """Frame the whole detector again in every 2D view."""
        for v in [self._view2d, *self._grid.views(), self._rings]:
            v.fit()

    def toggle_log(self) -> None:
        self._log = not self._log
        self.btn_log.setChecked(self._log)
        self._render()

    def _on_scale_changed(self) -> None:
        self._stop_animation()
        self._render()

    def toggle_overlay(self) -> None:
        self._overlay_on = not self._overlay_on
        self.btn_overlay.setChecked(self._overlay_on)
        self._render()

    def toggle_axes(self) -> None:
        self._axes = not self._axes
        self.btn_axes.setChecked(self._axes)
        self._view2d.set_axes_visible(self._axes)
        self._grid.set_axes_visible(self._axes)

    def toggle_unhit(self) -> None:
        self._unhit = not self._unhit
        self.btn_unhit.setChecked(self._unhit)
        for v in (self._view2d, self._view3d, self._grid, self._rings):
            v.set_unhit_visible(self._unhit)

    def cycle_cmap(self) -> None:
        self._cmap_i = (self._cmap_i + 1) % len(CMAPS)
        label, name = CMAPS[self._cmap_i]
        self.btn_cmap.setText(f"Cmap: {label}")
        for v in (self._view2d, self._view3d, self._grid, self._rings):
            v.set_colormap(name)
        self._render()

    def cycle_projection(self) -> None:
        projs = self.geom.projections
        if len(projs) < 2:
            self._status.showMessage("Only the unrolled projection: pass --mapping for the CNN image.", 3000)
            return
        self._projection = projs[(projs.index(self._projection) + 1) % len(projs)]
        self.btn_proj.setText(f"Proj: {self._projection}")
        self._view2d.set_geometry(self.geom, self._projection)
        self._grid.set_geometry(self.geom, self._projection)
        self._rings.set_geometry(self.geom, self._projection)
        self._render()

    def toggle_theme(self) -> None:
        self._dark = not self._dark
        set_dark(self._dark)
        for v in (self._view2d, self._view3d, self._grid, self._rings):
            v.set_theme(self._dark)
        self._hist.set_theme(self._dark)
        self._info.retheme()
        self.btn_theme.setText("Light mode" if self._dark else "Dark mode")
        self._render()

    def toggle_menu(self) -> None:
        on = not self._right.isVisible()
        self._right.setVisible(on)
        self.btn_menu.setText("Menu ▸" if on else "Menu ◂")

    def _toggle_hist(self, which: str) -> None:
        on = (self.btn_qhist if which == "charge" else self.btn_thist).isChecked()
        self._hist.set_hist_visible(which, on)
        want = self.btn_qhist.isChecked() or self.btn_thist.isChecked()
        self._hist_dock.setVisible(want)
        self._update_hist()

    def _toggle_qlog(self) -> None:
        self._hist.set_charge_log_y(self.btn_qlog.isChecked())

    def _update_hist(self) -> None:
        if self._hist_dock.isVisible():
            ev = self.current_event
            self._hist.set_event(ev.charge, ev.time, self.geom.tube_ids)

    def _toggle_pmt_source(self) -> None:
        sources = self.reader.pmt_sources
        new = sources[(sources.index(self.reader.pmt_source) + 1) % len(sources)]
        if self.reader.set_pmt_source(new):
            self.btn_source.setText(f"PMT: {new}")
            self._cache.clear()
            self.load_event(self._current)

    # ── PMT click ─────────────────────────────────────────────────────────────

    def _clear_pmt(self) -> None:
        self._info.clear_pmt_info()
        self._selected_row = -1
        for v in (self._view2d, self._grid, self._rings):
            v.set_selected_pmt(-1)

    def _on_pmt_clicked(self, row: int) -> None:
        if row < 0:
            self._clear_pmt()
            return
        self._selected_row = row
        for v in (self._view2d, self._grid, self._rings):
            v.set_selected_pmt(row)
        ev = self.current_event
        extra = [(name, f"{float(m.values[row]):.4g}") for name, m in ev.maps.items()]
        for s in ev.sub_events[1:]:
            if s.charge[row] > 0:
                extra.append((s.short, f"{float(s.charge[row]):.2f} p.e."))
        self._info.show_pmt_info(row, float(ev.charge[row]), float(ev.time[row]),
                                 self.geom.positions[row], extra)

    # ── animation ─────────────────────────────────────────────────────────────

    def toggle_run(self) -> None:
        if self._timer.isActive():
            self._stop_animation()
        else:
            self._start_animation()

    def _start_animation(self) -> None:
        if self._view not in ("2d", "3d"):
            self._status.showMessage("The animation runs in the 2D and 3D views.", 3000)
            self.btn_run.setChecked(False)
            return
        ev = self.current_event
        t = ev.time[self.geom.tube_ids]
        hit = (ev.charge[self.geom.tube_ids] > 0) & np.isfinite(t)
        if not hit.any():
            self.btn_run.setChecked(False)
            return
        self._anim = dict(times=np.quantile(np.sort(t[hit]), np.linspace(0, 1, 200)), frame=0,
                          drawn=self._drawn(ev.charge, ev.time, self._quantity, ev), t=t)
        self.btn_run.setChecked(True)
        self.btn_run.setText("■ Stop")
        self._timer.start()
        self._anim_step()

    def _anim_step(self) -> None:
        a = self._anim
        if a is None:
            return
        cursor = float(a["times"][a["frame"]])
        seen = np.isfinite(a["t"]) & (a["t"] <= cursor)
        (self._view2d if self._view == "2d" else self._view3d).draw(a["drawn"], seen)
        self._update_status(f"[anim] t={cursor:.1f} ns  {int(seen.sum())} PMTs  "
                            f"frame {a['frame'] + 1}/{a['times'].size}")
        a["frame"] += 1
        if a["frame"] >= a["times"].size:
            self._stop_animation()

    def _stop_animation(self) -> None:
        if self._anim is None:
            return
        self._timer.stop()
        self._anim = None
        self.btn_run.setChecked(False)
        self.btn_run.setText("▶ Run")
        self._render()
