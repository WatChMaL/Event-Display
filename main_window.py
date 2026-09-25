"""
Main application window.

Layout:
  ┌─────────────────────────────────────────────────────────────────┐
  │ NavBar:  [← Prev]  Event 3 / 47  [Next →]   Event#: [___] [Go] │
  ├────────────────────────────────────┬────────────────────────────┤
  │                                    │                            │
  │   EventDisplayWidget               │   InfoPanel                │
  │   (2D unfolded cylinder)           │   (event / PMT info)       │
  │                                    │                            │
  ├────────────────────────────────────┴────────────────────────────┤
  │ ToggleBar: [Charge] [Time] [Log] [▶ Run] [Vertex] … [☀ Theme]  │
  ├─────────────────────────────────────────────────────────────────┤
  │ StatusBar                                                        │
  └─────────────────────────────────────────────────────────────────┘

Keyboard shortcuts:
  ← / → / P / N   navigate events
  C / T            charge / time mode
  L                toggle log scale
  V                toggle vertex overlay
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
    QPushButton, QSpinBox, QSplitter, QStackedWidget,
    QStatusBar, QVBoxLayout, QWidget,
)

from .display import EventDisplayWidget
from .display_3d import EventDisplay3DWidget
from .histograms import HistogramPanel
from .info_panel import InfoPanel
from .reader import SKDETSIMReader
from .theme import C_CHARGE, C_EVENT, C_INFO, C_TIME, _DARK, _LIGHT, make_qss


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

        self._display    = EventDisplayWidget()
        self._display_3d = EventDisplay3DWidget()
        self._view_3d    = False
        self._info       = InfoPanel()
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

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setHandleWidth(3)
        splitter.addWidget(self._stack)
        splitter.addWidget(self._info)
        splitter.setSizes([980, 300])
        root.addWidget(splitter, 1)

        root.addWidget(self._build_togglebar())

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
        self._btn_run     = QPushButton("▶  Run event")
        self._btn_run.setStyleSheet("color:#6b7280;")
        self._btn_vertex  = QPushButton("Vertex  ✓")
        self._btn_vertex.setStyleSheet(f"color:{C_EVENT};")
        self._btn_view    = QPushButton("3D view")
        self._btn_view.setStyleSheet("color:#6b7280;")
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

        for w in (self._btn_charge, self._btn_time, self._btn_log,
                  self._btn_run, self._btn_vertex, self._btn_view, self._btn_source,
                  self._btn_qhist, self._btn_thist, self._btn_qlog):
            lay.addWidget(w)
        lay.addStretch()
        lay.addWidget(self._btn_theme)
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
        if mode == self._color_mode:
            return
        self._color_mode = mode
        self._stop_animation()
        if mode == "charge":
            self._btn_charge.setStyleSheet(f"color:{C_CHARGE};")
            self._btn_charge.setText("Charge  ✓")
            self._btn_time.setStyleSheet("color:#6b7280;")
            self._btn_time.setText("Time  ✗")
        else:
            self._btn_time.setStyleSheet(f"color:{C_TIME};")
            self._btn_time.setText("Time  ✓")
            self._btn_charge.setStyleSheet("color:#6b7280;")
            self._btn_charge.setText("Charge  ✗")
        self._render()

    # ── log scale ─────────────────────────────────────────────────────────────

    def _toggle_log(self) -> None:
        self._log_on = not self._log_on
        on = self._log_on
        self._btn_log.setText(f"Log  {'✓' if on else '✗'}")
        self._btn_log.setStyleSheet(f"color:{C_INFO};" if on else "color:#6b7280;")
        self._display.set_log_scale(on)
        self._display_3d.set_log_scale(on)
        self._render()

    # ── vertex overlay ────────────────────────────────────────────────────────

    def _toggle_vertex(self) -> None:
        self._show_vertex = not self._show_vertex
        on = self._show_vertex
        self._btn_vertex.setText(f"Vertex  {'✓' if on else '✗'}")
        self._btn_vertex.setStyleSheet(f"color:{C_EVENT};" if on else "color:#6b7280;")
        self._update_vertex_overlay()

    def _update_vertex_overlay(self) -> None:
        ev = self._cache.get(self._current)
        if ev is None:
            return
        meta = ev["meta"]
        v = meta["vertex"]
        primaries = meta.get("primaries", None)

        if primaries:
            # New ML format: vertex star only, per-primary arrows handled below
            self._active_display.set_vertex(
                float(v[0]), float(v[1]), float(v[2]),
                show=self._show_vertex,
            )
            self._active_display.set_primaries(primaries, v, show=self._show_vertex)
        else:
            d = meta["direction"]
            self._active_display.set_vertex(
                float(v[0]), float(v[1]), float(v[2]),
                float(d[0]), float(d[1]), float(d[2]),
                show=self._show_vertex,
            )
            self._active_display.set_primaries([], v, show=False)

        nu_dir = meta.get("nu_dir")
        if nu_dir is not None and np.linalg.norm(nu_dir) > 1e-6:
            self._active_display.set_neutrino_dir(
                float(v[0]), float(v[1]), float(v[2]),
                float(nu_dir[0]), float(nu_dir[1]), float(nu_dir[2]),
                show=self._show_vertex,
            )
        else:
            self._active_display.set_neutrino_dir(0, 0, 0, 0, 0, 1, show=False)

    # ── theme ─────────────────────────────────────────────────────────────────

    def _toggle_theme(self) -> None:
        self._dark = not self._dark
        p = _DARK if self._dark else _LIGHT
        QApplication.instance().setStyleSheet(make_qss(p))
        self._display.set_theme(self._dark)
        self._display_3d.set_theme(self._dark)
        self._hist.set_theme(self._dark)
        if self._dark:
            self._btn_theme.setText("☀  Light mode")
            self._btn_theme.setStyleSheet("color:#facc15;")
        else:
            self._btn_theme.setText("🌙  Dark mode")
            self._btn_theme.setStyleSheet("color:#6b7280;")

    # ── 2D / 3D view toggle ───────────────────────────────────────────────────

    @property
    def _active_display(self):
        return self._display_3d if self._view_3d else self._display

    def _toggle_view(self) -> None:
        self._stop_animation()
        self._view_3d = not self._view_3d
        self._stack.setCurrentIndex(1 if self._view_3d else 0)
        self._btn_view.setText("2D view" if self._view_3d else "3D view")
        self._btn_view.setStyleSheet(
            f"color:{C_INFO};" if self._view_3d else "color:#6b7280;")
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
        self._update_nav()
        self._update_vertex_overlay()
        self._render()
        self._update_histograms()
        self._update_status()

    def _render(self) -> None:
        ev = self._cache.get(self._current)
        if ev is None:
            return
        self._active_display.set_event(ev["charge"], ev["time"], mode=self._color_mode)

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
        )
        if np.isfinite(e_val):
            msg += f"  ·  {e_val:.1f} MeV"
        if extra:
            msg += f"  ·  {extra}"
        self._status.showMessage(msg)

    # ── PMT click ─────────────────────────────────────────────────────────────

    def _on_pmt_clicked(self, tube_id: int) -> None:
        if not self._view_3d:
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
        self._info.show_pmt_info(tube_id, charge, time, pos_3d)

    # ── animation ─────────────────────────────────────────────────────────────

    def _toggle_run(self) -> None:
        if self._timer.isActive():
            self._stop_animation()
        else:
            self._start_animation()

    def _start_animation(self) -> None:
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

        v = charge[ids][hit] if self._color_mode == "charge" else time[ids][hit]
        self._anim_vmin    = float(v.min())
        self._anim_vmax    = float(v.max())
        self._anim_charge  = charge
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
            mode=self._color_mode,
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
                  self._btn_vertex, self._btn_view):
            w.setEnabled(enabled)
