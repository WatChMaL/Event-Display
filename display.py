"""
pyqtgraph 2D event display widget.

- Barrel rectangle + two cap disk outlines drawn once as background items.
- Single ScatterPlotItem for all PMTs; updated in-place on each render.
- Vertex star + direction arrow overlaid as separate items.
- Click on a hit PMT emits pmtClicked(tube_id).  Click on background emits pmtClicked(-1).
- Log scale, charge/time modes, time-cursor animation all supported.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QBrush, QColor, QPen

from .geometry import SKGeometry
from .scale import color_limits, attn_limits, attn_log, FQ_LABELS, FQ_MODES, fq_limits, fq_transform
from .theme import _DARK, _LIGHT, PLOT, colormap, pdg_color

pg.setConfigOptions(antialias=True, useOpenGL=True, background="k", foreground="w")

_CMAP_DIV    = pg.colormap.get("CET-D1")      # diverging, fiTQun -lnL(mu) - (-lnL(e))


class EventDisplayWidget(pg.GraphicsLayoutWidget):

    pmtClicked = pyqtSignal(int)   # tube_id, or -1 for background

    def __init__(self, parent=None, compact: bool = False):
        """compact=True (side-by-side panels): a short title on top, then a horizontal colour
        bar, then the plot -- no colour bar on the right."""
        super().__init__(parent)
        self._compact = compact
        self._title: Optional[pg.LabelItem] = None
        if compact:
            self._title = self.addLabel("", row=0, col=0, size="11pt")
        self._plot: pg.PlotItem = self.addPlot(row=2 if compact else 0, col=0)
        self._plot.setAspectLocked(True)
        self._plot.showAxis("bottom", True)
        self._plot.showAxis("left", True)
        self._plot.setLabel("bottom", "unwrapped φ·R  (cm)")
        self._plot.setLabel("left",   "z  (cm)")
        self._plot.setMenuEnabled(False)
        self._plot.hideButtons()

        self._scatter: Optional[pg.ScatterPlotItem] = None
        self._geom: Optional[SKGeometry] = None
        self._cbar: Optional[pg.ColorBarItem] = None
        self._cbar_key: Optional[tuple] = None

        self._vertex_item:   Optional[pg.ScatterPlotItem] = None
        self._dir_item:      Optional[pg.PlotDataItem]    = None
        self._nu_item:       Optional[pg.PlotDataItem]    = None
        self._pri_items:     list[pg.PlotDataItem]        = []
        self._selected_item: Optional[pg.ScatterPlotItem] = None

        self._log_scale = False
        self._mode = "charge"   # last mode drawn; 'attn' switches the log/limits
        self._charge_max: Optional[float] = None
        self._scatter_hit = False   # flag: last click landed on a scatter point
        self._det_items: list = []  # barrel rectangle + cap disks
        self._dark = True
        self._show_unhit = True     # False: unhit PMTs fully transparent
        self._cmap_name = "viridis" # sequential map (pyqtgraph name); fq Δ keeps _CMAP_DIV
        self._apply_palette()

    # ── theme ─────────────────────────────────────────────────────────────────

    def set_theme(self, dark: bool) -> None:
        """Background, detector outline/fill, unlit PMTs, axes, colour bar and title.
        The hit PMTs are recoloured by the next set_event (the main window re-renders)."""
        self._dark = dark
        self._apply_palette()
        self.setBackground(pg.mkColor((_DARK if dark else _LIGHT)["BG"]))
        if self._title is not None:
            self._title.setText(self._title.text, size="11pt", color=self._title_color)
        for item in self._det_items:
            item.setPen(self._det_pen)
            item.setBrush(self._det_brush)
        self._style_axes(self._plot.getAxis("bottom"), self._plot.getAxis("left"),
                         *(self._cbar_axes() if self._cbar is not None else []))
        if self._selected_item is not None:
            self._selected_item.setPen(pg.mkPen(color=self._pal["SELECT"], width=2))
        if self._scatter is not None:
            self._scatter.setBrush(self._nohit_brush)

    def _apply_palette(self) -> None:
        self._pal = pal = PLOT[self._dark]
        hide = (0, 0, 0, 0)
        self._nohit_brush = QBrush(QColor(*(pal["NOHIT"] if self._show_unhit else hide)))   # non-hit
        self._grey_brush  = QBrush(QColor(*(pal["UNSEEN"] if self._show_unhit else hide)))  # animation: not yet hit
        self._det_pen     = QPen(QColor(*pal["DET_EDGE"]), 0)
        self._det_brush   = QBrush(QColor(*pal["DET_FILL"]))
        self._title_color = pal["TITLE"]

    def set_colormap(self, name: str) -> None:
        """Sequential colour map (pyqtgraph name); takes effect on the next set_event."""
        self._cmap_name = name

    def set_unhit_visible(self, on: bool) -> None:
        """Show / hide the PMTs without a hit (they stay clickable). Takes effect on the
        next set_event; fiTQun maps colour every PMT fiTQun considers, so are unaffected."""
        self._show_unhit = on
        self._apply_palette()

    def _cbar_axes(self) -> list:
        """The colour bar is a PlotItem: ticks on one axis, the label on another."""
        return [self._cbar.getAxis(n) for n in ("left", "right", "top", "bottom")]

    def _style_axes(self, *axes) -> None:
        col = pg.mkColor(self._pal["AXIS"])
        for ax in axes:
            ax.setPen(col)
            ax.setTextPen(col)   # also recolours the axis label

    # ── log scale ─────────────────────────────────────────────────────────────

    def set_log_scale(self, on: bool) -> None:
        self._log_scale = on

    def set_charge_max(self, vmax: Optional[float]) -> None:
        """Fix the charge scale to 0 → vmax (None: each event's own range)."""
        self._charge_max = vmax

    # ── geometry setup ────────────────────────────────────────────────────────

    def set_title(self, text: str) -> None:
        """Short description above the panel (compact mode only)."""
        if self._title is not None:
            self._title.setText(text, size="11pt", color=self._title_color)

    def set_axes_visible(self, on: bool) -> None:
        """Show / hide the z and unwrapped φ·R axes."""
        self._plot.showAxis("bottom", on)
        self._plot.showAxis("left", on)

    def set_geometry(self, geom: SKGeometry) -> None:
        self._geom = geom
        self._plot.clear()
        self._cbar = None
        self._vertex_item = None
        self._dir_item    = None
        self._nu_item     = None
        self._pri_items   = []

        # Background outlines
        bx, by, bw, bh = geom.barrel_rect()
        rect = pg.QtWidgets.QGraphicsRectItem(bx, by, bw, bh)
        rect.setPen(self._det_pen)
        rect.setBrush(self._det_brush)
        self._plot.addItem(rect)
        self._det_items = [rect]

        for (cx, cy, cr) in geom.cap_circles():
            disk = pg.QtWidgets.QGraphicsEllipseItem(cx - cr, cy - cr, 2 * cr, 2 * cr)
            disk.setPen(self._det_pen)
            disk.setBrush(self._det_brush)
            self._plot.addItem(disk)
            self._det_items.append(disk)

        # Scatter — all PMTs, initially dim
        valid_ids = geom.tube_ids
        pos_2d = geom.pos_2d[valid_ids]   # (N, 2)
        self._scatter = pg.ScatterPlotItem(
            pos=pos_2d,
            size=5,
            pen=None,
            brush=self._nohit_brush,
            pxMode=True,
            data=valid_ids,   # store tube_id in each spot so click handler gets it
        )
        self._scatter.sigClicked.connect(self._on_scatter_clicked)
        self._plot.addItem(self._scatter)
        self._plot.scene().sigMouseClicked.connect(self._on_scene_clicked)

        x0, x1, y0, y1 = geom.plot_bounds()
        self._plot.setRange(xRange=(x0, x1), yRange=(y0, y1), padding=0.01)
        self._style_axes(self._plot.getAxis("bottom"), self._plot.getAxis("left"))

    # ── PMT click ─────────────────────────────────────────────────────────────

    def _on_scatter_clicked(self, _scatter, points, *_) -> None:
        if not points:
            return
        self._scatter_hit = True
        tube_id = int(points[0].data())
        self.pmtClicked.emit(tube_id)

    def _on_scene_clicked(self, ev) -> None:
        if ev.button() != Qt.MouseButton.LeftButton:
            return
        if self._scatter_hit:
            self._scatter_hit = False
            return
        self.pmtClicked.emit(-1)

    # ── vertex / direction overlay ────────────────────────────────────────────

    def set_vertex(
        self,
        vx: float, vy: float, vz: float,
        dx: float = 0., dy: float = 0., dz: float = 0.,
        show: bool = True,
    ) -> None:
        if self._geom is None:
            return
        if self._vertex_item is not None:
            self._plot.removeItem(self._vertex_item)
            self._vertex_item = None
        if self._dir_item is not None:
            self._plot.removeItem(self._dir_item)
            self._dir_item = None
        if not show:
            return

        xv, yv = self._geom.vertex_2d(vx, vy, vz)
        self._vertex_item = pg.ScatterPlotItem(
            pos=[[xv, yv]], size=14,
            symbol="star",
            pen=pg.mkPen(color=(251, 146, 60, 220), width=1),
            brush=pg.mkBrush(color=(251, 146, 60, 180)),
            pxMode=True,
        )
        self._plot.addItem(self._vertex_item)

        if np.linalg.norm([dx, dy, dz]) > 1e-6:
            x0, y0, x1, y1 = self._geom.direction_2d(vx, vy, vz, dx, dy, dz, length=400.0)
            self._dir_item = pg.PlotDataItem(
                x=[x0, x1], y=[y0, y1],
                pen=pg.mkPen(color=(45, 212, 191, 200), width=2),
            )
            self._plot.addItem(self._dir_item)

    def set_neutrino_dir(
        self,
        vx: float, vy: float, vz: float,
        dx: float, dy: float, dz: float,
        show: bool = True,
    ) -> None:
        if self._nu_item is not None:
            self._plot.removeItem(self._nu_item)
            self._nu_item = None
        if not show or self._geom is None:
            return
        # Draw from 700 cm upstream to vertex (incoming direction)
        x0, y0, x1, y1 = self._geom.direction_2d(vx, vy, vz, -dx, -dy, -dz, length=700.0)
        self._nu_item = pg.PlotDataItem(
            x=[x1, x0], y=[y1, y0],   # upstream → vertex
            pen=pg.mkPen(color=(160, 100, 255, 160), width=1.5,
                         style=Qt.PenStyle.DashLine),
        )
        self._plot.addItem(self._nu_item)

    def set_primaries(
        self,
        primaries: list,
        vertex: np.ndarray,
        show: bool = True,
    ) -> None:
        for item in self._pri_items:
            self._plot.removeItem(item)
        self._pri_items = []
        if not show or not primaries or self._geom is None:
            return

        for p in primaries:
            px, py, pz = p["px"], p["py"], p["pz"]
            p_mag = float(np.sqrt(px**2 + py**2 + pz**2))
            if p_mag < 1e-6:
                continue
            dx, dy, dz = px / p_mag, py / p_mag, pz / p_mag
            start = p["start"]
            if np.all(np.isfinite(start)):
                vx, vy, vz = float(start[0]), float(start[1]), float(start[2])
            else:
                vx, vy, vz = float(vertex[0]), float(vertex[1]), float(vertex[2])
            r, g, b, a = pdg_color(p["pdg"])
            qcol = (int(r * 255), int(g * 255), int(b * 255), int(a * 255))
            x0, y0, x1, y1 = self._geom.direction_2d(vx, vy, vz, dx, dy, dz, length=400.0)
            item = pg.PlotDataItem(
                x=[x0, x1], y=[y0, y1],
                pen=pg.mkPen(color=qcol, width=2),
            )
            self._plot.addItem(item)
            self._pri_items.append(item)

    # ── selected PMT highlight ────────────────────────────────────────────────

    def set_selected_pmt(self, tube_id: int) -> None:
        if self._selected_item is not None:
            self._plot.removeItem(self._selected_item)
            self._selected_item = None
        if tube_id < 0 or self._geom is None:
            return
        x, y = self._geom.pos_2d[tube_id]
        self._selected_item = pg.ScatterPlotItem(
            pos=[[x, y]], size=14,
            symbol="o",
            pen=pg.mkPen(color=self._pal["SELECT"], width=2),
            brush=pg.mkBrush(None),
            pxMode=True,
        )
        self._plot.addItem(self._selected_item)

    # ── full event render ─────────────────────────────────────────────────────

    def set_event(
        self,
        charge: np.ndarray,
        time:   np.ndarray,
        mode:   str = "charge",
    ) -> None:
        if self._scatter is None or self._geom is None:
            return
        values, valid = self._pick(charge, time, mode)
        lo, hi = self._limits(values[valid], mode)
        self._scatter.setBrush(self._make_brushes(values, valid, lo, hi))
        self._sync_cbar(lo, hi, mode)

    # ── time-cursor render (animation) ────────────────────────────────────────

    def set_event_at_time(
        self,
        charge: np.ndarray,
        time:   np.ndarray,
        t_cursor: float,
        mode: str = "charge",
        vmin: Optional[float] = None,
        vmax: Optional[float] = None,
    ) -> None:
        if self._scatter is None or self._geom is None:
            return
        values, valid = self._pick(charge, time, mode)
        seen = valid & np.isfinite(time[self._geom.tube_ids]) & (time[self._geom.tube_ids] <= t_cursor)
        raw = (np.array([vmin, vmax]) if vmin is not None and vmax is not None
               else values[seen])
        if mode == "attn" and vmin is not None and vmax is not None:
            # p1 / p99 of the event's attention ratio, fixed for the whole animation
            lo, hi = ((float(attn_log(np.array(vmin))), float(attn_log(np.array(vmax))))
                      if self._log_scale else (0.0, float(vmax)))
        else:
            lo, hi = self._limits(raw, mode)
        self._scatter.setBrush(self._make_brushes_range(values, seen, lo, hi))

    # ── internals ─────────────────────────────────────────────────────────────

    def _pick(
        self, charge: np.ndarray, time: np.ndarray, mode: str
    ) -> tuple[np.ndarray, np.ndarray]:
        ids = self._geom.tube_ids
        self._mode = mode
        if mode == "attn":                       # `charge` carries the attention ratio
            v     = charge[ids].astype(np.float32)
            valid = v > 0
        elif mode in FQ_MODES:                   # fiTQun map: every PMT fiTQun considers
            v     = charge[ids].astype(np.float32)
            valid = np.isfinite(v)
        elif mode == "charge":
            v     = charge[ids].astype(np.float32)
            valid = v > 0
        else:
            v     = time[ids].astype(np.float32)
            valid = np.isfinite(v) & (charge[ids] > 0)
        return v, valid

    def _log(self, v: np.ndarray) -> np.ndarray:
        if self._mode == "attn":
            return attn_log(v) if self._log_scale else v
        if self._mode in FQ_MODES:
            return fq_transform(v, self._mode, self._log_scale)
        return np.log1p(np.maximum(v, 0.0)) if self._log_scale else v

    def _limits(self, raw: np.ndarray, mode: str) -> tuple[float, float]:
        if mode == "attn":
            return attn_limits(raw, self._log_scale)
        if mode in FQ_MODES:
            return fq_limits(raw, mode, self._log_scale)
        fixed = self._charge_max if mode == "charge" else None
        return color_limits(raw, fixed, self._log_scale)

    def _cbar_label(self, mode: str) -> str:
        if mode == "attn":
            base = "CLS attention / uniform"
            return f"log10({base})" if self._log_scale else base
        if mode in FQ_MODES:
            base = FQ_LABELS[mode]
            if not self._log_scale:
                return base
            return f"log10({base})" if mode in ("fqmu", "fqfish") else f"sign·log10(1+|{base}|)"
        base = "Charge (p.e.)" if mode == "charge" else "Time (ns)"
        return f"log(1+{base})" if self._log_scale else base

    def _make_brushes(
        self, values: np.ndarray, valid: np.ndarray, lo: float, hi: float,
        unlit: Optional[QBrush] = None,
    ) -> list[QBrush]:
        """One brush per PMT; (lo, hi) are in displayed space, values outside are clipped."""
        out = [unlit or self._nohit_brush] * values.size
        if not valid.any():
            return out
        norm   = np.clip((self._log(values[valid]) - lo) / (hi - lo), 0.0, 1.0)
        colors = self._cmap().map(norm, mode="qcolor")
        for k, i in enumerate(np.nonzero(valid)[0]):
            out[i] = QBrush(colors[k])
        return out

    def _make_brushes_range(
        self, values: np.ndarray, seen: np.ndarray, lo: float, hi: float
    ) -> list[QBrush]:
        return self._make_brushes(values, seen, lo, hi, unlit=self._grey_brush)

    def _cmap(self, mode: Optional[str] = None):
        return _CMAP_DIV if (mode or self._mode) == "fqdnll" else colormap(self._cmap_name)

    def _sync_cbar(self, lo: float, hi: float, mode: str) -> None:
        key   = (mode, self._log_scale, self._cmap_name)
        label = self._cbar_label(mode)
        if self._cbar is None or self._cbar_key != key:
            if self._cbar is not None:
                self.removeItem(self._cbar)
            if self._compact:
                self._cbar = pg.ColorBarItem(
                    values=(lo, hi), colorMap=self._cmap(mode), interactive=False, width=10,
                    label=label, orientation="horizontal",
                )
                self.addItem(self._cbar, row=1, col=0)
            else:
                self._cbar = pg.ColorBarItem(
                    values=(lo, hi), colorMap=self._cmap(mode),
                    interactive=False, width=18, label=label,
                )
                self.addItem(self._cbar, row=0, col=1)
            self._cbar.axis.enableAutoSIPrefix(False)   # no "(x0.001)" on log10 ratios
            self._style_axes(*self._cbar_axes())
            self._cbar_key = key
        else:
            self._cbar.setLevels((lo, hi))
