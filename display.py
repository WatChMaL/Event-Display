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
from .theme import _DARK, pdg_color

pg.setConfigOptions(antialias=True, useOpenGL=True, background="k", foreground="w")

_NOHIT_BRUSH = QBrush(QColor(28, 28, 36, 100))   # dim for non-hit PMTs
_GREY_BRUSH  = QBrush(QColor(60, 60, 70, 60))    # during animation: not yet hit
_CMAP        = pg.colormap.get("viridis")


class EventDisplayWidget(pg.GraphicsLayoutWidget):

    pmtClicked = pyqtSignal(int)   # tube_id, or -1 for background

    def __init__(self, parent=None):
        super().__init__(parent)
        self._plot: pg.PlotItem = self.addPlot(row=0, col=0)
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
        self._scatter_hit = False   # flag: last click landed on a scatter point

    # ── theme ─────────────────────────────────────────────────────────────────

    def set_theme(self, dark: bool) -> None:
        p = _DARK if dark else dict(BG="#f1f5f9")
        self.setBackground(pg.mkColor(p["BG"]))

    # ── log scale ─────────────────────────────────────────────────────────────

    def set_log_scale(self, on: bool) -> None:
        self._log_scale = on

    # ── geometry setup ────────────────────────────────────────────────────────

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
        rect.setPen(QPen(QColor(110, 110, 130, 160), 0))
        rect.setBrush(QBrush(QColor(18, 18, 26)))
        self._plot.addItem(rect)

        for (cx, cy, cr) in geom.cap_circles():
            disk = pg.QtWidgets.QGraphicsEllipseItem(cx - cr, cy - cr, 2 * cr, 2 * cr)
            disk.setPen(QPen(QColor(110, 110, 130, 160), 0))
            disk.setBrush(QBrush(QColor(18, 18, 26)))
            self._plot.addItem(disk)

        # Scatter — all PMTs, initially dim
        valid_ids = geom.tube_ids
        pos_2d = geom.pos_2d[valid_ids]   # (N, 2)
        self._scatter = pg.ScatterPlotItem(
            pos=pos_2d,
            size=5,
            pen=None,
            brush=_NOHIT_BRUSH,
            pxMode=True,
            data=valid_ids,   # store tube_id in each spot so click handler gets it
        )
        self._scatter.sigClicked.connect(self._on_scatter_clicked)
        self._plot.addItem(self._scatter)
        self._plot.scene().sigMouseClicked.connect(self._on_scene_clicked)

        x0, x1, y0, y1 = geom.plot_bounds()
        self._plot.setRange(xRange=(x0, x1), yRange=(y0, y1), padding=0.01)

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
            pen=pg.mkPen(color=(255, 255, 255, 230), width=2),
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
        self._scatter.setBrush(self._make_brushes(values, valid, grey_invalid=False))
        self._sync_cbar(values, valid, mode)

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
        brushes = self._make_brushes_range(values, seen, vmin, vmax)
        self._scatter.setBrush(brushes)

    # ── internals ─────────────────────────────────────────────────────────────

    def _pick(
        self, charge: np.ndarray, time: np.ndarray, mode: str
    ) -> tuple[np.ndarray, np.ndarray]:
        ids = self._geom.tube_ids
        if mode == "charge":
            v     = charge[ids].astype(np.float32)
            valid = v > 0
        else:
            v     = time[ids].astype(np.float32)
            valid = np.isfinite(v) & (charge[ids] > 0)
        return v, valid

    def _log(self, v: np.ndarray) -> np.ndarray:
        return np.log1p(np.maximum(v, 0.0)) if self._log_scale else v

    def _log_s(self, x: float) -> float:
        return float(np.log1p(max(x, 0.0))) if self._log_scale else float(x)

    def _cbar_label(self, mode: str) -> str:
        base = "Charge (p.e.)" if mode == "charge" else "Time (ns)"
        return f"log(1+{base})" if self._log_scale else base

    def _make_brushes(
        self, values: np.ndarray, valid: np.ndarray, grey_invalid: bool
    ) -> list[QBrush]:
        n   = values.size
        out = [_NOHIT_BRUSH] * n
        if not valid.any():
            return [_GREY_BRUSH] * n if grey_invalid else out
        v    = self._log(values[valid])
        vmin, vmax = float(v.min()), float(v.max())
        if vmax <= vmin:
            vmax = vmin + 1e-6
        norm   = (v - vmin) / (vmax - vmin)
        colors = _CMAP.map(norm, mode="qcolor")
        for k, i in enumerate(np.nonzero(valid)[0]):
            out[i] = QBrush(colors[k])
        if grey_invalid:
            for i in np.nonzero(~valid)[0]:
                out[i] = _GREY_BRUSH
        return out

    def _make_brushes_range(
        self,
        values: np.ndarray,
        seen:   np.ndarray,
        vmin:   Optional[float],
        vmax:   Optional[float],
    ) -> list[QBrush]:
        n   = values.size
        out = [_GREY_BRUSH] * n
        if not seen.any():
            return out
        v  = self._log(values[seen])
        lo = self._log_s(vmin) if vmin is not None else float(v.min())
        hi = self._log_s(vmax) if vmax is not None else float(v.max())
        if hi <= lo:
            hi = lo + 1e-6
        norm   = np.clip((v - lo) / (hi - lo), 0.0, 1.0)
        colors = _CMAP.map(norm, mode="qcolor")
        for k, i in enumerate(np.nonzero(seen)[0]):
            out[i] = QBrush(colors[k])
        return out

    def _sync_cbar(self, values: np.ndarray, valid: np.ndarray, mode: str) -> None:
        if valid.any():
            v = self._log(values[valid])
            lo, hi = float(v.min()), float(v.max())
            if hi <= lo:
                hi = lo + 1e-6
        else:
            lo, hi = 0.0, 1.0

        key   = (mode, self._log_scale)
        label = self._cbar_label(mode)
        if self._cbar is None or self._cbar_key != key:
            if self._cbar is not None:
                self.removeItem(self._cbar)
            self._cbar = pg.ColorBarItem(
                values=(lo, hi), colorMap=_CMAP,
                interactive=False, width=18, label=label,
            )
            self.addItem(self._cbar, row=0, col=1)
            self._cbar_key = key
        else:
            self._cbar.setLevels((lo, hi))
