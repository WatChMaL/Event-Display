"""
pyqtgraph OpenGL 3D event display widget.

- GLScatterPlotItem for all PMTs; colours updated in-place on each render.
- Cylinder wireframe (top + bottom rings + vertical lines) drawn once.
- Vertex orange sphere + cyan direction arrow as separate items.
- Log scale, charge/time modes, time-cursor animation all supported.
- PMT click is not supported in GL mode (no pick signals).
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pyqtgraph as pg
import pyqtgraph.opengl as gl

from .geometry import SKGeometry
from .theme import _DARK, pdg_color

_CMAP = pg.colormap.get("viridis")

# RGBA float (0-1) constants
_DIM_COLOR  = np.array([0.11, 0.11, 0.14, 0.40], dtype=np.float32)  # dim non-hit
_GREY_COLOR = np.array([0.24, 0.24, 0.28, 0.24], dtype=np.float32)  # animation unseen


def _build_cylinder_wireframe(radius: float, z_min: float, z_max: float,
                               n_seg: int = 64) -> list[gl.GLLinePlotItem]:
    """Return GLLinePlotItems for top ring, bottom ring, and vertical staves."""
    theta = np.linspace(0, 2 * np.pi, n_seg + 1)
    xs = radius * np.cos(theta)
    ys = radius * np.sin(theta)

    col = (0.42, 0.42, 0.52, 0.55)

    top = gl.GLLinePlotItem(
        pos=np.column_stack([xs, ys, np.full(n_seg + 1, z_max)]),
        color=col, width=1, antialias=True, mode="line_strip",
    )
    bot = gl.GLLinePlotItem(
        pos=np.column_stack([xs, ys, np.full(n_seg + 1, z_min)]),
        color=col, width=1, antialias=True, mode="line_strip",
    )
    # 8 vertical staves
    staves = []
    for i in range(0, n_seg, n_seg // 8):
        pts = np.array([[xs[i], ys[i], z_min], [xs[i], ys[i], z_max]])
        staves.append(gl.GLLinePlotItem(pos=pts, color=col, width=1, antialias=True))
    return [top, bot] + staves


class EventDisplay3DWidget(gl.GLViewWidget):

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setBackgroundColor(pg.mkColor(_DARK["BG"]))

        self._scatter:      Optional[gl.GLScatterPlotItem] = None
        self._vertex_item:  Optional[gl.GLScatterPlotItem] = None
        self._dir_item:     Optional[gl.GLLinePlotItem]    = None
        self._nu_item:      Optional[gl.GLLinePlotItem]    = None
        self._pri_items:    list[gl.GLLinePlotItem]        = []
        self._wire:         list[gl.GLLinePlotItem]        = []

        self._geom:      Optional[SKGeometry] = None
        self._log_scale: bool = False

    # ── theme ─────────────────────────────────────────────────────────────────

    def set_theme(self, dark: bool) -> None:
        self.setBackgroundColor(pg.mkColor(_DARK["BG"] if dark else "#f1f5f9"))

    # ── log scale ─────────────────────────────────────────────────────────────

    def set_log_scale(self, on: bool) -> None:
        self._log_scale = on

    # ── geometry setup ────────────────────────────────────────────────────────

    def set_geometry(self, geom: SKGeometry) -> None:
        self._geom = geom

        # Remove old items
        if self._scatter is not None:
            self.removeItem(self._scatter)
        for w in self._wire:
            self.removeItem(w)
        self._wire = []
        if self._vertex_item is not None:
            self.removeItem(self._vertex_item)
            self._vertex_item = None
        if self._dir_item is not None:
            self.removeItem(self._dir_item)
            self._dir_item = None
        if self._nu_item is not None:
            self.removeItem(self._nu_item)
            self._nu_item = None
        for item in self._pri_items:
            self.removeItem(item)
        self._pri_items = []

        # Cylinder wireframe
        for item in _build_cylinder_wireframe(geom.radius, geom.z_min, geom.z_max):
            self.addItem(item)
            self._wire.append(item)

        # Scatter — all valid PMTs, initially dim
        pos = geom.positions[geom.tube_ids].astype(np.float32)
        n   = pos.shape[0]
        color = np.tile(_DIM_COLOR, (n, 1))
        self._scatter = gl.GLScatterPlotItem(pos=pos, color=color, size=4, pxMode=True)
        self.addItem(self._scatter)

        # Camera
        self.setCameraPosition(distance=geom.radius * 3.5, elevation=25, azimuth=45)

    # ── no-op for API parity with 2D widget ──────────────────────────────────

    def set_selected_pmt(self, tube_id: int) -> None:
        pass

    # ── vertex / direction overlay ────────────────────────────────────────────

    def set_vertex(
        self,
        vx: float, vy: float, vz: float,
        dx: float = 0., dy: float = 0., dz: float = 0.,
        show: bool = True,
    ) -> None:
        if self._vertex_item is not None:
            self.removeItem(self._vertex_item)
            self._vertex_item = None
        if self._dir_item is not None:
            self.removeItem(self._dir_item)
            self._dir_item = None
        if not show:
            return

        self._vertex_item = gl.GLScatterPlotItem(
            pos=np.array([[vx, vy, vz]], dtype=np.float32),
            color=np.array([[0.98, 0.57, 0.24, 0.90]], dtype=np.float32),
            size=14, pxMode=True,
        )
        self.addItem(self._vertex_item)

        if np.linalg.norm([dx, dy, dz]) > 1e-6:
            end = np.array([vx + 400 * dx, vy + 400 * dy, vz + 400 * dz], dtype=np.float32)
            pts = np.array([[vx, vy, vz], end], dtype=np.float32)
            self._dir_item = gl.GLLinePlotItem(
                pos=pts,
                color=(0.18, 0.83, 0.75, 0.80),
                width=2, antialias=True,
            )
            self.addItem(self._dir_item)

    def set_neutrino_dir(
        self,
        vx: float, vy: float, vz: float,
        dx: float, dy: float, dz: float,
        show: bool = True,
    ) -> None:
        if self._nu_item is not None:
            self.removeItem(self._nu_item)
            self._nu_item = None
        if not show:
            return
        # Draw from 700 cm upstream to vertex
        start = np.array([vx - 700*dx, vy - 700*dy, vz - 700*dz], dtype=np.float32)
        vtx   = np.array([vx, vy, vz], dtype=np.float32)
        self._nu_item = gl.GLLinePlotItem(
            pos=np.array([start, vtx]),
            color=(0.62, 0.39, 1.0, 0.65),   # violet, semi-transparent
            width=1.5, antialias=True,
        )
        self.addItem(self._nu_item)

    def set_primaries(
        self,
        primaries: list,
        vertex: np.ndarray,
        show: bool = True,
    ) -> None:
        for item in self._pri_items:
            self.removeItem(item)
        self._pri_items = []
        if not show or not primaries:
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
            end = np.array([vx + 400*dx, vy + 400*dy, vz + 400*dz], dtype=np.float32)
            pts = np.array([[vx, vy, vz], end], dtype=np.float32)
            item = gl.GLLinePlotItem(
                pos=pts,
                color=pdg_color(p["pdg"]),
                width=2, antialias=True,
            )
            self.addItem(item)
            self._pri_items.append(item)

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
        self._scatter.setData(color=self._make_rgba(values, valid))

    # ── time-cursor render (animation) ────────────────────────────────────────

    def set_event_at_time(
        self,
        charge:   np.ndarray,
        time:     np.ndarray,
        t_cursor: float,
        mode:     str = "charge",
        vmin:     Optional[float] = None,
        vmax:     Optional[float] = None,
    ) -> None:
        if self._scatter is None or self._geom is None:
            return
        values, valid = self._pick(charge, time, mode)
        ids = self._geom.tube_ids
        seen = valid & np.isfinite(time[ids]) & (time[ids] <= t_cursor)
        self._scatter.setData(color=self._make_rgba_range(values, seen, vmin, vmax))

    # ── internals ─────────────────────────────────────────────────────────────

    def _pick(self, charge: np.ndarray, time: np.ndarray, mode: str):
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

    def _make_rgba(self, values: np.ndarray, valid: np.ndarray) -> np.ndarray:
        n   = values.size
        out = np.tile(_DIM_COLOR, (n, 1))
        if not valid.any():
            return out
        v    = self._log(values[valid])
        vmin, vmax = float(v.min()), float(v.max())
        if vmax <= vmin:
            vmax = vmin + 1e-6
        norm   = (v - vmin) / (vmax - vmin)
        colors = _CMAP.map(norm, mode="float")   # (k, 4) float64
        out[valid] = colors.astype(np.float32)
        return out

    def _make_rgba_range(
        self,
        values: np.ndarray,
        seen:   np.ndarray,
        vmin:   Optional[float],
        vmax:   Optional[float],
    ) -> np.ndarray:
        n   = values.size
        out = np.tile(_GREY_COLOR, (n, 1))
        if not seen.any():
            return out
        v  = self._log(values[seen])
        lo = self._log_s(vmin) if vmin is not None else float(v.min())
        hi = self._log_s(vmax) if vmax is not None else float(v.max())
        if hi <= lo:
            hi = lo + 1e-6
        norm   = np.clip((v - lo) / (hi - lo), 0.0, 1.0)
        colors = _CMAP.map(norm, mode="float")
        out[seen] = colors.astype(np.float32)
        return out
