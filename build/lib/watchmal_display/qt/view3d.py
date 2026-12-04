"""
3D view (pyqtgraph OpenGL): every PMT at its position, a cylinder wireframe sized from the
geometry, and the overlays (vertex, arrows). Same ``draw`` / ``set_overlay`` API as the 2D view;
no PMT picking in GL.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pyqtgraph as pg
import pyqtgraph.opengl as gl
from PyQt6.QtCore import pyqtSignal

from .. import particles
from ..geometry import Geometry
from ..overlay import Overlay
from ..scale import Drawn
from .theme import DIVERGING, colormap, pal


def _wireframe(radius: float, z_min: float, z_max: float, col: tuple, n_seg: int = 64) -> list:
    theta = np.linspace(0, 2 * np.pi, n_seg + 1)
    xs, ys = radius * np.cos(theta), radius * np.sin(theta)
    rings = [gl.GLLinePlotItem(pos=np.column_stack([xs, ys, np.full(n_seg + 1, z)]), color=col,
                               width=1, antialias=True, mode="line_strip") for z in (z_min, z_max)]
    staves = [gl.GLLinePlotItem(pos=np.array([[xs[i], ys[i], z_min], [xs[i], ys[i], z_max]]),
                                color=col, width=1, antialias=True)
              for i in range(0, n_seg, n_seg // 8)]
    return rings + staves


class View3D(gl.GLViewWidget):

    pmtClicked = pyqtSignal(int)     # API parity with View2D; never emitted

    def __init__(self, parent=None):
        super().__init__(parent)
        self._geom: Optional[Geometry] = None
        self._scatter: Optional[gl.GLScatterPlotItem] = None
        self._wire: list = []
        self._ov_items: list = []
        self._overlay: Optional[Overlay] = None
        self._last: Optional[tuple] = None
        self._dark = True
        self._show_unhit = True
        self._cmap_name = "viridis"
        self.setBackgroundColor(pg.mkColor(pal(True)["BG"]))

    def set_theme(self, dark: bool) -> None:
        self._dark = dark
        p = pal(dark)
        self.setBackgroundColor(pg.mkColor(p["BG"]))
        for w in self._wire:
            w.setData(color=p["WIRE"])
        if self._scatter is not None:
            self._scatter.setGLOptions(p["GL_BLEND"])
        self.set_overlay(self._overlay)
        self._repaint()

    def set_colormap(self, name: str) -> None:
        self._cmap_name = name
        self._repaint()

    def set_unhit_visible(self, on: bool) -> None:
        self._show_unhit = on
        self._repaint()

    def set_geometry(self, geom: Geometry, projection: str = "unrolled") -> None:
        self._geom = geom
        for it in [self._scatter, *self._wire]:
            if it is not None:
                self.removeItem(it)
        p = pal(self._dark)
        self._wire = _wireframe(geom.radius, geom.z_min, geom.z_max, p["WIRE"])
        for it in self._wire:
            self.addItem(it)
        pos = geom.positions[geom.tube_ids].astype(np.float32)
        self._scatter = gl.GLScatterPlotItem(pos=pos, color=self._unlit(pos.shape[0]), size=4,
                                             pxMode=True, glOptions=p["GL_BLEND"])
        self.addItem(self._scatter)
        self.setCameraPosition(distance=geom.radius * 3.5, elevation=25, azimuth=45)
        self.set_overlay(self._overlay)
        self._repaint()

    def _unlit(self, n: int, unseen: bool = False) -> np.ndarray:
        rgba = np.array(pal(self._dark)["GREY3D" if unseen else "DIM3D"], dtype=np.float32)
        if not self._show_unhit:
            rgba[3] = 0.0
        return np.tile(rgba, (n, 1))

    def draw(self, drawn: Drawn, seen: Optional[np.ndarray] = None) -> None:
        self._last = (drawn, seen)
        self._repaint()

    def _repaint(self) -> None:
        if self._scatter is None or self._last is None:
            return
        drawn, seen = self._last
        lit = np.isfinite(drawn.norm)
        if seen is not None:
            lit &= seen
        out = self._unlit(drawn.norm.size, unseen=seen is not None)
        if lit.any():
            cmap = colormap(DIVERGING if drawn.diverging else self._cmap_name)
            out[lit] = cmap.map(drawn.norm[lit], mode="float").astype(np.float32)
        self._scatter.setData(color=out)

    def set_overlay(self, overlay: Optional[Overlay]) -> None:
        for it in self._ov_items:
            self.removeItem(it)
        self._ov_items = []
        self._overlay = overlay
        if overlay is None:
            return
        p = pal(self._dark)
        for a in overlay.arrows:
            if a.kind == "primary":
                col = particles.color(a.pdg, self._dark)
            elif a.kind == "neutrino":
                col = (*(c / 255 for c in p["NEUTRINO"]), 0.65)
            else:
                col = (*(c / 255 for c in p["DIRECTION"]), 0.85)
            item = gl.GLLinePlotItem(pos=np.array([a.start, a.end], dtype=np.float32), color=col,
                                     width=2, antialias=True)
            self.addItem(item)
            self._ov_items.append(item)
        if overlay.vertex is not None:
            star = gl.GLScatterPlotItem(pos=np.array([overlay.vertex], dtype=np.float32),
                                        color=np.array([[*(c / 255 for c in p["VERTEX"]), 0.9]],
                                                       dtype=np.float32),
                                        size=14, pxMode=True, glOptions=p["GL_BLEND"])
            self.addItem(star)
            self._ov_items.append(star)

    def set_selected_pmt(self, row: int) -> None:   # no picking in GL
        pass
