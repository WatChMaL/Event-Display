"""
The PMTs of one 2D plot, drawn and picked the same way by the single view and the ring panels.

* ``cnn`` projection: **one RGBA image on the CNN pixel grid** (``pg.ImageItem``), as the
  original multi-ring display did. Pixel-exact (no overlapping markers, so no smearing at any
  zoom) and cheap: one ``setImage`` per redraw.
* ``unrolled`` projection: a ``ScatterPlotItem`` at the PMT positions (they lie on no grid),
  coloured from a 256-entry table of brushes reused across PMTs, instead of one new brush per
  PMT and redraw.

Picking does not go through the item: :meth:`PmtLayer.row_at` maps a scene position to the
pixel (cnn) or to the nearest PMT within its drawn radius (unrolled).
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QBrush, QColor, QPen

from .. import particles
from ..geometry import Geometry
from ..overlay import Overlay
from ..scale import Drawn
from .theme import DIVERGING, colormap, pal

N_LUT = 256


def lut(cmap_name: str, diverging: bool = False) -> np.ndarray:
    """(N_LUT, 4) uint8 RGBA table of a colour map."""
    cm = colormap(DIVERGING if diverging else cmap_name)
    return cm.getLookupTable(0.0, 1.0, N_LUT, alpha=True).astype(np.uint8)


def lut_index(norm: np.ndarray) -> np.ndarray:
    return np.clip((norm * (N_LUT - 1)).round().astype(np.int64), 0, N_LUT - 1)


class PmtLayer:
    def __init__(self, plot: pg.PlotItem) -> None:
        self.plot = plot
        self.geom: Optional[Geometry] = None
        self.projection = "unrolled"
        self._items: list = []
        self._image: Optional[pg.ImageItem] = None
        self._scatter: Optional[pg.ScatterPlotItem] = None
        self._brush_cache: dict = {}

    @property
    def is_image(self) -> bool:
        return self.projection == "cnn"

    def set_geometry(self, geom: Geometry, projection: str, dark: bool) -> None:
        for it in self._items:
            self.plot.removeItem(it)
        self._items, self._image, self._scatter = [], None, None
        self.geom, self.projection = geom, projection
        if projection == "cnn":
            col_row = np.floor(geom.image_pos[geom.tube_ids]).astype(np.int64)
            self._col, self._row = col_row[:, 0], col_row[:, 1]
            self._shape = geom.image_shape
            self._pixel_row = np.full(self._shape, -1, dtype=np.int64)   # image pixel -> geometry row
            self._pixel_row[self._row, self._col] = geom.tube_ids
            self._image = pg.ImageItem(axisOrder="row-major")
            self.plot.addItem(self._image)
            self._items.append(self._image)
        else:
            p = pal(dark)
            bx, by, bw, bh = geom.barrel_rect()
            outline = [pg.QtWidgets.QGraphicsRectItem(bx, by, bw, bh)]
            outline += [pg.QtWidgets.QGraphicsEllipseItem(cx - r, cy - r, 2 * r, 2 * r)
                        for cx, cy, r in geom.cap_circles()]
            for it in outline:
                it.setPen(QPen(QColor(*p["DET_EDGE"]), 0))
                it.setBrush(QBrush(QColor(*p["DET_FILL"])))
                self.plot.addItem(it)
            self._outline = outline
            self._xy = geom.positions_2d("unrolled")[geom.tube_ids]
            self._scatter = pg.ScatterPlotItem(pos=self._xy, size=5, symbol="o", pen=None, pxMode=True)
            self.plot.addItem(self._scatter)
            self._items += outline + [self._scatter]

    def set_theme(self, dark: bool) -> None:
        if self._scatter is not None:
            p = pal(dark)
            for it in self._outline:
                it.setPen(QPen(QColor(*p["DET_EDGE"]), 0))
                it.setBrush(QBrush(QColor(*p["DET_FILL"])))

    def paint(self, drawn: Optional[Drawn], seen: Optional[np.ndarray], cmap_name: str,
              dark: bool, show_unhit: bool) -> None:
        """Colour the PMTs: colour map on the drawn ones, the theme's 'no hit' colour on the
        others (hidden when ``show_unhit`` is off). ``seen`` (animation) = PMTs lit so far."""
        if self.geom is None:
            return
        unlit = tuple(pal(dark)["UNSEEN" if seen is not None else "NOHIT"])
        unlit = unlit if show_unhit else (0, 0, 0, 0)
        if drawn is None:
            idx, codes, table = np.array([], np.int64), np.array([], np.int64), None
        else:
            lit = np.isfinite(drawn.norm)
            if seen is not None:
                lit &= seen
            idx = np.flatnonzero(lit)
            codes = lut_index(drawn.norm[idx])
            table = lut(cmap_name, drawn.diverging)
        if self._image is not None:
            rgba = np.zeros(self._shape + (4,), dtype=np.uint8)
            rgba[self._row, self._col] = unlit
            if idx.size:
                rgba[self._row[idx], self._col[idx]] = table[codes]
            self._image.setImage(rgba, levels=(0, 255), autoLevels=False)
            return
        unlit_brush = QBrush(QColor(*unlit))
        brushes = np.empty(self._xy.shape[0], dtype=object)
        brushes[:] = unlit_brush
        if idx.size:
            key = (cmap_name, drawn.diverging)
            if key not in self._brush_cache:
                self._brush_cache[key] = np.array([QBrush(QColor(*c)) for c in table], dtype=object)
            brushes[idx] = self._brush_cache[key][codes]
        self._scatter.setBrush(brushes.tolist())

    def row_at(self, scene_pos) -> int:
        """Geometry row of the PMT under a scene position, or -1."""
        if self.geom is None or not self.plot.vb.sceneBoundingRect().contains(scene_pos):
            return -1
        p = self.plot.vb.mapSceneToView(scene_pos)
        if self._image is not None:
            r, c = int(np.floor(p.y())), int(np.floor(p.x()))
            if 0 <= r < self._shape[0] and 0 <= c < self._shape[1]:
                return int(self._pixel_row[r, c])
            return -1
        d2 = (self._xy[:, 0] - p.x()) ** 2 + (self._xy[:, 1] - p.y()) ** 2
        i = int(np.argmin(d2))
        # accept within ~4 screen pixels of the marker centre, or the sensor radius
        px = self.plot.vb.viewPixelSize()
        tol = max(4 * max(px), self.geom.sensor_radius)
        return int(self.geom.tube_ids[i]) if d2[i] <= tol ** 2 else -1


def overlay_items(geom: Geometry, projection: str, overlay: Optional[Overlay], dark: bool) -> list:
    """Vertex star and direction arrows projected on the barrel (unrolled only: the CNN image
    has no geometric axis to draw them on)."""
    if overlay is None or projection != "unrolled":
        return []
    p = pal(dark)
    items = []
    for a in overlay.arrows:
        x0, y0, x1, y1 = geom.direction_2d(*a.start, *a.direction, length=a.length)
        if a.kind == "primary":
            pen = pg.mkPen(color=particles.color_hex(a.pdg, dark), width=2)
        elif a.kind == "neutrino":
            pen = pg.mkPen(color=(*p["NEUTRINO"], 170), width=1.5, style=Qt.PenStyle.DashLine)
        else:
            pen = pg.mkPen(color=(*p["DIRECTION"], 220), width=2)
        items.append(pg.PlotDataItem(x=[x0, x1], y=[y0, y1], pen=pen))
    if overlay.vertex is not None:
        xv, yv = geom.vertex_2d(*overlay.vertex)
        items.append(pg.ScatterPlotItem(pos=[[xv, yv]], size=14, symbol="star", pxMode=True,
                                        pen=pg.mkPen(color=(*p["VERTEX"], 230), width=1),
                                        brush=pg.mkBrush(color=(*p["VERTEX"], 180))))
    return items


def marker_item(geom: Geometry, projection: str, row: int, dark: bool):
    x, y = geom.positions_2d(projection)[row]
    return pg.ScatterPlotItem(pos=[[x, y]], size=14, symbol="o", pxMode=True,
                              pen=pg.mkPen(color=pal(dark)["SELECT"], width=2), brush=pg.mkBrush(None))
