"""
2D view: every PMT as one point of a ScatterPlotItem, on the unrolled cylinder (barrel
rectangle + cap disks) or on the CNN image grid.

- ``draw(drawn)`` colours the PMTs from a :class:`~watchmal_display.scale.Drawn`; ``seen``
  (animation) greys the PMTs not lit yet.
- Clicking a PMT emits ``pmtClicked(row)``, clicking the background ``pmtClicked(-1)``; a
  double click emits ``doubleClicked``.
- ``compact=True`` (panel grids): short title on top, horizontal colour bar, no axes labels.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QBrush, QColor, QPen

from .. import particles
from ..geometry import Geometry
from ..overlay import Overlay
from ..scale import Drawn
from .theme import DIVERGING, colormap, pal

pg.setConfigOptions(antialias=True, background="k", foreground="w")


class View2D(pg.GraphicsLayoutWidget):

    pmtClicked = pyqtSignal(int)
    doubleClicked = pyqtSignal()

    def __init__(self, parent=None, compact: bool = False):
        super().__init__(parent)
        self._compact = compact
        self._title = self.addLabel("", row=0, col=0, size="10pt") if compact else None
        self._title_text = ""
        self._plot: pg.PlotItem = self.addPlot(row=2 if compact else 0, col=0)
        self._plot.setAspectLocked(True)
        self._plot.setMenuEnabled(False)
        self._plot.hideButtons()
        self._geom: Optional[Geometry] = None
        self._projection = "unrolled"
        self._scatter: Optional[pg.ScatterPlotItem] = None
        self._cbar: Optional[pg.ColorBarItem] = None
        self._cbar_key: Optional[tuple] = None
        self._det_items: list = []
        self._ov_items: list = []
        self._selected: Optional[pg.ScatterPlotItem] = None
        self._overlay: Optional[Overlay] = None
        self._last: Optional[tuple] = None          # (drawn, seen) for re-colouring
        self._dark = True
        self._show_unhit = True
        self._axes = True
        self._cmap_name = "viridis"
        self._scatter_hit = False
        self.user_zoomed = False                    # until the user zooms, every resize re-fits
        self._plot.getViewBox().sigRangeChangedManually.connect(self._on_manual_range)
        self.scene().sigMouseClicked.connect(self._on_scene_clicked)

    def _on_manual_range(self, *_):
        self.user_zoomed = True

    def fit(self) -> None:
        """Frame the whole detector (and forget any user zoom)."""
        self.user_zoomed = False
        if self._geom is not None:
            x0, x1, y0, y1 = self._geom.plot_bounds(self._projection)
            self._plot.setRange(xRange=(x0, x1), yRange=(y0, y1), padding=0.01)

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        if not getattr(self, "user_zoomed", True):     # called by the base __init__ already
            self.fit()

    @property
    def view_box(self):
        return self._plot.vb

    # ── settings ──────────────────────────────────────────────────────────────

    def set_theme(self, dark: bool) -> None:
        self._dark = dark
        p = pal(dark)
        self.setBackground(pg.mkColor(p["BG"]))
        for item in self._det_items:
            item.setPen(QPen(QColor(*p["DET_EDGE"]), 0))
            item.setBrush(QBrush(QColor(*p["DET_FILL"])))
        self._style_axes()
        self.set_title(self._title_text)
        self._repaint()

    def set_colormap(self, name: str) -> None:
        self._cmap_name = name
        self._cbar_key = None
        self._repaint()

    def set_unhit_visible(self, on: bool) -> None:
        self._show_unhit = on
        self._repaint()

    def set_axes_visible(self, on: bool) -> None:
        self._axes = on
        show = on and not self._compact
        self._plot.showAxis("bottom", show)
        self._plot.showAxis("left", show)

    def set_title(self, text: str) -> None:
        self._title_text = text
        if self._title is not None:
            self._title.setText(text, size="10pt", color=pal(self._dark)["TITLE"])

    def set_geometry(self, geom: Geometry, projection: str = "unrolled") -> None:
        self._geom, self._projection = geom, projection
        self._plot.clear()
        self._cbar_key = None
        self._det_items, self._ov_items, self._selected = [], [], None
        p = pal(self._dark)
        if projection == "unrolled":
            bx, by, bw, bh = geom.barrel_rect()
            items = [pg.QtWidgets.QGraphicsRectItem(bx, by, bw, bh)]
            items += [pg.QtWidgets.QGraphicsEllipseItem(cx - r, cy - r, 2 * r, 2 * r)
                      for cx, cy, r in geom.cap_circles()]
            for it in items:
                it.setPen(QPen(QColor(*p["DET_EDGE"]), 0))
                it.setBrush(QBrush(QColor(*p["DET_FILL"])))
                self._plot.addItem(it)
            self._det_items = items
            self._plot.setLabel("bottom", "unrolled φ·R  (cm)")
            self._plot.setLabel("left", "z  (cm)")
        else:
            self._plot.setLabel("bottom", "CNN image column")
            self._plot.setLabel("left", "− row")
        self._scatter = pg.ScatterPlotItem(
            pos=geom.positions_2d(projection)[geom.tube_ids],
            size=5 if projection == "unrolled" else 7, symbol="o" if projection == "unrolled" else "s",
            pen=None, brush=self._unlit_brush(), pxMode=True, data=geom.tube_ids)
        self._scatter.sigClicked.connect(self._on_scatter_clicked)
        self._plot.addItem(self._scatter)
        self.fit()
        self.set_axes_visible(self._axes)
        self._style_axes()
        if self._overlay is not None:
            self.set_overlay(self._overlay)
        self._repaint()

    # ── drawing ───────────────────────────────────────────────────────────────

    def draw(self, drawn: Drawn, seen: Optional[np.ndarray] = None) -> None:
        """Colour the PMTs; ``seen`` (animation) = mask of the PMTs lit so far."""
        self._last = (drawn, seen)
        self._repaint()
        self._sync_cbar(drawn)

    def _cmap(self, drawn: Drawn):
        return colormap(DIVERGING if drawn.diverging else self._cmap_name)

    def _unlit_brush(self, unseen: bool = False) -> QBrush:
        rgba = pal(self._dark)["UNSEEN" if unseen else "NOHIT"]
        return QBrush(QColor(*(rgba if self._show_unhit else (0, 0, 0, 0))))

    def _repaint(self) -> None:
        if self._scatter is None:
            return
        if self._last is None:
            self._scatter.setBrush(self._unlit_brush())
            return
        drawn, seen = self._last
        lit = np.isfinite(drawn.norm)
        if seen is not None:
            lit &= seen
        unlit = self._unlit_brush(unseen=seen is not None)
        brushes = [unlit] * drawn.norm.size
        idx = np.flatnonzero(lit)
        if idx.size:
            for i, c in zip(idx, self._cmap(drawn).map(drawn.norm[idx], mode="qcolor")):
                brushes[i] = QBrush(c)
        self._scatter.setBrush(brushes)

    def _sync_cbar(self, drawn: Drawn) -> None:
        key = (drawn.label, drawn.diverging, self._cmap_name)
        if self._cbar is None or self._cbar_key != key:
            if self._cbar is not None:
                self.removeItem(self._cbar)
            kw = dict(values=(drawn.lo, drawn.hi), colorMap=self._cmap(drawn), interactive=False,
                      label=drawn.label)
            if self._compact:
                self._cbar = pg.ColorBarItem(width=10, orientation="horizontal", **kw)
                self.addItem(self._cbar, row=1, col=0)
            else:
                self._cbar = pg.ColorBarItem(width=18, **kw)
                self.addItem(self._cbar, row=0, col=1)
            self._cbar.axis.enableAutoSIPrefix(False)
            self._cbar_key = key
            self._style_axes()
        else:
            self._cbar.setLevels((drawn.lo, drawn.hi))

    def _style_axes(self) -> None:
        col = pg.mkColor(pal(self._dark)["AXIS"])
        axes = [self._plot.getAxis(n) for n in ("bottom", "left")]
        if self._cbar is not None:
            axes += [self._cbar.getAxis(n) for n in ("left", "right", "top", "bottom")]
        for ax in axes:
            ax.setPen(col)
            ax.setTextPen(col)

    # ── overlays ──────────────────────────────────────────────────────────────

    def set_overlay(self, overlay: Optional[Overlay]) -> None:
        """Vertex star and arrows, projected on the barrel. None clears; not drawn on the CNN
        image (it has no geometric meaning there)."""
        for it in self._ov_items:
            self._plot.removeItem(it)
        self._ov_items = []
        self._overlay = overlay
        if overlay is None or self._geom is None or self._projection != "unrolled":
            return
        p = pal(self._dark)
        for a in overlay.arrows:
            x0, y0, x1, y1 = self._geom.direction_2d(*a.start, *a.direction, length=a.length)
            if a.kind == "primary":
                pen = pg.mkPen(color=particles.color_hex(a.pdg, self._dark), width=2)
            elif a.kind == "neutrino":
                pen = pg.mkPen(color=(*p["NEUTRINO"], 170), width=1.5, style=Qt.PenStyle.DashLine)
            else:
                pen = pg.mkPen(color=(*p["DIRECTION"], 220), width=2)
            item = pg.PlotDataItem(x=[x0, x1], y=[y0, y1], pen=pen)
            self._plot.addItem(item)
            self._ov_items.append(item)
        if overlay.vertex is not None:
            xv, yv = self._geom.vertex_2d(*overlay.vertex)
            star = pg.ScatterPlotItem(pos=[[xv, yv]], size=14, symbol="star", pxMode=True,
                                      pen=pg.mkPen(color=(*p["VERTEX"], 230), width=1),
                                      brush=pg.mkBrush(color=(*p["VERTEX"], 180)))
            self._plot.addItem(star)
            self._ov_items.append(star)

    def set_selected_pmt(self, row: int) -> None:
        if self._selected is not None:
            self._plot.removeItem(self._selected)
            self._selected = None
        if row < 0 or self._geom is None:
            return
        x, y = self._geom.positions_2d(self._projection)[row]
        self._selected = pg.ScatterPlotItem(pos=[[x, y]], size=14, symbol="o", pxMode=True,
                                            pen=pg.mkPen(color=pal(self._dark)["SELECT"], width=2),
                                            brush=pg.mkBrush(None))
        self._plot.addItem(self._selected)

    # ── mouse ─────────────────────────────────────────────────────────────────

    def _on_scatter_clicked(self, _scatter, points, *_) -> None:
        if len(points):
            self._scatter_hit = True
            self.pmtClicked.emit(int(points[0].data()))

    def _on_scene_clicked(self, ev) -> None:
        if ev.button() != Qt.MouseButton.LeftButton:
            return
        if ev.double():
            self.doubleClicked.emit()
            return
        if self._scatter_hit:
            self._scatter_hit = False
            return
        self.pmtClicked.emit(-1)
