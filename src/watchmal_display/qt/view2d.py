"""
2D view of one event: the unrolled cylinder (barrel rectangle + cap disks) or the CNN image grid,
drawn by :class:`~watchmal_display.qt.pmt_layer.PmtLayer` (an image on the CNN grid, a scatter
plot on the unrolled cylinder).

- ``draw(drawn)`` colours the PMTs from a :class:`~watchmal_display.scale.Drawn`; ``seen``
  (animation) greys the PMTs not lit yet.
- Clicking a PMT emits ``pmtClicked(row)``, clicking elsewhere ``pmtClicked(-1)``; a double click
  emits ``doubleClicked``.
- ``compact=True`` (free panels): short title on top, horizontal colour bar, no axes.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt, pyqtSignal

from ..geometry import Geometry
from ..overlay import Overlay
from ..scale import Drawn
from .pmt_layer import PmtLayer, marker_item, overlay_items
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
        self._layer = PmtLayer(self._plot)
        self._geom: Optional[Geometry] = None
        self._projection = "unrolled"
        self._cbar: Optional[pg.ColorBarItem] = None
        self._cbar_key: Optional[tuple] = None
        self._ov_items: list = []
        self._selected = None
        self._selected_row = -1
        self._overlay: Optional[Overlay] = None
        self._last: Optional[tuple] = None          # (drawn, seen) for re-colouring
        self._dark = True
        self._show_unhit = True
        self._axes = True
        self._cmap_name = "viridis"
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
        self.setBackground(pg.mkColor(pal(dark)["BG"]))
        self._layer.set_theme(dark)
        self._style_axes()
        self.set_title(self._title_text)
        self._repaint()
        self.set_overlay(self._overlay)
        self.set_selected_pmt(self._selected_row)

    def set_colormap(self, name: str) -> None:
        self._cmap_name = name
        self._cbar_key = None
        self._repaint()
        if self._last is not None:
            self._sync_cbar(self._last[0])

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
        for it in self._ov_items:
            self._plot.removeItem(it)
        if self._selected is not None:
            self._plot.removeItem(self._selected)
        self._ov_items, self._selected = [], None
        self._layer.set_geometry(geom, projection, self._dark)
        if projection == "unrolled":
            self._plot.setLabel("bottom", "unrolled φ·R  (cm)")
            self._plot.setLabel("left", "z  (cm)")
        else:
            self._plot.setLabel("bottom", "CNN image column")
            self._plot.setLabel("left", "CNN image row")
        self.fit()
        self.set_axes_visible(self._axes)
        self._style_axes()
        self.set_overlay(self._overlay)
        self._repaint()

    # ── drawing ───────────────────────────────────────────────────────────────

    def draw(self, drawn: Drawn, seen: Optional[np.ndarray] = None) -> None:
        """Colour the PMTs; ``seen`` (animation) = mask of the PMTs lit so far."""
        self._last = (drawn, seen)
        self._repaint()
        self._sync_cbar(drawn)

    def _repaint(self) -> None:
        drawn, seen = self._last if self._last is not None else (None, None)
        self._layer.paint(drawn, seen, self._cmap_name, self._dark, self._show_unhit)

    def _sync_cbar(self, drawn: Drawn) -> None:
        key = (drawn.label, drawn.diverging, self._cmap_name)
        if self._cbar is None or self._cbar_key != key:
            if self._cbar is not None:
                self.removeItem(self._cbar)
            kw = dict(values=(drawn.lo, drawn.hi),
                      colorMap=colormap(DIVERGING if drawn.diverging else self._cmap_name),
                      interactive=False, label=drawn.label)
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
        """Vertex star and arrows (unrolled only). None clears."""
        for it in self._ov_items:
            self._plot.removeItem(it)
        self._overlay = overlay
        self._ov_items = (overlay_items(self._geom, self._projection, overlay, self._dark)
                          if self._geom is not None else [])
        for it in self._ov_items:
            self._plot.addItem(it)

    def set_selected_pmt(self, row: int) -> None:
        if self._selected is not None:
            self._plot.removeItem(self._selected)
            self._selected = None
        self._selected_row = row
        if row < 0 or self._geom is None:
            return
        self._selected = marker_item(self._geom, self._projection, row, self._dark)
        self._plot.addItem(self._selected)

    # ── mouse ─────────────────────────────────────────────────────────────────

    def _on_scene_clicked(self, ev) -> None:
        if ev.button() != Qt.MouseButton.LeftButton:
            return
        if ev.double():
            self.doubleClicked.emit()
            return
        self.pmtClicked.emit(self._layer.row_at(ev.scenePos()))
