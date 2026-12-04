"""
The multi-ring panels: one canvas, one plot per sub-event (whole event, true particles, reco
rings), all on ONE colour scale shown by a single colour bar on the right.

Built like the original segmentation display (``analysis/seg_display.py``, WatChMaL fork
PR #15): each panel is a plot of the same ``GraphicsLayoutWidget``, without axes, its PMTs drawn
by :class:`~watchmal_display.qt.pmt_layer.PmtLayer` (one image per panel on the CNN grid).
The free "Panels" mode keeps :class:`~watchmal_display.qt.multi_panel.PanelGrid` (one colour
bar per panel, since each panel may show a different quantity).

Zoom and pan are synchronised on manual changes only, and kept across events.
"""

from __future__ import annotations

from typing import Optional

import pyqtgraph as pg
from PyQt6.QtCore import Qt, pyqtSignal

from ..geometry import Geometry
from ..overlay import Overlay
from ..scale import Drawn
from .pmt_layer import PmtLayer, marker_item, overlay_items
from .theme import DIVERGING, colormap, pal


class RingsView(pg.GraphicsLayoutWidget):

    pmtClicked = pyqtSignal(int)
    panelDoubleClicked = pyqtSignal(int)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._geom: Optional[Geometry] = None
        self._projection = "unrolled"
        self._dark = True
        self._show_unhit = True
        self._cmap_name = "viridis"
        self._plots: list[pg.PlotItem] = []
        self._layers: list[PmtLayer] = []
        self._markers: list = []
        self._panels: list = []
        self._selected_row = -1
        self._zoom: Optional[tuple] = None          # range chosen by the user, kept across events
        self.scene().sigMouseClicked.connect(self._on_click)

    # ── settings ──────────────────────────────────────────────────────────────

    def set_geometry(self, geom: Geometry, projection: str = "unrolled") -> None:
        self._geom, self._projection, self._zoom = geom, projection, None
        self._redraw()

    def set_theme(self, dark: bool) -> None:
        self._dark = dark
        self.setBackground(pg.mkColor(pal(dark)["BG"]))
        self._redraw()

    def set_colormap(self, name: str) -> None:
        self._cmap_name = name
        self._redraw()

    def set_unhit_visible(self, on: bool) -> None:
        self._show_unhit = on
        for layer, (_, _, drawn, _) in zip(self._layers, self._panels):
            layer.paint(drawn, None, self._cmap_name, self._dark, on)

    def set_axes_visible(self, on: bool) -> None:      # panels never show axes
        pass

    def set_selected_pmt(self, row: int) -> None:
        for p, m in zip(self._plots, self._markers):
            if m is not None:
                p.removeItem(m)
        self._selected_row = row
        self._markers = []
        for p in self._plots:
            m = marker_item(self._geom, self._projection, row, self._dark) if row > 0 else None
            if m is not None:
                p.addItem(m)
            self._markers.append(m)

    def fit(self) -> None:
        self._zoom = None
        for p in self._plots:
            self._fit(p)

    # ── content ───────────────────────────────────────────────────────────────

    def show_panels(self, panels: list[tuple[tuple[int, int], str, Drawn, Optional[Overlay]]],
                    selected_row: int = -1) -> None:
        """``panels``: (grid position, title html, drawn, overlay) per panel. Every ``drawn``
        must share the same levels: the colour bar is the first one's."""
        self._panels = list(panels)
        self._selected_row = selected_row
        self._redraw()

    def _redraw(self) -> None:
        self.clear()
        self._plots, self._layers, self._markers = [], [], []
        if self._geom is None or not self._panels:
            return
        p = pal(self._dark)
        for (r, c), title, drawn, overlay in self._panels:
            plot = self.addPlot(row=r, col=c)
            plot.setTitle(title, color=p["TITLE"], size="9pt")
            plot.hideAxis("left")
            plot.hideAxis("bottom")
            plot.setAspectLocked(True)
            plot.setMenuEnabled(False)
            plot.hideButtons()
            layer = PmtLayer(plot)
            layer.set_geometry(self._geom, self._projection, self._dark)
            layer.paint(drawn, None, self._cmap_name, self._dark, self._show_unhit)
            for it in overlay_items(self._geom, self._projection, overlay, self._dark):
                plot.addItem(it)
            if self._zoom is not None:
                plot.setRange(xRange=self._zoom[0], yRange=self._zoom[1], padding=0)
            else:
                self._fit(plot)
            plot.vb.sigRangeChangedManually.connect(lambda _m, vb=plot.vb: self._sync_zoom(vb))
            self._plots.append(plot)
            self._layers.append(layer)
        self.set_selected_pmt(self._selected_row)
        n_rows = max(r for (r, _), *_ in self._panels) + 1
        n_cols = max(c for (_, c), *_ in self._panels) + 1
        grid = self.ci.layout
        for c in range(n_cols):                  # equal panel widths, whatever the title lengths
            grid.setColumnStretchFactor(c, 1)
            grid.setColumnPreferredWidth(c, 1)
        grid.setColumnStretchFactor(n_cols, 0)
        d = self._panels[0][2]
        bar = pg.ColorBarItem(values=(d.lo, d.hi), width=14, interactive=False, label=d.label,
                              colorMap=colormap(DIVERGING if d.diverging else self._cmap_name))
        bar.axis.enableAutoSIPrefix(False)
        for name in ("left", "right"):
            ax = bar.getAxis(name)
            ax.setPen(pg.mkColor(p["AXIS"]))
            ax.setTextPen(pg.mkColor(p["AXIS"]))
        self.addItem(bar, row=0, col=n_cols, rowspan=n_rows)

    def _fit(self, plot) -> None:
        x0, x1, y0, y1 = self._geom.plot_bounds(self._projection)
        plot.setRange(xRange=(x0, x1), yRange=(y0, y1), padding=0.01)

    def _sync_zoom(self, source) -> None:
        (x0, x1), (y0, y1) = source.viewRange()
        self._zoom = ((x0, x1), (y0, y1))
        for p in self._plots:
            if p.vb is not source:
                p.vb.blockSignals(True)
                p.vb.setRange(xRange=(x0, x1), yRange=(y0, y1), padding=0)
                p.vb.blockSignals(False)

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        if getattr(self, "_zoom", 1) is None:
            for p in self._plots:
                self._fit(p)

    # ── mouse ─────────────────────────────────────────────────────────────────

    def _on_click(self, ev) -> None:
        if ev.button() != Qt.MouseButton.LeftButton:
            return
        pos = ev.scenePos()
        i = next((k for k, p in enumerate(self._plots) if p.sceneBoundingRect().contains(pos)), None)
        if i is None:
            return
        if ev.double():
            self.panelDoubleClicked.emit(i)
        else:
            self.pmtClicked.emit(self._layers[i].row_at(pos))
