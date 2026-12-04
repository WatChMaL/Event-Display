"""
A grid of compact 2D views of the SAME event, used by two modes of the main window:

* **Panels**: 1-6 free panels, the content of each chosen in the side menu (charge, time, any
  extra map). One panel is *active* (▶): the Display buttons set its content.
* **Rings**: one panel per sub-event of a multi-ring event (whole event, true particles, reco
  rings), placed by :mod:`watchmal_display.layout`, all on one shared colour scale.

The grid only holds views and positions; the window decides what each view draws. Zoom and pan
are synchronised on *manual* changes only (``sigRangeChangedManually``): linking the axes of
aspect-locked plots of slightly different widths feeds back on itself and the range blows up.
"""

from __future__ import annotations

from typing import Optional

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import QGridLayout, QWidget

from ..geometry import Geometry
from .view2d import View2D


class PanelGrid(QWidget):

    pmtClicked = pyqtSignal(int)
    panelClicked = pyqtSignal(int)
    panelDoubleClicked = pyqtSignal(int)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._grid = QGridLayout(self)
        self._grid.setContentsMargins(0, 0, 0, 0)
        self._grid.setSpacing(4)
        self._views: list[View2D] = []
        self._geom: Optional[Geometry] = None
        self._projection = "unrolled"
        self._settings = dict(theme=True, axes=True, unhit=True, cmap="viridis")

    def views(self) -> list[View2D]:
        return list(self._views)

    def set_positions(self, positions: list[tuple[int, int]]) -> None:
        """One view per (row, col); views are reused, created or dropped as needed."""
        # keep a zoom the user chose; otherwise every panel frames the detector on its own
        rng = (self._views[0].view_box.viewRange()
               if self._views and self._views[0].user_zoomed else None)
        while len(self._views) > len(positions):
            v = self._views.pop()
            self._grid.removeWidget(v)
            v.hide()                      # deleteLater waits for the event loop: hide it now
            v.setParent(None)
            v.deleteLater()
        while len(self._views) < len(positions):
            self._views.append(self._new_view())
        for v in self._views:
            self._grid.removeWidget(v)
        for v, (r, c) in zip(self._views, positions):
            self._grid.addWidget(v, r, c)
        n_rows = max((r for r, _ in positions), default=0) + 1
        n_cols = max((c for _, c in positions), default=0) + 1
        for r in range(max(n_rows, self._grid.rowCount())):
            self._grid.setRowStretch(r, 1 if r < n_rows else 0)
        for c in range(max(n_cols, self._grid.columnCount())):
            self._grid.setColumnStretch(c, 1 if c < n_cols else 0)
        for v in self._views:
            if rng is not None:
                v.user_zoomed = True
                v.view_box.setRange(xRange=rng[0], yRange=rng[1], padding=0)
            else:
                v.fit()

    def _new_view(self) -> View2D:
        v = View2D(compact=True)
        s = self._settings
        v.set_theme(s["theme"])
        v.set_colormap(s["cmap"])
        v.set_unhit_visible(s["unhit"])
        if self._geom is not None:
            v.set_geometry(self._geom, self._projection)
        v.set_axes_visible(s["axes"])
        v.pmtClicked.connect(self.pmtClicked)
        v.scene().sigMouseClicked.connect(lambda _ev, v=v: self._emit(self.panelClicked, v))
        v.doubleClicked.connect(lambda v=v: self._emit(self.panelDoubleClicked, v))
        vb = v.view_box
        vb.sigRangeChangedManually.connect(lambda _m, vb=vb: self._sync_zoom(vb))
        return v

    def _emit(self, signal, view: View2D) -> None:
        if view in self._views:
            signal.emit(self._views.index(view))

    def _sync_zoom(self, source) -> None:
        (x0, x1), (y0, y1) = source.viewRange()
        for v in self._views:
            vb = v.view_box
            if vb is not source:
                v.user_zoomed = True
                vb.blockSignals(True)
                vb.setRange(xRange=(x0, x1), yRange=(y0, y1), padding=0)
                vb.blockSignals(False)

    # ── forwarded settings ────────────────────────────────────────────────────

    def set_geometry(self, geom: Geometry, projection: str = "unrolled") -> None:
        self._geom, self._projection = geom, projection
        for v in self._views:
            v.set_geometry(geom, projection)

    def set_theme(self, dark: bool) -> None:
        self._settings["theme"] = dark
        for v in self._views:
            v.set_theme(dark)

    def set_axes_visible(self, on: bool) -> None:
        self._settings["axes"] = on
        for v in self._views:
            v.set_axes_visible(on)

    def set_colormap(self, name: str) -> None:
        self._settings["cmap"] = name
        for v in self._views:
            v.set_colormap(name)

    def set_unhit_visible(self, on: bool) -> None:
        self._settings["unhit"] = on
        for v in self._views:
            v.set_unhit_visible(on)

    def set_overlay(self, overlay) -> None:
        for v in self._views:
            v.set_overlay(overlay)

    def set_selected_pmt(self, row: int) -> None:
        for v in self._views:
            v.set_selected_pmt(row)
