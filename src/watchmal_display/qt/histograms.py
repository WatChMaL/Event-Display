"""
Per-event charge / time histogram panel (SK-style, unfilled step outlines).

Two side-by-side pyqtgraph plots — charge (p.e.) on the left, time (ns) on the
right — built from the hit PMTs of the currently displayed event. Lives in a
detachable bottom dock (see MainWindow); the charge plot supports a log-y toggle.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pyqtgraph as pg
from PyQt6.QtWidgets import QHBoxLayout, QWidget

from .theme import _DARK, _LIGHT, C_CHARGE, C_TIME, remap

_NBINS = 60


class HistogramPanel(QWidget):
    """Charge + time distributions for one event, themable and log-y capable."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.setSpacing(6)

        self._q_plot = self._make_plot("Charge  (p.e.)", C_CHARGE)
        self._t_plot = self._make_plot("Times  (ns)",    C_TIME)
        lay.addWidget(self._q_plot)
        lay.addWidget(self._t_plot)

        # One reusable step curve per plot.
        self._q_curve = self._q_plot.plot([0, 1], [0], stepMode="center",
                                          pen=pg.mkPen(C_CHARGE, width=1))
        self._t_curve = self._t_plot.plot([0, 1], [0], stepMode="center",
                                          pen=pg.mkPen(C_TIME, width=1))

        # Both hidden until their toggle turns them on (the dock owns overall
        # visibility); otherwise an off histogram would show whenever the dock opens.
        self._q_plot.setVisible(False)
        self._t_plot.setVisible(False)

        self._charge_log = False
        self.set_theme(True)

    @staticmethod
    def _make_plot(xlabel: str, color: str) -> pg.PlotWidget:
        pw = pg.PlotWidget()
        pi = pw.getPlotItem()
        pi.setMenuEnabled(True)              # keep pyqtgraph's right-click menu
        pi.hideButtons()
        pi.setLabel("bottom", xlabel)
        pi.setLabel("left", "count")
        pi.showGrid(x=False, y=False)
        return pw

    # ── per-event update ──────────────────────────────────────────────────────

    def set_event(self, charge: np.ndarray, time: np.ndarray, tube_ids: np.ndarray) -> None:
        """Recompute both histograms from a dense event over its hit PMTs."""
        q_all = charge[tube_ids]
        t_all = time[tube_ids]
        hit = (q_all > 0) & np.isfinite(t_all)
        q = q_all[hit]
        t = t_all[hit]

        self._set_curve(self._q_curve, q)
        self._set_curve(self._t_curve, t)

    @staticmethod
    def _set_curve(curve: pg.PlotDataItem, values: np.ndarray) -> None:
        if values.size == 0:
            curve.setData([0, 1], [0], stepMode="center")
            return
        vmin = float(values.min())
        vmax = float(values.max())
        if vmax <= vmin:
            vmax = vmin + 1.0
        counts, edges = np.histogram(values, bins=_NBINS, range=(vmin, vmax))
        curve.setData(edges, counts, stepMode="center")

    # ── log-y (charge only) ───────────────────────────────────────────────────

    def set_charge_log_y(self, on: bool) -> None:
        self._charge_log = on
        self._q_plot.setLogMode(x=False, y=on)

    # ── per-histogram visibility ──────────────────────────────────────────────

    def set_hist_visible(self, which: str, on: bool) -> None:
        plot = self._q_plot if which == "charge" else self._t_plot
        plot.setVisible(on)

    # ── theme ─────────────────────────────────────────────────────────────────

    def set_theme(self, dark: bool) -> None:
        p = _DARK if dark else _LIGHT
        bg   = pg.mkColor(p["BG"])
        axis = pg.mkColor(p["TEXT"])
        for pw in (self._q_plot, self._t_plot):
            pw.setBackground(bg)
            pi = pw.getPlotItem()
            for ax in ("bottom", "left"):
                a = pi.getAxis(ax)
                a.setPen(axis)
                a.setTextPen(axis)
        # set_dark() has switched the palette before this call: remap() gives the shade
        self._q_curve.setPen(pg.mkPen(remap(C_CHARGE), width=1))
        self._t_curve.setPen(pg.mkPen(remap(C_TIME), width=1))
