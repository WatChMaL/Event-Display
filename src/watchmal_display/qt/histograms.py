"""Charge and time distributions of the hit PMTs of the current event (SK-style step outlines),
in a detachable bottom dock; the charge plot has a log-y toggle."""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PyQt6.QtWidgets import QHBoxLayout, QWidget

from .theme import pal

_NBINS = 60


class HistogramPanel(QWidget):

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        self._q_plot = self._make_plot("charge [p.e.]")
        self._t_plot = self._make_plot("time [ns]")
        lay.addWidget(self._q_plot)
        lay.addWidget(self._t_plot)
        self._q_curve = self._q_plot.plot([0, 1], [0], stepMode="center")
        self._t_curve = self._t_plot.plot([0, 1], [0], stepMode="center")
        self._q_plot.setVisible(False)
        self._t_plot.setVisible(False)
        self.set_theme(True)

    @staticmethod
    def _make_plot(xlabel: str) -> pg.PlotWidget:
        pw = pg.PlotWidget()
        pi = pw.getPlotItem()
        pi.hideButtons()
        pi.setLabel("bottom", xlabel)
        pi.setLabel("left", "PMTs")
        return pw

    def set_event(self, charge: np.ndarray, time: np.ndarray, tube_ids: np.ndarray) -> None:
        q, t = charge[tube_ids], time[tube_ids]
        hit = (q > 0) & np.isfinite(t)
        self._set_curve(self._q_curve, q[hit])
        self._set_curve(self._t_curve, t[hit])

    @staticmethod
    def _set_curve(curve, values: np.ndarray) -> None:
        if values.size == 0:
            curve.setData([0, 1], [0], stepMode="center")
            return
        lo, hi = float(values.min()), float(values.max())
        counts, edges = np.histogram(values, bins=_NBINS, range=(lo, hi if hi > lo else lo + 1.0))
        curve.setData(edges, counts, stepMode="center")

    def set_charge_log_y(self, on: bool) -> None:
        self._q_plot.setLogMode(x=False, y=on)

    def set_hist_visible(self, which: str, on: bool) -> None:
        (self._q_plot if which == "charge" else self._t_plot).setVisible(on)

    def set_theme(self, dark: bool) -> None:
        p = pal(dark)
        for pw in (self._q_plot, self._t_plot):
            pw.setBackground(pg.mkColor(p["BG"]))
            for ax in ("bottom", "left"):
                a = pw.getPlotItem().getAxis(ax)
                a.setPen(pg.mkColor(p["TEXT"]))
                a.setTextPen(pg.mkColor(p["TEXT"]))
        self._q_curve.setPen(pg.mkPen(p["CHARGE"], width=1))
        self._t_curve.setPen(pg.mkPen(p["TIME"], width=1))
