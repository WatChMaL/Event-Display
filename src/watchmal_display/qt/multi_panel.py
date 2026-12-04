"""
Side-by-side view: several 2D unfolded displays of the SAME event, each with its own content.

Each panel is a compact ``EventDisplayWidget``: a short title on top (``Charge``,
``Attn p · L1`` …), a horizontal colour bar under it (a charge in p.e. and an attention ratio
share no scale), then the map. The content of each panel is chosen in the side menu
(``controls()``), not on the panel, to keep the maps uncluttered as in WatChMaL's
``analysis/seg_display.py``. Default: Charge | <net> L1 | <net> L<last>.

One panel is ACTIVE (title marked ▶, the last one by default; a click on a panel makes it
active): the main Display buttons (Charge, Time, Attn L1–L4) set ITS content, and Net switches
the network of every attention panel.

Zoom and pan are synchronised on manual changes only (``sigRangeChangedManually``): linking
the axes of aspect-locked plots of slightly different widths feeds back on itself.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import (
    QComboBox, QGridLayout, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget,
)

from .display import EventDisplayWidget
from .geometry import SKGeometry

MAX_PANELS = 6


FQ_OPTIONS = [("fq μ predicted", "fq:mu"), ("fq −lnL e", "fq:nll_e"), ("fq −lnL μ", "fq:nll_mu"),
              ("fq Δ −lnL μ−e", "fq:dnll"), ("fq Fisher p", "fq:fish_p"),
              ("fq Fisher dir", "fq:fish_dir"), ("fq Fisher vtx", "fq:fish_vtx")]


def content_options(attn_tasks: list[str], n_layers: int, fq: bool = False) -> list[tuple[str, str]]:
    """(label, key) of every selectable content.

    key = charge | time | attn:<task>:<layer> | fq:<map> (fiTQun per-PMT maps, all PMTs).
    """
    opts = [("Charge", "charge"), ("Time", "time")]
    for task in attn_tasks:
        opts += [(f"Attn {task} · L{l + 1}", f"attn:{task}:{l + 1}") for l in range(n_layers)]
    if fq:
        opts += FQ_OPTIONS
    return opts


def default_keys(attn_tasks: list[str], n_layers: int) -> list[str]:
    if attn_tasks and n_layers:
        t = attn_tasks[0]
        return ["charge", f"attn:{t}:1", f"attn:{t}:{n_layers}"]
    return ["charge", "time"]


class MultiPanelWidget(QWidget):
    """Row(s) of compact EventDisplayWidget panels sharing the event, the zoom and overlays."""

    pmtClicked = pyqtSignal(int)
    activeChanged = pyqtSignal(str)   # content key of the active panel (it changed, or its content)

    def __init__(self, attn_tasks: list[str], n_layers: int, fq: bool = False, parent=None) -> None:
        super().__init__(parent)
        self._options = content_options(attn_tasks, n_layers, fq)
        self._labels = dict((k, l) for l, k in self._options)
        self._geom: SKGeometry | None = None
        self._log = False
        self._axes = True
        self._unhit = True
        self._cmap = "viridis"
        self._charge_max: float | None = None
        self._dark = True
        self._panels: list[tuple[QComboBox, EventDisplayWidget]] = []
        self._values_for: Callable[[dict, str], tuple[np.ndarray, str]] | None = None
        self._ev: dict | None = None
        self._overlay: Callable[[EventDisplayWidget], None] | None = None
        self._active = 0

        self._grid = QGridLayout(self)
        self._grid.setContentsMargins(0, 0, 0, 0)
        self._grid.setSpacing(4)

        # side-menu controls: +/- and one selector per panel
        self._controls = QWidget()
        c = QVBoxLayout(self._controls)
        c.setContentsMargins(8, 4, 8, 6)
        c.setSpacing(3)
        bar = QHBoxLayout()
        self._btn_add = QPushButton("+ panel")
        self._btn_del = QPushButton("− panel")
        self._btn_add.clicked.connect(lambda: self._add_panel())
        self._btn_del.clicked.connect(self._remove_panel)
        bar.addWidget(self._btn_add)
        bar.addWidget(self._btn_del)
        bar.addStretch()
        c.addLayout(bar)
        self._combo_box = QVBoxLayout()
        self._combo_box.setSpacing(2)
        c.addLayout(self._combo_box)

        for key in default_keys(attn_tasks, n_layers):
            self._add_panel(key)
        self.set_active(len(self._panels) - 1)

    def controls(self) -> QWidget:
        """Widget for the side menu: panel count and the content of each panel."""
        return self._controls

    # ── panels ────────────────────────────────────────────────────────────────

    def _add_panel(self, key: str | None = None) -> None:
        if len(self._panels) >= MAX_PANELS:
            return
        combo = QComboBox()
        for label, k in self._options:
            combo.addItem(label, k)
        keys = [k for _, k in self._options]
        combo.setCurrentIndex(keys.index(key) if key in keys else 0)
        row = QHBoxLayout()
        row.addWidget(QLabel(f"{len(self._panels) + 1}"))
        row.addWidget(combo, 1)
        holder = QWidget()
        holder.setLayout(row)
        row.setContentsMargins(0, 0, 0, 0)
        combo._holder = holder                      # removed together with the combo
        self._combo_box.addWidget(holder)

        disp = EventDisplayWidget(compact=True)
        disp.set_theme(self._dark)
        disp.set_log_scale(self._log)
        disp.set_charge_max(self._charge_max)
        if self._geom is not None:
            disp.set_geometry(self._geom)
        disp.set_axes_visible(self._axes)
        disp.set_unhit_visible(self._unhit)
        disp.set_colormap(self._cmap)
        disp.pmtClicked.connect(self.pmtClicked)
        vb = disp._plot.vb
        vb.sigRangeChangedManually.connect(lambda _m, vb=vb: self._sync_zoom(vb))
        combo.currentIndexChanged.connect(lambda _i, d=disp, c=combo: self._on_combo(d, c))
        disp.scene().sigMouseClicked.connect(lambda _ev, d=disp: self.set_active(self.displays().index(d)))
        self._panels.append((combo, disp))
        self._relayout()
        if len(self._panels) > 1 and self._geom is not None:
            (x0, x1), (y0, y1) = self._panels[0][1]._plot.vb.viewRange()
            vb.setRange(xRange=(x0, x1), yRange=(y0, y1), padding=0)
        if self._ev is not None:
            self._draw(disp, combo)
            if self._overlay is not None:
                self._overlay(disp)
        else:
            self._set_title(len(self._panels) - 1, combo, disp)

    def _remove_panel(self) -> None:
        if len(self._panels) <= 1:
            return
        combo, disp = self._panels.pop()
        if self._active >= len(self._panels):
            self.set_active(len(self._panels) - 1)
        self._grid.removeWidget(disp)
        disp.deleteLater()
        self._combo_box.removeWidget(combo._holder)
        combo._holder.deleteLater()
        self._relayout()

    # ── active panel ──────────────────────────────────────────────────────────

    def set_active(self, i: int) -> None:
        if not 0 <= i < len(self._panels):
            return
        changed = i != self._active
        self._active = i
        for k, (combo, disp) in enumerate(self._panels):
            self._set_title(k, combo, disp)
        if changed:
            self.activeChanged.emit(self.active_key())

    def active_key(self) -> str:
        return self._panels[self._active][0].currentData()

    def set_active_key(self, key: str) -> None:
        """Content of the active panel (key = charge | time | attn:<task>:<layer>)."""
        combo = self._panels[self._active][0]
        i = combo.findData(key)
        if i >= 0:
            combo.setCurrentIndex(i)

    def set_net(self, task: str) -> None:
        """Every attention panel switches to `task`, keeping its layer; fiTQun Fisher panels
        switch to the same parameter (p | dir | vtx)."""
        for combo, _ in self._panels:
            k = combo.currentData()
            new = (f"attn:{task}:{k.split(':')[2]}" if k.startswith("attn:")
                   else f"fq:fish_{task}" if k.startswith("fq:fish_") else None)
            if new is not None:
                i = combo.findData(new)
                if i >= 0:
                    combo.setCurrentIndex(i)

    def _set_title(self, k: int, combo: QComboBox, disp: EventDisplayWidget) -> None:
        disp.set_title(("▶  " if k == self._active else "") + combo.currentText())

    def _on_combo(self, disp: EventDisplayWidget, combo: QComboBox) -> None:
        self._draw(disp, combo)
        if self._panels and combo is self._panels[self._active][0]:
            self.activeChanged.emit(self.active_key())

    def _relayout(self) -> None:
        """One row up to 3 panels, then two rows."""
        n = len(self._panels)
        ncol = n if n <= 3 else (n + 1) // 2
        for i, (_, disp) in enumerate(self._panels):
            self._grid.removeWidget(disp)
            self._grid.addWidget(disp, i // ncol, i % ncol)
        self._btn_add.setEnabled(n < MAX_PANELS)
        self._btn_del.setEnabled(n > 1)

    def _sync_zoom(self, source) -> None:
        (x0, x1), (y0, y1) = source.viewRange()
        for d in self.displays():
            vb = d._plot.vb
            if vb is not source:
                vb.blockSignals(True)
                vb.setRange(xRange=(x0, x1), yRange=(y0, y1), padding=0)
                vb.blockSignals(False)

    # ── forwarded settings ────────────────────────────────────────────────────

    def displays(self) -> list[EventDisplayWidget]:
        return [d for _, d in self._panels]

    def keys(self) -> list[str]:
        return [c.currentData() for c, _ in self._panels]

    def set_geometry(self, geom: SKGeometry) -> None:
        self._geom = geom
        for d in self.displays():
            d.set_geometry(geom)
            d.set_axes_visible(self._axes)

    def set_log_scale(self, on: bool) -> None:
        self._log = on
        for d in self.displays():
            d.set_log_scale(on)

    def set_axes_visible(self, on: bool) -> None:
        self._axes = on
        for d in self.displays():
            d.set_axes_visible(on)

    def set_colormap(self, name: str) -> None:
        self._cmap = name
        for d in self.displays():
            d.set_colormap(name)

    def set_unhit_visible(self, on: bool) -> None:
        self._unhit = on
        for d in self.displays():
            d.set_unhit_visible(on)

    def set_charge_max(self, vmax: float | None) -> None:
        self._charge_max = vmax
        for d in self.displays():
            d.set_charge_max(vmax)

    def set_theme(self, dark: bool) -> None:
        self._dark = dark
        for d in self.displays():
            d.set_theme(dark)

    def set_selected_pmt(self, tube_id: int) -> None:
        for d in self.displays():
            d.set_selected_pmt(tube_id)

    # ── drawing ───────────────────────────────────────────────────────────────

    def set_event(self, ev: dict, values_for: Callable[[dict, str], tuple[np.ndarray, str]]) -> None:
        """Draw `ev` in every panel; `values_for(ev, key)` -> (array, display mode)."""
        self._ev, self._values_for = ev, values_for
        for combo, disp in self._panels:
            self._draw(disp, combo)

    def set_overlay(self, apply: Callable[[EventDisplayWidget], None]) -> None:
        """Vertex / direction overlay, applied to every panel (and to panels added later)."""
        self._overlay = apply
        for d in self.displays():
            apply(d)

    def _draw(self, disp: EventDisplayWidget, combo: QComboBox) -> None:
        k = next((i for i, (c, _) in enumerate(self._panels) if c is combo), -1)
        self._set_title(k, combo, disp)
        if self._ev is None or self._values_for is None:
            return
        values, mode = self._values_for(self._ev, combo.currentData())
        disp.set_event(values, self._ev["time"], mode=mode)
