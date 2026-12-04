"""
Right-hand info: Event, Particles (primaries, or the single particle), Rings (multi-ring files)
and the clicked PMT. HTML is built from the current palette when rendered, and re-rendered by
``retheme()`` on a theme change.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
from PyQt6.QtWidgets import QFrame, QTextEdit, QVBoxLayout, QWidget

from .. import particles
from .side_panel import Collapsible
from .theme import is_dark, pal


def _box() -> QTextEdit:
    box = QTextEdit()
    box.setReadOnly(True)
    box.setFrameShape(QFrame.Shape.NoFrame)
    return box


def _fin(x) -> bool:
    try:
        return bool(np.all(np.isfinite(x)))
    except TypeError:
        return False


def _v3(v, dec=0) -> str:
    return "(" + ", ".join(f"{c:.{dec}f}" for c in v) + ")"


class _Table:
    def __init__(self) -> None:
        self.p = pal()
        self.rows: list[str] = []

    def row(self, label: str, val: str, color: str = "TEXT") -> None:
        c = self.p.get(color, color)
        self.rows.append(f"<tr><td style='color:{self.p['MUTED']};padding:2px 8px 2px 0;"
                         f"white-space:nowrap'>{label}</td><td style='color:{c};text-align:right;"
                         f"padding:2px 0'>{val}</td></tr>")

    def head(self, html: str) -> None:
        self.rows.append(f"<tr><td colspan='2' style='padding:6px 0 1px 0;border-top:1px solid "
                         f"{self.p['BORDER']}'>{html}</td></tr>")

    def html(self) -> str:
        return "<table style='width:100%;border-collapse:collapse'>" + "".join(self.rows) + "</table>"


class InfoPanel(QWidget):

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        self._event, self._parts, self._rings, self._pmt = _box(), _box(), _box(), _box()
        self._sec_event = Collapsible("Event", self._event, stretch=True)
        self._sec_parts = Collapsible("Particles", self._parts, stretch=True)
        self._sec_rings = Collapsible("Rings", self._rings, stretch=True)
        self._sec_pmt = Collapsible("PMT", self._pmt, stretch=True)
        for s in (self._sec_event, self._sec_parts, self._sec_rings, self._sec_pmt):
            lay.addWidget(s, 1)
        self._sec_rings.setVisible(False)
        self._sec_pmt.setVisible(False)
        self._args: Optional[tuple] = None
        self._pmt_args: Optional[tuple] = None

    @property
    def sections(self) -> list[Collapsible]:
        return [self._sec_event, self._sec_parts, self._sec_rings, self._sec_pmt]

    def retheme(self) -> None:
        if self._args is not None:
            self.set_event(*self._args)
        if self._pmt_args is not None:
            self.show_pmt_info(*self._pmt_args)

    # ── event ─────────────────────────────────────────────────────────────────

    def set_event(self, idx: int, meta: dict[str, Any], n_pmts: int) -> None:
        self._args = (idx, meta, n_pmts)
        t = _Table()
        t.row("event #", str(idx), "EVENT")
        if meta.get("group"):
            t.row("group", str(meta["group"]))
        if meta.get("selection_role"):
            kin = meta.get("selection_kin", "")
            t.row(f"selected on {kin}" if kin else "selected as",
                  meta["selection_role"].replace("+", ", ").replace("_", " "), "WARN")
        t.row("hit PMTs", f"{meta.get('nhits', 0):,} / {n_pmts:,}", "CHARGE")
        if meta.get("n_digi_hits"):
            t.row("digi hits", f"{meta['n_digi_hits']:,}", "CHARGE")
        if meta.get("n_repeats_dropped"):
            t.row("repeat hits dropped", f"{meta['n_repeats_dropped']:,}", "MUTED")
        nu_e = meta.get("nu_energy", float("nan"))
        if _fin(nu_e):
            t.row("ν energy", f"{nu_e:.1f} MeV", "INFO")
        for key, label in (("energy", "E_tot"), ("momentum", "p")):
            v = meta.get(key, float("nan"))
            if _fin(v):
                t.row(label, f"{v:.1f} MeV" + ("/c" if key == "momentum" else ""), "INFO")
        if meta.get("mode") is not None:
            t.row("mode", particles.neut_mode_name(meta["mode"]))
        if meta.get("nu_pdg") is not None:
            t.row("neutrino", f"{particles.symbol(meta['nu_pdg'])}  ({meta['nu_pdg']})", "INFO")
        if meta.get("target_pdg") is not None:
            t.row("target", f"{particles.symbol(meta['target_pdg'])}  ({meta['target_pdg']})")
        for key, label in (("n_pri", "primaries"), ("n_sec", "secondaries")):
            if meta.get(key) is not None:
                vis = meta.get(f"n_visible_{key[2:]}")
                t.row(label, f"{meta[key]}" + (f"  ({vis} visible)" if vis is not None else ""))
        if meta.get("n_true_rings_v1") is not None:
            t.row("true rings", str(meta["n_true_rings_v1"]), "INFO")
        if meta.get("n_dcye_truth") is not None:
            t.row("decay-e (truth)", str(meta["n_dcye_truth"]))
        if meta.get("event_type", -1) not in (-1, None):
            t.row("event type", str(meta["event_type"]))
        if _fin(meta.get("trigger_time", float("nan"))):
            t.row("trigger time", f"{meta['trigger_time']:.1f} ns", "TIME")
        for key in ("dwall", "towall", "dwall_vertex"):
            if _fin(meta.get(key, float("nan"))):
                t.row(key, f"{meta[key]:.1f} cm")
        for key in ("fully_contained", "veto", "veto2"):
            if key in meta:
                t.row(key, str(bool(meta[key])))
        if "tube_id_base" in meta:
            t.row("tube_id base", str(meta["tube_id_base"]), "MUTED")
        self._event.setHtml(t.html())
        self._parts.setHtml(self._particles_html(meta))
        rings = self._rings_html(meta)
        self._sec_rings.setVisible(bool(rings))
        self._rings.setHtml(rings)

    @staticmethod
    def _particles_html(meta: dict) -> str:
        t = _Table()
        dark = is_dark()
        prims = meta.get("primaries") or []
        if prims and meta.get("n_rings") is None:
            for i, p in enumerate(prims):
                pdg = int(p.get("pdg", 0))
                m = p.get("mass", particles.mass(pdg))
                t.head(f"<span style='color:{particles.color_hex(pdg, dark)};font-weight:bold'>"
                       f"[{i + 1}] {particles.symbol(pdg)}</span> <span style='color:{t.p['MUTED']}'>"
                       f"({pdg})" + (f"  m₀ = {m:.1f} MeV" if _fin(m) else "") + "</span>")
                pm = p.get("p", float("nan"))
                if _fin(pm):
                    t.row("|p|", f"{pm:.0f} MeV/c")
                    if _fin(m):
                        t.row("KE", f"{np.hypot(pm, m) - m:.0f} MeV")
                if _fin(p.get("energy", float("nan"))):
                    t.row("E_tot", f"{p['energy']:.0f} MeV")
                if _fin(p.get("direction", np.nan)):
                    t.row("direction", _v3(p["direction"], 2))
                if "iflvc" in p:
                    t.row("iflvc", f"{p['iflvc']} ({'exited' if p['iflvc'] != 0 else 'absorbed'})")
                if "is_visible" in p:
                    t.row("Cherenkov", "✓" if p["is_visible"] else "✗", "GOOD" if p["is_visible"] else "MUTED")
                if _fin(p.get("start", np.nan)):
                    t.row("vtx", _v3(p["start"]) + " cm")
                if _fin(p.get("towall", np.nan)):
                    t.row("towall", f"{p['towall']:.0f} cm")
                if p.get("n_sec") is not None:
                    t.row("secondaries", str(p["n_sec"]))
            return t.html()
        pdg = int(meta.get("particle_pdg", 0))
        if pdg:
            t.row("PDG", f"{particles.symbol(pdg)}  ({pdg})", "EVENT")
        for key, label, dec, unit in (("vertex", "vertex", 0, " cm"), ("direction", "direction", 3, ""),
                                      ("stop", "stop", 0, " cm")):
            v = meta.get(key)
            if v is not None and _fin(v):
                t.row(label, _v3(v, dec) + unit)
        return t.html()

    @staticmethod
    def _rings_html(meta: dict) -> str:
        if meta.get("n_rings") is None:
            return ""
        t = _Table()
        dark = is_dark()
        t.row("reco rings", str(meta["n_rings"]), "INFO")
        for p in meta.get("primaries") or []:
            pdg = int(p["pdg"])
            t.row(p.get("label", "ring"), f"<span style='color:{particles.color_hex(pdg, dark)}'>"
                  f"{particles.symbol(pdg)}</span> {p['energy']:.0f} MeV")
        parents = meta.get("true_parents") or []
        if parents:
            t.head(f"<span style='color:{t.p['BRIGHT']}'>true particles (WCSim)</span>")
            for p in parents:
                ring = f"→ ring {p['ring']}" if p["ring"] is not None else "no ring"
                t.row(f"track {p['track_id']}", f"{particles.symbol(p['pdg'])} {p['energy']:.0f} MeV · "
                      f"{p['pe']:.0f} p.e. · {ring}")
        return t.html()

    # ── PMT ───────────────────────────────────────────────────────────────────

    def show_pmt_info(self, row: int, charge: float, time: float, pos: np.ndarray,
                      extra: Optional[list] = None) -> None:
        self._pmt_args = (row, charge, time, pos, extra)
        t_str = f"{time:.2f} ns" if np.isfinite(time) else "—"
        self._sec_pmt.set_title(f"PMT #{row}  ·  {charge:.2f} p.e.  ·  {t_str}")
        t = _Table()
        t.row("tube_id (1-based)", str(row), "CHARGE")
        t.row("charge", f"{charge:.3f} p.e.", "CHARGE")
        t.row("time", t_str, "TIME")
        for c, v in zip("xyz", pos):
            t.row(c, f"{v:.1f} cm")
        t.row("R", f"{np.hypot(pos[0], pos[1]):.1f} cm")
        for label, val in extra or []:
            t.row(label, val, "INFO")
        self._pmt.setHtml(t.html())
        self._sec_pmt.setVisible(True)

    def clear_pmt_info(self) -> None:
        self._pmt_args = None
        self._sec_pmt.setVisible(False)
        self._pmt.setHtml("")
