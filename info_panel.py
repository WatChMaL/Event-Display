"""
Right-side info panel.

Layout:
  ┌───────────────────────────────┐
  │  Event Info  (hits, ν, mode)  │
  ├───────────────────────────────┤
  │  Topology    (rings, dwall…)  │
  ├───────────────────────────────┤
  │  Primaries   (per-particle)   │
  ├───────────────────────────────┤
  │  Selected PMT  (on click)     │
  └───────────────────────────────┘
"""

from __future__ import annotations

from typing import Any

import numpy as np
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QFrame, QLabel, QSplitter, QTextEdit, QVBoxLayout, QWidget,
)

from .theme import C_CHARGE, C_EVENT, C_INFO, C_TIME, neut_mode_name, pdg_color_hex, pdg_sym

_TABLE = "width:100%;border-collapse:collapse;"


def _row(label: str, val: str, col: str = "#c8cdd8") -> str:
    return (
        f"<tr>"
        f"<td style='color:#6b7280;padding:2px 8px 2px 0;white-space:nowrap'>{label}</td>"
        f"<td style='color:{col};text-align:right;padding:2px 0'>{val}</td>"
        f"</tr>"
    )


def _section_label(text: str) -> QLabel:
    lbl = QLabel(f"  {text}")
    lbl.setStyleSheet(
        "color:#e8ecf4; font-weight:bold; font-size:12px;"
        "padding:6px 0; background:#13161d;"
        "border-bottom:1px solid #252a36;"
    )
    return lbl


def _text_box() -> QTextEdit:
    box = QTextEdit()
    box.setReadOnly(True)
    box.setFrameShape(QFrame.Shape.NoFrame)
    box.setStyleSheet("background:transparent; border:none; font-size:11px;")
    return box


def _section(title: str) -> tuple[QWidget, QTextEdit]:
    w = QWidget()
    lay = QVBoxLayout(w)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(0)
    lay.addWidget(_section_label(title))
    box = _text_box()
    lay.addWidget(box)
    return w, box


class InfoPanel(QWidget):

    def __init__(self, parent=None):
        super().__init__(parent)
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        self._splitter = QSplitter(Qt.Orientation.Vertical)
        self._splitter.setHandleWidth(4)
        self._splitter.setStyleSheet(
            "QSplitter::handle { background:#252a36; }"
            "QSplitter::handle:hover { background:#38bdf8; }"
        )

        event_w,    self._event_box    = _section("Event Info")
        topo_w,     self._topo_box     = _section("Topology")
        particle_w, self._particle_box = _section("Primaries")

        for w in (event_w, topo_w, particle_w):
            self._splitter.addWidget(w)

        # ── PMT section (hidden until a PMT is clicked) ───────────────────────
        self._pmt_section = QWidget()
        self._pmt_section.setVisible(False)
        pmt_lay = QVBoxLayout(self._pmt_section)
        pmt_lay.setContentsMargins(0, 0, 0, 0)
        pmt_lay.setSpacing(0)
        self._pmt_hdr = QLabel()
        self._pmt_hdr.setStyleSheet(
            "color:#e8ecf4; font-weight:bold; font-size:12px;"
            "padding:6px 0 6px 8px; background:#13161d;"
            "border-bottom:1px solid #252a36;")
        pmt_lay.addWidget(self._pmt_hdr)
        self._pmt_body = _text_box()
        pmt_lay.addWidget(self._pmt_body)
        self._splitter.addWidget(self._pmt_section)

        self._splitter.setSizes([180, 120, 260, 160])
        root.addWidget(self._splitter, 1)

    # ── public API ─────────────────────────────────────────────────────────────

    def set_event(self, event_idx: int, meta: dict[str, Any], n_total_pmts: int) -> None:
        nhit    = meta.get("nhits", 0)
        energy  = meta.get("energy", float("nan"))
        pdg     = meta.get("particle_pdg", 0)
        evtype  = meta.get("event_type", -1)
        trig    = meta.get("trigger_time", float("nan"))
        ndigi   = meta.get("n_digi_hits", 0)

        # ML-format fields
        nu_energy     = meta.get("nu_energy",      float("nan"))
        nu_pdg        = meta.get("nu_pdg",         None)
        target_pdg    = meta.get("target_pdg",     None)
        mode          = meta.get("mode",            None)
        n_pri         = meta.get("n_pri",           None)
        n_visible_pri = meta.get("n_visible_pri",   None)

        # ── Event Info ──────────────────────────────────────────────────────
        html = f"<table style='{_TABLE}'>"
        html += _row("event #",   str(event_idx),                C_EVENT)
        html += _row("hit PMTs",  f"{nhit:,} / {n_total_pmts:,}", C_CHARGE)
        html += _row("digi hits", f"{ndigi:,}",                   C_CHARGE)
        if np.isfinite(nu_energy):
            html += _row("ν energy", f"{nu_energy:.1f} MeV", C_INFO)
        elif np.isfinite(energy):
            html += _row("energy",   f"{energy:.1f} MeV",    C_INFO)
        if mode is not None:
            html += _row("mode",     neut_mode_name(mode),    "#c8cdd8")
        if nu_pdg is not None:
            html += _row("neutrino", f"{pdg_sym(nu_pdg)}  ({nu_pdg})", C_INFO)
        if target_pdg is not None:
            html += _row("target",   f"{pdg_sym(target_pdg)}  ({target_pdg})", "#c8cdd8")
        if n_pri is not None:
            vis_str = f"{n_visible_pri} visible" if n_visible_pri is not None else ""
            html += _row("primaries", f"{n_pri}  ({vis_str})", "#c8cdd8")
        n_sec         = meta.get("n_sec",        None)
        n_visible_sec = meta.get("n_visible_sec", None)
        n_dcye        = meta.get("n_dcye_truth",  None)
        if n_sec is not None:
            vis_str = f"{n_visible_sec} visible" if n_visible_sec is not None else ""
            html += _row("secondaries", f"{n_sec}  ({vis_str})", "#c8cdd8")
        if n_dcye is not None:
            html += _row("decay-e (truth)", str(n_dcye), "#c8cdd8")
        html += _row("event type",   str(evtype),        "#c8cdd8")
        html += _row("trigger time", f"{trig:.1f} ns",   C_TIME)
        dwall  = meta.get("dwall",  float("nan"))
        towall = meta.get("towall", float("nan"))
        if np.isfinite(dwall):
            html += _row("dwall",  f"{dwall:.1f} cm",  "#c8cdd8")
        if np.isfinite(towall):
            html += _row("towall", f"{towall:.1f} cm", "#c8cdd8")
        html += "</table>"
        self._event_box.setHtml(html)

        # ── Topology (NEUT truth) ───────────────────────────────────────────
        dwall_v  = meta.get("dwall_vertex", float("nan"))
        n_rings  = meta.get("n_true_rings_v1", None)

        topo = f"<table style='{_TABLE}'>"
        if n_rings is not None:
            topo += _row("true rings", str(n_rings), C_INFO)
        if np.isfinite(dwall_v):
            topo += _row("dwall (true vtx)", f"{dwall_v:.1f} cm", "#c8cdd8")
        topo += "</table>"
        self._topo_box.setHtml(topo)

        # ── Primaries ───────────────────────────────────────────────────────
        primaries = meta.get("primaries", None)
        if primaries:
            self._particle_box.setHtml(self._primaries_html(primaries))
        else:
            vertex = meta.get("vertex",    np.full(3, np.nan))
            direc  = meta.get("direction", np.full(3, np.nan))
            stop   = meta.get("stop",      np.full(3, np.nan))

            def fmt3(v): return f"({v[0]:.0f}, {v[1]:.0f}, {v[2]:.0f}) cm"
            # direction is a unit vector — show decimals, no length unit
            def fmt_dir(v): return f"({v[0]:.3f}, {v[1]:.3f}, {v[2]:.3f})"

            html2 = f"<table style='{_TABLE}'>"
            html2 += _row("PDG",       f"{pdg_sym(pdg)}  ({pdg})", C_EVENT)
            html2 += _row("vertex",    fmt3(vertex),    "#c8cdd8")
            html2 += _row("direction", fmt_dir(direc),  "#c8cdd8")
            html2 += _row("stop",      fmt3(stop),      "#c8cdd8")
            html2 += "</table>"
            self._particle_box.setHtml(html2)

    @staticmethod
    def _primaries_html(primaries: list) -> str:
        parts = []
        for i, p in enumerate(primaries):
            pdg    = p["pdg"]
            px, py, pz = p["px"], p["py"], p["pz"]
            mass   = p["mass"]
            p_mag  = float(np.sqrt(px**2 + py**2 + pz**2))
            e_tot  = float(np.sqrt(p_mag**2 + mass**2))
            ke     = e_tot - mass
            vis    = p["is_visible"]
            iflvc  = p.get("iflvc", -1)
            towall = p.get("towall", float("nan"))
            n_sec  = p.get("n_sec",  None)
            sx, sy, sz = p["start"]

            col      = pdg_color_hex(pdg)
            sym      = pdg_sym(pdg)
            fsi_exit = iflvc != 0
            fsi_mark = "exited" if fsi_exit else "absorbed"
            fsi_col  = "#c8cdd8" if fsi_exit else "#6b7280"
            vis_mark = "✓cher" if vis else "✗cher"
            vis_col  = "#4ade80" if vis else "#6b7280"
            vtx_str  = (f"({sx:.0f}, {sy:.0f}, {sz:.0f})"
                        if np.all(np.isfinite(p["start"])) else "—")
            tw_str   = f"{towall:.0f} cm" if np.isfinite(towall) else "—"

            def _r(label, val, col2="#c8cdd8"):
                return (f"<tr>"
                        f"<td style='color:#6b7280;padding:0 8px 2px 12px;white-space:nowrap'>{label}</td>"
                        f"<td style='color:{col2};text-align:right;padding:0 0 2px 0'>{val}</td>"
                        f"</tr>")

            rows = [
                # ── fixed: PDG identity + rest mass ───────────────────────
                (f"<tr><td colspan='2' style='padding:5px 0 1px 0;"
                 f"border-top:1px solid #252a36'>"
                 f"<span style='color:{col};font-weight:bold'>[{i+1}] {sym}</span>"
                 f"  <span style='color:#6b7280;font-size:10px'>({pdg})</span>"
                 f"  <span style='color:#6b7280'>m₀ = {mass:.1f} MeV</span>"
                 f"</td></tr>"),
                # ── event-dependent ────────────────────────────────────────
                _r("KE", f"{ke:.0f} MeV"),
            ]
            if p_mag > 1e-6:
                dir_str = (f"{px/p_mag:.2f}, {py/p_mag:.2f}, {pz/p_mag:.2f}")
                rows.append(_r("|p|",
                    f"{p_mag:.0f} MeV/c"
                    f"  <span style='color:#6b7280;font-size:10px'>({dir_str})</span>"))
            rows += [
                _r("iflvc",
                   f"{iflvc}  <span style='font-size:10px'>{fsi_mark}</span>", fsi_col),
                _r("Cherenkov", vis_mark, vis_col),
                _r("vtx",      f"{vtx_str} cm"),
                _r("towall",   tw_str),
            ]
            if n_sec is not None:
                rows.append(_r("secondaries", str(n_sec)))
            row = "".join(rows)
            parts.append(row)

        return f"<table style='{_TABLE}'>" + "".join(parts) + "</table>"

    def show_pmt_info(
        self,
        tube_id: int,
        charge:  float,
        time:    float,
        pos_3d:  np.ndarray,
    ) -> None:
        t_str = f"{time:.2f} ns" if np.isfinite(time) else "—"
        self._pmt_hdr.setText(f"  PMT #{tube_id}  ·  {charge:.2f} p.e.  ·  {t_str}")

        x, y, z = pos_3d
        r = float(np.sqrt(x**2 + y**2))
        html = f"<table style='{_TABLE}'>"
        html += _row("tube_id", str(tube_id),           C_CHARGE)
        html += _row("charge",  f"{charge:.3f} p.e.",   C_CHARGE)
        html += _row("time",    t_str,                   C_TIME)
        html += _row("x",       f"{x:.1f} cm",          "#c8cdd8")
        html += _row("y",       f"{y:.1f} cm",          "#c8cdd8")
        html += _row("z",       f"{z:.1f} cm",          "#c8cdd8")
        html += _row("R",       f"{r:.1f} cm",          "#c8cdd8")
        html += "</table>"
        self._pmt_body.setHtml(html)
        self._pmt_section.setVisible(True)

    def clear_pmt_info(self) -> None:
        self._pmt_section.setVisible(False)
        self._pmt_body.setHtml("")
