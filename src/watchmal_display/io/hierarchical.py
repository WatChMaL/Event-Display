"""
GhostHunter HDF5 event reader.

GhostHunter stores one HDF5 group per event (``event_0``, ``event_1``, …). Each
group holds per-hit arrays (``tube_ids`` / ``pmt_charge`` / ``pmt_time``, all of
length ``n_digi_hits``) plus per-event scalars (``energy``, ``vertex_{x,y,z}``,
``particle_dir_{x,y,z}``, …). PMT positions are looked up from the same geometry
NPZ used by the SKDETSIM reader, via ``tube_ids``, whose base is **resolved and printed** at open time rather than assumed — see
``detectors.resolve_tube_id_base``. Super-K files are 0-based, HK and WCTE 1-based, and every
geometry NPZ is 1-based.

A ``layout`` root attribute other than ``"hierarchical"`` is refused at open time -- this
reader only walks ``event_<i>`` groups. A file with no ``layout`` attribute at all still
opens: legacy files (pre 2026-09-26) never had one.

This reader produces the exact same ``{"charge", "time", "meta"}`` payload as
``SKDETSIMReader.load_event`` so the display / info-panel layer is unchanged.

Two GhostHunter schemas are handled transparently:
- flat converter output (``vertex_x``, ``particle_dir_x``, ``particle_stop_x``, …)
- ``ghosthunter_hierarchical_v1`` (``primary_vertex_x`` (n_pri,), ``primary_pdg``,
  ``t0`` …) — per-event scalars are taken from the first primary.

Group names sort lexically (``event_0, event_1, event_10, …``), so events are
indexed by their parsed integer suffix, not by listing order.

A ``read_zbs`` mode-0 buffer holds several hits on the same PMT, and the display draws one
value per PMT. Reducing to each PMT's **earliest** hit is therefore done here, explicitly:
writing a dense array and letting the last write win showed an arbitrary hit, since
``pmt_time`` is not sorted within an event. Measured on ``sk_sukap_e-_full.h5`` (200 events,
774 370 hit PMTs): 82 786 PMTs, 10.69 %, carried a time later than their earliest hit, by a
median of 8 956 ns and up to 38 093 ns.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import h5py
import numpy as np

from .detectors import _text, resolve_tube_id_base
from .geometry import SKGeometry
from .reduce import earliest_per_pmt


class GhostHunterReader:
    """Lazy reader for GhostHunter per-event-group HDF5 files."""

    def __init__(
        self,
        file_path: str | Path,
        geometry: SKGeometry,
        pmt_source: str = "hits",
        tube_id_base: int | None = None,
        reduce_multihit: bool = True,
    ) -> None:
        self.path = Path(file_path)
        self._geom = geometry
        # Kept only so MainWindow's PMT-source button has something to read; this
        # format has a single hit set, so set_pmt_source() always declines.
        self._pmt_source = pmt_source

        self._file = h5py.File(str(self.path), "r", locking=False)
        try:
            # This reader only knows how to walk event_<i> groups. A layout attribute that
            # says otherwise is refused rather than read anyway -- checked FIRST, before the
            # "no event_<i> groups" check below, so a file that is both declared non-
            # hierarchical AND happens to have no event group raises the informative layout
            # error rather than a generic KeyError. A file with no layout attribute at all
            # still opens -- legacy files (pre 2026-09-26) never had one.
            layout = self._file.attrs.get("layout")
            if layout is not None and _text(layout) != "hierarchical":
                raise ValueError(
                    f"{self.path}: layout={_text(layout)!r} is not 'hierarchical'. "
                    f"GhostHunterReader only reads hierarchical event_<i> groups; a flat "
                    f"file needs a different reader."
                )

            # Index events by their integer suffix (listing order is lexical).
            pairs: list[tuple[int, str]] = []
            for name in self._file.keys():
                if not name.startswith("event_") or name.endswith("_mask"):
                    continue
                suffix = name[len("event_"):]
                if suffix.isdigit():
                    pairs.append((int(suffix), name))
            pairs.sort(key=lambda t: t[0])
            self._event_names = [name for _, name in pairs]
            self._n_events = len(self._event_names)

            if self._n_events == 0:
                raise KeyError(
                    f"No 'event_<i>' groups found in {self.path}. "
                    f"Top-level keys: {list(self._file.keys())[:10]}"
                )

            self._keys = set(self._file[self._event_names[0]].keys())
            # VaT networks whose CLS attention is stored (vat_<task>_attn), in a fixed order.
            found = {k[len("vat_"):-len("_attn")] for k in self._keys
                     if k.startswith("vat_") and k.endswith("_attn")}
            order = ["p", "dir", "vtx"]
            self.attn_tasks = [t for t in order if t in found] + sorted(found - set(order))
            # VaT predictions stored without attention maps (e.g. the best / worst event DBs)
            found_p = {k[len("vat_"):-len("_pred")] for k in self._keys
                       if k.startswith("vat_") and k.endswith("_pred")}
            self.pred_tasks = [t for t in order if t in found_p] + sorted(found_p - set(order))
            if self.attn_tasks:
                n_layers = self._file[self._event_names[0]][f"vat_{self.attn_tasks[0]}_attn"].shape[0]
                self.attn_n_layers = int(n_layers)
                print(f"[reader_hdf5] VaT CLS attention found for {self.attn_tasks} "
                      f"({n_layers} layers); models: {_text(self._file.attrs.get('vat_models', '?'))}")
            else:
                self.attn_n_layers = 0
            # fiTQun per-PMT -lnL maps (sk4_fq_mc_data/fq_pmtdump/attach_fqpd.py)
            self.fq_available = {"fq_hit", "fq_e_nlq", "fq_mu_nlq"} <= self._keys
            if self.fq_available:
                print(f"[reader_hdf5] fiTQun per-PMT maps found: "
                      f"{_text(self._file.attrs.get('fq_pmtdump', '?'))}")
            self._reduce_multihit = reduce_multihit

            # Resolve the tube_id base: CLI flag, then the tube_id_base attribute, then the
            # legacy format attribute, then a scan -- and an explicit error if the scan is
            # ambiguous.
            # The scan samples the first 200 events, enough to reach a tube_id of 0 or n_pmt.
            sample = (self._file[n]["tube_ids"][:] for n in self._event_names[:200])
            decision = resolve_tube_id_base(self._file.attrs, sample, self._geom.max_id,
                                            cli_base=tube_id_base)
            self._base = decision.value
            print(f"[reader_hdf5] {self.path.name}: {decision}")
            print(f"[reader_hdf5] {self._n_events} events, geometry {self._geom.detector} "
                  f"({self._geom.max_id} PMTs), multi-hit reduction "
                  f"{'on (earliest per PMT)' if reduce_multihit else 'OFF'}")

            # Reported once, loudly: an unmapped hit is a configuration error, never noise.
            self._warned_out_of_geometry = False
        except Exception:
            self._file.close()
            raise

    def set_pmt_source(self, source: str) -> bool:
        """GhostHunter has a single hit set — no alternate source to switch to."""
        return False

    def close(self) -> None:
        self._file.close()

    def __enter__(self) -> "GhostHunterReader":
        return self

    def __exit__(self, *_) -> None:
        self.close()

    @property
    def n_events(self) -> int:
        return self._n_events

    # ── per-event load ────────────────────────────────────────────────────────

    def load_event(self, idx: int) -> dict[str, Any]:
        if idx < 0 or idx >= self._n_events:
            raise IndexError(f"event {idx} out of range [0, {self._n_events})")

        g = self._file[self._event_names[idx]]

        tube_ids = g["tube_ids"][:].astype(int)
        charges  = g["pmt_charge"][:].astype(np.float32)
        times    = g["pmt_time"][:].astype(np.float32)

        # File base -> the geometry's 1-based row index.
        rows = tube_ids + (1 - self._base)

        # Dense arrays indexed by geometry tube_id (index 0 = dummy), as the display expects.
        N = self._geom.max_id + 1
        charge_dense = np.zeros(N, dtype=np.float32)
        time_dense   = np.full(N, np.inf, dtype=np.float32)

        mask = (rows >= 1) & (rows <= N - 1)
        n_out = int((~mask).sum())
        if n_out and not self._warned_out_of_geometry:
            self._warned_out_of_geometry = True
            bad = np.unique(tube_ids[~mask])[:10]
            print(f"[reader_hdf5] WARNING event {idx}: {n_out}/{tube_ids.size} hits fall "
                  f"outside the geometry after applying base={self._base}. First offending "
                  f"tube_ids: {bad.tolist()}. Valid file range for this base is "
                  f"[{self._base}, {self._base + N - 2}]. This is a base or geometry "
                  f"mismatch, not noise -- check --tube-id-base and --pmt-geo.")

        rows_k, times_k, charges_k = rows[mask], times[mask], charges[mask]
        n_dropped = 0
        if self._reduce_multihit:
            rows_k, times_k, charges_k, n_dropped = earliest_per_pmt(
                rows_k, times_k, charges_k)
        charge_dense[rows_k] = charges_k
        time_dense[rows_k]   = times_k

        # VaT CLS attention (written by ghost_hunter/gh_scripts/vat_attention_display.py):
        # vat_<task>_attn is [n_layers, n_heads, n_hits] in the file's hit order, summing to 1
        # over the hits. Shown per PMT as the head-averaged weight relative to uniform
        # (1 = 1/n_hits); a PMT hit several times gets the SUM of its tokens' weights.
        attn: dict[str, np.ndarray] = {}
        preds: dict[str, np.ndarray] = {}
        for task in self.attn_tasks:
            a = np.asarray(g[f"vat_{task}_attn"][:], dtype=np.float64)    # [L, H, n_hits]
            if a.shape[-1] != tube_ids.size:
                raise ValueError(f"event {idx}: vat_{task}_attn has {a.shape[-1]} hits, "
                                 f"tube_ids {tube_ids.size}")
            ratio = a.mean(axis=1) * a.shape[-1]                            # [L, n_hits]
            dense = np.zeros((ratio.shape[0], N), dtype=np.float32)
            for layer in range(ratio.shape[0]):
                np.add.at(dense[layer], rows[mask], ratio[layer][mask])
            attn[task] = dense
        for task in self.pred_tasks:
            if f"vat_{task}_pred" in g:
                preds[task] = np.asarray(g[f"vat_{task}_pred"][:], dtype=np.float64)

        meta: dict[str, Any] = {
            "event_idx":    idx,
            "energy":       self._scalar(g, "energy", alt="primary_initial_energy"),
            "dwall":        self._scalar(g, "dwall"),
            "towall":       self._scalar(g, "towall"),
            "nhits":        int(tube_ids.size),
            "n_repeats_dropped": n_dropped,
            "n_out_of_geometry": n_out,
            "tube_id_base": self._base,
            "n_digi_hits":  int(self._scalar(g, "n_digi_hits", default=tube_ids.size)),
            "trigger_time": self._scalar(g, "trigger_time", alt="t0"),
            "event_type":   int(self._scalar(g, "event_type", default=-1)),
            # rank-0 fq prompt bases carry the PDG in event_type only (11 = e-, 13 = mu-)
            "particle_pdg": int(self._scalar(g, "particle_pdg", alt="primary_pdg",
                                             default=self._scalar(g, "event_type", default=0))),
            "vertex":    self._vec3(g, ("vertex_x", "vertex_y", "vertex_z"),
                                    alt=("primary_vertex_x", "primary_vertex_y",
                                         "primary_vertex_z")),
            "direction": self._vec3(g, ("particle_dir_x", "particle_dir_y", "particle_dir_z"),
                                    alt=("primary_direction_x", "primary_direction_y",
                                         "primary_direction_z")),
            "start":     self._vec3(g, ("particle_start_x", "particle_start_y",
                                        "particle_start_z"),
                                    alt=("primary_vertex_x", "primary_vertex_y",
                                         "primary_vertex_z")),
            "stop":      self._vec3(g, ("particle_stop_x", "particle_stop_y",
                                        "particle_stop_z")),
        }

        meta["vat_pred"] = preds
        meta["momentum"] = self._scalar(g, "momentum")
        fq = self._load_fq(g, N, meta) if self.fq_available else {}
        if not self.fq_available and {"fq1r_p", "fq1r_dir", "fq1r_vtx"} <= set(g.keys()):
            # official fiTQun 1R values only (no per-PMT maps): reconstructed p, direction, vertex
            d = np.asarray(g["fq1r_dir"][:], float)
            meta["fq_fit"] = {"hyp": "e" if abs(meta.get("particle_pdg", 11)) == 11 else "mu",
                              "p": float(np.ravel(g["fq1r_p"][()])[0]), "dir": d / np.linalg.norm(d),
                              "vtx": np.asarray(g["fq1r_vtx"][:], float)}
        if "selection_role" in g:
            meta["selection_role"] = _text(g["selection_role"][()])
            meta["selection_kin"] = _text(g["selection_kin"][()]) if "selection_kin" in g else ""
        return {"charge": charge_dense, "time": time_dense, "meta": meta, "attn": attn, "fq": fq}

    def _load_fq(self, g, N: int, meta: dict) -> dict[str, np.ndarray]:
        """fiTQun 1R maps over EVERY PMT fiTQun considers (hit or not), dense by geometry row.

        fiTQun index i = the file's tube_id convention (cable - 1). PMTs fiTQun ignores
        (flgHit = -1: missing, bad channel, hit in the microsecond before the window) are NaN.
        Keys: mu (predicted charge), nll_e / nll_mu (-lnL of the PMT, charge + time),
        dnll (= nll_mu - nll_e, > 0 favours e), fish_p / fish_dir / fish_vtx (Fisher
        information of the PMT on p, direction, vertex, divided by its mean over the PMTs).
        The predicted charge and the Fisher maps use the hypothesis of the true particle.
        """
        hyp = "e" if abs(meta.get("particle_pdg", 11)) == 11 else "mu"
        hit = g["fq_hit"][:]
        idx = np.arange(hit.size)
        rows = idx + (1 - self._base)
        ok = (rows >= 1) & (rows <= N - 1) & (hit >= 0)
        rows = rows[ok]

        def dense(v: np.ndarray) -> np.ndarray:
            out = np.full(N, np.nan, dtype=np.float32)
            out[rows] = np.asarray(v, dtype=np.float64)[ok]
            return out

        nll = {h: g[f"fq_{h}_nlq"][:].astype(np.float64) + g[f"fq_{h}_nlt"][:] for h in ("e", "mu")}
        grad = g[f"fq_{hyp}_grad"][:].astype(np.float64)              # d/d(x,y,z,t,th,ph,p)
        X = g[f"fq_{hyp}_X"][:]
        sin_t = max(abs(np.sin(X[4])), 1e-6)
        fish = {"p": grad[6] ** 2,
                "dir": grad[4] ** 2 + (grad[5] / sin_t) ** 2,
                "vtx": grad[0] ** 2 + grad[1] ** 2 + grad[2] ** 2}
        out = {"mu": dense(g[f"fq_{hyp}_mu"][:]),
               "nll_e": dense(nll["e"]), "nll_mu": dense(nll["mu"]),
               "dnll": dense(nll["mu"] - nll["e"])}
        for k, f in fish.items():
            m = f[ok].mean()
            out[f"fish_{k}"] = dense(f / m if m > 0 else f)
        # fiTQun fit of the true hypothesis, for the info panel
        Xe = {h: g[f"fq_{h}_X"] for h in ("e", "mu")}
        d = np.array([np.sin(X[4]) * np.cos(X[5]), np.sin(X[4]) * np.sin(X[5]), np.cos(X[4])])
        meta["fq_fit"] = {"hyp": hyp, "p": float(X[6]), "dir": d, "vtx": np.asarray(X[:3], float),
                          "nll_e": float(Xe["e"].attrs["nll"]), "nll_mu": float(Xe["mu"].attrs["nll"])}
        return out

    # ── helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _scalar(
        g: h5py.Group,
        key: str,
        alt: str | None = None,
        default: float = float("nan"),
    ) -> float:
        """Read a per-event scalar; for vector fields (e.g. per-primary) take the first.

        Falls back to ``alt`` (a differently-named field in another schema) when
        ``key`` is absent, then to ``default``.
        """
        for k in (key, alt):
            if k is None or k not in g:
                continue
            arr = np.asarray(g[k][()])
            if arr.ndim == 0:
                return float(arr)
            if arr.size:
                return float(arr.reshape(-1)[0])
        return default

    def _vec3(
        self,
        g: h5py.Group,
        keys: tuple[str, str, str],
        alt: tuple[str, str, str] | None = None,
    ) -> np.ndarray:
        """Assemble a 3-vector from three scalar fields, with an alternate name set."""
        if all(k in g for k in keys):
            return np.array([self._scalar(g, k) for k in keys])
        if alt and all(k in g for k in alt):
            return np.array([self._scalar(g, k) for k in alt])
        return np.array([np.nan, np.nan, np.nan])
