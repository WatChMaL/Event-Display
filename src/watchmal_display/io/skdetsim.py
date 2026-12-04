"""
SKDETSIM ROOT event reader.

Expands sparse (tube_id, charge, time) hit arrays into the dense per-row arrays of
:class:`~watchmal_display.event.Event`. SKDETSIM tube_ids are 1-based cable numbers, the geometry
rows themselves. Needs the ``root`` extra (uproot, awkward).

pmt_source='skam'  → branches: tube_ids / pmt_charge / pmt_time
pmt_source='sktqz' → branches: sktqz_pmt_id / sktqz_pmt_charge / sktqz_pmt_time
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import awkward as ak
import numpy as np
import uproot

from ..event import Event
from ..geometry import Geometry

# Scalar branches always loaded (missing ones are silently skipped)
_META_BRANCHES = [
    "vertex_x", "vertex_y", "vertex_z",
    "particle_dir_x", "particle_dir_y", "particle_dir_z",
    "particle_start_x", "particle_start_y", "particle_start_z",
    "particle_stop_x", "particle_stop_y", "particle_stop_z",
    "energy", "particle_pdg", "event_type",
    "n_digi_hits", "trigger_time", "dwall", "towall", "nhits", "sktqz_nhits",
]

# ML-format scalar branches (event_parser_ml output)
_ML_SCALAR_BRANCHES = [
    "mode", "nu_pdg", "nu_dir_x", "nu_dir_y", "nu_dir_z", "nu_energy", "target_pdg",
    "n_pri", "n_visible_pri", "n_true_rings_v1", "dwall_vertex",
    "n_sec", "n_visible_sec", "n_dcye_truth",
]

# ML-format per-primary vector branches
_ML_VECTOR_BRANCHES = [
    "pri_pdg", "pri_p_x", "pri_p_y", "pri_p_z",
    "pri_start_x", "pri_start_y", "pri_start_z",
    "pri_mass", "pri_iflvc", "pri_towall", "pri_is_visible_30",
]

# Secondary branches loaded only to compute per-primary counts
_ML_SEC_BRANCHES = ["sec_iorgprt"]

_SKAM_KEYS  = ("tube_ids",      "pmt_charge",       "pmt_time")
_SKTQZ_KEYS = ("sktqz_pmt_id", "sktqz_pmt_charge", "sktqz_pmt_time")


class SKDETSIMReader:
    """Lazy reader: opens the ROOT file once, loads one event at a time."""

    format = "skdetsim"

    def __init__(
        self,
        file_path: str | Path,
        geometry: Geometry,
        tree: str = "data",
        pmt_source: str = "skam",
    ) -> None:
        tree_name = tree
        self.path = Path(file_path)
        self.geometry = geometry
        self._geom = geometry
        self._pmt_source = pmt_source

        self._file = uproot.open(str(self.path))
        self._tree = self._file[tree_name]
        self._n_events = int(self._tree.num_entries)

        keys = self._tree.keys()
        if pmt_source == "sktqz":
            id_k, q_k, t_k = _SKTQZ_KEYS
        else:
            id_k, q_k, t_k = _SKAM_KEYS

        if id_k not in keys:
            raise KeyError(
                f"Branch '{id_k}' not found in tree '{tree_name}'. "
                f"Available: {keys[:20]}"
            )
        self._id_key  = id_k
        self._q_key   = q_k
        self._t_key   = t_k
        self._all_keys = keys

        # Only request meta branches that actually exist in the tree
        self._meta_keys = [k for k in _META_BRANCHES if k in keys]

        # ML-format branches (silently empty if opening an old-format file)
        self._ml_scalar_keys = [k for k in _ML_SCALAR_BRANCHES if k in keys]
        self._ml_vector_keys = [k for k in _ML_VECTOR_BRANCHES if k in keys]
        self._ml_sec_keys    = [k for k in _ML_SEC_BRANCHES    if k in keys]

    @property
    def pmt_sources(self) -> list[str]:
        """Hit sets present in the file (the viewer offers a toggle when there are two)."""
        return [n for n, (k, _, _) in (("skam", _SKAM_KEYS), ("sktqz", _SKTQZ_KEYS))
                if k in self._all_keys]

    @property
    def pmt_source(self) -> str:
        return self._pmt_source

    def set_pmt_source(self, source: str) -> bool:
        """Switch PMT branch set. Returns False if branches are absent."""
        id_k, q_k, t_k = _SKTQZ_KEYS if source == "sktqz" else _SKAM_KEYS
        if id_k not in self._all_keys:
            return False
        self._pmt_source = source
        self._id_key = id_k
        self._q_key  = q_k
        self._t_key  = t_k
        return True

    def close(self) -> None:
        self._file.close()

    def __enter__(self) -> "SKDETSIMReader":
        return self

    def __exit__(self, *_) -> None:
        self.close()

    @property
    def n_events(self) -> int:
        return self._n_events

    # ── per-event load ────────────────────────────────────────────────────────

    def load_event(self, idx: int) -> Event:
        if idx < 0 or idx >= self._n_events:
            raise IndexError(f"event {idx} out of range [0, {self._n_events})")

        branches = (
            [self._id_key, self._q_key, self._t_key]
            + self._meta_keys
            + self._ml_scalar_keys
            + self._ml_vector_keys
            + self._ml_sec_keys
        )
        raw = self._tree.arrays(branches, entry_start=idx, entry_stop=idx + 1)

        tube_ids = ak.to_numpy(raw[self._id_key][0]).astype(int)
        charges  = ak.to_numpy(raw[self._q_key][0]).astype(np.float32)
        times    = ak.to_numpy(raw[self._t_key][0]).astype(np.float32)

        # Dense arrays indexed by tube_id (index 0 = dummy)
        N = self._geom.max_id + 1
        charge_dense = np.zeros(N, dtype=np.float32)
        time_dense   = np.full(N, np.inf, dtype=np.float32)

        mask = (tube_ids >= 1) & (tube_ids <= N - 1)
        charge_dense[tube_ids[mask]] = charges[mask]
        time_dense[tube_ids[mask]]   = times[mask]

        # Scalar meta
        def _s(key: str, default=float("nan")):
            if key not in self._meta_keys:
                return default
            v = raw[key][0]
            return v.item() if hasattr(v, "item") else float(v)

        meta: dict[str, Any] = {
            "event_idx":    idx,
            "energy":       _s("energy"),
            "dwall":        _s("dwall"),
            "towall":       _s("towall"),
            "nhits":        int(_s("sktqz_nhits" if self._pmt_source == "sktqz" else "nhits", 0)),
            "n_digi_hits":  int(_s("n_digi_hits", 0)),
            "trigger_time": _s("trigger_time"),
            "event_type":   int(_s("event_type", -1)),
            "particle_pdg": int(_s("particle_pdg", 0)),
            "vertex":  np.array([_s("vertex_x"), _s("vertex_y"), _s("vertex_z")]),
            "direction": np.array([_s("particle_dir_x"), _s("particle_dir_y"), _s("particle_dir_z")]),
            "start":   np.array([_s("particle_start_x"), _s("particle_start_y"), _s("particle_start_z")]),
            "stop":    np.array([_s("particle_stop_x"),  _s("particle_stop_y"),  _s("particle_stop_z")]),
        }

        # ML-format scalars
        if self._ml_scalar_keys:
            def _ms(key, default=float("nan")):
                if key not in self._ml_scalar_keys:
                    return default
                v = raw[key][0]
                return v.item() if hasattr(v, "item") else float(v)

            meta["mode"]           = int(_ms("mode", 0))
            meta["nu_pdg"]         = int(_ms("nu_pdg", 0))
            meta["nu_dir"]         = np.array([_ms("nu_dir_x", 0.),
                                               _ms("nu_dir_y", 0.),
                                               _ms("nu_dir_z", 1.)])
            meta["nu_energy"]      = _ms("nu_energy")
            meta["target_pdg"]     = int(_ms("target_pdg", 0))
            meta["n_pri"]           = int(_ms("n_pri", 0))
            meta["n_visible_pri"]   = int(_ms("n_visible_pri", 0))
            meta["n_true_rings_v1"] = int(_ms("n_true_rings_v1", 0))
            meta["dwall_vertex"]    = _ms("dwall_vertex")
            meta["n_sec"]           = int(_ms("n_sec", 0))
            meta["n_visible_sec"]   = int(_ms("n_visible_sec", 0))
            meta["n_dcye_truth"]    = int(_ms("n_dcye_truth", 0))

        # ML-format per-primary vectors
        if self._ml_vector_keys:
            def _mv(key):
                if key not in self._ml_vector_keys:
                    return []
                return ak.to_numpy(raw[key][0]).tolist()

            pdgs   = _mv("pri_pdg")
            px_arr = _mv("pri_p_x")
            py_arr = _mv("pri_p_y")
            pz_arr = _mv("pri_p_z")
            sx_arr = _mv("pri_start_x")
            sy_arr = _mv("pri_start_y")
            sz_arr = _mv("pri_start_z")
            ms_arr  = _mv("pri_mass")
            fl_arr  = _mv("pri_iflvc")
            tw_arr  = _mv("pri_towall")
            vi_arr  = _mv("pri_is_visible_30")

            def _g(arr, j, default=0.0):
                return float(arr[j]) if j < len(arr) else default

            n_pri = meta.get("n_pri", len(pdgs))
            primaries = []
            for i in range(n_pri):
                p = np.array([_g(px_arr, i), _g(py_arr, i), _g(pz_arr, i)])
                p_mag = float(np.linalg.norm(p))
                primaries.append({
                    "pdg":        int(pdgs[i]) if i < len(pdgs) else 0,
                    "direction":  p / p_mag if p_mag > 1e-6 else np.full(3, np.nan),
                    "p":          p_mag,
                    "start":      np.array([_g(sx_arr, i, np.nan),
                                            _g(sy_arr, i, np.nan),
                                            _g(sz_arr, i, np.nan)]),
                    "mass":       _g(ms_arr, i),
                    "iflvc":      int(fl_arr[i]) if i < len(fl_arr) else -1,
                    "towall":     _g(tw_arr, i, np.nan),
                    "is_visible": bool(vi_arr[i]) if i < len(vi_arr) else False,
                })
            # Per-primary secondary counts via sec_iorgprt
            # SK convention: VCWORK primary i (0-indexed) has GEANT track i+1
            if "sec_iorgprt" in self._ml_sec_keys and primaries:
                iorg_np = np.array(
                    ak.to_numpy(raw["sec_iorgprt"][0]).tolist(), dtype=int
                )
                for i, pri in enumerate(primaries):
                    pri["n_sec"] = int(np.sum(iorg_np == i + 1))
            else:
                for pri in primaries:
                    pri["n_sec"] = 0

            meta["primaries"] = primaries

        return Event(index=idx, charge=charge_dense, time=time_dense, meta=meta)
