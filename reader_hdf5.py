"""
GhostHunter HDF5 event reader.

GhostHunter stores one HDF5 group per event (``event_0``, ``event_1``, …). Each
group holds per-hit arrays (``tube_ids`` / ``pmt_charge`` / ``pmt_time``, all of
length ``n_digi_hits``) plus per-event scalars (``energy``, ``vertex_{x,y,z}``,
``particle_dir_{x,y,z}``, …). PMT positions are looked up from the same geometry
NPZ used by the SKDETSIM reader, via ``tube_ids`` (1-based, shared ID space).

This reader produces the exact same ``{"charge", "time", "meta"}`` payload as
``SKDETSIMReader.load_event`` so the display / info-panel layer is unchanged.

Two GhostHunter schemas are handled transparently:
- flat converter output (``vertex_x``, ``particle_dir_x``, ``particle_stop_x``, …)
- ``ghosthunter_hierarchical_v1`` (``primary_vertex_x`` (n_pri,), ``primary_pdg``,
  ``t0`` …) — per-event scalars are taken from the first primary.

Group names sort lexically (``event_0, event_1, event_10, …``), so events are
indexed by their parsed integer suffix, not by listing order.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import h5py
import numpy as np

from .geometry import SKGeometry


class GhostHunterReader:
    """Lazy reader for GhostHunter per-event-group HDF5 files."""

    def __init__(
        self,
        file_path: str | Path,
        geometry: SKGeometry,
        pmt_source: str = "hits",
    ) -> None:
        self.path = Path(file_path)
        self._geom = geometry
        # Kept only so MainWindow's PMT-source button has something to read; this
        # format has a single hit set, so set_pmt_source() always declines.
        self._pmt_source = pmt_source

        self._file = h5py.File(str(self.path), "r", locking=False)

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

        # Dense arrays indexed by tube_id (index 0 = dummy), as the display expects.
        N = self._geom.max_id + 1
        charge_dense = np.zeros(N, dtype=np.float32)
        time_dense   = np.full(N, np.inf, dtype=np.float32)

        mask = (tube_ids >= 1) & (tube_ids <= N - 1)
        charge_dense[tube_ids[mask]] = charges[mask]
        time_dense[tube_ids[mask]]   = times[mask]

        meta: dict[str, Any] = {
            "event_idx":    idx,
            "energy":       self._scalar(g, "energy", alt="primary_initial_energy"),
            "dwall":        self._scalar(g, "dwall"),
            "towall":       self._scalar(g, "towall"),
            "nhits":        int(tube_ids.size),
            "n_digi_hits":  int(self._scalar(g, "n_digi_hits", default=tube_ids.size)),
            "trigger_time": self._scalar(g, "trigger_time", alt="t0"),
            "event_type":   int(self._scalar(g, "event_type", default=-1)),
            "particle_pdg": int(self._scalar(g, "particle_pdg", alt="primary_pdg",
                                             default=0)),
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

        return {"charge": charge_dense, "time": time_dense, "meta": meta}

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
