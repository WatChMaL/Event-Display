"""
Reader for hierarchical HDF5 files: one group per event (``event_0``, ``event_1``, ...).

Each group holds per-hit arrays (``tube_ids`` / ``pmt_charge`` / ``pmt_time``) and per-event
scalars. Two schemas are read transparently:

- flat-converter output (``vertex_x``, ``particle_dir_x``, ``particle_stop_x``, ...)
- ``ghosthunter_hierarchical_v1`` (``primary_vertex_x`` (n_pri,), ``primary_pdg``, ``t0`` ...)
  — per-event scalars are taken from the first primary.

The tube_id base is **resolved and printed** at open time, never assumed — see
:func:`watchmal_display.detectors.resolve_tube_id_base`. Super-K files are 0-based, HK and
WCTE 1-based, and every geometry NPZ is 1-based.

A ``layout`` attribute other than ``"hierarchical"`` is refused; a file with none still opens
(legacy files never had one). Groups are indexed by their integer suffix, not by listing order
(``event_10`` sorts before ``event_2``).

A raw ``read_zbs`` mode-0 buffer holds several hits on the same PMT; one value per PMT is drawn,
the **earliest** hit (measured on ``sk_sukap_e-_full.h5``, 200 events: letting the last write
win showed a later time on 10.69 % of hit PMTs, by a median of 8 956 ns).

**Map providers** (the extension hook). ``map_providers`` is a list of callables
``provider(group, ctx) -> dict[str, PmtMap]`` where ``ctx`` holds ``rows`` (geometry row of
each hit, -1 when outside the geometry), ``base``, ``n_rows`` and ``meta`` (writable). Each
returned map is added to ``Event.maps``. Providers registered under the entry-point group
``watchmal_display.map_providers`` are loaded automatically; the core registers none.
"""

from __future__ import annotations

from importlib.metadata import entry_points
from pathlib import Path
from typing import Any, Callable

import h5py
import numpy as np

from ..detectors import _text, resolve_tube_id_base
from ..event import Event, dense_from_hits
from ..geometry import Geometry

MapProvider = Callable[[h5py.Group, dict], dict]


def installed_map_providers() -> list[MapProvider]:
    """Providers registered by installed packages (entry-point group
    ``watchmal_display.map_providers``)."""
    try:
        eps = entry_points(group="watchmal_display.map_providers")
    except TypeError:                                   # Python < 3.10
        eps = entry_points().get("watchmal_display.map_providers", [])
    out = []
    for ep in eps:
        out.append(ep.load())
        print(f"[hierarchical] map provider {ep.name} ({ep.value})")
    return out


class HierarchicalReader:
    format = "hierarchical"

    def __init__(self, file_path: str | Path, geometry: Geometry, tube_id_base: int | None = None,
                 reduce_multihit: bool = True, map_providers: list[MapProvider] | None = None) -> None:
        self.path = Path(file_path)
        self.geometry = geometry
        self._reduce_multihit = reduce_multihit
        self._providers = installed_map_providers() if map_providers is None else list(map_providers)
        self._file = h5py.File(str(self.path), "r", locking=False)
        try:
            layout = self._file.attrs.get("layout")
            if layout is not None and _text(layout) != "hierarchical":
                raise ValueError(
                    f"{self.path}: layout={_text(layout)!r} is not 'hierarchical'. This reader "
                    f"only reads event_<i> groups; open the file with its own format.")
            pairs = sorted((int(k[6:]), k) for k in self._file
                           if k.startswith("event_") and k[6:].isdigit())
            self._names = [k for _, k in pairs]
            if not self._names:
                raise KeyError(f"no 'event_<i>' groups in {self.path}. Top-level keys: "
                               f"{list(self._file.keys())[:10]}")
            sample = (self._file[n]["tube_ids"][:] for n in self._names[:200])
            decision = resolve_tube_id_base(self._file.attrs, sample, geometry.max_id,
                                            cli_base=tube_id_base)
            self._base = decision.value
            print(f"[hierarchical] {self.path.name}: {decision}")
            print(f"[hierarchical] {self.n_events} events, geometry {geometry.detector}, multi-hit "
                  f"reduction {'on (earliest per PMT)' if reduce_multihit else 'OFF'}")
            self._warned = False
        except Exception:
            self._file.close()
            raise

    @property
    def n_events(self) -> int:
        return len(self._names)

    @property
    def tube_id_base(self) -> int:
        return self._base

    def close(self) -> None:
        self._file.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def load_event(self, idx: int) -> Event:
        if not 0 <= idx < self.n_events:
            raise IndexError(f"event {idx} out of range [0, {self.n_events})")
        g = self._file[self._names[idx]]
        tube_ids = g["tube_ids"][:].astype(np.int64)
        charges = g["pmt_charge"][:].astype(np.float64)
        times = g["pmt_time"][:].astype(np.float64)
        n_rows = self.geometry.n_rows

        rows = tube_ids + (1 - self._base)
        inside = (rows >= 1) & (rows < n_rows)
        n_out = int((~inside).sum())
        if n_out and not self._warned:
            self._warned = True
            print(f"[hierarchical] WARNING event {idx}: {n_out}/{tube_ids.size} hits fall outside "
                  f"the geometry with base={self._base} (first: "
                  f"{np.unique(tube_ids[~inside])[:10].tolist()}). A base or geometry mismatch, "
                  f"not noise: check --tube-id-base and --geometry.")
        r, t, q = rows[inside], times[inside], charges[inside]
        n_dropped = int(r.size - np.unique(r).size)
        if self._reduce_multihit:
            charge, time = dense_from_hits(r, t, q, n_rows, charge_rule="earliest")
        else:                                           # last write wins, as the old display did
            charge = np.zeros(n_rows, np.float32)
            time = np.full(n_rows, np.inf, np.float32)
            charge[r], time[r] = q, t
            n_dropped = 0

        meta: dict[str, Any] = {
            "event_idx": idx,
            "group": self._names[idx],
            "energy": _scalar(g, "energy", alt="primary_initial_energy"),
            "momentum": _scalar(g, "momentum"),
            "dwall": _scalar(g, "dwall"),
            "towall": _scalar(g, "towall"),
            "nhits": int(tube_ids.size),
            "n_repeats_dropped": n_dropped if self._reduce_multihit else 0,
            "n_out_of_geometry": n_out,
            "tube_id_base": self._base,
            "n_digi_hits": int(_scalar(g, "n_digi_hits", default=tube_ids.size)),
            "trigger_time": _scalar(g, "trigger_time", alt="t0"),
            "event_type": int(_scalar(g, "event_type", default=-1)),
            # rank-0 prompt bases carry the PDG in event_type only (11 = e-, 13 = mu-)
            "particle_pdg": int(_scalar(g, "particle_pdg", alt="primary_pdg",
                                        default=_scalar(g, "event_type", default=0))),
            "vertex": _vec3(g, "vertex_{}", "primary_vertex_{}"),
            "direction": _vec3(g, "particle_dir_{}", "primary_direction_{}"),
            "start": _vec3(g, "particle_start_{}", "primary_vertex_{}"),
            "stop": _vec3(g, "particle_stop_{}"),
        }
        if "selection_role" in g:
            meta["selection_role"] = _text(g["selection_role"][()])
            meta["selection_kin"] = _text(g["selection_kin"][()]) if "selection_kin" in g else ""

        ev = Event(index=idx, charge=charge, time=time, meta=meta)
        if self._providers:
            ctx = {"rows": np.where(inside, rows, -1), "base": self._base, "n_rows": n_rows,
                   "meta": meta, "tube_ids": tube_ids}
            for provider in self._providers:
                ev.maps.update(provider(g, ctx))
        return ev


def _scalar(g: h5py.Group, key: str, alt: str | None = None, default: float = float("nan")) -> float:
    """A per-event scalar; the first entry of a per-primary vector; ``alt`` then ``default``."""
    for k in (key, alt):
        if k is None or k not in g:
            continue
        arr = np.asarray(g[k][()])
        if arr.ndim == 0:
            return float(arr)
        if arr.size:
            return float(arr.reshape(-1)[0])
    return default


def _vec3(g: h5py.Group, fmt: str, alt: str | None = None) -> np.ndarray:
    for pattern in (fmt, alt):
        if pattern is None:
            continue
        keys = [pattern.format(c) for c in "xyz"]
        if all(k in g for k in keys):
            return np.array([_scalar(g, k) for k in keys])
    return np.full(3, np.nan)
