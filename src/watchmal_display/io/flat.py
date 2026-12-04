"""
Reader for WatChMaL flat HDF5 files (``hit_pmt`` / ``hit_time`` / ``hit_charge`` cut by
``event_hits_index``, one row per event in ``energies``, ``labels``, ``positions``, ``angles``...).

Port of ``analysis/load_h5_data.py:LoadData`` (A. Atta, WatChMaL fork PR #13), with the bugs
found in review fixed:

* **Lazy**: nothing per-event is read at open time except the hit index; ``LoadData`` read every
  dataset in full, then indexed it (slow on 10 M-event files).
* **No ``.squeeze()``**: a one-event file kept 0-d arrays and broke indexing.
* **tube_id base resolved**, not assumed. ``LoadData`` indexed the geometry with ``hit_pmt``
  directly, which silently assumes 0-based ids. WatChMaL's ``hit_pmt`` *is* 0-based by
  convention, so that is the default rung here — but it is checked against the data, and a
  ``tube_id_base`` attribute or ``--tube-id-base`` overrides it.
* **Zenith axis resolved**, not assumed. ``angles`` are (zenith, azimuth) about the tank axis;
  ``LoadData(zenith_axis=2)`` was wrong on files following the HKFD_Dec2025 convention (zenith
  about y, attribute ``angles_zenith_axis=1``: cos(true, derived) = 0.49 instead of 0.997). Order:
  argument, then the ``angles_zenith_axis`` attribute, then the axis measured against
  ``particle_dir_{x,y,z}`` when the file has them (median cosine > 0.999 on 200 events), then 2
  (z, the axis of the geometry NPZs), printed as an assumption. When the file also stores ``particle_dir_{x,y,z}``, those are used and
  the derived direction is compared against them on the first event, loudly.
* Labels: WatChMaL 0-3 or PDG codes, both accepted (``particles.to_pdg``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import h5py
import numpy as np

from ..detectors import BaseDecision, _text, resolve_tube_id_base
from ..event import Event, dense_from_hits
from ..geometry import Geometry
from ..particles import mass, to_pdg

_OPTIONAL_SCALARS = ("dwall", "towall", "trigger_time", "veto", "veto2", "fully_contained",
                     "event_ids", "neutrino_energy", "neutrino_pid")


def direction_from_angles(angles: np.ndarray, zenith_axis: int) -> np.ndarray:
    """Unit vectors from (zenith, azimuth) about ``zenith_axis`` (WatChMaL convention:
    the two transverse components, in axis order, are sinθ cosφ and sinθ sinφ)."""
    angles = np.atleast_2d(angles)
    along = np.cos(angles[:, 0])
    trans = np.column_stack((np.sin(angles[:, 0]) * np.cos(angles[:, 1]),
                             np.sin(angles[:, 0]) * np.sin(angles[:, 1])))
    return np.insert(trans, zenith_axis, along, axis=1)


def _measure_zenith_axis(f: h5py.File, n: int = 200) -> Optional[tuple[int, str]]:
    """The axis whose (zenith, azimuth) reading of ``angles`` reproduces ``particle_dir_*``
    (median cosine > 0.999 over the first ``n`` events), or None when no axis does."""
    angles = np.asarray(f["angles"][:n], float).reshape(-1, 2)
    d = np.column_stack([np.ravel(f[f"particle_dir_{c}"][:n]) for c in "xyz"]).astype(float)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    cos = [float(np.median(np.sum(direction_from_angles(angles, ax) * d, axis=1))) for ax in range(3)]
    best = int(np.argmax(cos))
    detail = ", ".join(f"axis {ax}: {c:.3f}" for ax, c in enumerate(cos))
    if cos[best] > 0.999:
        return best, f"MEASURED against particle_dir_* (median cos {detail}); no angles_zenith_axis attribute"
    print(f"[flat] WARNING: no zenith axis reproduces particle_dir_* (median cos {detail})")
    return None


class FlatReader:
    format = "flat"

    def __init__(self, file_path: str | Path, geometry: Geometry, tube_id_base: int | None = None,
                 idxs_path: str | None = None, idxs_set: str | None = None,
                 zenith_axis: int | None = None, charge_rule: str = "earliest") -> None:
        self.path = Path(file_path)
        self.geometry = geometry
        self._charge_rule = charge_rule
        self._file = h5py.File(str(self.path), "r", locking=False)
        f = self._file
        try:
            n_file = int(f["event_hits_index"].shape[0])
            self._hit_index = np.append(f["event_hits_index"][()], f["hit_pmt"].shape[0])
            if idxs_path and idxs_set:
                self.idxs = np.asarray(np.load(idxs_path, allow_pickle=True)[idxs_set]).astype(int)
                print(f"[flat] index set {idxs_set} of {idxs_path}: {self.idxs.size} events")
            else:
                self.idxs = np.arange(n_file)
            if self.idxs.size and (self.idxs.min() < 0 or self.idxs.max() >= n_file):
                raise IndexError(f"index set out of [0, {n_file})")

            self._has_dir = all(f"particle_dir_{c}" in f for c in "xyz")
            measured = _measure_zenith_axis(f) if self._has_dir and "angles" in f else None
            if zenith_axis is not None:
                self.zenith_axis, src = int(zenith_axis), "argument"
            elif "angles_zenith_axis" in f.attrs:
                self.zenith_axis, src = int(f.attrs["angles_zenith_axis"]), "angles_zenith_axis attribute"
            elif measured is not None:
                self.zenith_axis, src = measured
            else:
                self.zenith_axis, src = 2, "ASSUMED (no angles_zenith_axis attribute; z = tank axis)"
            print(f"[flat] zenith axis of `angles`: {self.zenith_axis} ({src}); direction from "
                  f"{'particle_dir_{x,y,z}' if self._has_dir else 'angles'}")

            sample = [f["hit_pmt"][self._hit_index[i]:self._hit_index[i + 1]]
                      for i in range(min(200, n_file))]
            decision = resolve_tube_id_base(
                f.attrs, sample, geometry.max_id, cli_base=tube_id_base,
                convention=BaseDecision(0, "WatChMaL flat convention",
                                        "hit_pmt is 0-based, indexing the geometry rows"))
            self._base = decision.value
            print(f"[flat] {self.path.name}: {decision}")
            print(f"[flat] {self.n_events} events, geometry {geometry.detector}")
            self._checked_dir = False
        except Exception:
            f.close()
            raise

    @property
    def n_events(self) -> int:
        return int(self.idxs.size)

    @property
    def tube_id_base(self) -> int:
        return self._base

    def nhits(self) -> np.ndarray:
        """Hit count of every selected event (cheap: from the index only)."""
        return np.diff(self._hit_index)[self.idxs]

    def close(self) -> None:
        self._file.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def _row(self, key: str, i: int) -> Optional[np.ndarray]:
        return np.asarray(self._file[key][i]) if key in self._file else None

    def load_event(self, idx: int) -> Event:
        if not 0 <= idx < self.n_events:
            raise IndexError(f"event {idx} out of range [0, {self.n_events})")
        f, i = self._file, int(self.idxs[idx])
        a, b = int(self._hit_index[i]), int(self._hit_index[i + 1])
        pmt = f["hit_pmt"][a:b].astype(np.int64)
        rows = pmt + (1 - self._base)
        inside = (rows >= 1) & (rows < self.geometry.n_rows)
        if not inside.all():
            print(f"[flat] WARNING event {idx}: {int((~inside).sum())} hits outside the geometry "
                  f"with base {self._base}")
        charge, time = dense_from_hits(rows[inside], f["hit_time"][a:b][inside],
                                       f["hit_charge"][a:b][inside], self.geometry.n_rows,
                                       charge_rule=self._charge_rule)

        pdg = int(to_pdg([int(np.ravel(f["labels"][i])[0])])[0]) if "labels" in f else 0
        energy = float(np.ravel(f["energies"][i])[0]) if "energies" in f else float("nan")
        m = mass(pdg)
        momentum = float(np.sqrt(max(energy ** 2 - m ** 2, 0.0))) if np.isfinite(m) else float("nan")
        vertex = np.asarray(f["positions"][i], float).reshape(-1)[:3] if "positions" in f \
            else np.full(3, np.nan)
        derived = (direction_from_angles(np.asarray(f["angles"][i], float).reshape(-1, 2),
                                         self.zenith_axis)[0] if "angles" in f else None)
        if self._has_dir:
            direction = np.array([float(np.ravel(f[f"particle_dir_{c}"][i])[0]) for c in "xyz"])
            if derived is not None and not self._checked_dir:
                self._checked_dir = True
                cos = float(np.dot(direction, derived) / np.linalg.norm(direction))
                flag = "consistent" if cos > 0.999 else "MISMATCH: wrong zenith axis?"
                print(f"[flat] check: cos(particle_dir, direction from angles about axis "
                      f"{self.zenith_axis}) = {cos:.4f} on event {idx} — {flag}")
        else:
            direction = derived if derived is not None else np.full(3, np.nan)

        meta: dict[str, Any] = {
            "event_idx": idx, "file_row": i, "nhits": int(b - a), "n_digi_hits": int(b - a),
            "tube_id_base": self._base, "particle_pdg": pdg, "energy": energy,
            "momentum": momentum, "vertex": vertex, "direction": direction,
            "start": vertex, "stop": np.full(3, np.nan), "event_type": -1,
            "trigger_time": float("nan"), "dwall": float("nan"), "towall": float("nan"),
        }
        for key in _OPTIONAL_SCALARS:
            v = self._row(key, i)
            if v is not None:
                meta[key] = float(np.ravel(v)[0])
        if "root_files" in f:
            meta["root_file"] = _text(np.ravel(f["root_files"][i])[0])
        if "neutrino_direction" in f:
            meta["nu_dir"] = np.asarray(f["neutrino_direction"][i], float).reshape(-1)[:3]
            meta["nu_energy"] = meta.pop("neutrino_energy", float("nan"))
        return Event(index=idx, charge=charge, time=time, meta=meta)
