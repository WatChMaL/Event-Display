"""
Per-hit truth of a WCSim HDF5 file (``wcsim_root_to_h5.py``; the ``src_file`` of segmented events).

``/events/digi_hits`` (tube_id **1-based**, time_ns, charge_pe, parent_track_id,
primary_track_id) cut by ``/events/digi_hit_index``; ``/events/particles`` by
``/events/particle_index``; true photons ``/events/hits`` by ``/events/hit_index``, and the photons
of each digitized hit in ``digi_photon_ids`` cut by ``digi_photon_index``.

Two traps, measured on batch_0000 (2026-11-20):

* ``digi_hits.primary_track_id`` is the primary of the **first photon only**: 14 % of the
  digitized hits mix primaries, carrying 42 % of the charge. :meth:`photon_split` shares each
  hit between primaries by photon count instead.
* Per-event reads are cached (the segmentation display used to re-read the same slice three
  times per event).

Port of ``WCSimTruth`` in ``analysis/load_seg_h5_data.py`` (WatChMaL fork PR #15).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import h5py
import numpy as np


class WCSimTruth:
    def __init__(self, path: str | Path, n_pmts: int, tube_id_base: int = 1) -> None:
        self.path = Path(path)
        self.n_pmts = n_pmts
        self.tube_id_base = tube_id_base
        self._file = h5py.File(str(self.path), "r", locking=False)
        ev = self._file["events"]
        self.hit_index = ev["digi_hit_index"][()]
        self.particle_index = ev["particle_index"][()]
        self.photon_hit_index = ev["hit_index"][()]
        self.digi_photon_index = ev["digi_photon_index"][()]
        print(f"[WCSimTruth] {self.path}: {len(self)} events, {int(self.hit_index[-1])} digitized "
              f"hits, tube_id base {tube_id_base}")
        # bound per instance, so the cache dies with the reader
        self.digi_hits = lru_cache(maxsize=16)(self._digi_hits)
        self.photon_split = lru_cache(maxsize=16)(self._photon_split)

    def __len__(self) -> int:
        return len(self.hit_index) - 1

    def close(self) -> None:
        self._file.close()

    def _digi_hits(self, src_event: int) -> dict:
        """Digitized hits of one event: ``row`` (geometry row = 1-based tube_id), time, charge,
        primary (first-photon label, -1 dark noise)."""
        a, b = self.hit_index[src_event], self.hit_index[src_event + 1]
        h = self._file["events/digi_hits"][a:b]
        row = h["tube_id"].astype(np.int64) + (1 - self.tube_id_base)
        if row.size and (row.min() < 1 or row.max() > self.n_pmts):
            raise ValueError(f"{self.path} event {src_event}: tube_id out of range for base "
                             f"{self.tube_id_base} and {self.n_pmts} PMTs")
        return dict(row=row, time=h["time_ns"].astype(float), charge=h["charge_pe"].astype(float),
                    primary=h["primary_track_id"].astype(int))

    def _photon_split(self, src_event: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(digi_row, primary, fraction): one entry per (digitized hit, primary) pair, digi_row
        local to the event, fractions summing to 1 per hit (-1 = dark-noise photons)."""
        a, b = self.hit_index[src_event], self.hit_index[src_event + 1]
        pa, pb = self.digi_photon_index[a], self.digi_photon_index[b]
        ev = self._file["events"]
        ids = ev["digi_photon_ids"][pa:pb]                       # local to the event's photons
        h0, h1 = self.photon_hit_index[src_event], self.photon_hit_index[src_event + 1]
        prim = ev["hits"].fields("primary_track_id")[h0:h1]
        n_ph = np.diff(self.digi_photon_index[a:b + 1])
        digi = np.repeat(np.arange(b - a), n_ph)
        pairs, counts = np.unique(np.stack([digi, prim[ids]], axis=1), axis=0, return_counts=True)
        return pairs[:, 0], pairs[:, 1], counts / n_ph[pairs[:, 0]]

    def particles(self, src_event: int) -> np.ndarray:
        a, b = self.particle_index[src_event], self.particle_index[src_event + 1]
        return self._file["events/particles"][a:b]
