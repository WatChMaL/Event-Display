"""
Reader for ring-segmented HDF5 files (``layout="event/ring"``):

    /event_XXXXXX/ring_K/{tube_ids, pmt_charge, pmt_time}         (n_hits,) per ring
    /event_XXXXXX/ring_K/{energy, event_type, vertex_[xyz], particle_dir_[xyz], ...}
    /event_XXXXXX/ring_K attrs: dominant_dice, matched_parent_track_id, source, ...
    /event_XXXXXX attrs: src_event (row in the WCSim file of the root attribute src_file)

written by the multi-ring segmentation (M. Elbaz's RingSegmentor, ``segmented_events_v2``) and
by Z. Hu's ``Root2h5*.py``. Their tube_id bases differ (1-based and 0-based), so the base goes
through the same cascade as every other reader.

Each :class:`~watchmal_display.event.Event` carries sub-events, one panel each:

* ``("event",)`` — the whole event. Without truth: the union of the rings (a PMT shared by
  rings gets the sum of its charges and its earliest time; hits in no ring are missing). With
  truth: the real digitized event of the WCSim file, dark noise included.
* ``("true", j)`` — with truth: the hits of true primary j, each hit shared between primaries
  by photon count (:meth:`WCSimTruth.photon_split`), so a PMT on two overlapping rings is in both.
* ``("reco", k)`` — ring k, under the true particle it is matched to (``Event.ring_match``).

The segmented files hold only the predicted rings (``write_true=False``); the truth lives in
the WCSim file named by ``src_file``/``src_event``. A truth file whose hits do not contain
>= 99 % of the ring hits of an event is the wrong file: truth is disabled for that event, loudly.

Port of ``LoadSegData`` (``analysis/load_seg_h5_data.py``, WatChMaL fork PR #15), made lazy (the
original read every ring scalar of every event at open time) and stateless (it mutated
``hit_*`` attributes, so callers depended on call order).
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any, Optional

import h5py
import numpy as np

from ..detectors import _text, resolve_tube_id_base
from ..event import Event, SubEvent, dense_from_hits
from ..geometry import Geometry
from ..particles import symbol
from .wcsim_truth import WCSimTruth


class SegmentedReader:
    format = "segmented"

    def __init__(self, file_path: str | Path, geometry: Geometry, tube_id_base: int | None = None,
                 truth_path: str | Path | None = None, truth_tube_id_base: int = 1) -> None:
        self.path = Path(file_path)
        self.geometry = geometry
        self._file = h5py.File(str(self.path), "r", locking=False)
        f = self._file
        try:
            self.file_attrs = dict(f.attrs)
            self.event_names = [k for _, k in sorted((int(k[6:]), k) for k in f
                                                       if k.startswith("event_") and k[6:].isdigit())]
            if not self.event_names:
                raise KeyError(f"no event_<i> groups in {self.path}")

            def sample():
                for name in self.event_names[:200]:
                    for k in f[name]:
                        if k.startswith("ring_"):
                            yield f[name][k]["tube_ids"][()]
            decision = resolve_tube_id_base(f.attrs, sample(), geometry.max_id, cli_base=tube_id_base)
            self._base = decision.value
            print(f"[segmented] {self.path.name}: {decision}")
            print(f"[segmented] {self.n_events} events, format "
                  f"{_text(f.attrs.get('format', '?'))}, geometry {geometry.detector}")
        except Exception:
            f.close()
            raise
        self.truth = WCSimTruth(truth_path, geometry.max_id, truth_tube_id_base) if truth_path else None
        if self.truth is None:
            src = _text(self.file_attrs.get("src_file", "")) or _text(
                f[self.event_names[0]].attrs.get("src_file", ""))
            print(f"[segmented] no truth file: panels = whole event (sum of rings) + rings"
                  + (f". The WCSim source is {src} (pass --truth)" if src else ""))

    @property
    def n_events(self) -> int:
        return len(self.event_names)

    @property
    def tube_id_base(self) -> int:
        return self._base

    @property
    def has_truth(self) -> bool:
        return self.truth is not None

    def close(self) -> None:
        self._file.close()
        if self.truth is not None:
            self.truth.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    # ── raw access ────────────────────────────────────────────────────────────

    def ring_names(self, idx: int) -> list[str]:
        g = self._file[self.event_names[idx]]
        return sorted((k for k in g if k.startswith("ring_")), key=lambda k: int(k.split("_")[1]))

    def ring_hits(self, idx: int, ring: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(geometry rows, time, charge) of one ring."""
        R = self._file[self.event_names[idx]][self.ring_names(idx)[ring]]
        rows = R["tube_ids"][()].astype(np.int64) + (1 - self._base)
        if rows.size and (rows.min() < 1 or rows.max() >= self.geometry.n_rows):
            raise ValueError(f"event {idx} ring {ring}: tube_ids out of the geometry with base "
                             f"{self._base} - wrong --tube-id-base or --geometry?")
        return rows, R["pmt_time"][()].astype(float), R["pmt_charge"][()].astype(float)

    def src_event(self, idx: int) -> int:
        a = self._file[self.event_names[idx]].attrs
        return int(a["src_event"]) if "src_event" in a else idx

    # ── event ─────────────────────────────────────────────────────────────────

    def load_event(self, idx: int) -> Event:
        if not 0 <= idx < self.n_events:
            raise IndexError(f"event {idx} out of range [0, {self.n_events})")
        n_rows = self.geometry.n_rows
        g = self._file[self.event_names[idx]]
        names = self.ring_names(idx)
        rings = [self.ring_hits(idx, k) for k in range(len(names))]
        info = [self._ring_info(g[n]) for n in names]

        if rings:
            rows = np.concatenate([r[0] for r in rings])
            t = np.concatenate([r[1] for r in rings])
            q = np.concatenate([r[2] for r in rings])
        else:
            rows, t, q = (np.array([], dtype=np.int64), np.array([]), np.array([]))

        parents = self._true_parents(idx, rows, t, info) if self.truth is not None else []
        subs: list[SubEvent] = []
        if parents:
            h = self.truth.digi_hits(self.src_event(idx))
            srow, sprim, frac = self.truth.photon_split(self.src_event(idx))
            ev_q, ev_t = dense_from_hits(h["row"], h["time"], h["charge"], n_rows, "sum")
            noise = float((h["charge"][srow] * frac)[sprim < 0].sum())
            subs.append(SubEvent(("event",), ["whole event (WCSim)",
                                              f"{h['charge'].sum():.0f} p.e. · dark noise {noise:.0f}"],
                                 "Event", ev_q, ev_t))
            for j, p in enumerate(parents):
                sel = sprim == p["track_id"]
                r = srow[sel]
                pq, pt = dense_from_hits(h["row"][r], h["time"][r], h["charge"][r] * frac[sel],
                                         n_rows, "sum")
                ring = f"→ ring {p['ring']}" if p["ring"] is not None else "· no ring"
                subs.append(SubEvent(("true", j), [f"true · {symbol(p['pdg'])} {p['energy']:.0f} MeV",
                                                   f"track {p['track_id']} · {p['pe']:.0f} p.e. {ring}"],
                                     f"True {symbol(p['pdg'])} {p['energy']:.0f}", pq, pt))
        else:
            ev_q, ev_t = dense_from_hits(rows, t, q, n_rows, "sum")
            subs.append(SubEvent(("event",), ["whole event", "(sum of rings)"], "Event", ev_q, ev_t))

        for k, ((rr, rt, rq), a) in enumerate(zip(rings, info)):
            rq_d, rt_d = dense_from_hits(rr, rt, rq, n_rows, "sum")
            title = [f"{'reco ring' if a['source'] == 'pred' else 'ring'} {k} · "
                     f"{symbol(a['pdg'])} {a['energy']:.0f} MeV"]
            if a["dice"] is not None:
                title.append(f"dice {a['dice']:.2f}" + (f" · ← track {a['track']}"
                                                        if a["track"] is not None else ""))
            subs.append(SubEvent(("reco", k), title, f"Ring {k}", rq_d, rt_d))

        rank = {p["track_id"]: j for j, p in enumerate(parents)}
        match = [rank.get(a["track"]) if a["track"] is not None else None for a in info]
        vertex = info[0]["vertex"] if info else np.full(3, np.nan)
        primaries = [dict(pdg=a["pdg"], direction=a["direction"], start=a["vertex"],
                          energy=a["energy"], label=f"ring {k}") for k, a in enumerate(info)]
        meta: dict[str, Any] = {
            "event_idx": idx, "group": self.event_names[idx], "src_event": self.src_event(idx),
            "nhits": int(np.count_nonzero(subs[0].charge > 0)), "n_rings": len(names),
            "n_true": len(parents), "tube_id_base": self._base, "vertex": vertex,
            "direction": info[0]["direction"] if info else np.full(3, np.nan),
            "particle_pdg": info[0]["pdg"] if info else 0,
            "energy": float("nan"), "event_type": -1, "trigger_time": float("nan"),
            "primaries": primaries, "true_parents": parents,
            "dwall": info[0]["dwall"] if info else float("nan"),
            "towall": info[0]["towall"] if info else float("nan"),
        }
        print(f"[segmented] {self.event_names[idx]}: {len(parents)} true particles, {len(names)} "
              f"rings, {meta['nhits']} hit PMTs in the whole event")
        return Event(index=idx, charge=subs[0].charge, time=subs[0].time, meta=meta,
                     sub_events=subs, ring_match=match)

    @staticmethod
    def _ring_info(R: h5py.Group) -> dict:
        def s(k, default=float("nan")):
            return float(np.ravel(R[k][()])[0]) if k in R else default
        a = R.attrs
        return dict(pdg=int(s("event_type", 0)), energy=s("energy"),
                    vertex=np.array([s(f"vertex_{c}") for c in "xyz"]),
                    direction=np.array([s(f"particle_dir_{c}") for c in "xyz"]),
                    dwall=s("dwall"), towall=s("towall"),
                    source=_text(a.get("source", "")),
                    dice=float(a["dominant_dice"]) if "dominant_dice" in a else None,
                    track=int(a["matched_parent_track_id"]) if "matched_parent_track_id" in a else None)

    def _true_parents(self, idx: int, rows: np.ndarray, t: np.ndarray, info: list) -> list[dict]:
        """True primaries of the event, or [] when the truth file does not hold this event."""
        src = self.src_event(idx)
        if not 0 <= src < len(self.truth):
            warnings.warn(f"[segmented] event {idx}: src_event {src} not in {self.truth.path}")
            return []
        h = self.truth.digi_hits(src)
        if rows.size:
            ring_keys = set(zip(rows.tolist(), np.round(t * 1000).astype(np.int64).tolist()))
            wc_keys = set(zip(h["row"].tolist(), np.round(h["time"] * 1000).astype(np.int64).tolist()))
            found = len(ring_keys & wc_keys) / len(ring_keys)
            if found < 0.99:
                warnings.warn(f"[segmented] event {idx}: only {found:.1%} of the ring hits are in WCSim "
                              f"event {src} of {self.truth.path} - wrong truth file? Truth disabled.")
                return []
        matched: dict[int, int] = {}
        for k, a in enumerate(info):
            if a["track"] is not None:
                matched.setdefault(a["track"], k)
        part = self.truth.particles(src)
        srow, sprim, frac = self.truth.photon_split(src)
        out = []
        for tid in np.unique(sprim[sprim > 0]):
            row = part[(part["track_id"] == tid) & (part["parent_id"] == 0)]
            ok = row.size > 0
            out.append(dict(
                track_id=int(tid), pdg=int(row["pdg"][0]) if ok else 0,
                energy=float(row["energy_mev"][0]) if ok else float("nan"),
                direction=(np.array([row["dir_x"][0], row["dir_y"][0], row["dir_z"][0]], float)
                           if ok and "dir_x" in row.dtype.names else np.full(3, np.nan)),
                pe=float((h["charge"][srow] * frac)[sprim == tid].sum()),
                pe_first_photon=float(h["charge"][h["primary"] == tid].sum()),
                ring=matched.get(int(tid))))
        return out
