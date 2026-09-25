"""The physical test: the right tube_id base makes the time residual narrower.

A wrong base is not a crash, it is a quiet mis-attribution — every hit assigned to the PMT one
row below, ~70 cm away in the median and over 10 m for the hits on a barrel/cap boundary. No
unit test on array indices can catch that; only physics can.

With the true vertex from the file, a hit's time residual is

    r = t_hit − d(PMT, vertex) / v,   v = c / n = 22.37 cm/ns  (n ≈ 1.34)

Read with the correct base, r concentrates on the prompt Cherenkov peak. Read one PMT off, the
distance term picks up the PMT-to-PMT spacing as noise and the distribution widens. The test
asserts the direction of that inequality, and prints both spreads so the margin is visible
rather than asserted.
"""

import os
import sys

import h5py
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

V_LIGHT_WATER = 22.37  # cm/ns, c/n with n = 1.34 (workspace convention)

H5 = "/Users/erwan/work/mc_prods/sk_sukap_smoke/sk_sukap_e-_prompt.h5"
GEO = "/Users/erwan/work/geom/sk_pmt_geom_dump_from_neut.npz"
N_EVENTS = 300


def _residual_iqr(h5_path, geo_path, base, n_events=N_EVENTS, per_event_t0=False):
    """IQR of the time residual when the file is READ as if it were `base`-based.

    ``t_vtx`` is not in the file -- SKDETSIM's ``timvc`` was never propagated -- and it varies
    by ~19 ns from event to event, which dominates the raw residual and dilutes the effect
    being measured. ``per_event_t0`` removes it by the per-event median of the residual, the
    workspace's usual estimator: it absorbs a geometric bias, so it is fine for comparing
    shapes and not for an absolute residual, which is exactly this test's use.
    """
    g = np.load(geo_path, allow_pickle=False)
    ids = g["tube_id"].astype(int)
    pos = np.zeros((int(ids.max()) + 1, 3))
    pos[ids] = g["position"].astype(float)
    n_pmt = int(ids.max())

    res = []
    with h5py.File(h5_path, "r") as h:
        names = [k for k in h.keys() if k.startswith("event_") and not k.endswith("_mask")]
        names.sort(key=lambda k: int(k.split("_")[1]))
        for name in names[:n_events]:
            ev = h[name]
            tube = ev["tube_ids"][:].astype(int)
            t = ev["pmt_time"][:].astype(float)
            if tube.size == 0:
                continue
            vtx = np.array([float(ev[f"vertex_{a}"][()]) for a in "xyz"])
            rows = tube + (1 - base)
            keep = (rows >= 1) & (rows <= n_pmt)
            d = np.linalg.norm(pos[rows[keep]] - vtx, axis=1)
            r_ev = t[keep] - d / V_LIGHT_WATER
            if per_event_t0 and r_ev.size:
                r_ev = r_ev - np.median(r_ev)
            res.append(r_ev)
    r = np.concatenate(res)
    q25, q75 = np.percentile(r, [25, 75])
    return float(q75 - q25), r.size


@pytest.mark.skipif(not (os.path.exists(H5) and os.path.exists(GEO)),
                    reason="SK smoke data or geometry not available")
def test_the_declared_base_gives_a_narrower_time_residual_than_the_wrong_one():
    # The file declares tube_id_base = 0.
    with h5py.File(H5, "r") as h:
        assert int(h.attrs["tube_id_base"]) == 0

    for label, t0 in (("raw residual", False), ("per-event t0 removed", True)):
        iqr_right, n_right = _residual_iqr(H5, GEO, base=0, per_event_t0=t0)
        iqr_wrong, n_wrong = _residual_iqr(H5, GEO, base=1, per_event_t0=t0)
        print(f"\n[physics] {label}, {n_right} hits")
        print(f"[physics]   base 0 (declared): IQR = {iqr_right:6.2f} ns")
        print(f"[physics]   base 1 (wrong)   : IQR = {iqr_wrong:6.2f} ns")
        print(f"[physics]   widening = {iqr_wrong - iqr_right:+.2f} ns "
              f"({100 * (iqr_wrong / iqr_right - 1):+.1f} %)")
        assert iqr_right < iqr_wrong, (
            f"{label}: the declared base 0 gives IQR {iqr_right:.2f} ns and the wrong base 1 "
            f"{iqr_wrong:.2f} ns. The declared base is not the narrower one, so either the "
            f"declaration or the geometry is wrong."
        )


@pytest.mark.skipif(not (os.path.exists(H5) and os.path.exists(GEO)),
                    reason="SK smoke data or geometry not available")
def test_reading_a_base_0_file_as_base_1_loses_the_hits_of_pmt_0():
    # Not a silent loss any more: the reader counts and reports them.
    sys.path.insert(0, os.path.dirname(os.path.dirname(
        os.path.dirname(os.path.abspath(__file__)))))
    from event_display.geometry import SKGeometry
    from event_display.reader_hdf5 import GhostHunterReader

    geom = SKGeometry.load(GEO, verbose=False)
    right = GhostHunterReader(H5, geom, tube_id_base=0)
    wrong = GhostHunterReader(H5, geom, tube_id_base=1)
    try:
        # Every hit maps with the declared base.
        assert all(right.load_event(i)["meta"]["n_out_of_geometry"] == 0 for i in range(20))
        # With the wrong base, tube_id n_pmt-1 = 11145 maps to row 11146... still in range,
        # so the loss shows up only on PMT 0; what always changes is the position.
        n_moved = 0
        for i in range(20):
            a = right.load_event(i)["time"]
            b = wrong.load_event(i)["time"]
            n_moved += int((np.isfinite(a) != np.isfinite(b)).sum())
        assert n_moved > 0, "the two bases gave the very same dense arrays, which cannot be"
    finally:
        right.close()
        wrong.close()
