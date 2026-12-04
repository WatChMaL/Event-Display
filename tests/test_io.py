"""Every reader on synthetic files: format detection, base resolution, hit placement, truth."""

import h5py
import numpy as np
import pytest

from conftest import N_EVENTS, SEG_DIGI, _event_hits
from watchmal_display.io import detect_format, open_file
from watchmal_display.io.flat import FlatReader, direction_from_angles
from watchmal_display.io.hierarchical import HierarchicalReader
from watchmal_display.io.segmented import SegmentedReader
from watchmal_display.particles import to_pdg


def test_detect_format(hier_h5, flat_h5, seg_files):
    assert detect_format(hier_h5(1)) == "hierarchical"
    assert detect_format(flat_h5) == "flat"
    assert detect_format(seg_files[0]) == "segmented"
    assert detect_format("x.root") == "skdetsim"


# ── hierarchical ─────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("base", [0, 1])
def test_hierarchical_puts_hits_on_the_same_pmts_whatever_the_base(hier_h5, geometry, base):
    with HierarchicalReader(hier_h5(base), geometry, map_providers=[]) as r:
        assert r.tube_id_base == base and r.n_events == N_EVENTS
        ev = r.load_event(3)
    tube, time, charge = _event_hits(3)
    assert ev.hit_rows().tolist() == sorted(set(tube.tolist()))
    # PMT 13 hit twice: the earliest hit (123 ns, 2 p.e.) wins, not the later 50 p.e. one
    assert ev.time[13] == 123.0 and ev.charge[13] == 2.0
    assert ev.meta["n_repeats_dropped"] == 1


def test_hierarchical_keep_multihit_is_last_write(hier_h5, geometry):
    with HierarchicalReader(hier_h5(1), geometry, reduce_multihit=False, map_providers=[]) as r:
        ev = r.load_event(0)
    assert ev.charge[10] == 50.0


def test_hierarchical_scan_when_undeclared(hier_h5, geometry):
    # event 0 hits tube_id 0 when written 0-based: the scan proves it
    with HierarchicalReader(hier_h5(0, declare=False), geometry, map_providers=[]) as r:
        assert r.tube_id_base == 0


def test_hierarchical_events_sorted_numerically(hier_h5, geometry):
    with HierarchicalReader(hier_h5(1), geometry, map_providers=[]) as r:
        assert r.load_event(10).meta["group"] == "event_10"
        assert r.load_event(2).meta["group"] == "event_2"


def test_hierarchical_refuses_other_layout(tmp_path, geometry):
    p = tmp_path / "x.h5"
    with h5py.File(p, "w") as f:
        f.attrs["layout"] = "event/ring"
        f.create_group("event_0")["tube_ids"] = [1]
    with pytest.raises(ValueError, match="not 'hierarchical'"):
        HierarchicalReader(p, geometry, map_providers=[])


def test_map_provider_hook(hier_h5, geometry):
    from watchmal_display.event import PmtMap

    def provider(group, ctx):
        v = np.full(ctx["n_rows"], np.nan)
        ok = ctx["rows"] >= 0
        v[ctx["rows"][ok]] = 7.0
        ctx["meta"]["provided"] = True
        return {"seven": PmtMap("seven", "seven", v)}

    with HierarchicalReader(hier_h5(1), geometry, map_providers=[provider]) as r:
        ev = r.load_event(0)
    assert ev.meta["provided"] and np.nansum(ev.maps["seven"].values) == 7.0 * ev.n_hit


# ── flat ─────────────────────────────────────────────────────────────────────────────────

def test_flat_reader(flat_h5, geometry):
    with FlatReader(flat_h5, geometry) as r:
        assert r.tube_id_base == 0
        assert r.nhits().tolist() == [4] * N_EVENTS
        ev = r.load_event(1)
    assert ev.hit_rows().tolist() == [2, 11, 31]
    assert ev.meta["particle_pdg"] == 13                     # WatChMaL label 2
    assert ev.meta["momentum"] == pytest.approx(np.sqrt(600.0 ** 2 - 105.658 ** 2))


def test_flat_direction_check_prints_consistent(flat_h5, geometry, capsys):
    with FlatReader(flat_h5, geometry) as r:
        assert r.zenith_axis == 2
        r.load_event(0)
    out = capsys.readouterr().out
    assert "MEASURED" in out and "consistent" in out
    with FlatReader(flat_h5, geometry, zenith_axis=1) as r:
        r.load_event(0)
    assert "MISMATCH" in capsys.readouterr().out


def test_flat_index_set(flat_h5, geometry, tmp_path):
    p = tmp_path / "idx.npz"
    np.savez(p, test_idxs=np.array([5, 7]))
    with FlatReader(flat_h5, geometry, idxs_path=str(p), idxs_set="test_idxs") as r:
        assert r.n_events == 2 and r.load_event(1).meta["file_row"] == 7


def test_direction_from_angles_is_unit():
    d = direction_from_angles(np.array([[0.3, 1.2], [2.0, -0.5]]), 1)
    assert np.allclose(np.linalg.norm(d, axis=1), 1.0)
    assert d[0, 1] == pytest.approx(np.cos(0.3))


def test_to_pdg():
    assert to_pdg([0, 1, 2, 3]).tolist() == [22, 11, 13, 111]
    assert to_pdg([11, 13, 211]).tolist() == [11, 13, 211]
    with pytest.raises(ValueError):
        to_pdg([11, 99999])


# ── segmented ────────────────────────────────────────────────────────────────────────────

def test_segmented_without_truth_is_the_union_of_rings(seg_files, geometry):
    seg, _ = seg_files
    with SegmentedReader(seg, geometry) as r:
        ev = r.load_event(0)
    keys = [s.key for s in ev.sub_events]
    assert keys == [("event",), ("reco", 0), ("reco", 1)]
    ring_q = sum(h[2] for h in SEG_DIGI if h[3][0] > 0)
    assert ev.charge.sum() == pytest.approx(ring_q)
    assert ev.meta["n_true"] == 0 and ev.ring_match == [None, None]


def test_segmented_with_truth_splits_by_photons(seg_files, geometry):
    seg, truth = seg_files
    with SegmentedReader(seg, geometry, truth_path=truth) as r:
        ev = r.load_event(1)
    keys = [s.key for s in ev.sub_events]
    assert keys == [("event",), ("true", 0), ("true", 1), ("reco", 0), ("reco", 1)]
    total = sum(h[2] for h in SEG_DIGI)
    assert ev.charge.sum() == pytest.approx(total)          # WCSim event, dark noise included
    t0, t1 = ev.sub_event(("true", 0)), ev.sub_event(("true", 1))
    # the mixed hit (tube 7 + event 1 = 8, 4 p.e.) is shared 2 / 2
    assert t0.charge[8] == pytest.approx(2.0) and t1.charge[8] == pytest.approx(2.0)
    assert t0.charge.sum() + t1.charge.sum() == pytest.approx(total - 1.0)
    assert ev.ring_match == [0, 1]
    p = ev.meta["true_parents"]
    assert [x["pdg"] for x in p] == [13, 11]
    # first-photon labelling gives primary 1 the whole mixed hit
    assert p[0]["pe_first_photon"] == pytest.approx(8.0) and p[0]["pe"] == pytest.approx(6.0)


def test_segmented_wrong_truth_is_disabled_loudly(seg_files, geometry, tmp_path):
    seg, truth = seg_files
    bad = tmp_path / "bad_truth.h5"
    with h5py.File(truth) as src, h5py.File(bad, "w") as dst:
        src.copy("events", dst)
        h = dst["events/digi_hits"][()]
        h["time_ns"] += 1000.0
        del dst["events/digi_hits"]
        dst["events/digi_hits"] = h
    with SegmentedReader(seg, geometry, truth_path=bad) as r:
        with pytest.warns(UserWarning, match="wrong truth file"):
            ev = r.load_event(0)
    assert ev.meta["n_true"] == 0


def test_open_file_auto(seg_files, geometry):
    r = open_file(seg_files[0], geometry)
    assert isinstance(r, SegmentedReader)
    r.close()


def test_flat_zenith_axis_measured_on_a_y_zenith_file(tmp_path, flat_h5, geometry):
    """HKFD_Dec2025 trap: zenith about y, no attribute. Measured, not assumed to be z."""
    p = tmp_path / "yzen.h5"
    with h5py.File(flat_h5) as src, h5py.File(p, "w") as dst:
        for k in src:
            src.copy(k, dst)
        a = src["angles"][()]
        d = direction_from_angles(a, 1)
        for c, col in zip("xyz", d.T):
            del dst[f"particle_dir_{c}"]
            dst[f"particle_dir_{c}"] = col
    with FlatReader(p, geometry) as r:
        assert r.zenith_axis == 1
