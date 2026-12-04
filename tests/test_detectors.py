"""The tube_id base is declared and verified, never guessed.

Five cases, one per branch of the cascade in ``detectors.resolve_tube_id_base``, plus the one
that must fail rather than pick a side.
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from detectors import (  # noqa: E402
    AmbiguousTubeIdBase,
    identify,
    resolve_tube_id_base,
    scan_tube_id_base,
)

N_PMT = 11146  # Super-K


def _hits(*values):
    return [np.array(values, dtype=np.int64)]


# ── the cascade, in order of precedence ───────────────────────────────────────────────────

def test_cli_flag_wins_over_everything():
    d = resolve_tube_id_base({"tube_id_base": 0, "format": "watchmal_flat"},
                             _hits(0, 5), N_PMT, cli_base=1)
    assert (d.value, d.source) == (1, "--tube-id-base flag")


def test_cli_flag_is_validated():
    with pytest.raises(ValueError, match="must be 0 or 1"):
        resolve_tube_id_base({}, _hits(1, 2), N_PMT, cli_base=2)


def test_tube_id_base_attribute_is_used_when_there_is_no_flag():
    # sk_sukap_*.h5 declare tube_id_base = 0, written by sk_root_to_h5.py:136.
    d = resolve_tube_id_base({"tube_id_base": 0}, _hits(5, 6), N_PMT)
    assert (d.value, d.source) == (0, "tube_id_base attribute")


def test_watchmal_flat_format_attribute_implies_base_0():
    # The pgun_ccan files carry format="watchmal_flat" and no tube_id_base; they hold
    # WatChMaL's hit_pmt verbatim, which is 0-based. Measured: [0, 11145]. `format` is now a
    # legacy rung, superseded by the explicit tube_id_base attribute when both are present.
    d = resolve_tube_id_base({"format": "watchmal_flat"}, _hits(5, 6), N_PMT)
    assert d.value == 0
    assert d.source == "legacy format attribute"


def test_format_attribute_is_accepted_as_bytes():
    d = resolve_tube_id_base({"format": b"watchmal_flat"}, _hits(5, 6), N_PMT)
    assert d.value == 0


def test_tube_id_base_contradicting_legacy_format_raises():
    with pytest.raises(ValueError, match="contradicts"):
        resolve_tube_id_base({"tube_id_base": 1, "format": "watchmal_flat"}, _hits(5, 6), N_PMT)


def test_patched_file_is_read_through_tube_id_base():
    d = resolve_tube_id_base({"tube_id_base": 0, "layout": "hierarchical",
                              "source_format": "watchmal_flat", "format": "watchmal_flat"},
                             _hits(5, 6), N_PMT)
    assert (d.value, d.source) == (0, "tube_id_base attribute")


# ── the scan, which can only prove an extreme ─────────────────────────────────────────────

def test_scan_proves_base_0_when_a_tube_id_of_zero_exists():
    d = scan_tube_id_base(_hits(0, 17, 11145), N_PMT)
    assert d.value == 0
    assert "0-based" in d.detail


def test_scan_proves_base_1_when_a_tube_id_equals_n_pmt():
    d = scan_tube_id_base(_hits(1, 17, N_PMT), N_PMT)
    assert d.value == 1
    assert "1-based" in d.detail


def test_scan_refuses_to_choose_when_neither_extreme_was_hit():
    with pytest.raises(AmbiguousTubeIdBase, match="both bases fit"):
        scan_tube_id_base(_hits(1, 17, N_PMT - 1), N_PMT)


def test_the_ambiguity_error_names_the_flag_that_resolves_it():
    with pytest.raises(AmbiguousTubeIdBase, match=r"--tube-id-base"):
        scan_tube_id_base(_hits(1, 17, N_PMT - 1), N_PMT)


def test_scan_rejects_ids_out_of_range_for_both_bases():
    with pytest.raises(AmbiguousTubeIdBase, match="out of range for both bases"):
        scan_tube_id_base(_hits(1, N_PMT + 5), N_PMT)


def test_scan_refuses_an_empty_sample():
    with pytest.raises(AmbiguousTubeIdBase, match="no hit at all"):
        scan_tube_id_base([np.array([], dtype=np.int64)], N_PMT)


def test_scan_accumulates_across_events():
    # No single event reaches an extreme; together they prove 0-based.
    arrays = [np.array([17, 200]), np.array([0, 300])]
    assert scan_tube_id_base(arrays, N_PMT).value == 0


# ── detector identification ───────────────────────────────────────────────────────────────

@pytest.mark.parametrize("n_pmt,name,sensor", [
    (11146, "SK", 25.4),
    (19746, "HK FD", 25.4),
    (1843, "WCTE", 3.81),
])
def test_known_detectors_are_named_from_their_pmt_count(n_pmt, name, sensor):
    det = identify(n_pmt)
    assert det.name == name
    assert det.sensor_radius == pytest.approx(sensor)


def test_an_unknown_detector_is_flagged_rather_than_given_the_sk_radius():
    det = identify(4242)
    assert "unknown" in det.name
    assert not np.isfinite(det.sensor_radius)


# ── the layout guard in the HDF5 reader ───────────────────────────────────────────────────

def _write_minimal_hierarchical_h5(path, layout=None):
    """A single-event hierarchical file, just enough for GhostHunterReader to open it.

    The layout guard fires before the geometry is ever touched, so the reader is given a
    dummy stand-in for it rather than loading one of the real geometry NPZs.
    """
    import h5py

    with h5py.File(path, "w") as h:
        if layout is not None:
            h.attrs["layout"] = layout
        g = h.create_group("event_0")
        g.create_dataset("tube_ids", data=np.array([1, 2], dtype=np.int64))
        g.create_dataset("pmt_charge", data=np.array([1.0, 2.0], dtype=np.float32))
        g.create_dataset("pmt_time", data=np.array([1.0, 2.0], dtype=np.float32))


def test_reader_refuses_a_declared_non_hierarchical_layout(tmp_path):
    path = tmp_path / "flat_layout.h5"
    _write_minimal_hierarchical_h5(path, layout="flat")

    sys.path.insert(0, os.path.dirname(os.path.dirname(
        os.path.dirname(os.path.abspath(__file__)))))
    from event_display.reader_hdf5 import GhostHunterReader

    with pytest.raises(ValueError, match="layout"):
        GhostHunterReader(str(path), geometry=object())


def test_reader_opens_a_file_with_no_layout_attribute_at_all(tmp_path):
    # Legacy files have no `layout` attribute; the guard must not require one. A stand-in
    # geometry (just the two attributes the reader touches before load_event) keeps this test
    # from depending on a real geometry NPZ, which can be avoided since tube_id_base is given
    # explicitly here.
    import types

    path = tmp_path / "no_layout.h5"
    _write_minimal_hierarchical_h5(path, layout=None)

    sys.path.insert(0, os.path.dirname(os.path.dirname(
        os.path.dirname(os.path.abspath(__file__)))))
    from event_display.reader_hdf5 import GhostHunterReader

    geom = types.SimpleNamespace(max_id=2, detector="dummy")
    reader = GhostHunterReader(str(path), geom, tube_id_base=0)
    try:
        assert reader.n_events == 1
    finally:
        reader.close()


def test_reader_refuses_a_declared_flat_layout_even_with_no_event_groups(tmp_path):  # C1
    """The layout guard must fire before the "no event_<i> groups" check: a file that
    declares layout="flat" (or anything not "hierarchical") and also happens to have no
    event_<i> group at all must still raise the informative layout ValueError, not the
    generic "No event_<i> groups found" KeyError -- the two failures look similar from the
    caller's side, but only one of them says which reader the file actually needs."""
    import h5py

    path = tmp_path / "flat_no_events.h5"
    with h5py.File(path, "w") as h:
        h.attrs["layout"] = "flat"  # no event_<i> groups at all

    sys.path.insert(0, os.path.dirname(os.path.dirname(
        os.path.dirname(os.path.abspath(__file__)))))
    from event_display.reader_hdf5 import GhostHunterReader

    with pytest.raises(ValueError, match="layout"):
        GhostHunterReader(str(path), geometry=object())


def test_reader_closes_the_file_handle_when_the_constructor_raises(tmp_path):  # C1
    import h5py

    path = tmp_path / "flat_no_events.h5"
    with h5py.File(path, "w") as h:
        h.attrs["layout"] = "flat"

    sys.path.insert(0, os.path.dirname(os.path.dirname(
        os.path.dirname(os.path.abspath(__file__)))))
    from event_display.reader_hdf5 import GhostHunterReader

    opened: list[h5py.File] = []
    real_init = h5py.File.__init__

    def spy_init(self, *a, **kw):
        real_init(self, *a, **kw)
        opened.append(self)

    with pytest.MonkeyPatch().context() as mp:
        mp.setattr(h5py.File, "__init__", spy_init)
        with pytest.raises(ValueError, match="layout"):
            GhostHunterReader(str(path), geometry=object())

    assert len(opened) == 1
    assert not bool(opened[0])  # h5py.File.__bool__ is False once the handle is closed


# ── the real files, end to end ────────────────────────────────────────────────────────────

REAL = [
    ("/Users/erwan/work/mc_prods/sk_sukap_smoke/sk_sukap_e-_prompt.h5",
     "sk_pmt_geom_dump_from_neut", 0, "tube_id_base attribute"),
    ("/Users/erwan/work/mc_prods/sk_pgun_ccan/sk_pgun_ccan_e-_uniform_1k.h5",
     "sk_pmt_geom_dump_from_neut", 0, "legacy format attribute"),
    ("/Users/erwan/work/mc_prods/wat-repo-test-datasets/h5_datasets/hkfd_e-_rwcs_1k.h5",
     "hyperk_20inch_pmts", 1, "scan"),
    ("/Users/erwan/work/mc_prods/wcte/WCTE_uni_iso_FC_e-_0-1000MeV_TEST.h5",
     "wcte_mpmt_pmts", 1, "scan"),
]


@pytest.mark.parametrize("path,geo,base,source", REAL)
def test_real_files_resolve_to_the_right_base_with_no_hit_lost(path, geo, base, source):
    import h5py

    geo_path = f"/Users/erwan/work/geom/{geo}.npz"
    if not (os.path.exists(path) and os.path.exists(geo_path)):
        pytest.skip(f"data not available: {path}")

    sys.path.insert(0, os.path.dirname(os.path.dirname(
        os.path.dirname(os.path.abspath(__file__)))))
    from event_display.geometry import SKGeometry
    from event_display.reader_hdf5 import GhostHunterReader

    geom = SKGeometry.load(geo_path, verbose=False)
    with h5py.File(path, "r") as h:
        names = [k for k in h.keys() if k.startswith("event_") and not k.endswith("_mask")]
        sample = (h[n]["tube_ids"][:] for n in names[:200])
        d = resolve_tube_id_base(h.attrs, sample, geom.max_id)
    assert d.value == base
    assert d.source == source

    reader = GhostHunterReader(path, geom)
    try:
        for i in (0, 1, 2):
            meta = reader.load_event(i)["meta"]
            assert meta["tube_id_base"] == base
            # The point of the whole exercise: not one hit silently dropped.
            assert meta["n_out_of_geometry"] == 0
    finally:
        reader.close()
