"""Synthetic files for every reader: a mini cylindrical detector and a few events per format.

The mini detector has 48 barrel PMTs (4 rings of 12) and 6 + 6 cap PMTs: 60 PMTs, 1-based ids.
It is not a known detector, so the geometry derives the sensor radius from the PMT spacing.
Every fixture is built in a pytest tmp dir: no test touches a production file (those are the
``realdata`` tests, opt-in via WATCHMAL_DISPLAY_DATA).
"""

import os

import h5py
import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

def require_qt():
    """Skip unless the Qt stack really loads. pytest.importorskip only skips a *missing*
    module: on a headless node PyQt6 is often installed but fails to load a system library
    (libxkbcommon, libEGL...), which must skip as well, with the reason shown."""
    try:
        import PyQt6.QtGui  # noqa: F401
        import pyqtgraph  # noqa: F401
    except ImportError as exc:
        pytest.skip(f"Qt stack not loadable here: {exc}", allow_module_level=True)


R, H = 300.0, 600.0
N_PMT = 60


def _mini_geometry():
    pos, dirs, region = [], [], []
    for z in (-225.0, -75.0, 75.0, 225.0):
        for k in range(12):
            phi = 2 * np.pi * k / 12
            pos.append((R * np.cos(phi), R * np.sin(phi), z))
            dirs.append((-np.cos(phi), -np.sin(phi), 0.0))
            region.append(0)
    for zc, reg, dz in ((H / 2, 1, -1.0), (-H / 2, 2, 1.0)):
        for k in range(6):
            phi = 2 * np.pi * k / 6
            pos.append((150 * np.cos(phi), 150 * np.sin(phi), zc))
            dirs.append((0.0, 0.0, dz))
            region.append(reg)
    return np.array(pos), np.array(dirs), np.array(region)


@pytest.fixture(scope="session")
def data_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("synthetic")


@pytest.fixture(scope="session")
def geom_npz(data_dir):
    pos, dirs, region = _mini_geometry()
    path = data_dir / "mini_geom.npz"
    np.savez(path, tube_id=np.arange(1, N_PMT + 1), position=pos, direction=dirs, region=region)
    return path


@pytest.fixture(scope="session")
def mapping_npz(data_dir):
    rc = np.zeros((N_PMT, 2), int)
    rc[:48, 0] = np.arange(48) // 12 + 2           # barrel: rows 2-5
    rc[:48, 1] = np.arange(48) % 12
    rc[48:54] = np.column_stack((np.zeros(6), np.arange(6) + 3))
    rc[54:] = np.column_stack((np.full(6, 7), np.arange(6) + 3))
    path = data_dir / "mini_mapping.npz"
    np.savez(path, pmt_image_positions=rc)
    return path


@pytest.fixture(scope="session")
def geometry(geom_npz):
    from watchmal_display.geometry import Geometry
    return Geometry.load(geom_npz, verbose=False)


# Event e: PMTs (1-based) 1+e, 10+e, 30+e hit; PMT 10+e hit twice (the later hit has more charge)
def _event_hits(e):
    tube = np.array([1 + e, 10 + e, 30 + e, 10 + e])
    time = np.array([100.0, 120.0, 140.0, 900.0]) + e
    charge = np.array([1.0, 2.0, 3.0, 50.0])
    return tube, time, charge


N_EVENTS = 12


@pytest.fixture(scope="session")
def hier_h5(data_dir):
    """Factory: hierarchical file written with a given base (and whether to declare it)."""
    def make(base: int, declare: bool = True):
        path = data_dir / f"hier_b{base}_{int(declare)}.h5"
        if path.exists():
            return path
        with h5py.File(path, "w") as f:
            if declare:
                f.attrs["tube_id_base"] = base
            f.attrs["layout"] = "hierarchical"
            for e in range(N_EVENTS):
                g = f.create_group(f"event_{e}")
                tube, time, charge = _event_hits(e)
                g["tube_ids"] = tube - 1 + base
                g["pmt_time"] = time
                g["pmt_charge"] = charge
                g["energy"] = 500.0 + e
                g["particle_pdg"] = 13
                for c, v in zip("xyz", (0.0, 0.0, 10.0 * e)):
                    g[f"vertex_{c}"] = v
                for c, v in zip("xyz", (1.0, 0.0, 0.0)):
                    g[f"particle_dir_{c}"] = v
        return path
    return make


@pytest.fixture(scope="session")
def flat_h5(data_dir):
    """WatChMaL flat file, 0-based hit_pmt, labels 0-3, angles about z + particle_dir."""
    path = data_dir / "flat.h5"
    hits = [_event_hits(e) for e in range(N_EVENTS)]
    with h5py.File(path, "w") as f:
        f["hit_pmt"] = np.concatenate([h[0] - 1 for h in hits])
        f["hit_time"] = np.concatenate([h[1] for h in hits])
        f["hit_charge"] = np.concatenate([h[2] for h in hits])
        f["event_hits_index"] = np.cumsum([0] + [h[0].size for h in hits])[:-1]
        f["labels"] = np.array([1, 2] * (N_EVENTS // 2))
        f["energies"] = np.full((N_EVENTS, 1), 600.0)
        f["positions"] = np.zeros((N_EVENTS, 1, 3))
        theta, phi = np.pi / 3, np.pi / 4
        f["angles"] = np.tile([theta, phi], (N_EVENTS, 1))
        d = (np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta))
        for c, v in zip("xyz", d):
            f[f"particle_dir_{c}"] = np.full(N_EVENTS, v)
    return path


# ── segmented + WCSim truth ───────────────────────────────────────────────────────────────
# Two events, two primaries each (track 1 = mu-, track 2 = e-). Each digitized hit holds 2
# photons; hit 3 mixes the two primaries, hit 5 is dark noise. Ring k = hits of primary k+1
# (by first photon), as a segmentation would predict them.

SEG_DIGI = [  # (tube_id 1-based, time, charge, photon primaries)
    (5, 100.0, 2.0, (1, 1)),
    (6, 101.0, 2.0, (1, 1)),
    (7, 102.0, 4.0, (1, 2)),   # mixed: first photon from 1, half the charge from 2
    (20, 110.0, 2.0, (2, 2)),
    (21, 111.0, 2.0, (2, 2)),
    (40, 500.0, 1.0, (-1, -1)),  # dark noise
]


@pytest.fixture(scope="session")
def seg_files(data_dir):
    truth = data_dir / "wcsim_src.h5"
    seg = data_dir / "seg.h5"
    n_ev = 2
    digi_dt = np.dtype([("tube_id", "i4"), ("time_ns", "f8"), ("charge_pe", "f8"),
                        ("parent_track_id", "i4"), ("primary_track_id", "i4")])
    part_dt = np.dtype([("track_id", "i4"), ("parent_id", "i4"), ("pdg", "i4"), ("energy_mev", "f8"),
                        ("dir_x", "f8"), ("dir_y", "f8"), ("dir_z", "f8")])
    hit_dt = np.dtype([("primary_track_id", "i4")])
    digi, parts, photons, photon_ids, digi_ph_idx = [], [], [], [], [0]
    for e in range(n_ev):
        ph_local = 0
        for tube, t, q, prims in SEG_DIGI:
            digi.append((tube + e, t + e, q, prims[0], prims[0]))
            for p in prims:
                photons.append((p,))
                photon_ids.append(ph_local)
                ph_local += 1
            digi_ph_idx.append(digi_ph_idx[-1] + len(prims))
        parts += [(1, 0, 13, 800.0, 1.0, 0.0, 0.0), (2, 0, 11, 300.0, 0.0, 1.0, 0.0),
                  (3, 1, 11, 20.0, 0.0, 0.0, 1.0)]
    with h5py.File(truth, "w") as f:
        ev = f.create_group("events")
        ev["digi_hits"] = np.array(digi, digi_dt)
        ev["digi_hit_index"] = np.arange(n_ev + 1) * len(SEG_DIGI)
        ev["particles"] = np.array(parts, part_dt)
        ev["particle_index"] = np.arange(n_ev + 1) * 3
        ev["hits"] = np.array(photons, hit_dt)
        ev["hit_index"] = np.arange(n_ev + 1) * 2 * len(SEG_DIGI)
        ev["digi_photon_ids"] = np.array(photon_ids)
        ev["digi_photon_index"] = np.array(digi_ph_idx)
    with h5py.File(seg, "w") as f:
        f.attrs["layout"] = "event/ring"
        f.attrs["format"] = "segmented_events_v2"
        f.attrs["tube_id_base"] = 1
        f.attrs["src_file"] = str(truth)
        for e in range(n_ev):
            g = f.create_group(f"event_{e:06d}")
            g.attrs["src_event"] = e
            for k, (track, pdg, energy, d) in enumerate(((1, 13, 790.0, (1, 0, 0)),
                                                         (2, 11, 310.0, (0, 1, 0)))):
                sel = [h for h in SEG_DIGI if h[3][0] == track]
                R_ = g.create_group(f"ring_{k}")
                R_["tube_ids"] = np.array([h[0] + e for h in sel])
                R_["pmt_time"] = np.array([h[1] + e for h in sel])
                R_["pmt_charge"] = np.array([h[2] for h in sel])
                R_["event_type"] = pdg
                R_["energy"] = energy
                for c, v in zip("xyz", (0.0, 0.0, 0.0)):
                    R_[f"vertex_{c}"] = v
                for c, v in zip("xyz", d):
                    R_[f"particle_dir_{c}"] = float(v)
                R_.attrs["source"] = "pred"
                R_.attrs["dominant_dice"] = 0.9 - 0.1 * k
                R_.attrs["matched_parent_track_id"] = track
    return seg, truth


# ── opt-in production files ───────────────────────────────────────────────────────────────

@pytest.fixture
def real_paths():
    """``real_paths(data_rel, geom_name)`` -> absolute paths, or skip.

    WATCHMAL_DISPLAY_DATA = root of the production files (the paths in the tests are relative
    to it); WATCHMAL_DISPLAY_GEOM = directory of the geometry NPZs (default: the data root).
    """
    root = os.environ.get("WATCHMAL_DISPLAY_DATA")
    if not root:
        pytest.skip("WATCHMAL_DISPLAY_DATA not set")
    geom_dir = os.environ.get("WATCHMAL_DISPLAY_GEOM", root)

    def resolve(data_rel, geom_name=None):
        paths = [os.path.join(root, data_rel)]
        if geom_name is not None:
            paths.append(os.path.join(geom_dir, geom_name))
        missing = [p for p in paths if not os.path.exists(p)]
        if missing:
            pytest.skip(f"not available: {missing}")
        return paths if geom_name is not None else paths[0]
    return resolve
