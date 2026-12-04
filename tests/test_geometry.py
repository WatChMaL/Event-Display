import numpy as np
import pytest

from conftest import N_PMT, R
from watchmal_display.geometry import Geometry


def test_load(geometry):
    assert geometry.n_pmts == N_PMT and geometry.max_id == N_PMT and geometry.n_rows == N_PMT + 1
    assert geometry.radius == pytest.approx(R)
    assert (geometry.case[1:49] == 0).all() and (geometry.case[49:55] == 1).all()
    assert np.isfinite(geometry.sensor_radius) and geometry.sensor_radius > 0
    assert geometry.projections == ["unrolled"]


def test_key_aliases(tmp_path, geom_npz):
    f = np.load(geom_npz)
    p = tmp_path / "alias.npz"
    np.savez(p, tube_no=f["tube_id"], position=f["position"], orientation=f["direction"])
    g = Geometry.load(p, verbose=False)
    assert g.n_pmts == N_PMT and g.region_source.startswith("R > 0.9")


def test_zero_based_geometry_refused(tmp_path, geom_npz):
    f = np.load(geom_npz)
    p = tmp_path / "zero.npz"
    np.savez(p, tube_id=f["tube_id"] - 1, position=f["position"])
    with pytest.raises(ValueError, match="1-based"):
        Geometry.load(p, verbose=False)


def test_mapping(geom_npz, mapping_npz, tmp_path):
    g = Geometry.load(geom_npz, mapping=mapping_npz, verbose=False)
    assert "cnn" in g.projections and g.image_shape == (8, 12)
    xy = g.positions_2d("cnn")
    assert xy[1].tolist() == [0.5, 2.5]                # PMT 1: row 2, col 0 -> pixel centre
    assert g.plot_bounds("cnn") == (0.0, 12.0, 0.0, 8.0)
    bad = tmp_path / "bad.npz"
    np.savez(bad, pmt_image_positions=np.zeros((10, 2)))
    with pytest.raises(ValueError, match="not the same detector"):
        g.with_image_mapping(bad, verbose=False)


def test_unrolled_positions_finite(geometry):
    xy = geometry.positions_2d("unrolled")[geometry.tube_ids]
    assert np.isfinite(xy).all()
    lo, hi = geometry.plot_bounds("unrolled", 0.0)[:2], geometry.plot_bounds("unrolled", 0.0)[2:]
    assert len(lo) == 2 and len(hi) == 2
