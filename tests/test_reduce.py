"""Tests for the per-PMT reduction ported out of to_display_h5.py before its removal.

Run from the repository root:  python -m pytest tests/ -v
(No __init__.py is added anywhere for the import: sys.path is extended instead, per the
workspace convention.)
"""

import numpy as np
import pytest

from watchmal_display.reduce import (
    SK_TANK,
    Cylinder,
    cylinder_from_geometry,
    dwall,
    earliest_per_pmt,
    towall,
)


def test_earliest_per_pmt_keeps_the_first_hit_not_the_last():
    # PMT 7 is hit twice: 1500 ns, then 900 ns, in that array order. "Last write wins"
    # would show 900 here by luck; what must be guaranteed is "earliest", whatever the order.
    tube = np.array([7, 3, 7])
    t = np.array([1500.0, 800.0, 900.0])
    q = np.array([1.0, 2.0, 3.0])
    tube_o, t_o, q_o, dropped = earliest_per_pmt(tube, t, q)
    assert dropped == 1
    assert dict(zip(tube_o.tolist(), t_o.tolist())) == {3: 800.0, 7: 900.0}
    assert dict(zip(tube_o.tolist(), q_o.tolist())) == {3: 2.0, 7: 3.0}


def test_earliest_per_pmt_keeps_the_first_hit_when_it_comes_last_in_the_array():
    tube = np.array([5, 5, 5])
    t = np.array([2000.0, 1000.0, 300.0])
    q = np.array([9.0, 8.0, 7.0])
    tube_o, t_o, q_o, dropped = earliest_per_pmt(tube, t, q)
    assert dropped == 2
    assert tube_o.tolist() == [5]
    assert t_o.tolist() == [300.0]
    assert q_o.tolist() == [7.0]


def test_earliest_per_pmt_is_a_no_op_without_repeats():
    tube = np.array([1, 2, 3])
    t = np.array([100.0, 200.0, 300.0])
    q = np.array([1.0, 2.0, 3.0])
    tube_o, t_o, q_o, dropped = earliest_per_pmt(tube, t, q)
    assert dropped == 0
    np.testing.assert_array_equal(tube_o, tube)
    np.testing.assert_array_equal(t_o, t)
    np.testing.assert_array_equal(q_o, q)


def test_earliest_per_pmt_handles_an_empty_event():
    empty = np.array([], dtype=np.int64)
    tube_o, t_o, q_o, dropped = earliest_per_pmt(empty, empty.astype(float), empty.astype(float))
    assert dropped == 0
    assert tube_o.size == 0


def test_dwall_at_the_centre_is_the_smaller_half_dimension():
    # SK: r = 1690, z_half = 1810 -> the barrel is the nearest wall from the centre.
    assert dwall((0.0, 0.0, 0.0)) == pytest.approx(1690.0)


def test_dwall_is_measured_to_the_nearest_wall():
    # 90 cm below the top cap, 1690 cm from the barrel: the cap wins.
    assert dwall((0.0, 0.0, 1720.0)) == pytest.approx(90.0)


def test_towall_along_plus_x_from_the_centre_is_the_radius():
    assert towall((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)) == pytest.approx(1690.0)


def test_towall_straight_up_from_the_centre_is_the_half_height():
    assert towall((0.0, 0.0, 0.0), (0.0, 0.0, 1.0)) == pytest.approx(1810.0)


def test_towall_takes_the_cap_when_the_track_exits_through_it():
    # From 1700 cm up, pointing up: 110 cm of cap left, far less than the barrel.
    assert towall((0.0, 0.0, 1700.0), (0.0, 0.0, 1.0)) == pytest.approx(110.0)


def test_towall_is_shorter_than_dwall_is_never_assumed():
    # A track pointing back towards the centre travels further than the nearest wall.
    v, d = (1600.0, 0.0, 0.0), (-1.0, 0.0, 0.0)
    assert towall(v, d) > dwall(v)


def test_cylinder_is_parameterisable_for_another_detector():
    hk = Cylinder(r=3243.0, z_half=3296.5, name="HK FD")
    assert dwall((0.0, 0.0, 0.0), hk) == pytest.approx(3243.0)
    assert towall((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), hk) == pytest.approx(3296.5)


@pytest.mark.realdata
@pytest.mark.parametrize(
    "name,expected_r,expected_z_half",
    [("sk_pmt_geom_dump_from_neut.npz", 1690.0, 1810.0), ("hyperk_20inch_pmts.npz", 3243.0, 3296.5)],
)
def test_cylinder_from_geometry_matches_the_npz(name, expected_r, expected_z_half):
    import os
    geom_dir = os.environ.get("WATCHMAL_DISPLAY_GEOM")
    if not geom_dir or not os.path.exists(os.path.join(geom_dir, name)):
        pytest.skip("WATCHMAL_DISPLAY_GEOM not set or geometry missing")
    npz = os.path.join(geom_dir, name)
    pos = np.load(npz, allow_pickle=False)["position"].astype(float)
    cyl = cylinder_from_geometry(pos)
    assert cyl.r == pytest.approx(expected_r, abs=0.1)
    assert cyl.z_half == pytest.approx(expected_z_half, abs=0.1)


def test_sk_tank_matches_the_constants_to_display_h5_used():
    # to_display_h5.py:32 -> RINTK, ZMAX = 1690.0, 1810.0
    assert (SK_TANK.r, SK_TANK.z_half) == (1690.0, 1810.0)
