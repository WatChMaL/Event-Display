from watchmal_display.layout import compact, manual_grid, panel_grid, visible_keys


def test_grid_puts_each_ring_under_its_particle():
    pos = panel_grid(2, [1, 0, None], 3)
    assert pos[("event",)] == (0, 0)
    assert pos[("true", 0)] == (0, 1) and pos[("true", 1)] == (0, 2)
    assert pos[("reco", 0)] == (1, 2) and pos[("reco", 1)] == (1, 1)
    assert pos[("reco", 2)] == (1, 3)          # unmatched: extra column


def test_second_ring_on_same_particle_gets_extra_column():
    pos = panel_grid(1, [0, 0], 2)
    assert pos[("reco", 0)] == (1, 1) and pos[("reco", 1)] == (1, 2)


def test_without_truth_one_row():
    pos = panel_grid(0, [None, None], 2)
    assert pos == {("event",): (0, 0), ("reco", 0): (0, 1), ("reco", 1): (0, 2)}


def test_views_and_compact():
    pos = panel_grid(2, [0, 1], 2)
    keys = list(pos)
    assert visible_keys(keys, "true") == [("event",), ("true", 0), ("true", 1)]
    reco = visible_keys(keys, "reco")
    assert compact(pos, reco) == {("event",): (0, 0), ("reco", 0): (0, 1), ("reco", 1): (0, 2)}
    assert visible_keys(keys, "custom", hidden=keys) == [("event",)]
    both = [("true", 0), ("reco", 0)]
    assert compact(pos, both) == {("true", 0): (0, 0), ("reco", 0): (1, 0)}


def test_manual_grid():
    assert manual_grid(3) == [(0, 0), (0, 1), (0, 2)]
    assert manual_grid(4) == [(0, 0), (0, 1), (1, 0), (1, 1)]
