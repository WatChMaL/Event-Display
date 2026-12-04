"""Notebook figures: plotly (Atta) and matplotlib (Nick Prouse), with their fixed bugs."""

import numpy as np
import pytest

from watchmal_display.io.hierarchical import HierarchicalReader


@pytest.fixture
def event(hier_h5, geometry):
    with HierarchicalReader(hier_h5(1), geometry, map_providers=[]) as r:
        return r.load_event(2)


def test_plotly_event(event, geometry):
    pytest.importorskip("plotly")
    from watchmal_display.plotly3d import plot_event_3d
    fig = plot_event_3d(event, geometry, quantity="time",
                        pred={"vertex": [0, 0, 0], "direction": [0, 0, 1]})
    names = [t.name for t in fig.data]
    assert "hits" in names and "true vertex" in names and "predicted direction" in names
    hits = fig.data[names.index("hits")]
    assert len(hits.x) == event.n_hit
    # tank sized from the geometry, not HK
    tank = fig.data[names.index("tank")]
    assert np.nanmax(np.asarray(tank.z)) == pytest.approx(geometry.z_max)


def test_mpl_does_not_mutate_input_and_norm_is_fresh():
    pytest.importorskip("matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from watchmal_display.mpl import plot_event_2d
    coords = np.array([[0, 0], [1, 0], [2, 0]], float)
    data = np.array([0.0, 1.0, 10.0])
    fig1, ax1 = plot_event_2d(data, coords, coords)
    assert data[0] == 0.0                                 # was set to NaN upstream
    fig2, ax2 = plot_event_2d(np.array([0.0, 100.0, 1000.0]), coords, coords)
    n1, n2 = ax1.collections[1].norm, ax2.collections[1].norm
    assert n1 is not n2 and n2.vmax == pytest.approx(1000.0)
    plt.close("all")


@pytest.mark.parametrize("projection", ["unrolled", "3d"])
def test_mpl_event(event, geometry, projection):
    pytest.importorskip("matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from watchmal_display.mpl import plot_event
    fig, ax = plot_event(event, geometry, projection=projection)
    assert fig is not None
    plt.close("all")
