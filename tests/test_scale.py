"""Fixed charge scale: the same charge must get the same colour in every event.

"""

import sys

import numpy as np
import pytest

from watchmal_display.scale import color_limits, n_saturated, prepare, shared_levels, suggested_max

# ── pure logic ────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("values", [[1.0, 3.0], [2.0, 500.0], []])
def test_fixed_limits_do_not_depend_on_the_event(values):
    assert color_limits(np.array(values), 10.0, log=False) == (0.0, 10.0)


def test_fixed_limits_in_log_scale():
    lo, hi = color_limits(np.array([1.0]), 10.0, log=True)
    assert (lo, hi) == (0.0, pytest.approx(np.log1p(10.0)))


def test_auto_limits_follow_the_event():
    assert color_limits(np.array([2.0, 8.0]), None, log=False) == (2.0, 8.0)
    assert color_limits(np.array([]), None, log=False) == (0.0, 1.0)
    lo, hi = color_limits(np.array([4.0, 4.0]), None, log=False)
    assert lo == 4.0 and hi > lo


def test_saturated_means_strictly_above():
    assert n_saturated(np.array([1.0, 10.0, 10.5]), 10.0) == 1


def test_suggested_max_rounds_up_to_a_tenth():
    assert suggested_max(np.array([12.84])) == pytest.approx(12.9)
    assert suggested_max(np.array([73.3], dtype=np.float32)) == pytest.approx(73.3)
    assert suggested_max(np.array([])) == pytest.approx(0.1)


# ── prepare(): the one colour computation shared by 2D, 3D and the animation ─────────────

def _dense(charges, n=8):
    charge = np.zeros(n, dtype=np.float32)
    time = np.full(n, np.inf, dtype=np.float32)
    for i, q in enumerate(charges, start=1):
        charge[i] = q
        time[i] = 900.0 + 10.0 * i
    return charge, time


IDS = np.arange(1, 8)


def test_same_charge_same_norm_across_events_with_a_fixed_max():
    a = prepare(*_dense([5.0, 6.0]), IDS, charge_max=10.0)
    b = prepare(*_dense([5.0, 50.0]), IDS, charge_max=10.0)
    assert a.norm[0] == b.norm[0] == pytest.approx(0.5)
    assert b.norm[1] == 1.0                                   # saturated, clipped
    assert (a.lo, a.hi) == (b.lo, b.hi) == (0.0, 10.0)
    assert np.isnan(a.norm[2:]).all()                         # unhit: not drawn


def test_time_ignores_the_fixed_charge_max():
    auto = prepare(*_dense([5.0, 6.0, 7.0]), IDS, quantity="time")
    fixed = prepare(*_dense([5.0, 6.0, 7.0]), IDS, quantity="time", charge_max=10.0)
    assert (auto.lo, auto.hi) == (fixed.lo, fixed.hi) == (910.0, 930.0)


def test_levels_override_and_log():
    d = prepare(*_dense([5.0, 50.0]), IDS, levels=(0.0, 100.0))
    assert d.norm[1] == pytest.approx(0.5)
    lg = prepare(*_dense([5.0, 50.0]), IDS, log=True, charge_max=12.9)
    assert (lg.lo, lg.hi) == (0.0, pytest.approx(np.log1p(12.9)))


def test_shared_levels():
    from watchmal_display.scale import displayed
    pairs = [displayed(*_dense(q), IDS, "charge")[:2] for q in ([1.0], [3.0, 9.0])]
    assert shared_levels(pairs) == (1.0, 9.0)


def test_maps():
    from watchmal_display.event import PmtMap
    charge, time = _dense([1.0, 2.0])
    v = np.full(8, np.nan)
    v[1:4] = [-2.0, 1.0, 4.0]
    div = prepare(charge, time, IDS, "map:d", pmap=PmtMap("d", "d", v, scale="diverging"))
    assert div.diverging and div.lo == -div.hi
    hit = prepare(charge, time, IDS, "map:h", pmap=PmtMap("h", "h", v, hit_only=True))
    assert np.isfinite(hit.norm[:2]).all() and np.isnan(hit.norm[2])


# ── widgets ───────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def app():
    from conftest import require_qt
    require_qt()
    from PyQt6.QtWidgets import QApplication
    return QApplication.instance() or QApplication(sys.argv[:1])


def _viridis(x):
    import pyqtgraph as pg
    return pg.colormap.get("viridis").map(np.array([x]), mode="byte")[0][:3]


def _rgb2d(widget, i):
    c = widget._layer._scatter.points()[i].brush().color()
    return np.array([c.red(), c.green(), c.blue()])


def _rgb3d(widget, i):
    return widget._scatter.color[i][:3] * 255


@pytest.mark.qt
def test_2d_and_3d_draw_the_prepared_colours(app, geometry):
    from watchmal_display.qt.view2d import View2D
    from watchmal_display.qt.view3d import View3D
    charge = np.zeros(geometry.n_rows, np.float32)
    time = np.full(geometry.n_rows, np.inf, np.float32)
    charge[[1, 2]], time[[1, 2]] = (5.0, 50.0), (900.0, 910.0)
    d = prepare(charge, time, geometry.tube_ids, charge_max=10.0)
    w2, w3 = View2D(), View3D()
    for w in (w2, w3):
        w.set_geometry(geometry)
        w.draw(d)
    np.testing.assert_allclose(_rgb2d(w2, 0), _viridis(0.5), atol=2)
    np.testing.assert_allclose(_rgb2d(w2, 1), _viridis(1.0), atol=2)
    np.testing.assert_allclose(_rgb3d(w3, 0), _viridis(0.5), atol=2)
    assert tuple(w2._cbar.levels()) == (0.0, 10.0)


@pytest.mark.qt
def test_cnn_projection_paints_one_pixel_per_pmt(app, geom_npz, mapping_npz):
    from watchmal_display.geometry import Geometry
    from watchmal_display.qt.view2d import View2D
    g = Geometry.load(geom_npz, mapping=mapping_npz, verbose=False)
    charge = np.zeros(g.n_rows, np.float32)
    time = np.full(g.n_rows, np.inf, np.float32)
    charge[[1, 2]], time[[1, 2]] = (5.0, 50.0), (900.0, 910.0)
    w = View2D()
    w.set_geometry(g, "cnn")
    w.draw(prepare(charge, time, g.tube_ids, charge_max=10.0))
    img = w._layer._image.image                      # (rows, cols, 4), row-major
    assert img.shape[:2] == g.image_shape
    np.testing.assert_allclose(img[2, 0, :3], _viridis(0.5), atol=2)   # PMT 1: row 2, col 0
    np.testing.assert_allclose(img[2, 1, :3], _viridis(1.0), atol=2)
    assert img[0, 0, 3] == 0                         # no PMT there: transparent
    assert w._layer._pixel_row[2, 1] == 2


# ── main window ───────────────────────────────────────────────────────────────

class _FakeReader:
    format = "fake"
    n_events = 3
    _charges = ([2.0, 12.84], [5.0, 50.0, 40.0], [])

    def __init__(self, geom):
        from pathlib import Path
        self.geometry = geom
        self.path = Path("fake.h5")

    def load_event(self, idx):
        from watchmal_display.event import Event
        charge = np.zeros(self.geometry.n_rows, np.float32)
        time = np.full(self.geometry.n_rows, np.inf, np.float32)
        for i, q in enumerate(self._charges[idx], start=1):
            charge[i], time[i] = q, 900.0 + 10.0 * i
        nan3 = np.full(3, np.nan)
        return Event(idx, charge, time, meta={"nhits": len(self._charges[idx]), "vertex": np.zeros(3),
                                              "direction": nan3, "start": nan3, "stop": nan3})

    def close(self):
        pass


@pytest.fixture
def window(app, geometry):
    from watchmal_display.qt.main_window import MainWindow
    w = MainWindow(_FakeReader(geometry))
    w.show()
    app.processEvents()
    yield w
    w.close()


@pytest.mark.qt
def test_off_by_default_and_field_follows_the_event(window):
    s = window._scale
    assert not s.checkbox.isChecked() and not s.spin.isEnabled()
    assert s.fixed_max() is None
    assert s.spin.value() == pytest.approx(12.9)
    assert s.count_label.text() == "—"
    window.load_event(1)
    assert s.spin.value() == pytest.approx(50.0)


@pytest.mark.qt
def test_fixed_scale_survives_event_changes_and_counts_saturated(window):
    s = window._scale
    s.checkbox.setChecked(True)
    window.load_event(1)
    assert s.spin.value() == pytest.approx(12.9)
    assert tuple(window._view2d._cbar.levels()) == pytest.approx((0.0, 12.9))
    assert s.count_label.text() == "2"
    s.spin.setValue(45.0)
    assert s.count_label.text() == "1"
    window.load_event(2)                       # no hit at all
    assert s.count_label.text() == "0"
    assert tuple(window._view2d._cbar.levels()) == pytest.approx((0.0, 45.0))
    window.set_quantity("time")
    assert s.count_label.text() == "—"
    window.set_quantity("charge")
    s.checkbox.setChecked(False)
    window.load_event(1)
    assert s.spin.value() == pytest.approx(50.0)
    assert tuple(window._view2d._cbar.levels()) == pytest.approx((5.0, 50.0))


@pytest.mark.qt
def test_log_toggle_keeps_the_fixed_bounds(window):
    window._scale.checkbox.setChecked(True)
    window.toggle_log()
    assert tuple(window._view2d._cbar.levels()) == pytest.approx((0.0, np.log1p(12.9)))


@pytest.mark.qt
def test_f_key_toggles_and_enter_releases_focus(app, window):
    from PyQt6.QtCore import Qt
    from PyQt6.QtTest import QTest
    window.activateWindow()
    app.processEvents()
    QTest.keyClick(window, Qt.Key.Key_F)
    assert window._scale.checkbox.isChecked()
    spin = window._scale.spin
    spin.setFocus()
    app.processEvents()
    QTest.keyClick(spin, Qt.Key.Key_Return)
    assert not spin.hasFocus()
    QTest.keyClick(window, Qt.Key.Key_Right)
    assert window._current == 1


@pytest.mark.qt
def test_max_field_takes_a_dot_whatever_the_system_locale(app):
    from PyQt6.QtCore import QLocale, Qt
    from PyQt6.QtTest import QTest
    previous = QLocale()
    QLocale.setDefault(QLocale(QLocale.Language.French, QLocale.Country.France))
    try:
        from watchmal_display.qt.scale_panel import ScalePanel
        panel = ScalePanel()
        panel.checkbox.setChecked(True)
        panel.spin.selectAll()
        QTest.keyClicks(panel.spin, "25.5")
        QTest.keyClick(panel.spin, Qt.Key.Key_Return)
        assert panel.fixed_max() == pytest.approx(25.5)
        assert panel.spin.text() == "25.5 p.e."
    finally:
        QLocale.setDefault(previous)
