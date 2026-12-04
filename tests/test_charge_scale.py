"""Fixed charge scale: the same charge must get the same colour in every event.

Run from sk4_fq_mc_data:
    QT_QPA_PLATFORM=offscreen python -m pytest event_display/tests/test_charge_scale.py
"""

import os
import sys

import numpy as np
import pytest

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(_REPO))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from event_display.scale import color_limits, n_saturated, suggested_max  # noqa: E402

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


# ── widgets ───────────────────────────────────────────────────────────────────

GEO = "/Users/erwan/work/geom/sk_pmt_geom_dump_from_neut.npz"


@pytest.fixture(scope="module")
def app():
    from PyQt6.QtWidgets import QApplication
    return QApplication.instance() or QApplication(sys.argv[:1])


@pytest.fixture(scope="module")
def geom():
    if not os.path.exists(GEO):
        pytest.skip("SK geometry file not available")
    from event_display.geometry import SKGeometry
    return SKGeometry.load(GEO, verbose=False)


def _event(geom, charges):
    """Dense charge / time arrays with PMTs 1, 2, ... holding the given charges."""
    charge = np.zeros(geom.max_id + 1, dtype=np.float32)
    time = np.full(geom.max_id + 1, np.inf, dtype=np.float32)
    for i, q in enumerate(charges, start=1):
        charge[i] = q
        time[i] = 900.0 + 10.0 * i
    return charge, time


def _viridis(x):
    import pyqtgraph as pg
    return pg.colormap.get("viridis").map(np.array([x]), mode="byte")[0][:3]


def _rgb2d(widget, i):
    c = widget._scatter.points()[i].brush().color()
    return np.array([c.red(), c.green(), c.blue()])


def _rgb3d(widget, i):
    return widget._scatter.color[i][:3] * 255


def test_2d_same_charge_same_colour_across_events(app, geom):
    from event_display.display import EventDisplayWidget
    w = EventDisplayWidget()
    w.set_geometry(geom)
    w.set_charge_max(10.0)
    w.set_event(*_event(geom, [5.0, 6.0]))
    first = _rgb2d(w, 0)
    w.set_event(*_event(geom, [5.0, 50.0]))
    assert np.array_equal(_rgb2d(w, 0), first)
    np.testing.assert_allclose(first, _viridis(0.5), atol=2)
    np.testing.assert_allclose(_rgb2d(w, 1), _viridis(1.0), atol=2)
    assert tuple(w._cbar.levels()) == (0.0, 10.0)


def test_3d_and_animation_use_the_fixed_scale(app, geom):
    from event_display.display import EventDisplayWidget
    from event_display.display_3d import EventDisplay3DWidget
    charge, time = _event(geom, [5.0, 50.0])
    w3 = EventDisplay3DWidget()
    w3.set_geometry(geom)
    w3.set_charge_max(10.0)
    w3.set_event(charge, time)
    np.testing.assert_allclose(_rgb3d(w3, 0), _viridis(0.5), atol=2)
    np.testing.assert_allclose(_rgb3d(w3, 1), _viridis(1.0), atol=2)
    w2 = EventDisplayWidget()
    w2.set_geometry(geom)
    w2.set_charge_max(10.0)
    for w, rgb in ((w2, _rgb2d), (w3, _rgb3d)):
        # the animation passes the event's own range: the fixed scale must win
        w.set_event_at_time(charge, time, 1e9, mode="charge", vmin=5.0, vmax=50.0)
        np.testing.assert_allclose(rgb(w, 0), _viridis(0.5), atol=2)


def test_time_mode_ignores_the_fixed_charge_scale(app, geom):
    from event_display.display import EventDisplayWidget
    ev = _event(geom, [5.0, 6.0, 7.0])
    w = EventDisplayWidget()
    w.set_geometry(geom)
    w.set_event(*ev, mode="time")
    auto = [_rgb2d(w, i) for i in range(3)]
    levels = tuple(w._cbar.levels())
    w.set_charge_max(10.0)
    w.set_event(*ev, mode="time")
    assert all(np.array_equal(a, _rgb2d(w, i)) for i, a in enumerate(auto))
    assert tuple(w._cbar.levels()) == levels


# ── main window ───────────────────────────────────────────────────────────────


class _FakeReader:
    _pmt_source = "hits"
    n_events = 3
    _charges = ([2.0, 12.84], [5.0, 50.0, 40.0], [])

    def __init__(self, geom):
        from pathlib import Path
        self._geom = geom
        self.path = Path("fake.h5")

    def load_event(self, idx):
        charge, time = _event(self._geom, self._charges[idx])
        nan3 = np.full(3, np.nan)
        meta = {"nhits": len(self._charges[idx]), "vertex": np.zeros(3),
                "direction": nan3, "start": nan3, "stop": nan3}
        return {"charge": charge, "time": time, "meta": meta}


@pytest.fixture
def window(app, geom):
    from event_display.main_window import MainWindow
    w = MainWindow(_FakeReader(geom))
    w.show()
    app.processEvents()
    yield w
    w.close()


def test_off_by_default_and_field_follows_the_event(window):
    s = window._scale
    assert not s.checkbox.isChecked() and not s.spin.isEnabled()
    assert s.fixed_max() is None
    assert s.spin.value() == pytest.approx(12.9)
    assert s.count_label.text() == "—"
    window.load_event(1)
    assert s.spin.value() == pytest.approx(50.0)


def test_fixed_scale_survives_event_changes_and_counts_saturated(window):
    s = window._scale
    s.checkbox.setChecked(True)
    window.load_event(1)
    assert s.spin.value() == pytest.approx(12.9)
    assert tuple(window._display._cbar.levels()) == pytest.approx((0.0, 12.9))
    assert s.count_label.text() == "2"
    s.spin.setValue(45.0)
    assert s.count_label.text() == "1"
    window.load_event(2)                       # no hit at all
    assert s.count_label.text() == "0"
    assert tuple(window._display._cbar.levels()) == pytest.approx((0.0, 45.0))
    window._set_mode("time")
    assert s.count_label.text() == "—"
    window._set_mode("charge")
    s.checkbox.setChecked(False)
    window.load_event(1)
    assert s.spin.value() == pytest.approx(50.0)
    assert tuple(window._display._cbar.levels()) == pytest.approx((5.0, 50.0))


def test_log_toggle_keeps_the_fixed_bounds(window):
    window._scale.checkbox.setChecked(True)
    window._toggle_log()
    assert tuple(window._display._cbar.levels()) == pytest.approx((0.0, np.log1p(12.9)))


def test_3d_view_receives_the_scale(window):
    window._scale.checkbox.setChecked(True)
    window.load_event(1)
    window._toggle_view()
    np.testing.assert_allclose(_rgb3d(window._display_3d, 0), _viridis(5.0 / 12.9), atol=2)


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
    assert spin.hasFocus()
    QTest.keyClick(spin, Qt.Key.Key_Return)
    assert not spin.hasFocus()
    QTest.keyClick(window, Qt.Key.Key_Right)
    assert window._current == 1


def test_panel_sits_above_event_info(window):
    # 2026-11-26: the scale lives in its own collapsible section of the right-hand menu
    column = window._info.parentWidget()
    section = window._scale.parentWidget()
    assert section.parentWidget() is column
    lay = column.layout()
    assert lay.indexOf(section) < lay.indexOf(window._info)


def test_max_field_takes_a_dot_whatever_the_system_locale(app):
    from PyQt6.QtCore import QLocale, Qt
    from PyQt6.QtTest import QTest
    previous = QLocale()
    QLocale.setDefault(QLocale(QLocale.Language.French, QLocale.Country.France))
    try:
        from event_display.scale_panel import ScalePanel
        panel = ScalePanel()
        panel.checkbox.setChecked(True)
        panel.spin.selectAll()
        QTest.keyClicks(panel.spin, "25.5")
        QTest.keyClick(panel.spin, Qt.Key.Key_Return)
        assert panel.fixed_max() == pytest.approx(25.5)
        assert panel.spin.text() == "25.5 p.e."
    finally:
        QLocale.setDefault(previous)
