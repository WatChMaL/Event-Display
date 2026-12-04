"""Offscreen smoke tests of the viewer on every format: open, step, switch every view."""

import pytest

pytest.importorskip("PyQt6")
pytest.importorskip("pyqtgraph")

pytestmark = pytest.mark.qt


@pytest.fixture(scope="module")
def app():
    from PyQt6.QtWidgets import QApplication

    from watchmal_display.qt.theme import set_dark
    a = QApplication.instance() or QApplication([])
    set_dark(True)
    yield a


def _exercise(win, app, views):
    from watchmal_display import layout
    win.show()
    app.processEvents()
    for name in views:
        win._set_view(name)
        app.processEvents()
        for q in ("time", "charge"):
            win.set_quantity(q)
        win.toggle_log()
        win.toggle_log()
        win.next_event()
        win.prev_event()
        app.processEvents()
    if "rings" in views:
        win._set_view("rings")
        for v in layout.VIEWS:
            win.set_rings_view(v)
            app.processEvents()
        win._on_panel_double_clicked(1)
        win._on_panel_double_clicked(0)
    win.toggle_theme()
    win.cycle_cmap()
    win.toggle_axes()
    win.toggle_unhit()
    win._on_pmt_clicked(int(win.current_event.hit_rows()[0]))
    win._clear_pmt()
    app.processEvents()
    win.close()


def test_hierarchical(app, hier_h5, geometry):
    from watchmal_display.io.hierarchical import HierarchicalReader
    from watchmal_display.qt.main_window import MainWindow
    r = HierarchicalReader(hier_h5(0), geometry, map_providers=[])
    _exercise(MainWindow(r), app, ["2d", "3d", "panels"])
    r.close()


def test_flat_with_cnn_mapping(app, flat_h5, geom_npz, mapping_npz):
    from watchmal_display.geometry import Geometry
    from watchmal_display.io.flat import FlatReader
    from watchmal_display.qt.main_window import MainWindow
    g = Geometry.load(geom_npz, mapping=mapping_npz, verbose=False)
    r = FlatReader(flat_h5, g)
    win = MainWindow(r)
    win.cycle_projection()
    _exercise(win, app, ["2d", "panels"])
    r.close()


@pytest.mark.parametrize("with_truth", [False, True])
def test_segmented(app, seg_files, geometry, with_truth):
    from watchmal_display.io.segmented import SegmentedReader
    from watchmal_display.qt.main_window import MainWindow
    seg, truth = seg_files
    r = SegmentedReader(seg, geometry, truth_path=truth if with_truth else None)
    win = MainWindow(r)
    assert win._view == "rings"
    _exercise(win, app, ["rings", "2d", "3d"])
    r.close()


def test_cli_parser():
    from watchmal_display.cli import build_parser, reader_kwargs
    a = build_parser().parse_args(["f.h5", "-g", "g.npz", "--tube-id-base", "0", "--keep-multihit"])
    assert reader_kwargs(a, "hierarchical") == {"tube_id_base": 0, "reduce_multihit": False}
