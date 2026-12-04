"""End-to-end on production files (opt-in): WATCHMAL_DISPLAY_DATA = the mc_prods root.

* the HK FD multi-ring batch (segmentation + its WCSim source + the CNN mapping);
* a WatChMaL flat HK file with ``particle_dir_*`` (the zenith-axis check must say consistent).
"""

import numpy as np
import pytest

pytestmark = pytest.mark.realdata

SEG = "hk_seg_test/seg_b0000.h5"
TRUTH = "hk_seg_test/wcsim_src_b0000.h5"
GEO = "hk_seg_test/HK_HybridmPMT_WithOD_Realistic_geo_dump.npz"
MAP = "hk_seg_test/HK_HybridmPMT_WithOD_Realistic_mapping_squashed.npz"
FLAT = "hk_seg_test/hkfd_emu_2k_watchmal_labels.h5"


@pytest.fixture(scope="module")
def hk_geom(request):
    import os

    from watchmal_display.geometry import Geometry
    root = os.environ.get("WATCHMAL_DISPLAY_DATA")
    if not root or not os.path.exists(os.path.join(root, GEO)):
        pytest.skip("HK geometry not available")
    return Geometry.load(os.path.join(root, GEO), mapping=os.path.join(root, MAP))


def test_segmented_with_truth(real_paths, hk_geom):
    from watchmal_display.io.segmented import SegmentedReader
    seg, truth = real_paths(SEG, None), real_paths(TRUTH, None)
    with SegmentedReader(seg, hk_geom, truth_path=truth) as r:
        n_true_total, n_match = 0, 0
        for i in range(min(10, r.n_events)):
            ev = r.load_event(i)
            assert ev.meta["n_true"] > 0, f"event {i}: truth disabled"
            n_true_total += ev.meta["n_true"]
            n_match += sum(m is not None for m in ev.ring_match)
            whole = ev.sub_event(("event",)).charge.sum()
            trues = sum(s.charge.sum() for s in ev.sub_events if s.group == "true")
            # the true panels share the whole event minus dark noise, never more
            assert trues <= whole + 1e-3
            # every ring hit is in the whole event
            for s in ev.sub_events:
                if s.group == "reco":
                    assert (ev.charge[s.charge > 0] > 0).all()
        print(f"\n[realdata] 10 events: {n_true_total} true particles, {n_match} matched rings")


def test_flat_direction_consistent(real_paths, hk_geom, capsys):
    from watchmal_display.io.flat import FlatReader
    with FlatReader(real_paths(FLAT, None), hk_geom) as r:
        ev = r.load_event(0)
        assert ev.meta["n_digi_hits"] == ev.meta["nhits"]
        assert np.isfinite(ev.meta["direction"]).all()
        lost = sum(int(r.nhits()[i]) - r.load_event(i).n_hit for i in range(20))
    out = capsys.readouterr().out
    print(out)
    assert "MISMATCH" not in out
    assert lost >= 0


@pytest.mark.qt
def test_viewer_on_the_multi_ring_batch(real_paths, hk_geom):
    from conftest import require_qt
    require_qt()
    from PyQt6.QtWidgets import QApplication

    from watchmal_display.io.segmented import SegmentedReader
    from watchmal_display.qt.main_window import MainWindow
    from watchmal_display.qt.theme import set_dark
    app = QApplication.instance() or QApplication([])
    set_dark(True)
    with SegmentedReader(real_paths(SEG, None), hk_geom, truth_path=real_paths(TRUTH, None)) as r:
        win = MainWindow(r)
        win.show()
        app.processEvents()
        assert win._view == "rings" and win._projection == "cnn"
        for v in ("all", "true", "reco"):
            win.set_rings_view(v)
            app.processEvents()
        win.next_event()
        app.processEvents()
        win.close()
