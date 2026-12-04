"""
watchmal-display FILE --geometry GEOM.npz [options]

Opens any supported event file in the viewer:

  hierarchical HDF5   event_<i>/{tube_ids, pmt_charge, pmt_time, ...}     (SK, HK FD, WCTE)
  WatChMaL flat HDF5  hit_pmt / event_hits_index + per-event arrays
  segmented HDF5      event_<i>/ring_<k>/...  (multi-ring; add --truth WCSIM.h5)
  SKDETSIM ROOT       (needs the root extra)

The tube_id base is resolved from --tube-id-base, then the tube_id_base attribute, then the
legacy format attribute, then the format's convention, then a scan of the data, and fails with
an explicit message when none decides: it is never assumed.
"""

from __future__ import annotations

import argparse
import sys

from .geometry import Geometry
from .io import FORMATS, open_file
from .layout import VIEWS as RINGS_VIEWS


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="watchmal-display", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("file", help="event file (.h5 / .hdf5 / .root)")
    p.add_argument("-g", "--geometry", required=True, help="geometry NPZ (tube_id/tube_no, position, ...)")
    p.add_argument("--mapping", help="CNN mapping NPZ (pmt_image_positions): adds the CNN-image projection")
    p.add_argument("--format", default="auto", choices=("auto", *FORMATS))
    p.add_argument("-e", "--event", type=int, default=0, help="first event shown")
    p.add_argument("--tube-id-base", choices=("auto", "0", "1"), default="auto")
    p.add_argument("--view", choices=("2d", "3d", "panels", "rings"), default=None,
                   help="first view (default: rings for multi-ring files, else 2d)")
    p.add_argument("--rings-view", choices=RINGS_VIEWS, default="all")
    p.add_argument("--projection", choices=("unrolled", "cnn"), default=None,
                   help="2D projection (default: cnn when --mapping is given)")
    p.add_argument("--light", action="store_true", help="start in the light theme")
    g = p.add_argument_group("hierarchical / flat")
    g.add_argument("--keep-multihit", action="store_true",
                   help="hierarchical: do not reduce a multi-hit buffer to each PMT's earliest hit")
    g.add_argument("--idxs", help="flat: NPZ of index sets (train/val/test split)")
    g.add_argument("--idxs-set", help="flat: name of the index set, e.g. test_idxs")
    g.add_argument("--zenith-axis", type=int, choices=(0, 1, 2), default=None,
                   help="flat: axis the `angles` zenith is measured from (default: file attribute, else 2)")
    g = p.add_argument_group("segmented")
    g.add_argument("--truth", help="WCSim HDF5 the events come from (attribute src_file)")
    g = p.add_argument_group("skdetsim")
    g.add_argument("--tree", default="data")
    g.add_argument("--pmt-source", choices=("skam", "sktqz"), default="skam")
    return p


def reader_kwargs(args, fmt: str) -> dict:
    base = None if args.tube_id_base == "auto" else int(args.tube_id_base)
    if fmt == "hierarchical":
        return dict(tube_id_base=base, reduce_multihit=not args.keep_multihit)
    if fmt == "flat":
        return dict(tube_id_base=base, idxs_path=args.idxs, idxs_set=args.idxs_set,
                    zenith_axis=args.zenith_axis)
    if fmt == "segmented":
        return dict(tube_id_base=base, truth_path=args.truth)
    return dict(tree=args.tree, pmt_source=args.pmt_source)


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    from .io import detect_format
    fmt = detect_format(args.file) if args.format == "auto" else args.format
    geom = Geometry.load(args.geometry, mapping=args.mapping)
    try:
        reader = open_file(args.file, geom, fmt, **reader_kwargs(args, fmt))
    except (ValueError, KeyError) as exc:
        sys.exit(f"Cannot open {args.file}:\n  {exc}")

    from PyQt6.QtWidgets import QApplication

    from .qt.main_window import MainWindow
    from .qt.theme import set_dark

    app = QApplication.instance() or QApplication(sys.argv[:1])
    set_dark(not args.light)
    win = MainWindow(reader, view=args.view, rings_view=args.rings_view,
                     projection=args.projection, dark=not args.light)
    win.resize(1500, 880)
    if args.event:
        win.load_event(args.event)
    win.show()
    ret = app.exec()
    reader.close()
    sys.exit(ret)


if __name__ == "__main__":
    main()
