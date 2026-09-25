"""
SK event display — SKDETSIM ROOT or GhostHunter HDF5.

Usage:
    conda run -n visu python -m event_display FILE [options]

The input format is auto-detected from the extension (.root → SKDETSIM,
.h5/.hdf5 → GhostHunter); override with --format.

Options:
    --format {auto,skdetsim,ghosthunter}
                          input format  [default: auto]
    --tree TREE           TTree name (SKDETSIM only)  [default: data]
    --pmt-source {skam,sktqz}
                          PMT hit branch set (SKDETSIM only)  [default: skam]
    --pmt-geo PATH        path to the PMT geometry NPZ  [default: per-format]
    --event N             initial event to display  [default: 0]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PyQt6.QtWidgets import QApplication

from .geometry import SKGeometry
from .main_window import MainWindow
from .reader import SKDETSIMReader
from .reader_hdf5 import GhostHunterReader
from .theme import _DARK, make_qss

# Per-format default geometry. SKDETSIM mirrors the historical repo-relative path;
# GhostHunter defaults to the SK PMT dump in the sibling geom/ directory.
_DEFAULT_GEO_SKDETSIM = Path(__file__).parent.parent / "geom" / "pmt_geom.npz"
_DEFAULT_GEO_GHOSTHUNTER = (
    Path(__file__).parents[2] / "geom" / "sk_pmt_geom_dump_from_neut.npz"
)

_HDF5_EXTS = {".h5", ".hdf5", ".hdf"}


def _detect_format(file_path: str) -> str:
    return "ghosthunter" if Path(file_path).suffix.lower() in _HDF5_EXTS else "skdetsim"


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m event_display",
        description="SK event display (SKDETSIM ROOT or GhostHunter HDF5)",
    )
    parser.add_argument("file", help="Path to the SKDETSIM ROOT or GhostHunter HDF5 file")
    parser.add_argument("--format", default="auto",
                        choices=["auto", "skdetsim", "ghosthunter"],
                        help="Input format  [default: auto-detect from extension]")
    parser.add_argument("--tree",       default="data",
                        help="TTree name, SKDETSIM only  [default: data]")
    parser.add_argument("--pmt-source", default="skam",
                        choices=["skam", "sktqz"],
                        help="PMT branch set, SKDETSIM only  [default: skam]")
    parser.add_argument("--pmt-geo",    default=None,
                        help="PMT geometry NPZ path  [default: per-format]")
    parser.add_argument("--event",      type=int, default=0,
                        help="Initial event index  [default: 0]")
    args = parser.parse_args()

    fmt = _detect_format(args.file) if args.format == "auto" else args.format

    if args.pmt_geo:
        geo_path = Path(args.pmt_geo)
    elif fmt == "ghosthunter":
        geo_path = _DEFAULT_GEO_GHOSTHUNTER
    else:
        geo_path = _DEFAULT_GEO_SKDETSIM
    if not geo_path.exists():
        sys.exit(f"Geometry file not found: {geo_path}\nPass --pmt-geo PATH")

    print(f"Loading geometry from {geo_path} …")
    geom = SKGeometry.load(geo_path)
    print(f"  {geom.n_pmts} PMTs  R={geom.radius:.0f} cm  H={geom.height:.0f} cm")

    if fmt == "ghosthunter":
        print(f"Opening {args.file}  format=ghosthunter …")
        reader = GhostHunterReader(args.file, geom)
    else:
        print(f"Opening {args.file}  tree={args.tree}  pmt-source={args.pmt_source} …")
        reader = SKDETSIMReader(args.file, args.tree, geom, pmt_source=args.pmt_source)
    print(f"  {reader.n_events} events")

    app = QApplication.instance() or QApplication(sys.argv)
    app.setStyleSheet(make_qss(_DARK))

    win = MainWindow(reader)
    win.resize(1400, 820)
    if args.event:
        win.load_event(min(args.event, reader.n_events - 1))
    win.show()

    ret = app.exec()
    reader.close()
    sys.exit(ret)


if __name__ == "__main__":
    main()
