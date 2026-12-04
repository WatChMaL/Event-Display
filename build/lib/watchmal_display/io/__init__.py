"""Readers: one per file layout, all returning :class:`~watchmal_display.event.Event`.

=================  ===========================================================  ==============
format             layout                                                       reader
=================  ===========================================================  ==============
``hierarchical``   ``event_<i>/{tube_ids, pmt_charge, pmt_time, ...}``           HierarchicalReader
``flat``           WatChMaL ``hit_pmt`` / ``event_hits_index`` + per-event arrays  FlatReader
``segmented``      ``event_<i>/ring_<k>/{tube_ids, ...}`` (multi-ring)           SegmentedReader
``skdetsim``       SKDETSIM ROOT tree (needs the ``root`` extra)                  SKDETSIMReader
=================  ===========================================================  ==============

Every reader has ``path``, ``geometry``, ``n_events``, ``load_event(i)``, ``close()`` and a
``format`` name, and prints what it resolved (tube_id base, layout, event count).
"""

from __future__ import annotations

from pathlib import Path

import h5py

from ..detectors import _text

FORMATS = ("hierarchical", "flat", "segmented", "skdetsim")


def detect_format(path: str | Path) -> str:
    """Name the layout of a file from its extension, attributes and structure."""
    path = Path(path)
    if path.suffix.lower() == ".root":
        return "skdetsim"
    with h5py.File(path, "r", locking=False) as f:
        layout = _text(f.attrs.get("layout", ""))
        if layout == "event/ring":
            return "segmented"
        if layout == "flat" or ("event_hits_index" in f and "hit_pmt" in f):
            return "flat"
        first = next((k for k in f if k.startswith("event_") and k[6:].isdigit()), None)
        if first is not None and any(k.startswith("ring_") for k in f[first]):
            return "segmented"
        if layout == "hierarchical" or first is not None:
            return "hierarchical"
    raise ValueError(f"{path}: cannot tell the layout (no event_<i> groups, no hit_pmt/"
                     f"event_hits_index, layout attribute {layout!r}); pass --format")


def open_file(path: str | Path, geometry, fmt: str = "auto", **kwargs):
    """Open ``path`` with the reader of its format (``fmt="auto"`` detects it).

    ``kwargs`` go to the reader: ``tube_id_base``, ``reduce_multihit`` (hierarchical),
    ``idxs_path``/``idxs_set``/``zenith_axis`` (flat), ``truth_path`` (segmented),
    ``tree``/``pmt_source`` (skdetsim), ``map_providers`` (hierarchical).
    """
    fmt = detect_format(path) if fmt == "auto" else fmt
    print(f"[io] {path}: format {fmt}")
    if fmt == "hierarchical":
        from .hierarchical import HierarchicalReader
        return HierarchicalReader(path, geometry, **kwargs)
    if fmt == "flat":
        from .flat import FlatReader
        return FlatReader(path, geometry, **kwargs)
    if fmt == "segmented":
        from .segmented import SegmentedReader
        return SegmentedReader(path, geometry, **kwargs)
    if fmt == "skdetsim":
        from .skdetsim import SKDETSIMReader
        return SKDETSIMReader(path, geometry, **kwargs)
    raise ValueError(f"unknown format {fmt!r}, expected one of {FORMATS}")
