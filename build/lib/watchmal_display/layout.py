"""Where each panel of a multi-ring event goes. Pure functions, no Qt, unit-tested.

Port of the layout part of ``analysis/seg_display.py`` (WatChMaL fork PR #15). The panels are
the sub-events of an :class:`~watchmal_display.event.Event`: ``("event",)``, ``("true", j)``,
``("reco", k)``.
"""

from __future__ import annotations

from typing import Iterable, Optional

VIEWS = ("all", "true", "reco", "custom")


def panel_grid(n_true: int, ring_match: list[Optional[int]], n_rings: int) -> dict[tuple, tuple[int, int]]:
    """Grid position {key: (row, col)} of every panel in the "all" view.

    Row 0: the whole event, then one panel per true particle. Row 1: the reco rings, each under
    the true particle it is matched to (``ring_match[k]`` = index of that particle, or None); a
    ring with no match, or whose particle already has a ring below it, gets an extra column.
    Without truth (n_true = 0) the rings go on row 0, after the event.
    """
    pos = {("event",): (0, 0)}
    for j in range(n_true):
        pos[("true", j)] = (0, 1 + j)
    row = 1 if n_true else 0
    used, extra = set(), 1 + n_true
    for k in range(n_rings):
        j = ring_match[k] if k < len(ring_match) else None
        if n_true and j is not None and j not in used:
            used.add(j)
            pos[("reco", k)] = (row, 1 + j)
        elif n_true:
            pos[("reco", k)] = (row, extra)
            extra += 1
        else:
            pos[("reco", k)] = (row, 1 + k)
    return pos


def visible_keys(keys: Iterable[tuple], view: str, hidden: Iterable[tuple] = ()) -> list[tuple]:
    """Panels shown by a view: all / true (event + true particles) / reco (event + rings) /
    custom (all but ``hidden``). Never empty: falls back to the whole event."""
    keys = list(keys)
    if view == "all":
        out = keys
    elif view == "true":
        out = [k for k in keys if k[0] in ("event", "true")]
    elif view == "reco":
        out = [k for k in keys if k[0] in ("event", "reco")]
    elif view == "custom":
        hidden = set(hidden)
        out = [k for k in keys if k not in hidden]
    else:
        raise ValueError(f"unknown view {view!r}, expected one of {VIEWS}")
    return out or [("event",)]


def compact(pos: dict[tuple, tuple[int, int]], keys: list[tuple]) -> dict[tuple, tuple[int, int]]:
    """Positions of ``keys`` only, empty columns removed. Two rows are kept only when some column
    still holds two panels (a true particle above its ring); otherwise one row."""
    cols = sorted({pos[k][1] for k in keys})
    two_rows = len(cols) < len(keys)
    rows = sorted({pos[k][0] for k in keys}) if two_rows else None
    return {k: (rows.index(pos[k][0]) if two_rows else 0, cols.index(pos[k][1])) for k in keys}


def manual_grid(n: int) -> list[tuple[int, int]]:
    """Positions of n free panels: one row up to 3, then two rows."""
    ncol = n if n <= 3 else (n + 1) // 2
    return [(i // ncol, i % ncol) for i in range(n)]
