"""The one event model every reader produces and every view consumes.

Per-PMT quantities are **dense** arrays indexed by geometry row: row ``r`` is the PMT whose
1-based geometry tube_id is ``r``; row 0 is a dummy. A reader therefore resolves the file's
tube_id base once, and nothing downstream ever subtracts a base again.

* ``charge`` — p.e., 0 for a PMT without a hit.
* ``time``   — ns, ``inf`` for a PMT without a hit.

Two optional extensions:

* ``maps`` — extra per-PMT quantities (NaN = not drawn), e.g. a fit's predicted charge or a
  network's attention. The core ships none; a reader receives *map providers* (see
  :mod:`watchmal_display.io.hierarchical`), which is how non-core analyses plug in without
  touching the core.
* ``sub_events`` — parts of the event drawn in their own panel: the reco rings of a
  segmentation and the true particles behind them (:mod:`watchmal_display.io.segmented`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np


@dataclass
class PmtMap:
    """An extra per-PMT quantity.

    ``scale``: ``"linear"`` (min-max), ``"ratio"`` (positive, robust 1st-99th percentile range,
    log10 in log mode) or ``"diverging"`` (symmetric around 0).
    ``hit_only``: draw only the PMTs with a hit (else every finite value).
    """

    name: str
    label: str
    values: np.ndarray
    scale: str = "linear"
    hit_only: bool = False


@dataclass
class SubEvent:
    """A panel-worthy part of an event.

    ``key`` is ``("event",)``, ``("true", j)`` or ``("reco", k)``; ``title`` is a list of short
    lines; ``short`` labels a toggle button.
    """

    key: tuple
    title: list[str]
    short: str
    charge: np.ndarray
    time: np.ndarray

    @property
    def group(self) -> str:
        return self.key[0]


@dataclass
class Event:
    index: int
    charge: np.ndarray
    time: np.ndarray
    meta: dict[str, Any] = field(default_factory=dict)
    maps: dict[str, PmtMap] = field(default_factory=dict)
    sub_events: list[SubEvent] = field(default_factory=list)
    # for each reco ring k: index j of the true particle it is matched to, or None
    ring_match: list[Optional[int]] = field(default_factory=list)

    @property
    def n_hit(self) -> int:
        return int(np.count_nonzero(self.charge > 0))

    def hit_rows(self) -> np.ndarray:
        """Geometry rows of the hit PMTs."""
        return np.flatnonzero(self.charge > 0)

    def sub_event(self, key: tuple) -> SubEvent:
        for s in self.sub_events:
            if s.key == key:
                return s
        raise KeyError(key)


def dense_from_hits(rows: np.ndarray, time: np.ndarray, charge: np.ndarray, n_rows: int,
                    charge_rule: str = "earliest") -> tuple[np.ndarray, np.ndarray]:
    """Dense (charge, time) over ``n_rows`` geometry rows from hit lists.

    A PMT hit several times keeps its **earliest** time. Its charge is that of the earliest hit
    (``charge_rule="earliest"``, a raw multi-hit buffer) or the sum of its hits
    (``charge_rule="sum"``, charge split between rings, or several triggers).
    ``rows`` must already be valid rows in [1, n_rows).
    """
    q = np.zeros(n_rows, dtype=np.float32)
    t = np.full(n_rows, np.inf, dtype=np.float32)
    rows = np.asarray(rows, dtype=np.int64)
    if rows.size == 0:
        return q, t
    time = np.asarray(time, dtype=np.float64)
    charge = np.asarray(charge, dtype=np.float64)
    np.minimum.at(t, rows, time)
    if charge_rule == "sum":
        np.add.at(q, rows, charge)
    elif charge_rule == "earliest":
        order = np.lexsort((time, rows))
        r = rows[order]
        first = np.r_[True, r[1:] != r[:-1]]
        q[r[first]] = charge[order][first]
    else:
        raise ValueError(f"charge_rule must be 'earliest' or 'sum', got {charge_rule!r}")
    return q, t
