"""What a view draws for one quantity, computed once and shared by every renderer.

Before the merge the 2D and 3D widgets each carried their own copy of ``_pick``, ``_log``,
``_limits`` and the colour computation. :func:`prepare` now does it once, without any GUI
import: it returns a :class:`Drawn`, the per-PMT position on the colour map in [0, 1] (NaN for
a PMT that is not drawn) plus the colour-bar limits and label. A renderer only maps ``norm``
through its colour map.

Quantities: ``"charge"``, ``"time"``, or ``"map:<name>"`` for an :class:`~watchmal_display.event.PmtMap`.

By default a scale spans the event's own values. A fixed charge maximum spans 0 → max for every
event, so that one colour means one charge across events. ``levels`` imposes the limits
(displayed space), e.g. one scale shared by several panels, or kept during an animation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .event import PmtMap


@dataclass(frozen=True)
class Drawn:
    norm: np.ndarray     # (n_pmts,) in [0, 1], NaN = not drawn; order of geometry.tube_ids
    lo: float            # colour-bar limits, displayed space
    hi: float
    label: str
    diverging: bool = False


def color_limits(values: np.ndarray, fixed_max: Optional[float],
                 log: bool) -> tuple[float, float]:
    """(lo, hi) in displayed space (log(1+v) when ``log``), with hi > lo.

    ``values`` are the raw values being drawn; they are ignored when ``fixed_max`` is set.
    """
    if fixed_max is not None:
        lo, hi = 0.0, float(fixed_max)
    elif values.size:
        lo, hi = float(values.min()), float(values.max())
    else:
        return 0.0, 1.0
    if log:
        lo, hi = float(np.log1p(max(lo, 0.0))), float(np.log1p(max(hi, 0.0)))
    if hi <= lo:
        hi = lo + 1e-6
    return lo, hi


def n_saturated(values: np.ndarray, fixed_max: float) -> int:
    """Number of values strictly above the fixed maximum."""
    return int(np.count_nonzero(values > fixed_max))


def suggested_max(values: np.ndarray) -> float:
    """Largest value rounded up to a tenth (at least 0.1): nothing saturates at this max."""
    top = float(values.max()) if values.size else 0.0
    # round() first: a float32 73.3 is 73.3000031 and must not become 73.4
    return max(float(np.ceil(round(top * 10.0, 3))) / 10.0, 0.1)


def _ratio_limits(v: np.ndarray, log: bool) -> tuple[float, float]:
    """Robust range of a positive quantity: 1st-99th percentile (log10 in log mode)."""
    v = v[np.isfinite(v) & (v > 0)]
    if not v.size:
        return 0.0, 1.0
    p1, p99 = (float(x) for x in np.percentile(v, [1.0, 99.0]))
    lo, hi = (np.log10(p1), np.log10(p99)) if log else (0.0, p99)
    return float(lo), float(hi if hi > lo else lo + 1e-6)


def displayed(charge: np.ndarray, time: np.ndarray, tube_ids: np.ndarray, quantity: str,
              log: bool = False, pmap: Optional[PmtMap] = None
              ) -> tuple[np.ndarray, np.ndarray, str, str]:
    """(values in displayed space, valid mask, colour-bar label, scale kind) per geometry PMT."""
    q = charge[tube_ids].astype(np.float64)
    if quantity == "charge":
        valid = q > 0
        v = np.log1p(np.maximum(q, 0.0)) if log else q
        return v, valid, ("log(1+charge [p.e.])" if log else "charge [p.e.]"), "linear"
    if quantity == "time":
        t = time[tube_ids].astype(np.float64)
        valid = np.isfinite(t) & (q > 0)
        v = np.where(valid, t, np.nan)
        if log:
            v = np.log1p(np.maximum(v, 0.0))
        return v, valid, ("log(1+time [ns])" if log else "time [ns]"), "linear"
    if quantity.startswith("map:"):
        if pmap is None:
            raise KeyError(f"{quantity}: no such map in this event")
        raw = pmap.values[tube_ids].astype(np.float64)
        valid = np.isfinite(raw)
        if pmap.hit_only:
            valid &= q > 0
        label = pmap.label
        if pmap.scale == "ratio":
            valid &= raw > 0
            v = np.log10(np.maximum(raw, 1e-6)) if log else raw
            label = f"log10({label})" if log else label
        elif pmap.scale == "diverging":
            v = np.sign(raw) * np.log10(1.0 + np.abs(raw)) if log else raw
            label = f"sign·log10(1+|{label}|)" if log else label
        else:
            v = np.log1p(np.maximum(raw, 0.0)) if log else raw
            label = f"log(1+{label})" if log else label
        return v, valid, label, pmap.scale
    raise ValueError(f"unknown quantity {quantity!r}")


def limits(v: np.ndarray, valid: np.ndarray, kind: str, log: bool, quantity: str,
           charge_max: Optional[float] = None, raw: Optional[np.ndarray] = None
           ) -> tuple[float, float]:
    """Colour-bar limits in displayed space for ``displayed()`` output."""
    if quantity == "charge":
        return color_limits(raw[valid] if raw is not None else np.expm1(v[valid]) if log
                            else v[valid], charge_max, log)
    if kind == "ratio":
        return _ratio_limits(10 ** v[valid] if log else v[valid], log)
    if kind == "diverging":
        a = np.abs(v[valid])
        hi = float(np.percentile(a, 99.0)) if a.size else 1.0
        hi = hi if hi > 0 else 1e-6
        return -hi, hi
    w = v[valid]
    if not w.size:
        return 0.0, 1.0
    lo, hi = float(w.min()), float(w.max())
    return lo, hi if hi > lo else lo + 1e-6


def prepare(charge: np.ndarray, time: np.ndarray, tube_ids: np.ndarray, quantity: str = "charge",
            log: bool = False, charge_max: Optional[float] = None,
            pmap: Optional[PmtMap] = None, levels: Optional[tuple[float, float]] = None) -> Drawn:
    """Everything a renderer needs to colour the PMTs for one quantity."""
    v, valid, label, kind = displayed(charge, time, tube_ids, quantity, log, pmap)
    if levels is None:
        raw = charge[tube_ids].astype(np.float64) if quantity == "charge" else None
        lo, hi = limits(v, valid, kind, log, quantity, charge_max, raw)
    else:
        lo, hi = float(levels[0]), float(levels[1])
        hi = hi if hi > lo else lo + 1e-6
    norm = np.full(v.shape, np.nan)
    norm[valid] = np.clip((v[valid] - lo) / (hi - lo), 0.0, 1.0)
    return Drawn(norm=norm, lo=lo, hi=hi, label=label, diverging=kind == "diverging")


def shared_levels(drawn_inputs: list[tuple[np.ndarray, np.ndarray]]) -> tuple[float, float]:
    """One (lo, hi) over several panels, from their ``displayed()`` (values, valid) pairs."""
    finite = [v[m] for v, m in drawn_inputs if m.any()]
    if not finite:
        return 0.0, 1.0
    allv = np.concatenate(finite)
    lo, hi = float(allv.min()), float(allv.max())
    return lo, hi if hi > lo else lo + 1e-6
