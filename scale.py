"""Colour-scale limits shared by the 2D and 3D views.

By default a scale spans each event's own values. A fixed charge maximum instead spans
0 → max for every event, so that one colour means one charge across events.
"""

from __future__ import annotations

from typing import Optional

import numpy as np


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


def attn_limits(values: np.ndarray, log: bool) -> tuple[float, float]:
    """(lo, hi) in displayed space for CLS attention expressed as a ratio to uniform.

    Robust range: the 1st-99th percentile of the hit PMTs (a handful of PMTs can carry tens of
    times the uniform weight and would otherwise flatten the map); values outside are clipped.
    Linear: [0, p99]. Log: log10 of [p1, p99] (1 = uniform maps to 0).
    """
    v = values[np.isfinite(values) & (values > 0)]
    if not v.size:
        return 0.0, 1.0
    p1, p99 = (float(x) for x in np.percentile(v, [1.0, 99.0]))
    lo, hi = (np.log10(p1), np.log10(p99)) if log else (0.0, p99)
    if hi <= lo:
        hi = lo + 1e-6
    return float(lo), float(hi)


def attn_log(v: np.ndarray) -> np.ndarray:
    """Displayed value of an attention ratio in log mode: log10, floored at 1e-6."""
    return np.log10(np.maximum(v, 1e-6))


# ── fiTQun per-PMT maps (fq_pmtdump) ─────────────────────────────────────────────────────────
# Display modes: fqmu (predicted charge), fqfish (Fisher information / mean) are positive and
# scaled like the attention ratio; fqnll (-lnL of the PMT) is sequential, fqdnll (-lnL_mu +
# lnL_e) diverging around 0. Every PMT fiTQun considers is drawn, hit or not.
FQ_MODES = ("fqmu", "fqfish", "fqnll", "fqdnll")
FQ_LABELS = {
    "fqmu":   "fiTQun predicted charge μ (p.e.)",
    "fqfish": "Fisher information / mean",
    "fqnll":  "−ln L of the PMT",
    "fqdnll": "−ln L(μ) + ln L(e)   (> 0: favours e)",
}


def fq_transform(v: np.ndarray, mode: str, log: bool) -> np.ndarray:
    """Displayed value: log10 for positive maps, sign·log10(1+|v|) for -lnL maps."""
    if not log:
        return v
    if mode in ("fqmu", "fqfish"):
        return attn_log(v)
    return np.sign(v) * np.log10(1.0 + np.abs(v))


def fq_limits(values: np.ndarray, mode: str, log: bool) -> tuple[float, float]:
    """(lo, hi) in displayed space: p1-p99 (positive maps as attention), ±p99 of |v| (diff)."""
    v = values[np.isfinite(values)]
    if mode in ("fqmu", "fqfish"):
        return attn_limits(v, log)
    if not v.size:
        return -1.0, 1.0
    t = fq_transform(v, mode, log)
    if mode == "fqdnll":
        hi = float(np.percentile(np.abs(t), 99.0))
        hi = hi if hi > 0 else 1e-6
        return -hi, hi
    lo, hi = (float(x) for x in np.percentile(t, [1.0, 99.0]))
    if hi <= lo:
        hi = lo + 1e-6
    return lo, hi
