"""Detector identification and tube_id base resolution.

Two things the display used to guess, and must not:

**The tube_id base.** The HDF5 files of this project do not share one. Super-K hierarchical
files are 0-based, ``[0, 11145]`` — a convention inherited from WatChMaL's ``hit_pmt`` and
frozen by 101 GB of production — while HK FD and WCTE are 1-based, ``[1, n_pmt]``. Every
geometry NPZ (SK, HK, WCTE) is 1-based. The old reader assumed 1-based
unconditionally (``reader_hdf5.py`` masked on ``tube_ids >= 1``), so a Super-K file lost the
hits of PMT 0 without a word and drew every other hit one PMT low: ~70 cm in the median, over
10 m for the ~1.7 % of hits sitting on a barrel/cap boundary.

The base is therefore **declared, then verified** — never inferred silently. The cascade is:
CLI flag, then the ``tube_id_base`` root attribute, then the legacy ``format`` attribute, then a
scan of the data, and **an explicit error when the scan is ambiguous**. A scan can only ever
prove 0-based (a tube_id of 0 exists) or 1-based (a tube_id equal to n_pmt exists); when neither
extreme was hit, both bases fit the data and no amount of staring at it helps.

``format="watchmal_flat"`` on a hierarchical file marks a legacy pgun_ccan file (pre
2026-09-26) whose hits were copied verbatim from WatChMaL's 0-based ``hit_pmt``; newer files
carry ``tube_id_base`` explicitly instead. A ``tube_id_base`` other than 0 alongside that
legacy ``format`` attribute is a contradiction in the file, not a tie to break, and is refused
rather than silently preferring one of the two.

**The sensor radius.** The previous default was the SK 20-inch radius, 25.4 cm, for every
detector — 6.7 times too large for a WCTE 3-inch mPMT tube. Measured nearest-neighbour PMT
spacing (median over a 400-PMT sample): SK 67.0 cm, HK FD 100.0 cm, WCTE 8.0 cm. Half the WCTE
spacing, 4.00 cm, agrees with the 3-inch radius 3.81 cm to 5 %, which is the cross-check behind
the value below.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping

import numpy as np


@dataclass(frozen=True)
class Detector:
    name: str
    n_pmt: int           # highest valid 1-based tube_id
    sensor_radius: float  # cm, for drawing
    note: str = ""


# Keyed by the geometry NPZ's highest tube_id, which identifies the detector unambiguously
# among the three we use.
DETECTORS: dict[int, Detector] = {
    11146: Detector("SK", 11146, 25.4, "20-inch; spacing 67.0 cm"),
    19746: Detector("HK FD", 19746, 25.4, "20-inch; spacing 100.0 cm"),
    1843: Detector("WCTE", 1843, 3.81, "3-inch mPMT; spacing 8.0 cm, half = 4.00 cm"),
}


def identify(n_pmt: int) -> Detector:
    """Name the detector from its PMT count, or fall back to half the PMT spacing."""
    if n_pmt in DETECTORS:
        return DETECTORS[n_pmt]
    return Detector(f"unknown ({n_pmt} PMTs)", n_pmt, float("nan"),
                    "not a known detector; pass the sensor radius explicitly")


@dataclass(frozen=True)
class BaseDecision:
    value: int
    source: str
    detail: str = ""

    def __str__(self) -> str:
        d = f" — {self.detail}" if self.detail else ""
        return f"base={self.value} (source: {self.source}){d}"


class AmbiguousTubeIdBase(ValueError):
    """The data fits both bases. Raised instead of picking one."""


def scan_tube_id_base(tube_id_arrays: Iterable[np.ndarray], n_pmt: int) -> BaseDecision:
    """Decide the base from the data alone, or raise.

    Proof of 0-based: some tube_id equals 0, impossible in a 1-based file.
    Proof of 1-based: some tube_id equals n_pmt, out of range for a 0-based file.
    Anything else fits both, and is an error rather than a coin toss.
    """
    lo, hi, n_seen = None, None, 0
    for a in tube_id_arrays:
        a = np.asarray(a)
        if a.size == 0:
            continue
        n_seen += a.size
        amin, amax = int(a.min()), int(a.max())
        lo = amin if lo is None else min(lo, amin)
        hi = amax if hi is None else max(hi, amax)

    if lo is None:
        raise AmbiguousTubeIdBase(
            "no hit at all in the events scanned: the base cannot be established from the "
            "data. Pass --tube-id-base {0,1}, or write a tube_id_base root attribute."
        )
    span = f"tube_ids span [{lo}, {hi}] over {n_seen} hits, n_pmt={n_pmt}"
    if lo < 0 or hi > n_pmt:
        raise AmbiguousTubeIdBase(
            f"{span}: out of range for both bases (valid are [0, {n_pmt - 1}] and "
            f"[1, {n_pmt}]). The geometry does not match the file."
        )
    if lo == 0:
        return BaseDecision(0, "scan", f"{span}; a tube_id of 0 exists, so 0-based")
    if hi == n_pmt:
        return BaseDecision(1, "scan", f"{span}; a tube_id of n_pmt exists, so 1-based")
    raise AmbiguousTubeIdBase(
        f"{span}: neither extreme was hit, so both bases fit and the scan cannot decide. "
        f"Pass --tube-id-base {{0,1}} explicitly, or add a tube_id_base root attribute to "
        f"the file."
    )


def _text(value: Any) -> Any:
    """Decode a bytes-valued HDF5 attribute to str; pass through anything else unchanged."""
    return value.decode() if isinstance(value, bytes) else value


def resolve_tube_id_base(
    attrs: Mapping[str, Any],
    tube_id_arrays: Iterable[np.ndarray],
    n_pmt: int,
    cli_base: int | None = None,
    convention: BaseDecision | None = None,
) -> BaseDecision:
    """CLI flag, then tube_id_base, then the legacy format rung, then the format's own
    convention (``convention``, e.g. WatChMaL flat ``hit_pmt`` is 0-based), then a scan, then
    an error.

    A convention is still checked against the data: a 0-based convention with a tube_id equal
    to n_pmt (or a 1-based one with a tube_id of 0) is a contradiction and raises.
    """
    if cli_base is not None:
        if cli_base not in (0, 1):
            raise ValueError(f"--tube-id-base must be 0 or 1, got {cli_base!r}")
        return BaseDecision(cli_base, "--tube-id-base flag")

    if "tube_id_base" in attrs:
        base = int(attrs["tube_id_base"])
        legacy = attrs.get("format")
        if legacy is not None and _text(legacy) == "watchmal_flat" and base != 0:
            raise ValueError(
                f"tube_id_base={base} contradicts the legacy format='watchmal_flat' attribute, "
                f"which marks hits copied verbatim from WatChMaL's 0-based hit_pmt. Fix the "
                f"file rather than picking one of the two."
            )
        return BaseDecision(base, "tube_id_base attribute")

    # Legacy rung: format="watchmal_flat" on a hierarchical file = legacy pgun_ccan (pre
    # 2026-09-26), hit_pmt copied verbatim, 0-based.
    fmt = attrs.get("format")
    if fmt is not None and _text(fmt) == "watchmal_flat":
        # hy_flat_to_hier_hdf5.py copies WatChMaL's hit_pmt straight into tube_ids, and
        # WatChMaL's hit_pmt is 0-based. Measured on the pgun_ccan files: [0, 11145].
        return BaseDecision(0, "legacy format attribute",
                            'format="watchmal_flat" carries WatChMaL hit_pmt, 0-based')

    if convention is not None:
        lo, hi = None, None
        for a in tube_id_arrays:
            a = np.asarray(a)
            if a.size:
                lo = int(a.min()) if lo is None else min(lo, int(a.min()))
                hi = int(a.max()) if hi is None else max(hi, int(a.max()))
        if lo is not None:
            top = n_pmt - 1 + convention.value
            if lo < convention.value or hi > top:
                raise ValueError(
                    f"{convention.source} says base {convention.value}, but tube_ids span "
                    f"[{lo}, {hi}], outside [{convention.value}, {top}]. Pass --tube-id-base "
                    f"explicitly, or check the geometry.")
        return convention

    return scan_tube_id_base(tube_id_arrays, n_pmt)
