"""Per-PMT reduction and containment geometry for the event display.

Ported verbatim from ``sk4_fq_mc_data/skdetsim_audit/to_display_h5.py:40-61`` when that
intermediate writer was retired (2026-09-25). It was the only place holding these three
functions, and the display needs all three:

* ``earliest_per_pmt`` — a raw ``read_zbs`` mode-0 buffer holds **several hits on the same
  PMT** (10.1 % of hit PMTs on ``sk_sukap_e-_full.h5``). The display draws one value per PMT
  from a dense array, where the *last write wins*; since ``pmt_time`` is not sorted in any
  event, that is an arbitrary hit, not the last one. Measured on 200 events / 774 370 hit
  PMTs: 82 786 PMTs (10.69 %) would show a time later than their earliest hit, by a median
  of 8 956 ns and up to 38 093 ns. Reducing to the earliest hit is what ``to_display_h5.py``
  did, and it is the prompt Cherenkov hit — the one worth looking at.

* ``dwall`` / ``towall`` — the Super-K hierarchical HDF5 files written by ``sk_root_to_h5.py``
  carry no ``dwall``/``towall`` dataset, while the HK and WCTE producers do. Prefer the stored
  dataset when the file has one; compute it here only when it does not.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Cylinder:
    """Inner-detector cylinder used for containment variables. Lengths in cm."""

    r: float        # inner radius
    z_half: float   # half height, the detector being centred on z = 0
    name: str = ""


# Super-K inner detector, as used by to_display_h5.py:32 (RINTK, ZMAX).
# Consistent with sk_pmt_geom_dump_from_neut.npz, whose PMTs sit at R <= 1690.0 cm
# and |z| <= 1810.0 cm exactly.
SK_TANK = Cylinder(r=1690.0, z_half=1810.0, name="SK")


def cylinder_from_geometry(position: np.ndarray, name: str = "") -> Cylinder:
    """Infer the cylinder from a geometry NPZ's PMT positions.

    An approximation: it returns the PMT *surface*, not the wall behind it. Use it only for a
    detector whose true dimensions are not at hand, and never to reproduce a stored
    dwall/towall.
    """
    r = float(np.hypot(position[:, 0], position[:, 1]).max())
    z = position[:, 2]
    return Cylinder(r=r, z_half=float((z.max() - z.min()) / 2.0), name=name)


def dwall(v, tank: Cylinder = SK_TANK) -> float:
    """Distance from vertex ``v`` to the nearest wall, cm."""
    return float(min(tank.r - np.hypot(v[0], v[1]), tank.z_half - abs(v[2])))


def towall(v, d, tank: Cylinder = SK_TANK) -> float:
    """Distance from vertex ``v`` to the wall along direction ``d``, cm."""
    a = d[0] ** 2 + d[1] ** 2
    b = v[0] * d[0] + v[1] * d[1]
    c = v[0] ** 2 + v[1] ** 2 - tank.r ** 2
    ts = (-b + np.sqrt(max(b * b - a * c, 0.0))) / a if a > 0 else np.inf
    tc = (np.sign(d[2]) * tank.z_half - v[2]) / d[2] if d[2] != 0 else np.inf
    return float(min(ts, tc))


def earliest_per_pmt(tube, t, q):
    """One (tube, t, q) per PMT: its earliest hit. Returns arrays + number of dropped repeats."""
    if len(tube) == 0:
        return tube, t, q, 0
    o = np.lexsort((t, tube))
    tube, t, q = tube[o], t[o], q[o]
    first = np.r_[True, tube[1:] != tube[:-1]]
    return tube[first], t[first], q[first], int((~first).sum())
