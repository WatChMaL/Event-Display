"""Vertex and direction overlays, computed once from an event's ``meta`` for every renderer.

* a vertex marker at ``meta["vertex"]``;
* one arrow per primary (``meta["primaries"]``: ``direction``, ``start``, ``pdg``), coloured by
  particle, starting at the primary's own start point when finite;
* otherwise one arrow along ``meta["direction"]``;
* the incoming neutrino (``meta["nu_dir"]``), dashed, ending at the vertex.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

ARROW_LENGTH = 400.0     # cm
NEUTRINO_LENGTH = 700.0  # cm


@dataclass
class Arrow:
    start: np.ndarray
    direction: np.ndarray   # unit vector
    length: float
    kind: str               # "direction" | "primary" | "neutrino" | "predicted"
    pdg: int = 0

    @property
    def end(self) -> np.ndarray:
        return self.start + self.length * self.direction


@dataclass
class Overlay:
    vertex: Optional[np.ndarray] = None
    arrows: list[Arrow] = field(default_factory=list)


def _unit(v) -> Optional[np.ndarray]:
    v = np.asarray(v, dtype=float).reshape(-1)[:3]
    n = float(np.linalg.norm(v)) if np.all(np.isfinite(v)) else 0.0
    return v / n if n > 1e-9 else None


def overlay_from_meta(meta: dict) -> Overlay:
    vertex = np.asarray(meta.get("vertex", np.full(3, np.nan)), float)
    if not np.all(np.isfinite(vertex)):
        return Overlay()
    ov = Overlay(vertex=vertex)
    primaries = meta.get("primaries") or []
    for p in primaries:
        d = _unit(p.get("direction", np.full(3, np.nan)))
        if d is None:
            continue
        start = np.asarray(p.get("start", vertex), float)
        ov.arrows.append(Arrow(start if np.all(np.isfinite(start)) else vertex, d, ARROW_LENGTH,
                               "primary", int(p.get("pdg", 0))))
    if not primaries:
        d = _unit(meta.get("direction", np.full(3, np.nan)))
        if d is not None:
            ov.arrows.append(Arrow(vertex, d, ARROW_LENGTH, "direction", int(meta.get("particle_pdg", 0))))
    nu = _unit(meta.get("nu_dir", np.zeros(3)))
    if nu is not None:
        ov.arrows.append(Arrow(vertex - NEUTRINO_LENGTH * nu, nu, NEUTRINO_LENGTH, "neutrino"))
    return ov
