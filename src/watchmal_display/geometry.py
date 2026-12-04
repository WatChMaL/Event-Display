"""
Water-Cherenkov PMT geometry, loaded from a geometry NPZ.

Accepted NPZ keys (the two conventions in use):

    tube_id   | tube_no      (N,) int, 1-based
    position                 (N, 3) cm, z along the tank axis
    direction | orientation  (N, 3)
    region                   (N,) int, optional: 0 barrel, 1 top cap, 2 bottom cap

The same keys carry SK (11 146 PMTs), HK FD (19 746) and WCTE (1 843); the detector is
identified from the PMT count. ``region``, where present, decides the barrel/cap split; the
R > 0.9 R_max heuristic is used only without it (it is exact on SK, and wrong on 5.55 % of HK FD
and 2.44 % of WCTE PMTs, which are cap PMTs at large R).

Every per-PMT array is a lookup indexed by **geometry row** = 1-based tube_id (row 0 unused);
see :mod:`watchmal_display.event`.

Two 2D projections:

* ``unrolled`` — barrel + caps:
    barrel :  x = R (φ − π),   y = z
    top cap:  x = −y,          y =  x + z_max + R
    bot cap:  x = −y,          y = −x + z_min − R
* ``cnn`` — the CNN input image of WatChMaL (``pmt_image_positions`` of a mapping NPZ, one
  (row, column) per 0-based PMT id), drawn with x = column and y = row: image rows grow with z
  on the HK mapping (top cap ~ row 222, bottom cap ~ row 52 of 274), so the detector stands
  upright. Positions are pixel centres. Attach it with :meth:`Geometry.with_image_mapping`.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Optional

import numpy as np

from .detectors import identify

_ALIASES = {"tube_id": ("tube_id", "tube_no"), "direction": ("direction", "orientation")}


def _key(f, name: str) -> Optional[str]:
    for k in _ALIASES.get(name, (name,)):
        if k in f:
            return k
    return None


@dataclass
class Geometry:
    positions: np.ndarray    # (max_id+1, 3) cm
    directions: np.ndarray   # (max_id+1, 3)
    tube_ids: np.ndarray     # valid tube_ids = rows (1-based, len N)
    case: np.ndarray         # (max_id+1,) int8: 0 barrel, 1 top, 2 bottom
    pos_2d: np.ndarray       # (max_id+1, 2) unrolled, cm

    radius: float            # barrel radius (mean R of the barrel PMTs), cm
    height: float            # full height of the PMT layout, cm
    sensor_radius: float = 25.4
    detector: str = ""
    region_source: str = ""
    n_region_disagree: int = 0
    path: str = ""
    image_pos: Optional[np.ndarray] = None   # (max_id+1, 2) CNN (x=col, y=-row), NaN off-image
    image_shape: Optional[tuple] = None      # (n_rows, n_cols) of the CNN image

    @classmethod
    def load(cls, path: str | Path, sensor_radius: float | None = None,
             mapping: str | Path | None = None, verbose: bool = True) -> "Geometry":
        f = np.load(path, allow_pickle=False)
        k_id, k_dir = _key(f, "tube_id"), _key(f, "direction")
        if k_id is None or "position" not in f:
            raise KeyError(f"{path}: a geometry NPZ needs tube_id (or tube_no) and position; "
                           f"found {list(f.keys())}")
        ids = f[k_id].astype(int)
        pos = f["position"].astype(np.float64)
        dirs = f[k_dir].astype(np.float64) if k_dir else np.zeros_like(pos)
        if ids.min() < 1:
            raise ValueError(f"{path}: geometry tube_ids must be 1-based, min is {ids.min()}")
        n = int(ids.max()) + 1

        positions = np.zeros((n, 3))
        directions = np.zeros((n, 3))
        positions[ids] = pos
        directions[ids] = dirs

        r_xy = np.hypot(pos[:, 0], pos[:, 1])
        heuristic = np.where(r_xy > 0.9 * r_xy.max(), 0, np.where(pos[:, 2] > 0, 1, 2))
        if "region" in f:
            per_pmt = f["region"].astype(np.int8)
            source = "region field"
            n_disagree = int((per_pmt != heuristic).sum())
        else:
            per_pmt = heuristic.astype(np.int8)
            source = "R > 0.9 R_max heuristic (no region field in the NPZ)"
            n_disagree = 0
        case = np.zeros(n, dtype=np.int8)
        case[ids] = per_pmt

        barrel = per_pmt == 0
        radius = float(np.mean(r_xy[barrel])) if barrel.any() else float(r_xy.max())
        height = float(pos[:, 2].max() - pos[:, 2].min())

        det = identify(n - 1)
        if sensor_radius is None:
            sensor_radius = det.sensor_radius
            if not np.isfinite(sensor_radius):
                # unknown detector: half the median nearest-neighbour spacing (sampled, O(N^2))
                rng = np.random.default_rng(0)
                sample = rng.choice(pos.shape[0], size=min(400, pos.shape[0]), replace=False)
                nn = [np.partition(np.linalg.norm(pos - pos[i], axis=1), 1)[1] for i in sample]
                sensor_radius = float(np.median(nn) / 2.0)
                det = replace(det, note=(det.note + "; radius from half the PMT spacing").strip("; "))

        if verbose:
            n_bar, n_top, n_bot = (int((per_pmt == k).sum()) for k in (0, 1, 2))
            print(f"[Geometry] {path}: {det.name}, {ids.size} PMTs, tube_id [{ids.min()}, {ids.max()}]")
            print(f"[Geometry] barrel/cap from the {source}: barrel {n_bar}, top {n_top}, "
                  f"bottom {n_bot}" + (f"; the heuristic would misplace {n_disagree}"
                                       if n_disagree else ""))
            print(f"[Geometry] R={radius:.1f} cm  H={height:.1f} cm  sensor r={sensor_radius:.2f} cm")

        geom = cls(positions=positions, directions=directions, tube_ids=ids, case=case,
                   pos_2d=_unroll(positions, case, radius, height), radius=radius,
                   height=height, sensor_radius=sensor_radius, detector=det.name,
                   region_source=source, n_region_disagree=n_disagree, path=str(path))
        if mapping is not None:
            geom = geom.with_image_mapping(mapping, verbose=verbose)
        return geom

    def with_image_mapping(self, path: str | Path, verbose: bool = True) -> "Geometry":
        """Attach a WatChMaL CNN mapping NPZ (``pmt_image_positions``, row k = 0-based PMT k)."""
        rc = np.load(path)["pmt_image_positions"].astype(int)
        if rc.shape[0] != self.max_id:
            raise ValueError(f"{path}: {rc.shape[0]} PMTs in the mapping, {self.max_id} in the "
                             f"geometry {self.path}: not the same detector")
        image = np.full((self.max_id + 1, 2), np.nan)
        image[1:, 0] = rc[:, 1] + 0.5          # pixel centres: x = column, y = row
        image[1:, 1] = rc[:, 0] + 0.5
        shape = (int(rc[:, 0].max()) + 1, int(rc[:, 1].max()) + 1)
        if verbose:
            print(f"[Geometry] CNN mapping {path}: image {shape[0]} x {shape[1]}")
        return replace(self, image_pos=image, image_shape=shape)

    # ── properties ────────────────────────────────────────────────────────────

    @property
    def n_pmts(self) -> int:
        return int(self.tube_ids.size)

    @property
    def max_id(self) -> int:
        return int(self.positions.shape[0] - 1)

    @property
    def n_rows(self) -> int:
        """Length of every dense per-PMT array (max_id + 1, row 0 unused)."""
        return int(self.positions.shape[0])

    @property
    def z_max(self) -> float:
        return self.height / 2.0

    @property
    def z_min(self) -> float:
        return -self.height / 2.0

    @property
    def projections(self) -> list[str]:
        return ["unrolled"] + (["cnn"] if self.image_pos is not None else [])

    # ── 2D layout ─────────────────────────────────────────────────────────────

    def positions_2d(self, projection: str = "unrolled") -> np.ndarray:
        """(max_id+1, 2) 2D position of every row in the given projection."""
        if projection == "unrolled":
            return self.pos_2d
        if projection == "cnn":
            if self.image_pos is None:
                raise ValueError("no CNN mapping attached (pass --mapping)")
            return self.image_pos
        raise ValueError(f"unknown projection {projection!r}")

    def barrel_rect(self) -> tuple[float, float, float, float]:
        """(x, y, w, h) of the barrel background rectangle (unrolled)."""
        return (-np.pi * self.radius, self.z_min, 2 * np.pi * self.radius, self.height)

    def cap_circles(self) -> tuple[tuple, tuple]:
        """((top_cx, top_cy, r), (bot_cx, bot_cy, r)) of the cap outlines (unrolled)."""
        r = self.radius
        return ((0.0, self.z_max + r, r), (0.0, self.z_min - r, r))

    def plot_bounds(self, projection: str = "unrolled", pad: float = 80.0
                    ) -> tuple[float, float, float, float]:
        """(x_min, x_max, y_min, y_max) of the layout."""
        if projection == "cnn":
            n_rows, n_cols = self.image_shape
            return 0.0, float(n_cols), 0.0, float(n_rows)
        x = np.pi * self.radius + pad
        return -x, x, self.z_min - 2 * self.radius - pad, self.z_max + 2 * self.radius + pad

    def vertex_2d(self, vx: float, vy: float, vz: float) -> tuple[float, float]:
        """A 3D point projected onto the barrel surface (unrolled)."""
        azimuth = float(np.arctan2(vy, vx)) % (2 * np.pi)
        return float(self.radius * (azimuth - np.pi)), float(vz)

    def direction_2d(self, vx, vy, vz, dx, dy, dz, length: float = 300.0
                     ) -> tuple[float, float, float, float]:
        """(x0, y0, x1, y1) of a direction arrow (unrolled): tangential and z components."""
        x0, y0 = self.vertex_2d(vx, vy, vz)
        az = float(np.arctan2(vy, vx))
        d_phi = -dx * np.sin(az) + dy * np.cos(az)
        return x0, y0, x0 + length * d_phi, y0 + length * dz


def _unroll(positions: np.ndarray, case: np.ndarray, radius: float, height: float) -> np.ndarray:
    x, y, z = positions[:, 0], positions[:, 1], positions[:, 2]
    azimuth = np.arctan2(y, x) % (2 * np.pi)
    out = np.zeros((positions.shape[0], 2))
    b, t, d = case == 0, case == 1, case == 2
    out[b, 0], out[b, 1] = radius * (azimuth[b] - np.pi), z[b]
    out[t, 0], out[t, 1] = -y[t], x[t] + height / 2 + radius
    out[d, 0], out[d, 1] = -y[d], -x[d] - height / 2 - radius
    return out


SKGeometry = Geometry   # name used before the merge
