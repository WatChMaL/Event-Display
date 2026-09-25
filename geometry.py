"""
Water-Cherenkov PMT geometry — loaded from a geometry NPZ.

NPZ format:  tube_id (int32, 1-based)  ·  position (N×3, cm)  ·  direction (N×3)
             region (N,) int, optional  ·  region_names, optional

The same three keys carry SK (11 146 PMTs), HK FD (19 746) and WCTE (1 843), so one loader
serves all three; the detector is identified from the PMT count. HK and WCTE additionally carry
`region`, which is authoritative for the barrel/cap split and replaces the radius heuristic
wherever it exists.

All coordinates are kept in cm.
2D unwrap convention (barrel / top cap / bottom cap):
  barrel :  xp = R*(azimuth − π),     yp = z
  top cap:  xp = −y,                   yp =  x + z_max + R
  bot cap:  xp = −y,                   yp = −x + z_min − R
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from .detectors import identify


@dataclass
class SKGeometry:
    # Lookup arrays indexed by tube_id (index 0 = dummy / unused).
    positions:  np.ndarray   # (max_id+1, 3) cm
    directions: np.ndarray   # (max_id+1, 3)
    tube_ids:   np.ndarray   # valid tube IDs (1-based, len N)
    case:       np.ndarray   # (max_id+1,) int8: 0=barrel 1=top 2=bottom
    pos_2d:     np.ndarray   # (max_id+1, 2) unwrapped cm

    radius:       float      # barrel radius cm
    height:       float      # full height cm
    sensor_radius: float = 25.4   # PMT radius cm, for drawing
    detector:     str = ""        # "SK", "HK FD", "WCTE", or "unknown (N PMTs)"
    region_source: str = ""       # how barrel/cap was decided
    n_region_disagree: int = 0    # PMTs where the heuristic differs from `region`

    @classmethod
    def load(cls, path: str | Path, sensor_radius: float | None = None,
             verbose: bool = True) -> "SKGeometry":
        f    = np.load(path, allow_pickle=False)
        ids  = f["tube_id"].astype(int)          # (N,)
        pos  = f["position"].astype(np.float64)  # (N, 3)
        dirs = f["direction"].astype(np.float64) # (N, 3)
        N    = int(ids.max()) + 1                # size of lookup arrays

        positions  = np.zeros((N, 3), dtype=np.float64)
        directions = np.zeros((N, 3), dtype=np.float64)
        positions[ids]  = pos
        directions[ids] = dirs

        R = np.sqrt(pos[:, 0]**2 + pos[:, 1]**2)

        # Barrel vs caps. The HK and WCTE NPZs carry an authoritative `region` field
        # (region_names = [barrel, top_cap, bottom_cap]); the SK dump does not, and there the
        # R > 0.9 R_max heuristic is exact -- its caps all sit at |z| = 1810.0 cm.
        # Where both exist they disagree, and not marginally: 1 096 of 19 746 PMTs on HK FD
        # (5.55 %) and 45 of 1 843 on WCTE (2.44 %). Those are cap PMTs at large R, which the
        # heuristic sends to the barrel rectangle at a z outside its own range -- off-frame.
        heuristic = np.where(R > 0.9 * R.max(), 0, np.where(pos[:, 2] > 0, 1, 2))
        if "region" in f:
            per_pmt = f["region"].astype(np.int8)
            source = "region field"
            n_disagree = int((per_pmt != heuristic).sum())
        else:
            per_pmt = heuristic.astype(np.int8)
            source = "R > 0.9 R_max heuristic (no region field in the NPZ)"
            n_disagree = 0

        case_arr = np.zeros(N, dtype=np.int8)
        case_arr[ids] = per_pmt

        # Cylinder dimensions, from the barrel PMTs only -- with the heuristic on HK FD the
        # barrel set is polluted by cap PMTs and the mean radius comes out biased low.
        barrel = per_pmt == 0
        radius = float(np.mean(R[barrel]))
        z_all  = pos[:, 2]
        height = float(z_all.max() - z_all.min())

        det = identify(N - 1)
        if sensor_radius is None:
            sensor_radius = det.sensor_radius
            if not np.isfinite(sensor_radius):
                # Unknown detector: half the median nearest-neighbour spacing, so drawn
                # sensors touch without overlapping. Sampled, the full matrix being O(N^2).
                rng = np.random.default_rng(0)
                sample = rng.choice(pos.shape[0], size=min(400, pos.shape[0]), replace=False)
                nn = [np.partition(np.linalg.norm(pos - pos[i], axis=1), 1)[1] for i in sample]
                sensor_radius = float(np.median(nn) / 2.0)
                det = replace(det, note=(det.note + "; radius from half the PMT spacing").strip("; "))

        if verbose:
            n_bar, n_top, n_bot = (int((per_pmt == k).sum()) for k in (0, 1, 2))
            print(f"[geometry] {det.name}: {ids.size} PMTs, tube_id [{ids.min()}, {ids.max()}]")
            print(f"[geometry] barrel/cap from the {source}: "
                  f"barrel {n_bar}, top {n_top}, bottom {n_bot}")
            if "region" in f:
                pct = 100.0 * n_disagree / max(ids.size, 1)
                verdict = ("the heuristic agrees" if n_disagree == 0
                           else "the heuristic would have misplaced them")
                print(f"[geometry] heuristic disagrees on {n_disagree} PMTs "
                      f"({pct:.2f} %) -- {verdict}")
            print(f"[geometry] R={radius:.1f} cm  H={height:.1f} cm  "
                  f"sensor r={sensor_radius:.2f} cm ({det.note})")

        pos_2d = cls._compute_2d(positions, case_arr, radius, height)

        return cls(
            positions=positions, directions=directions,
            tube_ids=ids, case=case_arr, pos_2d=pos_2d,
            radius=radius, height=height, sensor_radius=sensor_radius,
            detector=det.name, region_source=source, n_region_disagree=n_disagree,
        )

    # ── geometry helpers ──────────────────────────────────────────────────────

    @property
    def n_pmts(self) -> int:
        return int(self.tube_ids.size)

    @property
    def max_id(self) -> int:
        return int(self.positions.shape[0] - 1)

    @property
    def z_max(self) -> float:
        return self.height / 2.0

    @property
    def z_min(self) -> float:
        return -self.height / 2.0

    def barrel_rect(self) -> tuple[float, float, float, float]:
        """(x, y, w, h) for the barrel background rectangle in 2D."""
        return (-np.pi * self.radius, self.z_min,
                2 * np.pi * self.radius, self.height)

    def cap_circles(self) -> tuple[tuple, tuple]:
        """((top_cx, top_cy, r), (bot_cx, bot_cy, r)) for cap disk outlines."""
        r = self.radius
        return ((0.0, self.z_max + r, r), (0.0, self.z_min - r, r))

    def plot_bounds(self, pad: float = 80.0) -> tuple[float, float, float, float]:
        """(x_min, x_max, y_min, y_max) of the unwrapped layout."""
        x_ext = np.pi * self.radius + pad
        y_min = self.z_min - 2 * self.radius - pad
        y_max = self.z_max + 2 * self.radius + pad
        return -x_ext, x_ext, y_min, y_max

    def vertex_2d(self, vx: float, vy: float, vz: float) -> tuple[float, float]:
        """Project a 3D vertex (inside the detector) onto the barrel surface."""
        azimuth = float(np.arctan2(vy, vx))
        if azimuth < 0:
            azimuth += 2 * np.pi
        return float(self.radius * (azimuth - np.pi)), float(vz)

    def direction_2d(
        self, vx: float, vy: float, vz: float,
        dx: float, dy: float, dz: float,
        length: float = 300.0,
    ) -> tuple[float, float, float, float]:
        """Return (x0, y0, x1, y1) for a direction arrow in 2D."""
        x0, y0 = self.vertex_2d(vx, vy, vz)
        # Project direction: azimuthal component → horizontal, z-component → vertical
        r_horiz = np.sqrt(dx**2 + dy**2)
        azimuth_v = float(np.arctan2(vy, vx))
        # dot product of direction with azimuthal unit vector at vertex
        cos_az = np.cos(azimuth_v)
        sin_az = np.sin(azimuth_v)
        d_phi = dx * (-sin_az) + dy * cos_az   # tangential component
        d_r   = dx * cos_az   + dy * sin_az    # radial (ignored in unwrap)
        x1 = x0 + length * d_phi
        y1 = y0 + length * dz
        return x0, y0, x1, y1

    # ── internal ──────────────────────────────────────────────────────────────

    @staticmethod
    def _compute_2d(
        positions: np.ndarray,
        case: np.ndarray,
        radius: float,
        height: float,
    ) -> np.ndarray:
        x, y, z = positions[:, 0], positions[:, 1], positions[:, 2]
        z_max =  height / 2.0
        z_min = -height / 2.0

        azimuth = np.arctan2(y, x)
        azimuth = np.where(azimuth < 0, 2 * np.pi + azimuth, azimuth)

        xp = np.zeros_like(x)
        yp = np.zeros_like(y)

        b = case == 0
        xp[b] = radius * (azimuth[b] - np.pi)
        yp[b] = z[b]

        t = case == 1
        xp[t] = -y[t];  yp[t] = x[t] + z_max + radius

        d = case == 2
        xp[d] = -y[d];  yp[d] = -x[d] + z_min - radius

        return np.column_stack([xp, yp])
