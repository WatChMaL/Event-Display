"""
SK PMT geometry — loaded from pmt_geom.npz.

NPZ format:  tube_id (int32, 1-based)  ·  position (N×3, cm)  ·  direction (N×3)

All coordinates are kept in cm.
2D unwrap convention (barrel / top cap / bottom cap):
  barrel :  xp = R*(azimuth − π),     yp = z
  top cap:  xp = −y,                   yp =  x + z_max + R
  bot cap:  xp = −y,                   yp = −x + z_min − R
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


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
    sensor_radius: float = 25.4   # PMT radius cm (SK 20-inch)

    @classmethod
    def load(cls, path: str | Path, sensor_radius: float = 25.4) -> "SKGeometry":
        f    = np.load(path, allow_pickle=False)
        ids  = f["tube_id"].astype(int)          # (N,)
        pos  = f["position"].astype(np.float64)  # (N, 3)
        dirs = f["direction"].astype(np.float64) # (N, 3)
        N    = int(ids.max()) + 1                # size of lookup arrays

        positions  = np.zeros((N, 3), dtype=np.float64)
        directions = np.zeros((N, 3), dtype=np.float64)
        positions[ids]  = pos
        directions[ids] = dirs

        # Classify PMTs: barrel vs caps
        R = np.sqrt(pos[:, 0]**2 + pos[:, 1]**2)
        R_max = R.max()
        barrel_mask = R > 0.9 * R_max                   # large R → barrel

        case_arr = np.zeros(N, dtype=np.int8)
        # Top: not barrel, z > 0
        case_arr[ids[~barrel_mask & (pos[:, 2] > 0)]]  = 1
        # Bottom: not barrel, z <= 0
        case_arr[ids[~barrel_mask & (pos[:, 2] <= 0)]] = 2

        # Infer cylinder dimensions from actual positions
        radius = float(np.mean(R[barrel_mask]))
        z_all  = pos[:, 2]
        height = float(z_all.max() - z_all.min())

        pos_2d = cls._compute_2d(positions, case_arr, radius, height)

        return cls(
            positions=positions, directions=directions,
            tube_ids=ids, case=case_arr, pos_2d=pos_2d,
            radius=radius, height=height, sensor_radius=sensor_radius,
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
