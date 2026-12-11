"""Vectorized 15-ray forward boundary LiDAR and 5-point curvature lookahead sensors."""

from __future__ import annotations

import numpy as np

from sim.track import Track

LIDAR_ANGLES_DEG = np.array(
    [-90.0, -75.0, -60.0, -45.0, -32.0, -20.0, -10.0, 0.0, 10.0, 20.0, 32.0, 45.0, 60.0, 75.0, 90.0],
    dtype=np.float64,
)
LIDAR_ANGLES_RAD = np.deg2rad(LIDAR_ANGLES_DEG)
LOOKAHEAD_OFFSETS_M = np.array([25.0, 60.0, 105.0, 160.0, 230.0], dtype=np.float64)
CURVATURE_BANDS_M = (
    (0.0, 30.0),
    (30.0, 70.0),
    (70.0, 120.0),
    (120.0, 180.0),
    (180.0, 250.0),
)


class F1Sensors:
    """Computes normalized LiDAR ray distances and upcoming track curvature."""

    def __init__(
        self,
        track: Track,
        max_range: float = 220.0,
        local_window_m: float = 250.0,
        curvature_scale: float = 12.0,
    ) -> None:
        self.track = track
        self.max_range = float(max_range)
        self.local_window_m = float(local_window_m)
        self.curvature_scale = float(curvature_scale)

    def sense_lidar_raw(self, x: float, y: float, psi: float, s: float) -> np.ndarray:
        """Return 15 LiDAR distances in meters, clipped to [0, max_range]."""
        p0, p1 = self.track.get_local_boundary_segments(s, half_window_m=self.local_window_m)
        v = p1 - p0  # (M, 2)
        w = p0 - np.array([x, y], dtype=np.float64)  # (M, 2)

        ray_angles = psi + LIDAR_ANGLES_RAD  # (15,)
        d = np.column_stack([np.cos(ray_angles), np.sin(ray_angles)])  # (15, 2)

        # denom = d x v -> shape (15, M)
        denom = d[:, 0:1] * v[:, 1][None, :] - d[:, 1:2] * v[:, 0][None, :]
        # w x v -> shape (M,)
        w_cross_v = w[:, 0] * v[:, 1] - w[:, 1] * v[:, 0]
        # w x d -> shape (15, M)
        w_cross_d = w[:, 0][None, :] * d[:, 1:2] - w[:, 1][None, :] * d[:, 0:1]

        valid_denom = np.abs(denom) > 1e-9
        safe_denom = np.where(valid_denom, denom, 1.0)

        t = w_cross_v[None, :] / safe_denom
        u = w_cross_d / safe_denom

        hit = valid_denom & (t >= 0.0) & (u >= 0.0) & (u <= 1.0)
        t_masked = np.where(hit, t, self.max_range)
        dists = np.min(t_masked, axis=1)
        return np.clip(dists, 0.0, self.max_range)

    def sense_lidar(self, x: float, y: float, psi: float, s: float) -> np.ndarray:
        """Return 15 normalized LiDAR distances in [0, 1]."""
        return (self.sense_lidar_raw(x, y, psi, s) / self.max_range).astype(np.float32)

    def sense_curvature(self, s: float) -> np.ndarray:
        """Return 5 normalized peak-magnitude lookahead curvature values in [-1, 1]."""
        # Sample 5 points per forward band so short chicanes never fall between single offsets.
        band_peaks = np.empty(len(CURVATURE_BANDS_M), dtype=np.float64)
        for i, (start_m, end_m) in enumerate(CURVATURE_BANDS_M):
            sample_s = s + np.linspace(start_m, end_m, 5, dtype=np.float64)
            kappas = self.track.sample_curvature(sample_s)
            band_peaks[i] = kappas[int(np.argmax(np.abs(kappas)))]
        return np.tanh(self.curvature_scale * band_peaks).astype(np.float32)
