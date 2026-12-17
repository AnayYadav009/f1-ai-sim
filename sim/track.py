"""Track geometry module with periodic cubic splines, 0.5m arc-length LUT, and boundary segments."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d


def wrap_to_pi(angle: float | np.ndarray) -> float | np.ndarray:
    """Wrap angle(s) in radians to [-pi, pi)."""
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


@dataclass(frozen=True)
class TrackProjection:
    """Result of projecting a vehicle pose onto the track centerline."""

    s: float
    d_center: float
    psi_track: float
    w_left: float
    w_right: float
    kappa: float


class Track:
    """Closed-loop F1 circuit parameterized by true arc length s in [0, L_track)."""

    def __init__(
        self,
        csv_path: str | Path,
        lut_spacing: float = 0.5,
        smooth_sigma_m: float | None = None,
    ) -> None:
        self.csv_path = Path(csv_path)
        self.smooth_sigma_m = smooth_sigma_m
        raw = np.loadtxt(self.csv_path, delimiter=",", comments="#", dtype=np.float64)
        if raw.ndim != 2 or raw.shape[1] < 4:
            raise ValueError(f"Expected at least 4 columns in {self.csv_path}, got shape {raw.shape}")

        # Drop duplicate closing point if present
        if np.hypot(raw[0, 0] - raw[-1, 0], raw[0, 1] - raw[-1, 1]) < 1e-3:
            raw = raw[:-1]

        x_raw = raw[:, 0]
        y_raw = raw[:, 1]
        wr_raw = raw[:, 2]
        wl_raw = raw[:, 3]

        # Close loop for periodic chord-length spline
        x_closed = np.append(x_raw, x_raw[0])
        y_closed = np.append(y_raw, y_raw[0])
        wr_closed = np.append(wr_raw, wr_raw[0])
        wl_closed = np.append(wl_raw, wl_raw[0])

        ds_chord = np.hypot(np.diff(x_closed), np.diff(y_closed))
        # Guard against zero-length duplicate points
        keep = np.concatenate([[True], ds_chord > 1e-6])
        x_closed = x_closed[keep]
        y_closed = y_closed[keep]
        wr_closed = wr_closed[keep]
        wl_closed = wl_closed[keep]
        # Ensure exact closure
        x_closed[-1] = x_closed[0]
        y_closed[-1] = y_closed[0]
        wr_closed[-1] = wr_closed[0]
        wl_closed[-1] = wl_closed[0]

        ds_chord = np.hypot(np.diff(x_closed), np.diff(y_closed))
        t_chord = np.concatenate([[0.0], np.cumsum(ds_chord)])

        cs_x_t = CubicSpline(t_chord, x_closed, bc_type="periodic")
        cs_y_t = CubicSpline(t_chord, y_closed, bc_type="periodic")
        cs_wr_t = CubicSpline(t_chord, wr_closed, bc_type="periodic")
        cs_wl_t = CubicSpline(t_chord, wl_closed, bc_type="periodic")

        # Re-parameterize by true arc length s
        n_fine = max(int(t_chord[-1] / 0.05), 4000)
        t_fine = np.linspace(0.0, t_chord[-1], n_fine, endpoint=True)
        speed_t = np.hypot(cs_x_t(t_fine, 1), cs_y_t(t_fine, 1))
        dt = np.diff(t_fine)
        s_fine = np.concatenate([[0.0], np.cumsum(0.5 * (speed_t[:-1] + speed_t[1:]) * dt)])
        self.length: float = float(s_fine[-1])

        # Fit periodic cubic splines directly in true arc length s
        n_knots = max(len(x_raw) * 2, int(round(self.length / lut_spacing)))
        s_knots = np.linspace(0.0, self.length, n_knots + 1, endpoint=True)
        t_knots = np.interp(s_knots[:-1], s_fine, t_fine)

        xk = np.append(cs_x_t(t_knots), cs_x_t(0.0))
        yk = np.append(cs_y_t(t_knots), cs_y_t(0.0))
        wrk = np.append(cs_wr_t(t_knots), cs_wr_t(0.0))
        wlk = np.append(cs_wl_t(t_knots), cs_wl_t(0.0))

        if smooth_sigma_m is not None and smooth_sigma_m > 0.0:
            ds_knot = self.length / n_knots
            sigma_idx = float(smooth_sigma_m) / ds_knot
            x_sm = gaussian_filter1d(xk[:-1], sigma=sigma_idx, mode="wrap")
            y_sm = gaussian_filter1d(yk[:-1], sigma=sigma_idx, mode="wrap")
            xk = np.append(x_sm, x_sm[0])
            yk = np.append(y_sm, y_sm[0])
            # Re-parameterize smoothed centerline by its true arc length
            cs_x_sm = CubicSpline(s_knots, xk, bc_type="periodic")
            cs_y_sm = CubicSpline(s_knots, yk, bc_type="periodic")
            s_fine_sm = np.linspace(0.0, self.length, max(n_knots * 2, 4000), endpoint=True)
            spd_sm = np.hypot(cs_x_sm(s_fine_sm, 1), cs_y_sm(s_fine_sm, 1))
            ds_f = np.diff(s_fine_sm)
            s_arc_sm = np.concatenate([[0.0], np.cumsum(0.5 * (spd_sm[:-1] + spd_sm[1:]) * ds_f)])
            self.length = float(s_arc_sm[-1])
            s_knots = np.linspace(0.0, self.length, n_knots + 1, endpoint=True)
            u_knots = np.interp(s_knots[:-1], s_arc_sm, s_fine_sm)
            xk = np.append(cs_x_sm(u_knots), cs_x_sm(0.0))
            yk = np.append(cs_y_sm(u_knots), cs_y_sm(0.0))

        self.cs_x = CubicSpline(s_knots, xk, bc_type="periodic")
        self.cs_y = CubicSpline(s_knots, yk, bc_type="periodic")
        self.cs_wr = CubicSpline(s_knots, wrk, bc_type="periodic")
        self.cs_wl = CubicSpline(s_knots, wlk, bc_type="periodic")

        # Precompute ~0.5m arc-length Lookup Table (LUT)
        self.n_lut: int = max(10, int(round(self.length / lut_spacing)))
        self.ds_lut: float = self.length / self.n_lut
        self.s_lut = np.arange(self.n_lut, dtype=np.float64) * self.ds_lut

        self.x_lut = self.cs_x(self.s_lut)
        self.y_lut = self.cs_y(self.s_lut)
        dx = self.cs_x(self.s_lut, 1)
        dy = self.cs_y(self.s_lut, 1)
        ddx = self.cs_x(self.s_lut, 2)
        ddy = self.cs_y(self.s_lut, 2)

        norm = np.hypot(dx, dy)
        self.tx_lut = dx / norm
        self.ty_lut = dy / norm
        self.nx_lut = -self.ty_lut
        self.ny_lut = self.tx_lut
        self.psi_lut = np.arctan2(self.ty_lut, self.tx_lut)
        self.kappa_lut = (dx * ddy - dy * ddx) / (norm ** 3)

        self.w_right_lut = np.maximum(1.0, self.cs_wr(self.s_lut))
        self.w_left_lut = np.maximum(1.0, self.cs_wl(self.s_lut))

        # Explicit left & right boundary polylines (N_lut, 2)
        self.left_bound = np.column_stack(
            [self.x_lut + self.w_left_lut * self.nx_lut, self.y_lut + self.w_left_lut * self.ny_lut]
        )
        self.right_bound = np.column_stack(
            [self.x_lut - self.w_right_lut * self.nx_lut, self.y_lut - self.w_right_lut * self.ny_lut]
        )

        # Precompute boundary segments (N_lut, 2) start -> end for both walls
        self.left_seg_p0 = self.left_bound
        self.left_seg_p1 = np.roll(self.left_bound, -1, axis=0)
        self.right_seg_p0 = self.right_bound
        self.right_seg_p1 = np.roll(self.right_bound, -1, axis=0)

        self._local_window_idx = int(np.ceil(40.0 / self.ds_lut))

    def eval_centerline(self, s: float) -> tuple[float, float, float, float, float, float]:
        """Evaluate (x, y, psi_track, w_left, w_right, kappa) at arc length s."""
        s_mod = float(s % self.length)
        x = float(self.cs_x(s_mod))
        y = float(self.cs_y(s_mod))
        dx = float(self.cs_x(s_mod, 1))
        dy = float(self.cs_y(s_mod, 1))
        ddx = float(self.cs_x(s_mod, 2))
        ddy = float(self.cs_y(s_mod, 2))
        norm = float(np.hypot(dx, dy))
        psi = float(np.arctan2(dy, dx))
        kappa = float((dx * ddy - dy * ddx) / (norm ** 3))
        wl = float(max(1.0, self.cs_wl(s_mod)))
        wr = float(max(1.0, self.cs_wr(s_mod)))
        return x, y, psi, wl, wr, kappa

    def sample_curvature(self, s_query: np.ndarray) -> np.ndarray:
        """Evaluate signed curvature kappa at an array of arc-length positions."""
        s_mod = np.mod(s_query, self.length)
        dx = self.cs_x(s_mod, 1)
        dy = self.cs_y(s_mod, 1)
        ddx = self.cs_x(s_mod, 2)
        ddy = self.cs_y(s_mod, 2)
        norm = np.hypot(dx, dy)
        return (dx * ddy - dy * ddx) / (norm ** 3)

    def project(self, x: float, y: float, s_prev: float | None = None) -> TrackProjection:
        """Project global (x, y) onto centerline, returning TrackProjection."""
        if s_prev is None:
            dist2 = (self.x_lut - x) ** 2 + (self.y_lut - y) ** 2
            idx = int(np.argmin(dist2))
        else:
            center_idx = int(round((s_prev % self.length) / self.ds_lut)) % self.n_lut
            offsets = np.arange(-self._local_window_idx, self._local_window_idx + 1)
            cand_idx = (center_idx + offsets) % self.n_lut
            dist2 = (self.x_lut[cand_idx] - x) ** 2 + (self.y_lut[cand_idx] - y) ** 2
            best_local = int(np.argmin(dist2))
            if dist2[best_local] > 2500.0:  # >50m away, fall back to global search
                dist2_all = (self.x_lut - x) ** 2 + (self.y_lut - y) ** 2
                idx = int(np.argmin(dist2_all))
            else:
                idx = int(cand_idx[best_local])

        # Continuous refinement along local tangent
        ds_proj = (x - self.x_lut[idx]) * self.tx_lut[idx] + (y - self.y_lut[idx]) * self.ty_lut[idx]
        s_exact = float((self.s_lut[idx] + ds_proj) % self.length)

        cx, cy, psi_track, wl, wr, kappa = self.eval_centerline(s_exact)
        nx = -np.sin(psi_track)
        ny = np.cos(psi_track)
        d_center = float((x - cx) * nx + (y - cy) * ny)

        return TrackProjection(
            s=s_exact,
            d_center=d_center,
            psi_track=psi_track,
            w_left=wl,
            w_right=wr,
            kappa=kappa,
        )

    def is_within_track_limits(self, proj: TrackProjection) -> bool:
        """Return True if car center is within [-w_right, w_left]."""
        return -proj.w_right <= proj.d_center <= proj.w_left

    def get_local_boundary_segments(
        self, s: float, half_window_m: float = 150.0
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (p0, p1) arrays of shape (M, 2) for left+right walls within +-half_window_m of s."""
        center_idx = int(round((s % self.length) / self.ds_lut)) % self.n_lut
        half_idx = min(self.n_lut // 2, int(np.ceil(half_window_m / self.ds_lut)))
        offsets = np.arange(-half_idx, half_idx + 1)
        idx = (center_idx + offsets) % self.n_lut

        p0 = np.vstack([self.left_seg_p0[idx], self.right_seg_p0[idx]])
        p1 = np.vstack([self.left_seg_p1[idx], self.right_seg_p1[idx]])
        return p0, p1
