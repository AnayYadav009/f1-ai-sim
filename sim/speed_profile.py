"""Quasi-steady-state + forward-backward speed profile generator for closed-loop tracks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d

from sim.physics import F1CarParams, GRAVITY
from sim.track import Track


@dataclass(frozen=True)
class SpeedProfileResult:
    """Computed speed profile and diagnostics along track.s_lut."""

    s_lut: np.ndarray
    v_profile: np.ndarray
    v_corner: np.ndarray
    kappa_profile: np.ndarray
    lap_time_s: float
    max_centerline_shift_m: float


def _gaussian_curvature(track: Track, profile_smooth_sigma_m: float | None) -> tuple[np.ndarray, float]:
    """Return (kappa_profile, max_centerline_shift_m) via Gaussian smoothing of centerline."""
    if profile_smooth_sigma_m is None or profile_smooth_sigma_m <= 0.0:
        return track.kappa_lut.copy(), 0.0

    sigma_idx = float(profile_smooth_sigma_m) / track.ds_lut
    x_sm = gaussian_filter1d(track.x_lut, sigma=sigma_idx, mode="wrap")
    y_sm = gaussian_filter1d(track.y_lut, sigma=sigma_idx, mode="wrap")
    max_shift = float(np.max(np.hypot(x_sm - track.x_lut, y_sm - track.y_lut)))

    s_closed = np.append(track.s_lut, track.length)
    cs_x = CubicSpline(s_closed, np.append(x_sm, x_sm[0]), bc_type="periodic")
    cs_y = CubicSpline(s_closed, np.append(y_sm, y_sm[0]), bc_type="periodic")
    dx = cs_x(track.s_lut, 1)
    dy = cs_y(track.s_lut, 1)
    ddx = cs_x(track.s_lut, 2)
    ddy = cs_y(track.s_lut, 2)
    norm = np.hypot(dx, dy)
    kappa = (dx * ddy - dy * ddx) / (norm ** 3)
    return kappa, max_shift


def compute_profile_curvature(
    track: Track,
    profile_smooth_sigma_m: float | None,
    profile_curv_mode: str = "sigma6",
    car_params: F1CarParams | None = None,
) -> tuple[np.ndarray, float]:
    """Return (kappa_profile, max_centerline_shift_m) over track.s_lut."""
    if profile_curv_mode == "sigma6":
        return _gaussian_curvature(track, profile_smooth_sigma_m)
    if profile_curv_mode == "local_max":
        k_prof, max_shift = _gaussian_curvature(track, profile_smooth_sigma_m)
        k_local = track.kappa_lut
        kappa = np.where(np.abs(k_local) > np.abs(k_prof), k_local, k_prof)
        return kappa, max_shift
    if profile_curv_mode == "steer_clip":
        params = car_params or F1CarParams()
        k_lim = 0.85 * float(np.tan(params.delta_max)) / params.wheelbase
        k2 = track.kappa_lut
        kappa = np.sign(k2) * np.minimum(np.abs(k2), k_lim)
        return kappa, 0.0
    raise ValueError(f"Unsupported profile_curv_mode={profile_curv_mode!r}; expected 'sigma6', 'local_max', or 'steer_clip'.")


def _solve_corner_speeds(
    abs_kappa: np.ndarray,
    params: F1CarParams,
    safety_factor: float,
    min_speed_ms: float,
    v_cap_ms: float = 120.0,
) -> np.ndarray:
    """Iteratively solve corner-limited speed including aerodynamic downforce."""
    cla_total = params.clf_a + params.clr_a
    k_safe = np.maximum(abs_kappa, 1e-6)
    v = np.sqrt(safety_factor * params.mu * GRAVITY / k_safe)
    v = np.clip(v, min_speed_ms, v_cap_ms)
    for _ in range(40):
        g_eff = GRAVITY + 0.5 * params.rho * cla_total * (v * v) / params.mass
        v_next = np.sqrt(safety_factor * params.mu * g_eff / k_safe)
        v_next = np.clip(v_next, min_speed_ms, v_cap_ms)
        if float(np.max(np.abs(v_next - v))) < 1e-4:
            return v_next
        v = v_next
    return v


def _unscaled_lateral_limit(v: float, params: F1CarParams) -> float:
    """Unscaled maximum lateral acceleration a_y_full (m/s^2) at speed v."""
    q_dyn = 0.5 * params.rho * (v * v)
    f_down = q_dyn * (params.clf_a + params.clr_a)
    return params.mu * (GRAVITY + f_down / params.mass)


def _ellipse_factor(v: float, abs_kappa: float, params: F1CarParams) -> float:
    """Combined-slip g-g ellipse factor sqrt(max(0, 1 - (a_y / a_y_full)^2))."""
    a_y = (v * v) * abs_kappa
    a_y_full = _unscaled_lateral_limit(v, params)
    ratio = a_y / max(a_y_full, 1e-6)
    return float(np.sqrt(max(0.0, 1.0 - ratio * ratio)))


def _max_braking_decel(
    v: float,
    params: F1CarParams,
    safety_factor: float,
    abs_kappa: float = 0.0,
    use_ellipse: bool = True,
) -> float:
    """Braking deceleration (m/s^2) with g-g ellipse coupling, safety factor, and aero drag."""
    q_dyn = 0.5 * params.rho * (v * v)
    f_drag = q_dyn * params.cda
    f_down = q_dyn * (params.clf_a + params.clr_a)
    f_z_tot = params.mass * GRAVITY + f_down
    f_tire_max = params.mu * f_z_tot
    a_pure = min(params.f_brake_max, f_tire_max) / params.mass
    ell = _ellipse_factor(v, abs_kappa, params) if use_ellipse else 1.0
    return a_pure * ell * safety_factor + f_drag / params.mass


def _max_drive_accel(
    v: float,
    params: F1CarParams,
    safety_factor: float,
    abs_kappa: float = 0.0,
    use_ellipse: bool = True,
) -> float:
    """Forward acceleration (m/s^2) with g-g ellipse coupling, safety factor, and aero drag."""
    q_dyn = 0.5 * params.rho * (v * v)
    f_drag = q_dyn * params.cda
    f_down_r = q_dyn * params.clr_a
    f_z_r = params.mass * GRAVITY * (params.l_f / params.wheelbase) + f_down_r
    f_power = params.p_max / max(v, 5.0)
    f_drive_pure = min(params.f_drive_max, f_power, params.mu * f_z_r)
    ell = _ellipse_factor(v, abs_kappa, params) if use_ellipse else 1.0
    a_drive = (f_drive_pure / params.mass) * ell * safety_factor - f_drag / params.mass
    return max(0.0, a_drive)


def compute_speed_profile(
    track: Track,
    car_params: F1CarParams | None = None,
    safety_factor: float = 0.9,
    profile_smooth_sigma_m: float | None = 6.0,
    min_speed_ms: float = 10.0,
    use_ellipse: bool = True,
    profile_curv_mode: str = "sigma6",
) -> SpeedProfileResult:
    """Compute closed-loop longitudinal speed profile v_profile[s_index] along track.s_lut."""
    params = car_params or F1CarParams()
    kappa_profile, max_shift = compute_profile_curvature(
        track, profile_smooth_sigma_m, profile_curv_mode=profile_curv_mode, car_params=params
    )
    abs_kappa = np.abs(kappa_profile)
    v_corner = _solve_corner_speeds(abs_kappa, params, safety_factor, min_speed_ms)
    v = v_corner.copy()

    n = len(v)
    ds = track.ds_lut

    # Closed-loop forward-backward passes until convergence.
    # Backward pass evaluates a_y at i_next (v[i_next], |kappa[i_next]|);
    # Forward pass evaluates a_y at i_curr (v[i_curr], |kappa[i_curr]|).
    for _ in range(6):
        v_prev = v.copy()
        for step in range(2 * n):
            i_next = (n - 1 - step) % n
            i_curr = (i_next - 1) % n
            a_brk = _max_braking_decel(
                float(v[i_next]), params, safety_factor, abs_kappa=float(abs_kappa[i_next]), use_ellipse=use_ellipse
            )
            v_lim = float(np.sqrt(v[i_next] * v[i_next] + 2.0 * a_brk * ds))
            if v_lim < v[i_curr]:
                v[i_curr] = v_lim

        for step in range(2 * n):
            i_curr = step % n
            i_next = (i_curr + 1) % n
            a_drv = _max_drive_accel(
                float(v[i_curr]), params, safety_factor, abs_kappa=float(abs_kappa[i_curr]), use_ellipse=use_ellipse
            )
            v_lim = float(np.sqrt(v[i_curr] * v[i_curr] + 2.0 * a_drv * ds))
            if v_lim < v[i_next]:
                v[i_next] = v_lim

        if float(np.max(np.abs(v - v_prev))) < 1e-4:
            break

    v = np.maximum(v, min_speed_ms)
    lap_time_s = float(np.sum(ds / v))
    return SpeedProfileResult(
        s_lut=track.s_lut.copy(),
        v_profile=v,
        v_corner=v_corner,
        kappa_profile=kappa_profile,
        lap_time_s=lap_time_s,
        max_centerline_shift_m=max_shift,
    )


def longest_braking_zone(res: SpeedProfileResult, ds: float = 0.5) -> dict:
    """Return longest contiguous braking zone (where v_profile decreases) on the closed loop."""
    v = res.v_profile
    n = len(v)
    dv = np.roll(v, -1) - v
    braking = dv < -1e-4

    # Find longest contiguous run of True in circular array
    best_len = 0
    best_start = 0
    cur_len = 0
    cur_start = 0
    for k in range(2 * n):
        idx = k % n
        if braking[idx]:
            if cur_len == 0:
                cur_start = idx
            cur_len += 1
            if cur_len <= n and cur_len > best_len:
                best_len = cur_len
                best_start = cur_start
        else:
            cur_len = 0

    best_end = (best_start + best_len) % n
    return {
        "s_start_m": float(res.s_lut[best_start]),
        "s_end_m": float(res.s_lut[best_end]),
        "distance_m": float(best_len * ds),
        "v_start_kmh": float(v[best_start] * 3.6),
        "v_end_kmh": float(v[best_end] * 3.6),
    }
