"""Non-RL baseline controller: smoothed-path steering + speed-profile longitudinal PI+FF."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d

from sim.physics import F1CarParams, GRAVITY
from sim.speed_profile import SpeedProfileResult, compute_speed_profile
from sim.track import Track, wrap_to_pi


@dataclass
class SmoothedReferencePath:
    """Reference centerline matching the speed profile smoothing."""

    s_lut: np.ndarray
    x_lut: np.ndarray
    y_lut: np.ndarray
    psi_lut: np.ndarray
    kappa_lut: np.ndarray
    length: float
    ds_lut: float

    @classmethod
    def from_track(cls, track: Track, profile_smooth_sigma_m: float | None = 6.0) -> SmoothedReferencePath:
        if profile_smooth_sigma_m is None or profile_smooth_sigma_m <= 0.0:
            return cls(
                s_lut=track.s_lut.copy(),
                x_lut=track.x_lut.copy(),
                y_lut=track.y_lut.copy(),
                psi_lut=track.psi_lut.copy(),
                kappa_lut=track.kappa_lut.copy(),
                length=track.length,
                ds_lut=track.ds_lut,
            )

        sigma_idx = float(profile_smooth_sigma_m) / track.ds_lut
        x_sm = gaussian_filter1d(track.x_lut, sigma=sigma_idx, mode="wrap")
        y_sm = gaussian_filter1d(track.y_lut, sigma=sigma_idx, mode="wrap")
        s_closed = np.append(track.s_lut, track.length)
        cs_x = CubicSpline(s_closed, np.append(x_sm, x_sm[0]), bc_type="periodic")
        cs_y = CubicSpline(s_closed, np.append(y_sm, y_sm[0]), bc_type="periodic")
        dx = cs_x(track.s_lut, 1)
        dy = cs_y(track.s_lut, 1)
        ddx = cs_x(track.s_lut, 2)
        ddy = cs_y(track.s_lut, 2)
        norm = np.hypot(dx, dy)
        psi = np.arctan2(dy, dx)
        kappa = (dx * ddy - dy * ddx) / (norm ** 3)
        return cls(
            s_lut=track.s_lut.copy(),
            x_lut=x_sm,
            y_lut=y_sm,
            psi_lut=psi,
            kappa_lut=kappa,
            length=track.length,
            ds_lut=track.ds_lut,
        )

    def sample(self, s_query: float) -> tuple[float, float, float, float]:
        """Return (x, y, psi, kappa) at arc length s_query via linear LUT interpolation."""
        s_mod = float(s_query % self.length)
        f_idx = s_mod / self.ds_lut
        i0 = int(np.floor(f_idx)) % len(self.s_lut)
        i1 = (i0 + 1) % len(self.s_lut)
        frac = f_idx - np.floor(f_idx)
        x = float((1.0 - frac) * self.x_lut[i0] + frac * self.x_lut[i1])
        y = float((1.0 - frac) * self.y_lut[i0] + frac * self.y_lut[i1])
        d_psi = float(wrap_to_pi(self.psi_lut[i1] - self.psi_lut[i0]))
        psi = float(wrap_to_pi(self.psi_lut[i0] + frac * d_psi))
        kappa = float((1.0 - frac) * self.kappa_lut[i0] + frac * self.kappa_lut[i1])
        return x, y, psi, kappa


class BaselineDriver:
    """Stanley + curvature-FF steering and speed-profile PI+FF longitudinal controller."""

    def __init__(
        self,
        track: Track,
        car_params: F1CarParams | None = None,
        speed_scale: float = 0.8,
        safety_factor: float = 0.9,
        profile_smooth_sigma_m: float | None = 6.0,
        dt: float = 0.02,
        use_speed_steer_clamp: bool = False,
        use_stanley_damping: bool = False,
        use_traction_ellipse: bool = False,
        use_brake_ellipse: bool = False,
        profile_curv_mode: str = "sigma6",
    ) -> None:
        self.track = track
        self.params = car_params or F1CarParams()
        self.speed_scale = float(speed_scale)
        self.dt = float(dt)
        self.use_speed_steer_clamp = bool(use_speed_steer_clamp)
        self.use_stanley_damping = bool(use_stanley_damping)
        self.use_traction_ellipse = bool(use_traction_ellipse)
        self.use_brake_ellipse = bool(use_brake_ellipse)

        self.ref_path = SmoothedReferencePath.from_track(track, profile_smooth_sigma_m=profile_smooth_sigma_m)
        self.profile: SpeedProfileResult = compute_speed_profile(
            track,
            self.params,
            safety_factor=safety_factor,
            profile_smooth_sigma_m=profile_smooth_sigma_m,
            use_ellipse=True,
            profile_curv_mode=profile_curv_mode,
        )
        self._v_integral: float = 0.0
        self.last_delta_target: float = 0.0
        self._prev_delta_cmd: float = 0.0

    def reset(self) -> None:
        self._v_integral = 0.0
        self.last_delta_target = 0.0
        self._prev_delta_cmd = 0.0

    def sample_profile_speed(self, s_query: float) -> float:
        s_mod = float(s_query % self.ref_path.length)
        f_idx = s_mod / self.ref_path.ds_lut
        i0 = int(np.floor(f_idx)) % len(self.profile.v_profile)
        i1 = (i0 + 1) % len(self.profile.v_profile)
        frac = f_idx - np.floor(f_idx)
        v_base = float((1.0 - frac) * self.profile.v_profile[i0] + frac * self.profile.v_profile[i1])
        return v_base * self.speed_scale

    def act(self, x: float, y: float, psi: float, vx: float, s: float, r: float = 0.0) -> np.ndarray:
        """Compute [steer_cmd, pedal_cmd] in [-1, 1]^2."""
        p = self.params

        # 1. Steering: Stanley cross-track + heading + speed-dependent preview + curvature FF
        lookahead_m = float(np.clip(5.0 + 0.5 * vx, 6.0, 60.0))
        x_ref, y_ref, psi_ref, kappa_now = self.ref_path.sample(s)
        _, _, _, kappa_ff = self.ref_path.sample(s + 0.15 * lookahead_m)

        # Signed lateral offset from smoothed reference path (positive = left of ref)
        e_y = -(x - x_ref) * np.sin(psi_ref) + (y - y_ref) * np.cos(psi_ref)
        psi_err = float(wrap_to_pi(psi_ref - psi))

        if self.use_stanley_damping:
            # Softened CTE gain + yaw-rate damping + first-order low-pass
            cte_term = float(np.arctan2(18.0 * e_y, 10.0 + max(vx, 3.0)))
            yaw_damp = 0.15 * (r - vx * kappa_now)
            delta_stanley = psi_err - cte_term - yaw_damp
        else:
            delta_stanley = psi_err - float(np.arctan2(2.5 * e_y, max(vx, 3.0)))

        delta_ff = float(np.arctan(p.wheelbase * kappa_ff))
        delta_raw = delta_stanley + delta_ff

        if self.use_stanley_damping:
            alpha_lp = 0.35
            delta_raw = alpha_lp * delta_raw + (1.0 - alpha_lp) * self._prev_delta_cmd
            self._prev_delta_cmd = delta_raw

        if self.use_speed_steer_clamp:
            a_y_max_eff = p.mu * (GRAVITY + 0.5 * p.rho * (p.clf_a + p.clr_a) * (vx * vx) / p.mass)
            delta_lim = min(p.delta_max, a_y_max_eff * p.wheelbase / (max(vx, 5.0) ** 2))
        else:
            delta_lim = p.delta_max

        delta_target = float(np.clip(delta_raw, -delta_lim, delta_lim))
        self.last_delta_target = delta_target
        steer_cmd = float(np.clip(delta_target / p.delta_max, -1.0, 1.0))

        # 2. Longitudinal: look ahead v * 0.3 s on scaled speed profile + FF + PI
        d_look = max(1.0, vx * 0.30)
        v_now_prof = self.sample_profile_speed(s)
        v_target = self.sample_profile_speed(s + d_look)

        a_ff = (v_target * v_target - v_now_prof * v_now_prof) / (2.0 * d_look)
        v_err = v_target - vx
        self._v_integral = float(np.clip(self._v_integral + v_err * self.dt, -5.0, 5.0))
        a_req = a_ff + 2.2 * v_err + 0.4 * self._v_integral

        if self.use_brake_ellipse and a_ff < 0.0:
            # Cap PI brake correction to <= 20% beyond profile deceleration
            a_req = max(a_req, 1.20 * a_ff)

        # Map requested acceleration a_req to single-pedal command matching F1Physics.step
        f_drag = 0.5 * p.rho * p.cda * (vx * vx)
        f_net_req = p.mass * a_req + f_drag
        if f_net_req >= 0.0:
            f_drive_avail = min(p.f_drive_max, p.p_max / max(vx, 5.0))
            pedal_cmd = float(np.clip(f_net_req / max(f_drive_avail, 1.0), 0.0, 1.0))
            if self.use_traction_ellipse:
                a_y_est = (vx * vx) * abs(kappa_now)
                a_y_full = p.mu * (GRAVITY + 0.5 * p.rho * (p.clf_a + p.clr_a) * (vx * vx) / p.mass)
                max_pedal = float(np.sqrt(max(0.0, 1.0 - (a_y_est / max(a_y_full, 1e-6)) ** 2)))
                pedal_cmd = min(pedal_cmd, max_pedal)
        else:
            brake_cmd = float(np.clip((-f_net_req) / p.f_brake_max, 0.0, 1.0))
            if self.use_brake_ellipse:
                a_y_est = (vx * vx) * abs(kappa_now)
                q_dyn = 0.5 * p.rho * (vx * vx)
                a_y_full = p.mu * (GRAVITY + q_dyn * (p.clf_a + p.clr_a) / p.mass)
                max_brake_ell = float(np.sqrt(max(0.0, 1.0 - (a_y_est / max(a_y_full, 1e-6)) ** 2)))
                # Also cap by rear-axle friction-circle headroom (keep fc_r >= 0.95)
                ax_est = max(-5.0 * GRAVITY, -brake_cmd * p.f_brake_max / p.mass - f_drag / p.mass)
                delta_fz = (p.mass * ax_est * p.h_cg) / p.wheelbase
                fz_r_est = max(500.0, p.mass * GRAVITY * (p.l_f / p.wheelbase) + q_dyn * p.clr_a + delta_fz)
                fy_r_est = p.mass * a_y_est * (p.l_f / p.wheelbase)
                fx_r_cap = float(np.sqrt(max(0.0, (p.mu * fz_r_est / 0.95) ** 2 - fy_r_est * fy_r_est)))
                max_brake_rear = fx_r_cap / max((1.0 - p.brake_bias) * p.f_brake_max, 1.0)
                brake_cmd = min(brake_cmd, max_brake_ell, max_brake_rear)
            pedal_cmd = -brake_cmd

        return np.array([steer_cmd, pedal_cmd], dtype=np.float32)
