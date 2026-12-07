"""2.5D dynamic bicycle physics engine with aero downforce, weight transfer, and Pacejka tires."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sim.track import wrap_to_pi

GRAVITY = 9.81


@dataclass(frozen=True)
class F1CarParams:
    """Fixed baseline F1 car parameters for Phase 0 MVP."""

    mass: float = 798.0
    iz: float = 1150.0
    l_f: float = 1.65
    l_r: float = 1.95
    h_cg: float = 0.30
    delta_max: float = 0.35
    delta_rate_max: float = 1.8
    rho: float = 1.225
    cda: float = 1.15
    clf_a: float = 1.45
    clr_a: float = 1.85
    p_max: float = 735_000.0
    f_drive_max: float = 12_500.0
    f_brake_max: float = 26_000.0
    brake_bias: float = 0.56
    pacejka_b: float = 10.0
    pacejka_c: float = 1.35
    mu: float = 1.65

    @property
    def wheelbase(self) -> float:
        return self.l_f + self.l_r


@dataclass
class VehicleState:
    """Mutable vehicle state and telemetry."""

    x: float = 0.0
    y: float = 0.0
    psi: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    r: float = 0.0
    delta: float = 0.0
    ax_prev: float = 0.0
    ay_last: float = 0.0
    fz_f: float = 0.0
    fz_r: float = 0.0
    fx_f: float = 0.0
    fx_r: float = 0.0
    fy_f: float = 0.0
    fy_r: float = 0.0


class F1Physics:
    """50 Hz (2x 0.01s substeps) 2.5D dynamic bicycle model."""

    def __init__(self, params: F1CarParams | None = None, dt: float = 0.02, substeps: int = 2) -> None:
        self.params = params or F1CarParams()
        self.dt = dt
        self.substeps = substeps
        self.dt_sub = dt / substeps
        self.state = VehicleState()
        self.reset(0.0, 0.0, 0.0, 0.0)

    def reset(self, x: float, y: float, psi: float, vx: float = 0.0, vy: float = 0.0, r: float = 0.0) -> VehicleState:
        p = self.params
        l_total = p.wheelbase
        fz_f0 = p.mass * GRAVITY * (p.l_r / l_total) + 0.5 * p.rho * p.clf_a * vx * vx
        fz_r0 = p.mass * GRAVITY * (p.l_f / l_total) + 0.5 * p.rho * p.clr_a * vx * vx
        self.state = VehicleState(
            x=float(x),
            y=float(y),
            psi=float(wrap_to_pi(psi)),
            vx=float(max(0.0, vx)),
            vy=float(vy),
            r=float(r),
            delta=0.0,
            ax_prev=0.0,
            ay_last=0.0,
            fz_f=float(max(500.0, fz_f0)),
            fz_r=float(max(500.0, fz_r0)),
        )
        return self.state

    @staticmethod
    def _clamp_friction_circle(fx_req: float, fy_req: float, f_max: float) -> tuple[float, float]:
        f_tot = float(np.hypot(fx_req, fy_req))
        if f_tot > f_max and f_tot > 1e-9:
            scale = f_max / f_tot
            return fx_req * scale, fy_req * scale
        return fx_req, fy_req

    def step(self, steer_cmd: float, throttle_cmd: float, brake_cmd: float) -> VehicleState:
        """Advance physics by self.dt using self.substeps semi-implicit Euler substeps."""
        p = self.params
        s = self.state
        l_total = p.wheelbase

        steer_target = float(np.clip(steer_cmd, -1.0, 1.0)) * p.delta_max
        u_th = float(np.clip(throttle_cmd, 0.0, 1.0))
        u_br = float(np.clip(brake_cmd, 0.0, 1.0))
        max_d_delta = p.delta_rate_max * self.dt_sub

        for _ in range(self.substeps):
            # Steering slew-rate limit
            s.delta += float(np.clip(steer_target - s.delta, -max_d_delta, max_d_delta))

            # 1. Aerodynamic forces
            q_dyn = 0.5 * p.rho * (s.vx * s.vx)
            f_drag = q_dyn * p.cda
            f_down_f = q_dyn * p.clf_a
            f_down_r = q_dyn * p.clr_a

            # 2. 2.5D dynamic axle normal loads
            ax_clamped = float(np.clip(s.ax_prev, -5.0 * GRAVITY, 3.0 * GRAVITY))
            delta_fz = (p.mass * ax_clamped * p.h_cg) / l_total
            fz_f = max(500.0, p.mass * GRAVITY * (p.l_r / l_total) + f_down_f - delta_fz)
            fz_r = max(500.0, p.mass * GRAVITY * (p.l_f / l_total) + f_down_r + delta_fz)

            # 3. Longitudinal tire forces
            f_drive = u_th * min(p.f_drive_max, p.p_max / max(s.vx, 5.0))
            if s.vx > 0.0:
                f_brake_f = u_br * p.brake_bias * p.f_brake_max
                f_brake_r = u_br * (1.0 - p.brake_bias) * p.f_brake_max
            else:
                f_brake_f = 0.0
                f_brake_r = 0.0

            fx_f_req = -f_brake_f
            fx_r_req = f_drive - f_brake_r

            # 4. Slip angles & Pacejka lateral forces
            vx_eff = max(s.vx, 1.5)
            alpha_f = float(np.arctan2(s.vy + p.l_f * s.r, vx_eff)) - s.delta
            alpha_r = float(np.arctan2(s.vy - p.l_r * s.r, vx_eff))

            fy_f_req = -p.mu * fz_f * float(np.sin(p.pacejka_c * np.arctan(p.pacejka_b * alpha_f)))
            fy_r_req = -p.mu * fz_r * float(np.sin(p.pacejka_c * np.arctan(p.pacejka_b * alpha_r)))

            # 5. Friction circle clamping
            fx_f, fy_f = self._clamp_friction_circle(fx_f_req, fy_f_req, p.mu * fz_f)
            fx_r, fy_r = self._clamp_friction_circle(fx_r_req, fy_r_req, p.mu * fz_r)

            # 6. Rigid-body integration (semi-implicit Euler)
            cos_d = float(np.cos(s.delta))
            sin_d = float(np.sin(s.delta))
            fx_f_body = fx_f * cos_d - fy_f * sin_d
            fy_f_body = fx_f * sin_d + fy_f * cos_d

            ax = (fx_f_body + fx_r - f_drag) / p.mass + s.r * s.vy
            ay = (fy_f_body + fy_r) / p.mass - s.r * s.vx
            r_dot = (p.l_f * fy_f_body - p.l_r * fy_r) / p.iz

            s.vx = max(0.0, s.vx + ax * self.dt_sub)
            s.vy = s.vy + ay * self.dt_sub
            s.r = s.r + r_dot * self.dt_sub

            cos_psi = float(np.cos(s.psi))
            sin_psi = float(np.sin(s.psi))
            x_dot = s.vx * cos_psi - s.vy * sin_psi
            y_dot = s.vx * sin_psi + s.vy * cos_psi

            s.x += x_dot * self.dt_sub
            s.y += y_dot * self.dt_sub
            s.psi = float(wrap_to_pi(s.psi + s.r * self.dt_sub))

            s.ax_prev = ax
            s.ay_last = ay
            s.fz_f = fz_f
            s.fz_r = fz_r
            s.fx_f = fx_f
            s.fx_r = fx_r
            s.fy_f = fy_f
            s.fy_r = fy_r

        return s
