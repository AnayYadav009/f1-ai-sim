"""Unit tests for sim/physics.py: top speed, weight transfer, cornering stability, friction circle."""

from __future__ import annotations

import numpy as np

from sim.physics import F1Physics


def test_straight_line_acceleration_top_speed() -> None:
    phys = F1Physics()
    phys.reset(0.0, 0.0, 0.0, vx=0.0)
    # 12 seconds of full throttle on a straight (600 steps @ 50 Hz)
    for _ in range(600):
        st = phys.step(steer_cmd=0.0, throttle_cmd=1.0, brake_cmd=0.0)
        assert np.isfinite([st.x, st.y, st.psi, st.vx, st.vy, st.r]).all()

    speed_kmh = phys.state.vx * 3.6
    assert 310.0 <= speed_kmh <= 345.0, f"Expected 310-345 km/h after 12s, got {speed_kmh:.1f} km/h"


def test_braking_weight_transfer() -> None:
    phys = F1Physics()
    phys.reset(0.0, 0.0, 0.0, vx=70.0)
    fz_f_init = phys.state.fz_f
    fz_r_init = phys.state.fz_r

    # Apply heavy braking for several steps
    for _ in range(5):
        st = phys.step(steer_cmd=0.0, throttle_cmd=0.0, brake_cmd=1.0)

    assert st.fz_f > fz_f_init, "Front normal load must increase under braking"
    assert st.fz_r < fz_r_init, "Rear normal load must decrease under braking"


def test_steady_state_cornering_stability() -> None:
    phys = F1Physics()
    phys.reset(0.0, 0.0, 0.0, vx=40.0)
    for _ in range(250):
        st = phys.step(steer_cmd=0.10, throttle_cmd=0.4, brake_cmd=0.0)
        vals = np.array([st.x, st.y, st.psi, st.vx, st.vy, st.r, st.fz_f, st.fz_r])
        assert np.all(np.isfinite(vals))
    assert 0.05 < abs(phys.state.r) < 3.0


def test_friction_circle_clamping_full_brake_full_steer() -> None:
    phys = F1Physics()
    phys.reset(0.0, 0.0, 0.0, vx=60.0)
    p = phys.params
    for _ in range(50):
        st = phys.step(steer_cmd=1.0, throttle_cmd=0.0, brake_cmd=1.0)
        f_tot_f = np.hypot(st.fx_f, st.fy_f)
        f_tot_r = np.hypot(st.fx_r, st.fy_r)
        assert f_tot_f <= p.mu * st.fz_f + 1e-3
        assert f_tot_r <= p.mu * st.fz_r + 1e-3
        assert np.isfinite([st.x, st.y, st.psi, st.vx, st.vy, st.r]).all()
