"""Unit tests for sim/speed_profile.py and track_smooth_sigma_m schema checks."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from scripts.download_tracks import generate_test_oval
from sim.env_single import F1SingleEnv, assert_obs_schema_matches, write_obs_schema
from sim.physics import F1CarParams, GRAVITY
from sim.speed_profile import _max_braking_decel, _max_drive_accel, compute_speed_profile
from sim.track import Track


@pytest.fixture(scope="module")
def oval_track(tmp_path_factory: pytest.TempPathFactory) -> Track:
    csv_path = Path("tracks/test_oval.csv")
    if not csv_path.exists():
        csv_path = tmp_path_factory.mktemp("tracks") / "test_oval.csv"
        generate_test_oval(csv_path)
    return Track(csv_path)


def test_oval_speed_profile_curves_straights_and_continuity(oval_track: Track) -> None:
    params = F1CarParams()
    res = compute_speed_profile(oval_track, params, safety_factor=0.9, profile_smooth_sigma_m=None)
    v = res.v_profile

    assert v.shape == oval_track.s_lut.shape
    assert np.all(np.isfinite(v))
    assert np.all(v >= 10.0)

    # Continuity around closed loop (including wrap-around)
    dv = np.abs(np.diff(np.append(v, v[0])))
    assert np.max(dv) < 2.0

    # Curves (|kappa| > 0.008) should settle near a constant corner speed
    curve_mask = np.abs(oval_track.kappa_lut) > 0.008
    # Exclude entry/exit transition zones within 20m of straight
    v_curve = v[curve_mask]
    assert np.min(v_curve) > 40.0
    # Middle of the curve should be constant
    assert np.std(np.sort(v_curve)[: len(v_curve) // 2]) < 1.0

    # Straights (|kappa| < 1e-4) should reach higher power-limited speeds than curves
    straight_mask = np.abs(oval_track.kappa_lut) < 1e-4
    assert np.max(v[straight_mask]) > np.max(v_curve) + 15.0

    # Verify longitudinal step consistency never exceeds physics limits
    ds = oval_track.ds_lut
    for i in range(len(v)):
        j = (i + 1) % len(v)
        dv2 = v[j] ** 2 - v[i] ** 2
        if dv2 > 0:
            a_req = dv2 / (2.0 * ds)
            assert a_req <= _max_drive_accel(float(v[i]), params, 0.9) + 1e-3
        elif dv2 < 0:
            d_req = -dv2 / (2.0 * ds)
            assert d_req <= _max_braking_decel(float(v[j]), params, 0.9) + 1e-3


def test_backward_braking_distance_85_to_20_ms() -> None:
    """Verify backward-pass braking distance from 85 m/s to 20 m/s is physically consistent."""
    params = F1CarParams()
    ds = 0.5
    v = 20.0
    dist = 0.0
    while v < 85.0:
        a_brk = _max_braking_decel(v, params, safety_factor=0.9)
        v = float(np.sqrt(v * v + 2.0 * a_brk * ds))
        dist += ds
    # With safety_factor=0.9, f_brake_max=26kN + mu=1.65 tire limit, 85 -> 20 m/s takes ~123 m
    assert 90.0 <= dist <= 135.0


def test_schema_catches_track_smooth_sigma_mismatch(tmp_path: Path) -> None:
    oval_path = Path("tracks/test_oval.csv")
    if not oval_path.exists():
        pytest.skip("tracks/test_oval.csv not present")
    env_sm = F1SingleEnv(track_path=oval_path, track_smooth_sigma_m=2.0)
    env_raw = F1SingleEnv(track_path=oval_path, track_smooth_sigma_m=None)
    artifact = tmp_path / "model.onnx"
    artifact.write_bytes(b"")
    write_obs_schema(artifact, env_sm.get_obs_schema())
    assert_obs_schema_matches(artifact, env_sm)
    with pytest.raises(ValueError, match="track_smooth_sigma_m"):
        assert_obs_schema_matches(artifact, env_raw)


def test_ellipse_coupling_never_faster_and_reduces_curve_accel(oval_track: Track) -> None:
    params = F1CarParams()
    res_ell = compute_speed_profile(oval_track, params, safety_factor=0.9, profile_smooth_sigma_m=None, use_ellipse=True)
    res_no = compute_speed_profile(oval_track, params, safety_factor=0.9, profile_smooth_sigma_m=None, use_ellipse=False)
    assert np.all(res_ell.v_profile <= res_no.v_profile + 1e-6)
    assert res_ell.lap_time_s >= res_no.lap_time_s - 1e-6

    # On oval curve (kappa ~ 0.0101), both braking and drive accel are strictly below straight-line values
    k_curve = float(np.max(np.abs(oval_track.kappa_lut)))
    assert _max_braking_decel(35.0, params, 0.9, abs_kappa=k_curve, use_ellipse=True) < _max_braking_decel(
        35.0, params, 0.9, abs_kappa=0.0, use_ellipse=True
    )
    assert _max_drive_accel(35.0, params, 0.9, abs_kappa=k_curve, use_ellipse=True) < _max_drive_accel(
        35.0, params, 0.9, abs_kappa=0.0, use_ellipse=True
    )


def test_profile_curv_modes_valid_and_bounded(oval_track: Track) -> None:
    params = F1CarParams()
    res_s6 = compute_speed_profile(oval_track, params, profile_curv_mode="sigma6")
    res_lm = compute_speed_profile(oval_track, params, profile_curv_mode="local_max")
    res_sc = compute_speed_profile(oval_track, params, profile_curv_mode="steer_clip")
    assert np.all(np.abs(res_lm.kappa_profile) >= np.abs(res_s6.kappa_profile) - 1e-12)
    k_lim = 0.85 * np.tan(params.delta_max) / params.wheelbase
    assert float(np.max(np.abs(res_sc.kappa_profile))) <= k_lim + 1e-12
    assert np.all(res_lm.v_profile <= res_s6.v_profile + 1e-6)
