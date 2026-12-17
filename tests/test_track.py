"""Unit tests for sim/track.py: spline C2 closure, LUT monotonicity, projection, track limits."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from scripts.download_tracks import generate_test_oval
from sim.track import Track


@pytest.fixture(scope="module")
def oval_track(tmp_path_factory: pytest.TempPathFactory) -> Track:
    csv_path = Path("tracks/test_oval.csv")
    if not csv_path.exists():
        csv_path = tmp_path_factory.mktemp("tracks") / "test_oval.csv"
        generate_test_oval(csv_path)
    return Track(csv_path)


def test_spline_c2_closure(oval_track: Track) -> None:
    L = oval_track.length
    assert np.isclose(L, 1200.0, atol=2.0)

    eps = 1e-4
    for cs in (oval_track.cs_x, oval_track.cs_y):
        # C0, C1, C2 continuity across s=0 / s=L
        assert np.isclose(cs(0.0), cs(L), atol=1e-6)
        assert np.isclose(cs(eps, 1), cs(L - eps, 1), atol=1e-2)
        assert np.isclose(cs(eps, 2), cs(L - eps, 2), atol=1e-2)


def test_arc_length_lut_monotonicity(oval_track: Track) -> None:
    assert np.all(np.diff(oval_track.s_lut) > 0.0)
    assert oval_track.s_lut[0] == 0.0
    assert oval_track.s_lut[-1] < oval_track.length
    assert np.isclose(oval_track.ds_lut, 0.5, atol=0.05)


def test_projection_and_track_limits(oval_track: Track) -> None:
    s_test = 123.4
    cx, cy, psi, wl, wr, _ = oval_track.eval_centerline(s_test)
    nx, ny = -np.sin(psi), np.cos(psi)

    # Centerline point
    proj_c = oval_track.project(cx, cy, s_prev=None)
    assert np.isclose(proj_c.s, s_test, atol=0.1)
    assert np.isclose(proj_c.d_center, 0.0, atol=0.05)
    assert oval_track.is_within_track_limits(proj_c)

    # Inside left edge (+3.5m)
    proj_in = oval_track.project(cx + 3.5 * nx, cy + 3.5 * ny, s_prev=proj_c.s)
    assert np.isclose(proj_in.d_center, 3.5, atol=0.1)
    assert oval_track.is_within_track_limits(proj_in)

    # Outside right edge (-9.0m, since half-width is 7.0m)
    proj_out = oval_track.project(cx - 9.0 * nx, cy - 9.0 * ny, s_prev=proj_c.s)
    assert np.isclose(proj_out.d_center, -9.0, atol=0.1)
    assert not oval_track.is_within_track_limits(proj_out)


def test_track_smoothing_preserves_invariants(oval_csv_or_monza: Path | None = None) -> None:
    oval_path = Path("tracks/test_oval.csv")
    if not oval_path.exists():
        pytest.skip("tracks/test_oval.csv not present")
    raw = Track(oval_path, smooth_sigma_m=None)
    sm = Track(oval_path, smooth_sigma_m=2.0)
    assert np.all(np.diff(sm.s_lut) > 0.0)
    assert np.isclose(sm.length, raw.length, atol=1.0)
    assert np.max(np.abs(sm.kappa_lut)) <= np.max(np.abs(raw.kappa_lut)) + 1e-4

    monza_path = Path("tracks/Monza.csv")
    if monza_path.exists():
        m_raw = Track(monza_path, smooth_sigma_m=None)
        m_sm = Track(monza_path, smooth_sigma_m=2.0)
        assert np.max(np.abs(m_sm.kappa_lut)) < np.max(np.abs(m_raw.kappa_lut))
        dl = np.hypot(m_sm.left_bound[:, 0] - m_sm.x_lut, m_sm.left_bound[:, 1] - m_sm.y_lut)
        dr = np.hypot(m_sm.right_bound[:, 0] - m_sm.x_lut, m_sm.right_bound[:, 1] - m_sm.y_lut)
        assert np.allclose(dl, m_sm.w_left_lut, atol=1e-6)
        assert np.allclose(dr, m_sm.w_right_lut, atol=1e-6)
        assert np.allclose(m_sm.left_seg_p1, np.roll(m_sm.left_seg_p0, -1, axis=0))
        w_inner = np.where(m_sm.kappa_lut >= 0.0, m_sm.w_left_lut, m_sm.w_right_lut)
        assert np.max(np.abs(m_sm.kappa_lut) * w_inner) < 1.0
