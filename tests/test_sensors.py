"""Unit tests for sim/sensors.py: LiDAR boundary distances and analytical oval curvature."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from scripts.download_tracks import generate_test_oval
from sim.sensors import F1Sensors, LOOKAHEAD_OFFSETS_M
from sim.track import Track


@pytest.fixture(scope="module")
def oval_sensors(tmp_path_factory: pytest.TempPathFactory) -> tuple[Track, F1Sensors]:
    csv_path = Path("tracks/test_oval.csv")
    if not csv_path.exists():
        csv_path = tmp_path_factory.mktemp("tracks") / "test_oval.csv"
        generate_test_oval(csv_path)
    track = Track(csv_path)
    return track, F1Sensors(track)


def test_lidar_half_width_on_straight_centerline(oval_sensors: tuple[Track, F1Sensors]) -> None:
    track, sensors = oval_sensors
    # s=0 is midpoint of bottom straight; car aligned with track (+x)
    cx, cy, psi, wl, wr, _ = track.eval_centerline(0.0)
    dists = sensors.sense_lidar_raw(cx, cy, psi, s=0.0)
    assert dists.shape == (15,)

    # Index 0 is -90 deg (right wall), index 14 is +90 deg (left wall)
    assert np.isclose(dists[0], wr, atol=0.15)
    assert np.isclose(dists[14], wl, atol=0.15)
    # Forward ray (index 7, 0 deg) should reach max_range or far turn (>80m)
    assert dists[7] > 80.0


def test_curvature_lookahead_matches_oval_radius(oval_sensors: tuple[Track, F1Sensors]) -> None:
    track, sensors = oval_sensors
    # Straight length is 600 - pi*100 = 285.84m -> half_s = 142.92m
    # Semicircle (R=100m, kappa = +1/100 = +0.01) spans s in [142.92, 457.08]
    # Query from s = 180m so all lookahead points [200, 225, 255, 290, 330] lie inside the R=100m turn
    curv_norm = sensors.sense_curvature(180.0)
    assert curv_norm.shape == (5,)
    expected = np.tanh(25.0 * (1.0 / 100.0))
    assert np.allclose(curv_norm, expected, atol=0.03), f"Expected ~{expected:.4f}, got {curv_norm}"
    assert np.all(LOOKAHEAD_OFFSETS_M == np.array([20.0, 45.0, 75.0, 110.0, 150.0]))
