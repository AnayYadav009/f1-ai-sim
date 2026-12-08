"""Environment compliance tests for sim/env_single.py."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from stable_baselines3.common.env_checker import check_env

from scripts.download_tracks import generate_test_oval
from sim.env_single import F1SingleEnv


@pytest.fixture(scope="module")
def oval_csv(tmp_path_factory: pytest.TempPathFactory) -> Path:
    csv_path = Path("tracks/test_oval.csv")
    if not csv_path.exists():
        csv_path = tmp_path_factory.mktemp("tracks") / "test_oval.csv"
        generate_test_oval(csv_path)
    return csv_path


def test_sb3_env_checker(oval_csv: Path) -> None:
    env = F1SingleEnv(track_path=oval_csv)
    check_env(env, warn=True)


def test_random_policy_1000_step_rollout(oval_csv: Path) -> None:
    env = F1SingleEnv(track_path=oval_csv)
    obs, info = env.reset(seed=123)
    assert obs.shape == (25,)
    assert np.all(np.isfinite(obs))
    for key in ("lap_count", "current_lap_time", "last_lap_time", "best_lap_time", "offtrack_count", "speed_kmh"):
        assert key in info

    for _ in range(1000):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        assert obs.shape == (25,)
        assert np.all(np.isfinite(obs))
        assert np.isfinite(reward)
        if terminated or truncated:
            obs, info = env.reset()
            assert obs.shape == (25,)
            assert np.all(np.isfinite(obs))


def test_multitrack_sampling_and_curvature_spawn_speed(oval_csv: Path) -> None:
    monza = Path("tracks/Monza.csv")
    silverstone = Path("tracks/Silverstone.csv")
    if not (monza.exists() and silverstone.exists()):
        pytest.skip("Monza.csv or Silverstone.csv not present")

    env = F1SingleEnv(track_path=f"{monza},{silverstone}")
    seen_tracks: set[str] = set()
    straight_speeds: list[float] = []
    corner_speeds: list[float] = []

    for i in range(40):
        env.reset(seed=100 + i)
        seen_tracks.add(env.track_path.name)
        s0 = env._prev_s
        _, _, _, _, _, kappa0 = env.track.eval_centerline(s0)
        vx0 = env.physics.state.vx
        if abs(kappa0) < 0.003:
            straight_speeds.append(vx0)
        else:
            corner_speeds.append(vx0)

    assert seen_tracks == {"Monza.csv", "Silverstone.csv"}
    assert straight_speeds and all(55.0 <= v <= 88.0 for v in straight_speeds)
    assert corner_speeds and all(20.0 <= v <= 45.0 for v in corner_speeds)
