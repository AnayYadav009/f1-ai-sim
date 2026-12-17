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
    assert obs.shape == (29,)
    assert np.all(np.isfinite(obs))
    for key in ("lap_count", "current_lap_time", "last_lap_time", "best_lap_time", "offtrack_count", "speed_kmh"):
        assert key in info

    for _ in range(1000):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        assert obs.shape == (29,)
        assert np.all(np.isfinite(obs))
        assert np.isfinite(reward)
        if terminated or truncated:
            obs, info = env.reset()
            assert obs.shape == (29,)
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


def test_truncation_vs_termination_and_sb3_bootstrap(oval_csv: Path) -> None:
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import DummyVecEnv

    env = F1SingleEnv(track_path=oval_csv, max_steps=6000)
    env.reset(options={"eval_mode": True})
    # Advance to step 5999 cleanly on the straightaway
    env._step_count = 5999
    obs, reward, terminated, truncated, _ = env.step(np.array([0.0, 0.3], dtype=np.float32))
    assert obs.shape == (29,)
    assert terminated is False
    assert truncated is True
    assert reward > -50.0  # No -150 terminal penalty on truncation

    # Verify SB3 VecEnv sets TimeLimit.truncated and terminal_observation for Q-value bootstrapping
    vec_env = DummyVecEnv([lambda: Monitor(F1SingleEnv(track_path=oval_csv, max_steps=5))])
    try:
        vec_env.reset()
        for _ in range(5):
            _, _, dones, infos = vec_env.step(np.array([[0.0, 0.2]], dtype=np.float32))
        assert bool(dones[0]) is True
        assert infos[0].get("TimeLimit.truncated") is True
        assert "terminal_observation" in infos[0]
    finally:
        vec_env.close()


def test_obs_schema_generation_and_mismatch_assert(oval_csv: Path, tmp_path: Path) -> None:
    import json

    import gymnasium as gym
    from stable_baselines3 import SAC

    from scripts.eval_replay import run_eval
    from sim.env_single import assert_obs_schema_matches, write_obs_schema
    from training.export_onnx import export_sac_to_onnx

    env = F1SingleEnv(track_path=oval_csv)
    schema = env.get_obs_schema()
    assert schema["obs_dim"] == 29
    assert len(schema["names"]) == 29
    assert schema["env_version"] == "v1"

    model_file = tmp_path / "dummy.onnx"
    model_file.write_bytes(b"")
    schema_path = write_obs_schema(model_file, schema)
    assert schema_path.exists()
    assert_obs_schema_matches(model_file, env)

    # Deliberately corrupt schema -> assert fires
    bad_schema = dict(schema)
    bad_schema["obs_dim"] = 25
    schema_path.write_text(json.dumps(bad_schema), encoding="utf-8")
    with pytest.raises(ValueError, match="Observation schema mismatch"):
        assert_obs_schema_matches(model_file, env)

    # Deliberately wrong-dim SB3 model -> export_sac_to_onnx raises ValueError
    wrong_env = gym.make("Pendulum-v1")
    wrong_model = SAC("MlpPolicy", wrong_env, verbose=0)
    wrong_zip = tmp_path / "wrong_dir" / "wrong_model.zip"
    wrong_zip.parent.mkdir(parents=True, exist_ok=True)
    wrong_model.save(str(wrong_zip))
    with pytest.raises(ValueError, match="does not match"):
        export_sac_to_onnx(wrong_zip, tmp_path / "wrong_dir" / "wrong.onnx")

    # Export a valid model, then corrupt its obs_schema.json -> run_eval raises ValueError
    valid_model = SAC("MlpPolicy", env, verbose=0)
    valid_zip = tmp_path / "valid_dir" / "model.zip"
    valid_zip.parent.mkdir(parents=True, exist_ok=True)
    valid_model.save(str(valid_zip))
    valid_onnx = tmp_path / "valid_dir" / "model.onnx"
    export_sac_to_onnx(valid_zip, valid_onnx)
    assert (valid_onnx.parent / "obs_schema.json").exists()

    (valid_onnx.parent / "obs_schema.json").write_text(json.dumps(bad_schema), encoding="utf-8")
    with pytest.raises(ValueError, match="Observation schema mismatch"):
        run_eval(valid_onnx, oval_csv, laps=1, headless=True)


def test_run_snapshot_creation(oval_csv: Path, tmp_path: Path) -> None:
    import json

    from training.train import train

    run_dir = tmp_path / "run"
    save_zip = run_dir / "model.zip"
    train(
        track=oval_csv,
        total_timesteps=64,
        n_envs=1,
        save_path=save_zip,
        checkpoint_dir=run_dir,
        checkpoint_freq=0,
        eval_freq=0,
        seed=77,
        use_subproc=False,
        buffer_size=128,
        learning_starts=16,
        early_stop_patience=0,
    )
    snap_path = run_dir / "run_snapshot.json"
    assert snap_path.exists()
    snap = json.loads(snap_path.read_text(encoding="utf-8"))
    assert snap["seed"] == 77
    assert "git_hash" in snap and len(snap["git_hash"]) > 0
    assert snap["config"]["env_version"] == "v1"
    assert (run_dir / "obs_schema.json").exists()


def test_v2_env_features_steer_reward_eval_suite_and_onnx_parity(oval_csv: Path, tmp_path: Path) -> None:
    from stable_baselines3 import SAC
    from stable_baselines3.common.env_checker import check_env

    from sim.env_single import assert_obs_schema_matches
    from training.eval_suite import evaluate_policy_suite
    from training.export_onnx import export_sac_to_onnx

    env = F1SingleEnv(track_path=oval_csv, env_version="v2", steer_param="speed_dependent")
    check_env(env, warn=True)
    assert env.observation_space.shape == (52,)
    assert env.track_smooth_sigma_m == 2.0
    assert env.max_steps == 10_000
    assert env.reward_scale == 0.1
    assert env.overspeed_shaping_k == 0.1
    assert env.profile_scale == 0.70

    schema = env.get_obs_schema()
    assert schema["obs_dim"] == 52
    assert len(schema["names"]) == 52
    assert schema["profile_smooth_sigma_m"] == 6.0
    assert schema["profile_scale"] == 0.70
    assert schema["steer_param"] == "speed_dependent"

    # Speed-dependent steering clamp at high speed (vx = 80 m/s) restricts steer below delta_max
    env.reset(options={"eval_mode": True})
    env.physics.reset(env.physics.state.x, env.physics.state.y, env.physics.state.psi, vx=80.0)
    for _ in range(10):
        env.step(np.array([1.0, 0.0], dtype=np.float32))
    assert abs(env.physics.state.delta) < env.params.delta_max * 0.6

    # Eval suite runs cleanly
    suite_res = evaluate_policy_suite(
        lambda o: np.array([0.0, 0.0], dtype=np.float32),
        [oval_csv],
        env_kwargs={"env_version": "v2", "steer_param": "speed_dependent"},
        eval_max_steps=50,
        top_n_corners=2,
    )
    assert suite_res["corner_total"] == 4

    # v2 ONNX export + parity + schema validation
    model = SAC("MlpPolicy", env, verbose=0)
    zip_path = tmp_path / "v2_model.zip"
    onnx_path = tmp_path / "v2_model.onnx"
    model.save(str(zip_path))
    diff = export_sac_to_onnx(
        zip_path,
        onnx_path,
        env_kwargs={"env_version": "v2", "steer_param": "speed_dependent"},
    )
    assert diff < 1e-5
    assert_obs_schema_matches(onnx_path, env)

    # T4.8: v2 training spawns use profile_scale sampling U(0.5, cap) and +-1m / +-0.05 rad jitter
    env.set_profile_scale_cap(0.75)
    assert env.profile_scale_cap == 0.75
    seen_scales = []
    for i in range(15):
        env.reset(seed=200 + i)
        seen_scales.append(env._episode_profile_scale)
        assert 0.50 <= env._episode_profile_scale <= 0.75
        assert abs(env._proj.d_center) <= 1.05
    assert max(seen_scales) - min(seen_scales) > 0.05


def test_v21_profile_curv_mode_schema_check(oval_csv: Path, tmp_path: Path) -> None:
    from sim.env_single import assert_obs_schema_matches, write_obs_schema

    env_sc = F1SingleEnv(track_path=oval_csv, env_version="v2.1", profile_curv_mode="steer_clip")
    env_lm = F1SingleEnv(track_path=oval_csv, env_version="v2.1", profile_curv_mode="local_max")
    schema = env_sc.get_obs_schema()
    assert schema["env_version"] == "v2.1"
    assert schema["profile_curv_mode"] == "steer_clip"

    art = tmp_path / "m.zip"
    art.write_bytes(b"")
    write_obs_schema(art, schema)
    assert_obs_schema_matches(art, env_sc)
    with pytest.raises(ValueError, match="profile_curv_mode"):
        assert_obs_schema_matches(art, env_lm)
