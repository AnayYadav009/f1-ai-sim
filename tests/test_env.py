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


def test_v22_schema_dim_54_and_bounds(oval_csv: Path) -> None:
    env = F1SingleEnv(track_path=oval_csv, env_version="v2.2", profile_curv_mode="steer_clip")
    assert env.observation_space.shape == (54,)
    schema = env.get_obs_schema()
    assert schema["obs_dim"] == 54
    assert len(schema["names"]) == 54
    assert schema["names"][-2:] == ["margin_left", "margin_right"]
    obs, _ = env.reset(seed=7)
    assert obs.shape == (54,)
    assert np.all(obs >= -1.0) and np.all(obs <= 1.0)
    for _ in range(20):
        obs, _, term, trunc, _ = env.step(np.array([0.2, 0.5], dtype=np.float32))
        assert np.all(obs >= -1.0) and np.all(obs <= 1.0)
        if term or trunc:
            break


def test_v22_invariant_matches_v21_rewards(oval_csv: Path) -> None:
    """With all v2.2 limit flags off, rewards and first 52 obs dims match v2.1 exactly."""
    kw = {
        "track_path": oval_csv,
        "profile_curv_mode": "steer_clip",
        "steer_param": "speed_dependent",
        "overspeed_shaping_k": 0.5,
    }
    env21 = F1SingleEnv(env_version="v2.1", **kw)
    env22 = F1SingleEnv(env_version="v2.2", **kw)

    obs21, _ = env21.reset(seed=123)
    obs22, _ = env22.reset(seed=123)
    np.testing.assert_allclose(obs22[:52], obs21, atol=1e-7)

    rng = np.random.default_rng(99)
    for _ in range(100):
        act = rng.uniform(-0.8, 0.8, size=(2,)).astype(np.float32)
        o21, r21, t21, tr21, _ = env21.step(act)
        o22, r22, t22, tr22, _ = env22.step(act)
        np.testing.assert_allclose(o22[:52], o21, atol=1e-7)
        assert r22 == pytest.approx(r21, abs=1e-7)
        assert t22 == t21 and tr22 == tr21
        if t21 or tr21:
            break


def test_v22_margin_flag_ignored_in_eval(oval_csv: Path) -> None:
    """Eval mode must ignore train_limit_margin_m and use true track limits."""
    env = F1SingleEnv(
        track_path=oval_csv,
        env_version="v2.2",
        train_limit_margin_m=4.5,
        limit_penalty_mode="terminate",
    )
    env.reset(options={"eval_mode": True})
    # Place car at d = 3.5m (< w=7.0 - 0.9 = 6.1m true limit, but > 7.0 - 4.5 - 0.9 = 1.6m train limit)
    cx, cy, psi, _, _, _ = env.track.eval_centerline(0.0)
    nx, ny = -np.sin(psi), np.cos(psi)
    env.physics.reset(cx + 3.5 * nx, cy + 3.5 * ny, psi, vx=20.0)
    env._proj = env.track.project(env.physics.state.x, env.physics.state.y, s_prev=None)
    env._prev_s = env._proj.s
    _, _, term, _, info = env.step(np.array([0.0, 0.0], dtype=np.float32))
    assert not term
    assert info["offtrack_count"] == 0


def test_v22_event_penalty_fires_once_and_rearms(oval_csv: Path) -> None:
    """Event penalty fires once on entry, not while staying out, and re-arms after 25 clean steps."""
    from training.eval_suite import spawn_at_s

    env_base = F1SingleEnv(
        track_path=oval_csv,
        env_version="v2.2",
        train_limit_margin_m=2.0,
        limit_penalty_mode="per_step",
        reward_scale=0.1,
    )
    env_evt = F1SingleEnv(
        track_path=oval_csv,
        env_version="v2.2",
        train_limit_margin_m=2.0,
        limit_penalty_mode="event",
        limit_event_penalty=5.0,
        limit_rearm_steps=25,
        reward_scale=0.1,
    )
    # test_oval has w=7.0; with margin=2.0, w_eff=5.0, wheel edge at d > 4.1. Spawn at d=4.5 (training mode!)
    for e in (env_base, env_evt):
        e.reset(seed=1)
        spawn_at_s(e, 0.0, vx0=20.0, d_offset=4.5, d_psi=0.0)

    act = np.array([0.0, 0.0], dtype=np.float32)
    _, r_b1, _, _, _ = env_base.step(act)
    _, r_e1, _, _, _ = env_evt.step(act)
    assert (r_b1 - r_e1) == pytest.approx(5.0, abs=1e-4)

    # Step 2 still outside -> event penalty must NOT fire again
    _, r_b2, _, _, _ = env_base.step(act)
    _, r_e2, _, _, _ = env_evt.step(act)
    assert (r_b2 - r_e2) == pytest.approx(0.0, abs=1e-6)

    # Move inside (d=0.0) for 25 steps to re-arm, then step outside again
    for e in (env_base, env_evt):
        spawn_at_s(e, 0.0, vx0=20.0, d_offset=0.0, d_psi=0.0)
        e._limit_armed = env_evt._limit_armed if e is env_evt else True
        e._clean_limit_steps = 0
    for _ in range(25):
        env_base.step(act)
        env_evt.step(act)
    assert env_evt._limit_armed is True

    for e in (env_base, env_evt):
        spawn_at_s(e, 0.0, vx0=20.0, d_offset=4.5, d_psi=0.0)
    _, r_b3, _, _, _ = env_base.step(act)
    _, r_e3, _, _, _ = env_evt.step(act)
    assert (r_b3 - r_e3) == pytest.approx(5.0, abs=1e-4)


def test_v22_margin_shaping_zero_beyond_m0(oval_csv: Path) -> None:
    """Margin shaping is 0 when clearance >= m0 and quadratic when clearance < m0."""
    from training.eval_suite import spawn_at_s

    env0 = F1SingleEnv(track_path=oval_csv, env_version="v2.2", k_margin=0.0, m0=1.0, reward_scale=0.1)
    envm = F1SingleEnv(track_path=oval_csv, env_version="v2.2", k_margin=0.05, m0=1.0, reward_scale=0.1)
    act = np.array([0.0, 0.0], dtype=np.float32)

    # At d=0.0 on oval (w=7.0), clearance = 7.0 - 0.9 = 6.1 >= 1.0 -> diff = 0
    for e in (env0, envm):
        e.reset(seed=1)
        spawn_at_s(e, 0.0, vx0=20.0, d_offset=0.0, d_psi=0.0)
    _, r0, _, _, _ = env0.step(act)
    _, rm, _, _, _ = envm.step(act)
    assert r0 == pytest.approx(rm, abs=1e-7)

    # At d=5.6m (clearance = 7.0 - 5.6 - 0.9 = 0.5 < 1.0), scaled penalty = 0.1 * 0.05 * (0.5)^2 = 0.00125
    # Note: spawn_at_s clips d_offset to 0.75 * w = 5.25, so set position directly after reset
    for e in (env0, envm):
        e.reset(seed=1)
        cx, cy, psi, _, _, _ = e.track.eval_centerline(0.0)
        nx, ny = -np.sin(psi), np.cos(psi)
        e.physics.reset(cx + 5.6 * nx, cy + 5.6 * ny, psi, vx=20.0)
        e._proj = e.track.project(e.physics.state.x, e.physics.state.y, s_prev=None)
        e._prev_s = e._proj.s
    _, r0_c, _, _, _ = env0.step(act)
    _, rm_c, _, _, _ = envm.step(act)
    assert (r0_c - rm_c) == pytest.approx(0.00125, abs=1e-5)


def test_v22_margin_obs_use_true_widths(oval_csv: Path) -> None:
    """Margin obs channels must use true widths in both training and eval regardless of train_limit_margin_m."""
    env0 = F1SingleEnv(track_path=oval_csv, env_version="v2.2", train_limit_margin_m=0.0)
    envm = F1SingleEnv(track_path=oval_csv, env_version="v2.2", train_limit_margin_m=0.4)
    o0, _ = env0.reset(seed=11)
    om, _ = envm.reset(seed=11)
    np.testing.assert_allclose(o0, om, atol=1e-7)
    act = np.array([0.2, 0.4], dtype=np.float32)
    o0_s, _, _, _, _ = env0.step(act)
    om_s, _, _, _, _ = envm.step(act)
    np.testing.assert_allclose(o0_s, om_s, atol=1e-7)


def test_v22_start_line_spawn_prob(oval_csv: Path) -> None:
    """start_line_spawn_prob=1.0 spawns at (s=0, d=0, d_psi=0, vx=15) in training; eval unaffected."""
    env = F1SingleEnv(track_path=oval_csv, env_version="v2.2", start_line_spawn_prob=1.0)
    for s in range(5):
        env.reset(seed=s)
        assert env._proj.s == pytest.approx(0.0, abs=1e-3)
        assert env._proj.d_center == pytest.approx(0.0, abs=1e-4)
        assert env.physics.state.vx == pytest.approx(15.0, abs=1e-4)


def test_stage3_flags_default_equivalence(oval_csv: Path) -> None:
    """With same seed and 1k steps, default flags (omitted vs explicit) give identical SAC weights."""
    import torch
    from stable_baselines3 import SAC

    def _run(explicit_defaults: bool) -> dict[str, torch.Tensor]:
        kw = {
            "track_path": oval_csv,
            "env_version": "v2.2",
            "profile_curv_mode": "steer_clip",
            "steer_param": "speed_dependent",
        }
        if explicit_defaults:
            kw.update(
                {
                    "train_limit_margin_m": 0.0,
                    "limit_penalty_mode": "per_step",
                    "limit_event_penalty": 5.0,
                    "k_margin": 0.0,
                    "start_line_spawn_prob": 0.0,
                }
            )
        env = F1SingleEnv(**kw)
        env.reset(seed=42)
        env.action_space.seed(42)
        model = SAC(
            "MlpPolicy",
            env,
            learning_rate=3e-4,
            buffer_size=250_000,
            tau=0.005,
            ent_coef="auto_0.05",
            target_entropy="auto",
            seed=42,
            device="cpu",
            verbose=0,
        )
        model.learn(total_timesteps=500)
        return {k: v.detach().clone() for k, v in model.policy.state_dict().items()}

    w_a = _run(False)
    w_b = _run(False)
    w_c = _run(True)
    for k in w_a:
        torch.testing.assert_close(w_a[k], w_b[k])
        torch.testing.assert_close(w_a[k], w_c[k])


@pytest.mark.parametrize(
    "mode,pen_offset,term_offset",
    [
        ("strict_car", 6.1, 7.5),
        ("center", 7.0, 7.9),
        ("f1_four_wheels", 7.9, 8.4),
    ],
)
@pytest.mark.parametrize("side", [1.0, -1.0])
def test_track_limit_mode_thresholds(
    oval_csv: Path, mode: str, pen_offset: float, term_offset: float, side: float
) -> None:
    """Verify penalty and termination thresholds on both left (+1) and right (-1) sides."""
    act = np.array([0.0, 0.0], dtype=np.float32)

    def _step_at(d_pos: float) -> tuple[bool, dict]:
        env = F1SingleEnv(track_path=oval_csv, env_version="v2.2", track_limit_mode=mode)
        env.reset(options={"eval_mode": True})
        cx, cy, psi, _, _, _ = env.track.eval_centerline(0.0)
        nx, ny = -np.sin(psi), np.cos(psi)
        env.physics.reset(cx + d_pos * nx, cy + d_pos * ny, psi, vx=20.0)
        env._proj = env.track.project(env.physics.state.x, env.physics.state.y, s_prev=None)
        env._prev_s = env._proj.s
        _, _, term, _, info = env.step(act)
        return term, info

    eps = 0.05
    term_in_pen, info_in_pen = _step_at(side * (pen_offset - eps))
    assert not term_in_pen
    assert info_in_pen["offtrack_count"] == 0
    assert info_in_pen["track_limit_mode"] == mode

    term_out_pen, info_out_pen = _step_at(side * (pen_offset + eps))
    assert not term_out_pen
    assert info_out_pen["offtrack_count"] == 1
    assert info_out_pen["strict_offtrack_count"] == 1

    term_in_term, _ = _step_at(side * (term_offset - eps))
    assert not term_in_term

    term_out_term, _ = _step_at(side * (term_offset + eps))
    assert term_out_term


def test_track_limit_strict_count_and_v22_margin_obs_unchanged(oval_csv: Path) -> None:
    """v2.2 margin_* obs must stay unchanged across modes, while strict_offtrack_count tracks w - 0.9."""
    envs = {
        m: F1SingleEnv(track_path=oval_csv, env_version="v2.2", track_limit_mode=m)
        for m in ("strict_car", "center", "f1_four_wheels")
    }
    obs_by_mode = {}
    for m, e in envs.items():
        e.reset(options={"eval_mode": True})
        cx, cy, psi, _, _, _ = e.track.eval_centerline(0.0)
        nx, ny = -np.sin(psi), np.cos(psi)
        # Place at d = +6.5m (between strict 6.1m and center 7.0m)
        e.physics.reset(cx + 6.5 * nx, cy + 6.5 * ny, psi, vx=20.0)
        e._proj = e.track.project(e.physics.state.x, e.physics.state.y, s_prev=None)
        e._prev_s = e._proj.s
        obs_by_mode[m] = e._get_obs(e._proj)
        _, _, term, _, info = e.step(np.array([0.0, 0.0], dtype=np.float32))
        assert not term
        assert info["strict_offtrack_count"] == 1
        assert info["offtrack_count"] == (1 if m == "strict_car" else 0)

    np.testing.assert_allclose(obs_by_mode["strict_car"], obs_by_mode["center"], atol=1e-7)
    np.testing.assert_allclose(obs_by_mode["strict_car"], obs_by_mode["f1_four_wheels"], atol=1e-7)


def test_refuse_mismatched_demo_and_replay_buffer_modes(tmp_path: Path) -> None:
    """Demo and replay-buffer validators must refuse loading data from a different track_limit_mode."""
    import json
    from training.run_stage1 import validate_demo_track_limit_mode, validate_replay_buffer_track_limit_mode

    demo_npz = tmp_path / "demos.npz"
    np.savez(demo_npz, obs=np.zeros((1, 1)), track_limit_mode=np.array("strict_car"))
    data = np.load(demo_npz)
    validate_demo_track_limit_mode(demo_npz, data, "strict_car")
    with pytest.raises(ValueError, match="track_limit_mode"):
        validate_demo_track_limit_mode(demo_npz, data, "f1_four_wheels")

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "run_snapshot.json").write_text(
        json.dumps({"config": {"track_limit_mode": "center"}}),
        encoding="utf-8",
    )
    validate_replay_buffer_track_limit_mode(run_dir, "center")
    with pytest.raises(ValueError, match="track_limit_mode"):
        validate_replay_buffer_track_limit_mode(run_dir, "strict_car")


@pytest.mark.parametrize("spawn_s,expect_first_crossing_counts", [(0.0, True), (75.0, False), (1080.0, False), (3000.0, False)])
def test_full_lap_required_for_counting_and_timing(spawn_s: float, expect_first_crossing_counts: bool) -> None:
    """Only a full lap counts and is timed; partial first crossings reset timer & distance without counting."""
    from sim.baseline_driver import BaselineDriver
    from training.eval_suite import spawn_at_s

    monza = Path("tracks/Monza.csv")
    if not monza.exists():
        pytest.skip("tracks/Monza.csv not present")

    env = F1SingleEnv(
        track_path=monza,
        max_steps=20_000,
        env_version="v2.2",
        profile_curv_mode="steer_clip",
        track_smooth_sigma_m=2.0,
        profile_smooth_sigma_m=6.0,
        profile_scale=0.70,
        profile_scale_sampling=False,
    )
    driver = BaselineDriver(
        env.track,
        env.params,
        speed_scale=0.70,
        safety_factor=0.9,
        profile_smooth_sigma_m=6.0,
        profile_curv_mode="steer_clip",
    )
    env.reset(options={"eval_mode": True})
    driver.reset()
    if spawn_s > 0.0:
        vx0 = float(env._sample_profile(spawn_s))
        spawn_at_s(env, spawn_s, vx0)

    crossings = 0
    prev_s = env._prev_s
    lap1_time = None
    while crossings < 2:
        st = env.physics.state
        act = driver.act(st.x, st.y, st.psi, st.vx, env._proj.s, r=st.r)
        _, _, term, trunc, info = env.step(act)
        assert not term and not trunc
        cur_s = env._proj.s
        if prev_s > 0.7 * env.track.length and cur_s < 0.3 * env.track.length:
            crossings += 1
            if crossings == 1:
                if expect_first_crossing_counts:
                    assert info["lap_count"] == 1
                    assert info["last_lap_time"] is not None
                    lap1_time = float(info["last_lap_time"])
                    break
                else:
                    assert info["lap_count"] == 0
                    assert info["last_lap_time"] is None
                    assert env._current_lap_time == pytest.approx(0.0, abs=1e-9)
                    assert env._lap_distance == pytest.approx(cur_s, abs=1e-6)
            elif crossings == 2:
                assert info["lap_count"] == 1
                assert info["last_lap_time"] is not None
                lap1_time = float(info["last_lap_time"])
        prev_s = cur_s

    assert lap1_time is not None and lap1_time > 135.0


@pytest.mark.parametrize("spawn_frac", [0.05, 0.20, 0.80])
def test_partial_lap_training_mode_not_counted_or_timed(oval_csv: Path, spawn_frac: float) -> None:
    """Spawning at 5%, 20%, or 80% in training mode and crossing the line must not count or time the partial lap."""
    from sim.baseline_driver import BaselineDriver
    from training.eval_suite import spawn_at_s

    env = F1SingleEnv(
        track_path=oval_csv,
        max_steps=10_000,
        env_version="v2.2",
        profile_curv_mode="steer_clip",
        track_limit_mode="strict_car",
    )
    driver = BaselineDriver(
        env.track,
        env.params,
        speed_scale=0.70,
        safety_factor=0.9,
        profile_smooth_sigma_m=6.0,
        profile_curv_mode="steer_clip",
    )
    env.reset(seed=42)
    assert env._eval_mode is False
    driver.reset()

    s0 = spawn_frac * env.track.length
    spawn_at_s(env, s0, float(env._sample_profile(s0)))
    assert env._eval_mode is False

    prev_s = env._prev_s
    crossed = False
    for _ in range(5000):
        st = env.physics.state
        act = driver.act(st.x, st.y, st.psi, st.vx, env._proj.s, r=st.r)
        _, _, term, trunc, info = env.step(act)
        assert not term and not trunc
        cur_s = env._proj.s
        if prev_s > 0.7 * env.track.length and cur_s < 0.3 * env.track.length:
            crossed = True
            assert info["lap_count"] == 0
            assert info["last_lap_time"] is None
            assert info["best_lap_time"] is None
            assert env._current_lap_time == pytest.approx(0.0, abs=1e-9)
            assert env._lap_distance == pytest.approx(cur_s, abs=1e-6)
            break
        prev_s = cur_s

    assert crossed is True


def test_v22_obs_schema_mismatch_detected(tmp_path: Path, oval_csv: Path) -> None:
    """assert_obs_schema_matches must catch profile_scale, steer_param, and profile_curv_mode mismatches for v2.2."""
    import json
    from sim.env_single import assert_obs_schema_matches, write_obs_schema

    env_a = F1SingleEnv(
        track_path=oval_csv,
        env_version="v2.2",
        profile_curv_mode="steer_clip",
        steer_param="speed_dependent",
        profile_scale=0.70,
        track_limit_mode="strict_car",
    )
    art = tmp_path / "model.onnx"
    art.write_bytes(b"dummy")
    write_obs_schema(art, env_a.get_obs_schema())
    assert_obs_schema_matches(art, env_a)

    env_bad_curv = F1SingleEnv(
        track_path=oval_csv,
        env_version="v2.2",
        profile_curv_mode="sigma6",
        steer_param="speed_dependent",
        profile_scale=0.70,
        track_limit_mode="strict_car",
    )
    with pytest.raises(ValueError, match="profile_curv_mode"):
        assert_obs_schema_matches(art, env_bad_curv)

    env_bad_scale = F1SingleEnv(
        track_path=oval_csv,
        env_version="v2.2",
        profile_curv_mode="steer_clip",
        steer_param="speed_dependent",
        profile_scale=0.60,
        track_limit_mode="strict_car",
    )
    with pytest.raises(ValueError, match="profile_scale"):
        assert_obs_schema_matches(art, env_bad_scale)


def test_preload_demos_and_init_ckpt_multitrack(tmp_path: Path, oval_csv: Path) -> None:
    """preload_demos_into_replay_buffer and run_stage2_seed(--init-ckpt, --preload-demos, --track) work together."""
    from stable_baselines3 import SAC
    from stable_baselines3.common.vec_env import DummyVecEnv
    from training.run_stage1 import preload_demos_into_replay_buffer
    from training.run_stage2 import run_stage2_seed

    env_kw = {
        "env_version": "v2.2",
        "profile_curv_mode": "steer_clip",
        "steer_param": "speed_dependent",
        "track_limit_mode": "strict_car",
        "max_steps": 200,
    }
    vec = DummyVecEnv([lambda: F1SingleEnv(track_path=oval_csv, **env_kw) for _ in range(2)])
    model = SAC("MlpPolicy", vec, buffer_size=1000, learning_starts=0, device="cpu", seed=0)
    init_zip = tmp_path / "init" / "ckpts" / "ckpt_100.zip"
    init_zip.parent.mkdir(parents=True, exist_ok=True)
    model.num_timesteps = 100
    model.save(str(init_zip))
    model.save_replay_buffer(str(init_zip.parent.parent / "replay_buffer.pkl"))

    n_demo = 20
    obs_dim = int(vec.observation_space.shape[0])
    act_dim = int(vec.action_space.shape[0])
    demo_npz = tmp_path / "demos_test.npz"
    np.savez(
        demo_npz,
        obs=np.zeros((n_demo, obs_dim), dtype=np.float32),
        next_obs=np.zeros((n_demo, obs_dim), dtype=np.float32),
        action=np.zeros((n_demo, act_dim), dtype=np.float32),
        reward=np.ones((n_demo,), dtype=np.float32),
        done=np.zeros((n_demo,), dtype=np.bool_),
        track_limit_mode=np.array("strict_car"),
    )
    added = preload_demos_into_replay_buffer(model, demo_npz, expected_track_limit_mode="strict_car")
    assert added == n_demo
    assert model.replay_buffer.size() * model.replay_buffer.n_envs == n_demo
    vec.close()

    run_dir = tmp_path / "resume_run"
    run_stage2_seed(
        seed=7,
        total_steps=160,
        n_envs=2,
        run_dir_override=run_dir,
        resume=True,
        device="cpu",
        rb_save_freq=0,
        ckpt_freq=50,
        env_version="v2.2",
        profile_curv_mode="steer_clip",
        buffer_size=1000,
        track_limit_mode="strict_car",
        track=f"{oval_csv},{oval_csv}",
        init_ckpt=init_zip,
        preload_demos=[demo_npz],
        actor_freeze_steps=20,
    )
    assert (run_dir / "final_model.zip").exists()
    assert (run_dir / "replay_buffer.pkl").exists()
    snap = (run_dir / "run_snapshot.json").read_text(encoding="utf-8")
    assert "init_ckpt" in snap and "preload_demos" in snap



