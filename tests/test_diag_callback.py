"""Unit tests for Stage3DiagCallback replay-buffer metadata save/load and missing-metadata resume."""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv

from sim.env_single import F1SingleEnv
from training.diag_callback import Stage3DiagCallback


def _make_dummy_env():
    return DummyVecEnv([lambda: F1SingleEnv(track_path="tracks/Monza.csv", max_steps=200, env_version="v2.2")])


def test_diag_callback_metadata_save_load_and_missing_resume(tmp_path: Path) -> None:
    env = _make_dummy_env()
    try:
        model = SAC(
            "MlpPolicy",
            env,
            learning_starts=0,
            buffer_size=500,
            batch_size=16,
            policy_kwargs={"net_arch": [32, 32]},
            verbose=0,
            device="cpu",
        )
        # Simulate preloaded demo transitions at step 0
        obs = env.reset()
        for _ in range(20):
            act = np.zeros((1, 2), dtype=np.float32)
            model.replay_buffer.add(obs, obs, act, np.array([0.1]), np.array([False]), [{}])

        meta_path = tmp_path / "replay_buffer_meta.npz"
        csv1 = tmp_path / "diag1.csv"
        cb1 = Stage3DiagCallback(csv_path=csv1, env_kwargs={"env_version": "v2.2"}, log_freq_steps=10, meta_path=meta_path)
        model.learn(total_timesteps=20, callback=cb1, reset_num_timesteps=True)
        cb1.save_metadata()
        assert meta_path.exists()

        # Verify demo_frac decreased from 1.0 (20 demos + 20 online = 0.5)
        rows1 = list(csv.DictReader(csv1.open()))
        assert len(rows1) >= 2
        assert float(rows1[-1]["demo_fraction_in_buffer"]) < 0.9

        # Resume WITH metadata: should preserve exact demo_frac tracking
        rb_path = tmp_path / "rb.pkl"
        model.save_replay_buffer(str(rb_path))
        model_path = tmp_path / "m.zip"
        model.save(str(model_path))

        model2 = SAC.load(str(model_path), env=env, device="cpu")
        model2.load_replay_buffer(str(rb_path))
        csv2 = tmp_path / "diag2.csv"
        cb2 = Stage3DiagCallback(csv_path=csv2, env_kwargs={"env_version": "v2.2"}, log_freq_steps=10, meta_path=meta_path)
        model2.learn(total_timesteps=20, callback=cb2, reset_num_timesteps=False)
        rows2 = list(csv.DictReader(csv2.open()))
        assert float(rows2[-1]["demo_fraction_in_buffer"]) < 0.5

        # Resume WITHOUT metadata: should skip demo_frac update (NaN) instead of fabricating 1.0
        meta_path.unlink()
        model3 = SAC.load(str(model_path), env=env, device="cpu")
        model3.load_replay_buffer(str(rb_path))
        csv3 = tmp_path / "diag3.csv"
        cb3 = Stage3DiagCallback(csv_path=csv3, env_kwargs={"env_version": "v2.2"}, log_freq_steps=10, meta_path=meta_path)
        model3.learn(total_timesteps=20, callback=cb3, reset_num_timesteps=False)
        rows3 = list(csv.DictReader(csv3.open()))
        assert math.isnan(float(rows3[-1]["demo_fraction_in_buffer"]))
    finally:
        env.close()
