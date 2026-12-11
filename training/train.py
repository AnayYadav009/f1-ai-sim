"""Reusable Stable-Baselines3 SAC training CLI for local or Google Colab execution."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Callable

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import gymnasium as gym
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import (
    CheckpointCallback,
    EvalCallback,
    StopTrainingOnNoModelImprovement,
)
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from sim.env_single import F1SingleEnv
from training.export_onnx import export_sac_to_onnx


class EvalModeWrapper(gym.Wrapper):
    """Forces deterministic start-line evaluation (eval_mode=True) on reset."""

    def reset(self, **kwargs):
        options = dict(kwargs.pop("options", None) or {})
        options["eval_mode"] = True
        return self.env.reset(options=options, **kwargs)


def make_env(track_path: str, rank: int, seed: int, eval_mode: bool = False) -> Callable[[], Monitor]:
    """Create a monitored F1SingleEnv factory for vectorized environments."""

    def _init() -> Monitor:
        env: gym.Env = F1SingleEnv(track_path=track_path)
        if eval_mode:
            env = EvalModeWrapper(env)
        env.reset(seed=seed + rank)
        return Monitor(env)

    return _init


def train(
    track: str | Path,
    total_timesteps: int = 500_000,
    n_envs: int = 4,
    save_path: Path = Path("checkpoints/sac_f1_mvp.zip"),
    checkpoint_dir: Path = Path("checkpoints"),
    checkpoint_freq: int = 100_000,
    eval_freq: int = 25_000,
    load_model: Path | None = None,
    export_onnx: Path | None = None,
    seed: int = 42,
    use_subproc: bool = True,
    buffer_size: int = 250_000,
    learning_starts: int = 5_000,
    early_stop_patience: int = 6,
) -> Path:
    """Train or continue training an SB3 SAC agent on the specified track."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_dir = checkpoint_dir / "best"

    env_fns = [make_env(str(track), i, seed) for i in range(n_envs)]
    if use_subproc and n_envs > 1:
        vec_env = SubprocVecEnv(env_fns)
    else:
        vec_env = DummyVecEnv(env_fns)

    track_list = [t.strip() for t in str(track).split(",") if t.strip()]
    eval_env = (
        DummyVecEnv([make_env(t, i, seed + 1000, eval_mode=True) for i, t in enumerate(track_list)])
        if eval_freq > 0
        else None
    )

    try:
        if load_model is not None:
            print(f"Loading existing SAC model from {load_model}")
            model = SAC.load(str(load_model), env=vec_env, device="auto")
        else:
            model = SAC(
                policy="MlpPolicy",
                env=vec_env,
                learning_rate=3e-4,
                buffer_size=buffer_size,
                learning_starts=learning_starts,
                batch_size=256,
                gamma=0.998,
                tau=0.005,
                target_entropy="auto",
                policy_kwargs={"net_arch": [256, 256]},
                verbose=1,
                seed=seed,
                device="auto",
            )

        callbacks = []
        if checkpoint_freq > 0:
            save_freq = max(1, checkpoint_freq // n_envs)
            callbacks.append(
                CheckpointCallback(
                    save_freq=save_freq,
                    save_path=str(checkpoint_dir),
                    name_prefix="sac_f1",
                )
            )
        if eval_env is not None:
            stop_cb = (
                StopTrainingOnNoModelImprovement(
                    max_no_improvement_evals=early_stop_patience,
                    min_evals=6,
                    verbose=1,
                )
                if early_stop_patience > 0
                else None
            )
            callbacks.append(
                EvalCallback(
                    eval_env,
                    best_model_save_path=str(best_dir),
                    log_path=str(best_dir),
                    eval_freq=max(1, eval_freq // n_envs),
                    n_eval_episodes=max(1, len(track_list)),
                    deterministic=True,
                    render=False,
                    callback_after_eval=stop_cb,
                )
            )

        model.learn(
            total_timesteps=total_timesteps,
            callback=callbacks if callbacks else None,
            reset_num_timesteps=(load_model is None),
        )
        model.save(str(save_path))
        print(f"Saved trained SAC model to {save_path}")
    finally:
        vec_env.close()
        if eval_env is not None:
            eval_env.close()

    if export_onnx is not None:
        best_model_path = best_dir / "best_model.zip"
        model_to_export = best_model_path if best_model_path.exists() else save_path
        print(f"Exporting ONNX from {model_to_export}")
        export_sac_to_onnx(model_to_export, export_onnx)

    return save_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SB3 SAC driver on F1SingleEnv.")
    parser.add_argument("--track", type=str, default="tracks/Monza.csv")
    parser.add_argument("--total-timesteps", type=int, default=500_000)
    parser.add_argument("--n-envs", type=int, default=4)
    parser.add_argument("--save-path", type=Path, default=Path("checkpoints/sac_f1_mvp.zip"))
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--checkpoint-freq", type=int, default=100_000)
    parser.add_argument("--eval-freq", type=int, default=25_000)
    parser.add_argument("--load-model", type=Path, default=None)
    parser.add_argument("--export-onnx", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dummy-vec", action="store_true", help="Use DummyVecEnv instead of SubprocVecEnv")
    parser.add_argument("--buffer-size", type=int, default=250_000)
    parser.add_argument("--learning-starts", type=int, default=5_000)
    parser.add_argument(
        "--early-stop-patience",
        type=int,
        default=6,
        help="Stop after N consecutive evals without improvement (0 disables)",
    )
    args = parser.parse_args()

    train(
        track=args.track,
        total_timesteps=args.total_timesteps,
        n_envs=args.n_envs,
        save_path=args.save_path,
        checkpoint_dir=args.checkpoint_dir,
        checkpoint_freq=args.checkpoint_freq,
        eval_freq=args.eval_freq,
        load_model=args.load_model,
        export_onnx=args.export_onnx,
        seed=args.seed,
        use_subproc=not args.dummy_vec,
        buffer_size=args.buffer_size,
        learning_starts=args.learning_starts,
        early_stop_patience=args.early_stop_patience,
    )


if __name__ == "__main__":
    main()
