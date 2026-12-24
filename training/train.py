"""Reusable Stable-Baselines3 SAC training CLI for local or Google Colab execution."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import gymnasium as gym
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import (
    BaseCallback,
    CheckpointCallback,
    EvalCallback,
    StopTrainingOnNoModelImprovement,
)
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from sim.env_single import F1SingleEnv, write_obs_schema
from training.eval_suite import evaluate_policy_suite
from training.export_onnx import export_sac_to_onnx


class EvalModeWrapper(gym.Wrapper):
    """Forces deterministic start-line evaluation (eval_mode=True) on reset."""

    def reset(self, **kwargs):
        options = dict(kwargs.pop("options", None) or {})
        options["eval_mode"] = True
        return self.env.reset(options=options, **kwargs)


def _get_git_info() -> tuple[str, bool]:
    """Return (git_hash, is_dirty) for reproducibility snapshots."""
    try:
        git_hash = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT_DIR, text=True, stderr=subprocess.DEVNULL
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"], cwd=ROOT_DIR, text=True, stderr=subprocess.DEVNULL
            ).strip()
        )
        return git_hash, dirty
    except Exception:
        return "unknown", False


def write_run_snapshot(run_dir: Path, seed: int, config: dict[str, Any]) -> Path:
    """Write run_snapshot.json with git hash, seed, and training config."""
    git_hash, git_dirty = _get_git_info()
    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_hash": git_hash,
        "git_dirty": git_dirty,
        "seed": int(seed),
        "config": config,
    }
    out_path = Path(run_dir) / "run_snapshot.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return out_path


class EvalSuiteCallback(BaseCallback):
    """Evaluates policy on T4.4 fixed corner-approach + start-line suite and saves best_model.zip."""

    def __init__(
        self,
        track_paths: list[str],
        env_kwargs: dict[str, Any],
        eval_freq: int,
        best_model_save_path: Path,
        eval_max_steps: int = 50_000,
        verbose: int = 1,
    ) -> None:
        super().__init__(verbose=verbose)
        self.track_paths = track_paths
        self.env_kwargs = env_kwargs
        self.eval_freq = max(1, int(eval_freq))
        self.best_model_save_path = Path(best_model_save_path)
        self.eval_max_steps = int(eval_max_steps)
        self.best_score: tuple[float, int] = (-1.0, -1)

    def _on_step(self) -> bool:
        if self.n_calls % self.eval_freq != 0:
            return True

        def _predict(obs):
            act, _ = self.model.predict(obs, deterministic=True)
            return act

        res = evaluate_policy_suite(
            _predict,
            self.track_paths,
            env_kwargs=self.env_kwargs,
            eval_max_steps=self.eval_max_steps,
        )
        surv = res["corner_survival_rate"]
        total_laps = sum(lr["laps"] for lr in res["lap_results"])
        self.logger.record("eval/corner_survival_rate", surv)
        self.logger.record("eval/total_laps", total_laps)
        if self.verbose > 0:
            print(
                f"[EvalSuite @ {self.num_timesteps}] corner_survival={res['corner_survived']}/{res['corner_total']} "
                f"({100.0 * surv:.1f}%), total_laps={total_laps}"
            )

        score = (surv, total_laps)
        if score > self.best_score:
            self.best_score = score
            self.best_model_save_path.mkdir(parents=True, exist_ok=True)
            self.model.save(str(self.best_model_save_path / "best_model.zip"))
        return True


def make_env(
    track_path: str,
    rank: int,
    seed: int,
    eval_mode: bool = False,
    env_kwargs: dict[str, Any] | None = None,
) -> Callable[[], Monitor]:
    """Create a monitored F1SingleEnv factory for vectorized environments."""

    def _init() -> Monitor:
        kw = dict(env_kwargs or {})
        env: gym.Env = F1SingleEnv(track_path=track_path, **kw)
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
    early_stop_patience: int = 0,
    track_smooth_sigma_m: float | None = None,
    env_version: str = "v1",
    profile_smooth_sigma_m: float | None = 6.0,
    profile_scale: float = 0.70,
    steer_param: str = "raw",
    cmd_lowpass_alpha: float | None = None,
    reward_scale: float | None = None,
    overspeed_shaping_k: float | None = None,
    gamma: float = 0.998,
    train_max_steps: int | None = None,
    eval_max_steps: int = 50_000,
    tensorboard_log: Path | None = None,
    device: str = "auto",
    track_limit_mode: str = "strict_car",
) -> Path:
    """Train or continue training an SB3 SAC agent on the specified track."""
    import torch

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but torch.cuda.is_available() is False.")
    resolved_device = "cuda" if (device == "cuda" or (device == "auto" and torch.cuda.is_available())) else "cpu"
    dev_detail = torch.cuda.get_device_name(0) if resolved_device == "cuda" else "cpu"
    print(f"PyTorch device: {resolved_device} ({dev_detail})", flush=True)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_dir = checkpoint_dir / "best"

    env_kwargs: dict[str, Any] = {
        "env_version": env_version,
        "profile_smooth_sigma_m": profile_smooth_sigma_m,
        "profile_scale": profile_scale,
        "steer_param": steer_param,
        "cmd_lowpass_alpha": cmd_lowpass_alpha,
        "reward_scale": reward_scale,
        "overspeed_shaping_k": overspeed_shaping_k,
        "max_steps": train_max_steps,
        "track_limit_mode": track_limit_mode,
    }
    if track_smooth_sigma_m is not None:
        env_kwargs["track_smooth_sigma_m"] = track_smooth_sigma_m

    schema_env = F1SingleEnv(track_path=track, **env_kwargs)
    schema = schema_env.get_obs_schema()
    write_obs_schema(save_path, schema)
    write_obs_schema(checkpoint_dir / "checkpoint", schema)
    write_obs_schema(best_dir / "best_model.zip", schema)

    run_config = {
        "track": str(track),
        "total_timesteps": int(total_timesteps),
        "n_envs": int(n_envs),
        "save_path": str(save_path),
        "checkpoint_dir": str(checkpoint_dir),
        "checkpoint_freq": int(checkpoint_freq),
        "eval_freq": int(eval_freq),
        "load_model": str(load_model) if load_model is not None else None,
        "export_onnx": str(export_onnx) if export_onnx is not None else None,
        "use_subproc": bool(use_subproc),
        "buffer_size": int(buffer_size),
        "learning_starts": int(learning_starts),
        "early_stop_patience": int(early_stop_patience),
        "env_version": schema_env.env_version,
        "track_smooth_sigma_m": schema_env.track_smooth_sigma_m,
        "profile_smooth_sigma_m": schema_env.profile_smooth_sigma_m,
        "profile_scale": schema_env.profile_scale,
        "profile_scale_min": schema_env.profile_scale_min,
        "profile_scale_cap": schema_env.profile_scale_cap,
        "profile_scale_sampling": schema_env.profile_scale_sampling,
        "steer_param": schema_env.steer_param,
        "cmd_lowpass_alpha": schema_env.cmd_lowpass_alpha,
        "reward_scale": schema_env.reward_scale,
        "overspeed_shaping_k": schema_env.overspeed_shaping_k,
        "train_max_steps": schema_env.max_steps,
        "eval_max_steps": int(eval_max_steps),
        "device": resolved_device,
        "sac": {
            "learning_rate": 3e-4,
            "batch_size": 256,
            "gamma": float(gamma),
            "tau": 0.005,
            "target_entropy": "auto",
            "net_arch": [256, 256],
        },
    }
    write_run_snapshot(checkpoint_dir, seed=seed, config=run_config)
    if save_path.parent != checkpoint_dir:
        write_run_snapshot(save_path.parent, seed=seed, config=run_config)

    env_fns = [make_env(str(track), i, seed, env_kwargs=env_kwargs) for i in range(n_envs)]
    if use_subproc and n_envs > 1:
        vec_env = SubprocVecEnv(env_fns)
    else:
        vec_env = DummyVecEnv(env_fns)

    track_list = [t.strip() for t in str(track).split(",") if t.strip()]
    eval_env_kwargs = dict(env_kwargs)
    eval_env_kwargs["max_steps"] = int(eval_max_steps)
    eval_env = (
        DummyVecEnv(
            [make_env(t, i, seed + 1000, eval_mode=True, env_kwargs=eval_env_kwargs) for i, t in enumerate(track_list)]
        )
        if eval_freq > 0 and early_stop_patience > 0
        else None
    )

    try:
        if load_model is not None:
            print(f"Loading existing SAC model from {load_model}")
            model = SAC.load(str(load_model), env=vec_env, device=resolved_device)
            rb_candidate = Path(load_model).parent / "replay_buffer.pkl"
            if rb_candidate.exists():
                from training.run_stage1 import validate_replay_buffer_track_limit_mode

                validate_replay_buffer_track_limit_mode(Path(load_model).parent, track_limit_mode)
                model.load_replay_buffer(str(rb_candidate))
        else:
            model = SAC(
                policy="MlpPolicy",
                env=vec_env,
                learning_rate=3e-4,
                buffer_size=buffer_size,
                learning_starts=learning_starts,
                batch_size=256,
                gamma=gamma,
                tau=0.005,
                target_entropy="auto",
                policy_kwargs={"net_arch": [256, 256]},
                tensorboard_log=str(tensorboard_log) if tensorboard_log is not None else None,
                verbose=1,
                seed=seed,
                device=resolved_device,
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
        if eval_freq > 0:
            if early_stop_patience > 0 and eval_env is not None:
                stop_cb = StopTrainingOnNoModelImprovement(
                    max_no_improvement_evals=early_stop_patience,
                    min_evals=6,
                    verbose=1,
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
            else:
                callbacks.append(
                    EvalSuiteCallback(
                        track_paths=track_list,
                        env_kwargs=env_kwargs,
                        eval_freq=max(1, eval_freq // n_envs),
                        best_model_save_path=best_dir,
                        eval_max_steps=eval_max_steps,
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
        export_sac_to_onnx(model_to_export, export_onnx, env_kwargs=env_kwargs)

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
        default=0,
        help="Stop after N consecutive evals without improvement (0 disables, default)",
    )
    parser.add_argument("--track-smooth-sigma", type=float, default=None)
    parser.add_argument("--env-version", type=str, default="v1", choices=["v1", "v2"])
    parser.add_argument("--profile-smooth-sigma", type=float, default=6.0)
    parser.add_argument("--profile-scale", type=float, default=0.70)
    parser.add_argument("--steer-param", type=str, default="raw", choices=["raw", "speed_dependent"])
    parser.add_argument("--cmd-lowpass-alpha", type=float, default=None)
    parser.add_argument("--reward-scale", type=float, default=None)
    parser.add_argument("--overspeed-k", type=float, default=None)
    parser.add_argument("--gamma", type=float, default=0.998)
    parser.add_argument("--train-max-steps", type=int, default=None)
    parser.add_argument("--eval-max-steps", type=int, default=50_000)
    parser.add_argument("--tensorboard-log", type=Path, default=None)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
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
        track_smooth_sigma_m=args.track_smooth_sigma,
        env_version=args.env_version,
        profile_smooth_sigma_m=args.profile_smooth_sigma,
        profile_scale=args.profile_scale,
        steer_param=args.steer_param,
        cmd_lowpass_alpha=args.cmd_lowpass_alpha,
        reward_scale=args.reward_scale,
        overspeed_shaping_k=args.overspeed_k,
        gamma=args.gamma,
        train_max_steps=args.train_max_steps,
        eval_max_steps=args.eval_max_steps,
        tensorboard_log=args.tensorboard_log,
        device=args.device,
    )


if __name__ == "__main__":
    main()
