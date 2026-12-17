"""Stage 2 training runner: S3 (BC+SAC, speed_dependent, k=0.5) across seeds 0, 1, 2 to 500k."""

from __future__ import annotations

import argparse
import csv
import ctypes
import math
import sys
import time
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import SubprocVecEnv

from sim.env_single import F1SingleEnv, write_obs_schema
from training.run_pilot import make_env, write_run_snapshot
from training.run_stage1 import bc_pretrain_and_preload


def _prevent_sleep(enable: bool) -> None:
    if sys.platform != "win32":
        return
    ES_CONTINUOUS = 0x80000000
    ES_SYSTEM_REQUIRED = 0x00000001
    flags = (ES_CONTINUOUS | ES_SYSTEM_REQUIRED) if enable else ES_CONTINUOUS
    try:
        ctypes.windll.kernel32.SetThreadExecutionState(flags)
    except Exception:
        pass


class Stage2Callback(BaseCallback):
    """Lightweight Stage 2 callback: 10k checkpoints, actor-freeze unfreeze, NaN/divergence guard."""

    def __init__(
        self,
        ckpt_dir: Path,
        csv_path: Path,
        ckpt_freq_calls: int,
        actor_freeze_steps: int = 15_000,
        start_timesteps: int = 0,
        critic_diverge_thresh: float = 1e6,
        rb_save_freq: int = 50_000,
    ) -> None:
        super().__init__(verbose=0)
        self.ckpt_dir = Path(ckpt_dir)
        self.csv_path = Path(csv_path)
        self.ckpt_freq_calls = int(ckpt_freq_calls)
        self.actor_freeze_steps = int(actor_freeze_steps)
        self.start_timesteps = int(start_timesteps)
        self.critic_diverge_thresh = float(critic_diverge_thresh)
        self.rb_save_freq = int(rb_save_freq)
        self._last_rb_step = start_timesteps

        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.csv_path.exists():
            with self.csv_path.open("w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(["steps", "active_sps", "critic_loss", "actor_loss", "ent_coef"])

        self._frozen = False
        self._active_t0 = time.perf_counter()
        self._active_s0 = start_timesteps
        self._last_saved_step = start_timesteps

    def _on_training_start(self) -> None:
        self._active_t0 = time.perf_counter()
        self._active_s0 = int(self.num_timesteps)
        if self.actor_freeze_steps > 0 and int(self.num_timesteps) < self.actor_freeze_steps:
            for p in self.model.policy.actor.parameters():
                p.requires_grad_(False)
            self._frozen = True
            print(f"  [Stage2] Actor frozen for critic warm-up until {self.actor_freeze_steps} steps", flush=True)

    def _on_step(self) -> bool:
        steps = int(self.num_timesteps)
        if self._frozen and steps >= self.actor_freeze_steps:
            for p in self.model.policy.actor.parameters():
                p.requires_grad_(True)
            self._frozen = False
            print(f"  [Stage2] Unfroze actor at {steps} steps", flush=True)

        # Check critic loss for NaN / divergence
        logger_vals = getattr(self.model.logger, "name_to_value", {})
        c_loss = logger_vals.get("train/critic_loss")
        if c_loss is not None:
            c_val = float(c_loss)
            if math.isnan(c_val) or math.isinf(c_val) or c_val > self.critic_diverge_thresh:
                print(f"  [KILL] Critic loss diverged ({c_val}) at {steps} steps!", flush=True)
                return False

        # Save checkpoint every 10k steps
        next_target = ((self._last_saved_step // 10_000) + 1) * 10_000
        if steps >= next_target:
            snap_step = (steps // 10_000) * 10_000
            ckpt_path = self.ckpt_dir / f"ckpt_{snap_step}.zip"
            self.model.save(str(ckpt_path))
            self._last_saved_step = snap_step

            elapsed = max(time.perf_counter() - self._active_t0, 1e-6)
            active_sps = (steps - self._active_s0) / elapsed
            a_loss = logger_vals.get("train/actor_loss")
            ent_c = logger_vals.get("train/ent_coef")
            with self.csv_path.open("a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([snap_step, round(active_sps, 1), c_loss, a_loss, ent_c])
            print(
                f"  [ckpt {snap_step:>7d}] active_sps={active_sps:.1f} | critic={c_loss} | ent={ent_c}",
                flush=True,
            )
            if self.rb_save_freq > 0 and (snap_step - self._last_rb_step) >= self.rb_save_freq:
                rb_path = self.ckpt_dir.parent / "replay_buffer.pkl"
                self.model.save_replay_buffer(str(rb_path))
                self._last_rb_step = snap_step
                print(f"  [rb {snap_step:>7d}] saved {rb_path}", flush=True)
        return True


def run_stage2_seed(
    seed: int,
    total_steps: int = 500_000,
    n_envs: int = 4,
    lr_decay: bool = False,
    run_dir_override: Path | None = None,
    resume: bool = True,
    device: str = "auto",
    rb_save_freq: int = 50_000,
) -> Path:
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but torch.cuda.is_available() is False.")
    resolved_device = "cuda" if (device == "cuda" or (device == "auto" and torch.cuda.is_available())) else "cpu"
    dev_detail = torch.cuda.get_device_name(0) if resolved_device == "cuda" else "cpu"
    print(f"PyTorch device: {resolved_device} ({dev_detail})", flush=True)

    track = "tracks/Monza.csv"
    demo_npz = ROOT_DIR / "data" / "demos_monza_v2_spd.npz"
    if not demo_npz.exists():
        raise FileNotFoundError(f"Missing BC demo file: {demo_npz}")

    if run_dir_override is not None:
        run_dir = run_dir_override
    elif seed == 0:
        run_dir = ROOT_DIR / "checkpoints" / "stage1_S3"
    else:
        suffix = "_lrdecay" if lr_decay else ""
        run_dir = ROOT_DIR / "checkpoints" / f"stage2_S3_seed{seed}{suffix}"

    ckpt_dir = run_dir / "ckpts"
    csv_path = run_dir / f"stage2_S3_seed{seed}{'_lrdecay' if lr_decay else ''}.csv"
    tb_dir = run_dir / "tb"

    env_kwargs: dict[str, Any] = {
        "env_version": "v2",
        "track_smooth_sigma_m": 2.0,
        "profile_smooth_sigma_m": 6.0,
        "profile_scale": 0.70,
        "steer_param": "speed_dependent",
        "reward_scale": 0.1,
        "overspeed_shaping_k": 0.5,
        "max_steps": 10_000,
    }
    schema_env = F1SingleEnv(track_path=track, **env_kwargs)
    write_obs_schema(run_dir / "model.zip", schema_env.get_obs_schema())
    write_run_snapshot(
        run_dir,
        seed=seed,
        config={
            "name": f"S3_seed{seed}{'_lrdecay' if lr_decay else ''}",
            "total_steps": total_steps,
            "gamma": 0.995,
            "demo_npz": str(demo_npz),
            "init_ent_coef": 0.05,
            "actor_freeze_steps": 15_000,
            "lr_decay": lr_decay,
            "device": resolved_device,
            **env_kwargs,
        },
    )

    vec_env = SubprocVecEnv([make_env(track, i, seed, env_kwargs=env_kwargs) for i in range(n_envs)])
    _prevent_sleep(True)
    try:
        latest_ckpt = None
        start_steps = 0
        if resume and ckpt_dir.exists():
            ckpts = sorted(ckpt_dir.glob("ckpt_*.zip"), key=lambda p: int(p.stem.split("_")[1]))
            if ckpts:
                latest_ckpt = ckpts[-1]
                start_steps = int(latest_ckpt.stem.split("_")[1])

        if latest_ckpt is not None:
            print(f"\n=== Resuming S3 seed={seed} from {latest_ckpt} ({start_steps}/{total_steps}) ===", flush=True)
            model = SAC.load(str(latest_ckpt), env=vec_env, tensorboard_log=str(tb_dir), device=resolved_device)
            rb_path = run_dir / "replay_buffer.pkl"
            if rb_path.exists():
                model.load_replay_buffer(str(rb_path))
                print(f"  Loaded replay buffer ({model.replay_buffer.size()} transitions)", flush=True)
            else:
                model.learning_starts = start_steps + 1000
                print(f"  No replay_buffer.pkl; collecting 1000 warmup steps before updates", flush=True)
            reset_num = False
        else:
            if lr_decay:
                lr_sched = lambda prog_rem: 5e-5 + (3e-4 - 5e-5) * prog_rem
            else:
                lr_sched = 3e-4  # type: ignore[assignment]
            model = SAC(
                policy="MlpPolicy",
                env=vec_env,
                learning_rate=lr_sched,
                buffer_size=250_000,
                learning_starts=0,
                batch_size=256,
                gamma=0.995,
                tau=0.005,
                ent_coef="auto_0.05",
                target_entropy="auto",
                policy_kwargs={"net_arch": [256, 256]},
                tensorboard_log=str(tb_dir),
                verbose=0,
                seed=seed,
                device=resolved_device,
            )
            bc_pretrain_and_preload(model, demo_npz)
            reset_num = True

        remaining = max(0, total_steps - start_steps)
        if remaining > 0:
            cb = Stage2Callback(
                ckpt_dir=ckpt_dir,
                csv_path=csv_path,
                ckpt_freq_calls=max(1, 10_000 // n_envs),
                actor_freeze_steps=15_000,
                start_timesteps=start_steps,
                rb_save_freq=rb_save_freq,
            )
            print(f"=== Running S3 seed={seed}: target={total_steps}, remaining={remaining}, lr_decay={lr_decay} ===", flush=True)
            model.learn(total_timesteps=remaining, callback=cb, reset_num_timesteps=reset_num)
            model.save(str(run_dir / "final_model.zip"))
            model.save_replay_buffer(str(run_dir / "replay_buffer.pkl"))
        else:
            print(f"=== S3 seed={seed} already at {start_steps}/{total_steps} ===", flush=True)
    finally:
        _prevent_sleep(False)
        vec_env.close()
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2 multi-seed S3 trainer.")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--total-steps", type=int, default=500_000)
    parser.add_argument("--n-envs", type=int, default=4)
    parser.add_argument("--lr-decay", action="store_true")
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--rb-save-freq", type=int, default=50_000)
    args = parser.parse_args()

    run_stage2_seed(
        seed=args.seed,
        total_steps=args.total_steps,
        n_envs=args.n_envs,
        lr_decay=args.lr_decay,
        run_dir_override=args.run_dir,
        resume=not args.no_resume,
        device=args.device,
        rb_save_freq=args.rb_save_freq,
    )


if __name__ == "__main__":
    main()
