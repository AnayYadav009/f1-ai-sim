"""Stage 2 training runner: S3 (BC+SAC, speed_dependent, k=0.5) across seeds 0, 1, 2 to 500k."""

from __future__ import annotations

import argparse
import csv
import math
import sys
import time
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import torch
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback, CallbackList
from stable_baselines3.common.vec_env import SubprocVecEnv

from sim.env_single import F1SingleEnv, write_obs_schema
from training.diag_callback import Stage3DiagCallback
from training.run_stage1 import (
    _prevent_sleep,
    bc_pretrain_and_preload,
    preload_demos_into_replay_buffer,
    validate_replay_buffer_track_limit_mode,
)
from training.train import make_env, write_run_snapshot


class Stage2Callback(BaseCallback):
    """Lightweight Stage 2 callback: 10k checkpoints, actor-freeze unfreeze, NaN/divergence guard."""

    def __init__(
        self,
        ckpt_dir: Path,
        csv_path: Path,
        ckpt_freq_steps: int = 10_000,
        actor_freeze_steps: int = 15_000,
        start_timesteps: int = 0,
        critic_diverge_thresh: float = 1e6,
        rb_save_freq: int = 50_000,
        min_ent_coef: float | None = None,
        on_rb_save: Any = None,
    ) -> None:
        super().__init__(verbose=0)
        self.ckpt_dir = Path(ckpt_dir)
        self.csv_path = Path(csv_path)
        self.ckpt_freq_steps = int(ckpt_freq_steps)
        self.actor_freeze_steps = int(actor_freeze_steps)
        self.start_timesteps = int(start_timesteps)
        self.critic_diverge_thresh = float(critic_diverge_thresh)
        self.rb_save_freq = int(rb_save_freq)
        self.min_log_ent_coef = math.log(min_ent_coef) if min_ent_coef is not None else None
        self.on_rb_save = on_rb_save
        self._last_rb_step = start_timesteps

        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.csv_path.exists():
            with self.csv_path.open("w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(["steps", "active_sps", "critic_loss", "actor_loss", "ent_coef"])

        self._frozen = False
        self._freeze_until = 0
        self._active_t0 = time.perf_counter()
        self._active_s0 = start_timesteps
        self._last_saved_step = start_timesteps

    def _on_training_start(self) -> None:
        self._active_t0 = time.perf_counter()
        self._active_s0 = int(self.num_timesteps)
        freeze_until = self.start_timesteps + self.actor_freeze_steps
        if self.actor_freeze_steps > 0 and int(self.num_timesteps) < freeze_until:
            for p in self.model.policy.actor.parameters():
                p.requires_grad_(False)
            self._frozen = True
            self._freeze_until = freeze_until
            print(f"  [Stage2] Actor frozen for critic warm-up until {freeze_until} steps", flush=True)

    def _on_step(self) -> bool:
        steps = int(self.num_timesteps)
        if self._frozen and steps >= self._freeze_until:
            for p in self.model.policy.actor.parameters():
                p.requires_grad_(True)
            self._frozen = False
            print(f"  [Stage2] Unfroze actor at {steps} steps", flush=True)

        if self.min_log_ent_coef is not None and getattr(self.model, "log_ent_coef", None) is not None:
            with torch.no_grad():
                self.model.log_ent_coef.clamp_(min=self.min_log_ent_coef)

        # Check critic loss for NaN / divergence
        logger_vals = getattr(self.model.logger, "name_to_value", {})
        c_loss = logger_vals.get("train/critic_loss")
        if c_loss is not None:
            c_val = float(c_loss)
            if math.isnan(c_val) or math.isinf(c_val) or c_val > self.critic_diverge_thresh:
                print(f"  [KILL] Critic loss diverged ({c_val}) at {steps} steps!", flush=True)
                return False

        # Save checkpoint every ckpt_freq_steps
        next_target = ((self._last_saved_step // self.ckpt_freq_steps) + 1) * self.ckpt_freq_steps
        if steps >= next_target:
            snap_step = (steps // self.ckpt_freq_steps) * self.ckpt_freq_steps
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
                if self.on_rb_save is not None:
                    self.on_rb_save()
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
    ckpt_freq: int = 10_000,
    diag_1k: bool = False,
    target_entropy: float | str = "auto",
    env_version: str = "v2",
    profile_curv_mode: str = "sigma6",
    demos_path: Path | None = None,
    train_limit_margin_m: float = 0.0,
    limit_penalty_mode: str = "per_step",
    limit_event_penalty: float = 5.0,
    k_margin: float = 0.0,
    buffer_size: int = 250_000,
    min_ent_coef: float | None = None,
    tau: float = 0.005,
    lr_schedule: str = "constant",
    start_line_spawn_prob: float = 0.0,
    track_limit_mode: str = "strict_car",
    track: str = "tracks/Monza.csv",
    init_ckpt: Path | None = None,
    preload_demos: list[Path] | None = None,
    actor_freeze_steps: int | None = None,
) -> Path:
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but torch.cuda.is_available() is False.")
    resolved_device = "cuda" if (device == "cuda" or (device == "auto" and torch.cuda.is_available())) else "cpu"
    dev_detail = torch.cuda.get_device_name(0) if resolved_device == "cuda" else "cpu"
    print(f"PyTorch device: {resolved_device} ({dev_detail})", flush=True)

    track_list = [t.strip() for t in str(track).split(",") if t.strip()]
    if not track_list:
        raise ValueError("At least one track must be provided via --track.")

    demo_npz = demos_path if demos_path is not None else (ROOT_DIR / "data" / "demos_monza_v2_spd.npz")
    if init_ckpt is None and not demo_npz.exists():
        raise FileNotFoundError(f"Missing BC demo file: {demo_npz}")

    use_lr_linear = lr_decay or (lr_schedule == "linear")
    if run_dir_override is not None:
        run_dir = run_dir_override
    elif seed == 0:
        run_dir = ROOT_DIR / "checkpoints" / "stage1_S3"
    else:
        suffix = "_lrdecay" if use_lr_linear else ""
        run_dir = ROOT_DIR / "checkpoints" / f"stage2_S3_seed{seed}{suffix}"

    ckpt_dir = run_dir / "ckpts"
    csv_path = run_dir / f"stage2_S3_seed{seed}{'_lrdecay' if use_lr_linear else ''}.csv"
    tb_dir = run_dir / "tb"

    env_kwargs: dict[str, Any] = {
        "env_version": env_version,
        "profile_curv_mode": profile_curv_mode,
        "track_smooth_sigma_m": 2.0,
        "profile_smooth_sigma_m": 6.0,
        "profile_scale": 0.70,
        "steer_param": "speed_dependent",
        "reward_scale": 0.1,
        "overspeed_shaping_k": 0.5,
        "max_steps": 10_000,
        "track_limit_mode": track_limit_mode,
    }
    if env_version == "v2.2":
        env_kwargs.update(
            {
                "train_limit_margin_m": train_limit_margin_m,
                "limit_penalty_mode": limit_penalty_mode,
                "limit_event_penalty": limit_event_penalty,
                "k_margin": k_margin,
                "start_line_spawn_prob": start_line_spawn_prob,
            }
        )
    schema_env = F1SingleEnv(track_path=track_list[0], **env_kwargs)
    if resume and (run_dir / "replay_buffer.pkl").exists() and ckpt_dir.exists() and list(ckpt_dir.glob("ckpt_*.zip")):
        validate_replay_buffer_track_limit_mode(run_dir, track_limit_mode)
    write_obs_schema(run_dir / "model.zip", schema_env.get_obs_schema())
    eff_freeze = (15_000 if init_ckpt is None else 0) if actor_freeze_steps is None else int(actor_freeze_steps)
    write_run_snapshot(
        run_dir,
        seed=seed,
        config={
            "name": f"S3_seed{seed}{'_lrdecay' if use_lr_linear else ''}",
            "track": track_list,
            "total_steps": total_steps,
            "gamma": 0.995,
            "demo_npz": str(demo_npz) if init_ckpt is None else None,
            "init_ckpt": str(init_ckpt) if init_ckpt is not None else None,
            "preload_demos": [str(p) for p in preload_demos] if preload_demos else [],
            "init_ent_coef": 0.05,
            "actor_freeze_steps": eff_freeze,
            "lr_decay": use_lr_linear,
            "lr_schedule": "linear" if use_lr_linear else "constant",
            "buffer_size": buffer_size,
            "min_ent_coef": min_ent_coef,
            "tau": tau,
            "target_entropy": target_entropy,
            "device": resolved_device,
            **env_kwargs,
        },
    )

    vec_env = SubprocVecEnv(
        [make_env(track_list[i % len(track_list)], i, seed, env_kwargs=env_kwargs) for i in range(n_envs)]
    )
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
        elif init_ckpt is not None:
            print(f"\n=== Initializing S3 seed={seed} from {init_ckpt} ===", flush=True)
            model = SAC.load(str(init_ckpt), env=vec_env, tensorboard_log=str(tb_dir), device=resolved_device)
            start_steps = int(model.num_timesteps)
            rb_candidates = [init_ckpt.parent / "replay_buffer.pkl", init_ckpt.parent.parent / "replay_buffer.pkl"]
            rb_found = next((p for p in rb_candidates if p.exists()), None)
            if rb_found is not None:
                validate_replay_buffer_track_limit_mode(rb_found.parent, track_limit_mode)
                model.load_replay_buffer(str(rb_found))
                print(f"  Loaded init replay buffer {rb_found} ({model.replay_buffer.size()} transitions)", flush=True)
            else:
                model.learning_starts = start_steps + 1000
                print(f"  No init replay_buffer.pkl found; collecting 1000 warmup steps before updates", flush=True)
            if preload_demos:
                for dp in preload_demos:
                    preload_demos_into_replay_buffer(model, dp, expected_track_limit_mode=track_limit_mode)
                print(f"  Replay buffer size after preload: {model.replay_buffer.size()} transitions", flush=True)
            reset_num = False
        else:
            if use_lr_linear:
                lr_sched = lambda prog_rem: 5e-5 + (3e-4 - 5e-5) * prog_rem
            else:
                lr_sched = 3e-4  # type: ignore[assignment]
            model = SAC(
                policy="MlpPolicy",
                env=vec_env,
                learning_rate=lr_sched,
                buffer_size=buffer_size,
                learning_starts=0,
                batch_size=256,
                gamma=0.995,
                tau=tau,
                ent_coef="auto_0.05",
                target_entropy=target_entropy,
                policy_kwargs={"net_arch": [256, 256]},
                tensorboard_log=str(tb_dir),
                verbose=0,
                seed=seed,
                device=resolved_device,
            )
            bc_pretrain_and_preload(model, demo_npz, expected_track_limit_mode=track_limit_mode)
            reset_num = True

        remaining = max(0, total_steps - start_steps)
        if remaining > 0:
            diag_cb = None
            if diag_1k:
                diag_cb = Stage3DiagCallback(
                    csv_path=run_dir / f"diag_1k_seed{seed}.csv",
                    env_kwargs=env_kwargs,
                    log_freq_steps=1_000,
                    seed=seed,
                    meta_path=run_dir / "replay_buffer_meta.npz",
                )
            s2_cb = Stage2Callback(
                ckpt_dir=ckpt_dir,
                csv_path=csv_path,
                ckpt_freq_steps=ckpt_freq,
                actor_freeze_steps=eff_freeze if latest_ckpt is None else 0,
                start_timesteps=start_steps,
                rb_save_freq=rb_save_freq,
                min_ent_coef=min_ent_coef,
                on_rb_save=(diag_cb.save_metadata if diag_cb is not None else None),
            )
            cb: BaseCallback | CallbackList = CallbackList([s2_cb, diag_cb]) if diag_cb is not None else s2_cb
            print(f"=== Running S3 seed={seed}: target={total_steps}, remaining={remaining}, lr_decay={lr_decay}, diag_1k={diag_1k} ===", flush=True)
            model.learn(total_timesteps=remaining, callback=cb, reset_num_timesteps=reset_num)
            model.save(str(run_dir / "final_model.zip"))
            model.save_replay_buffer(str(run_dir / "replay_buffer.pkl"))
            if diag_cb is not None:
                diag_cb.save_metadata()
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
    parser.add_argument("--ckpt-freq", type=int, default=10_000)
    parser.add_argument("--diag-1k", action="store_true")
    parser.add_argument("--target-entropy", type=str, default="auto")
    parser.add_argument("--env-version", type=str, default="v2", choices=["v2", "v2.1", "v2.2"])
    parser.add_argument("--profile-curv-mode", type=str, default="sigma6", choices=["sigma6", "local_max", "steer_clip"])
    parser.add_argument("--demos", type=Path, default=None)
    parser.add_argument("--train-limit-margin-m", type=float, default=0.0)
    parser.add_argument("--limit-penalty-mode", type=str, default="per_step", choices=["per_step", "event", "terminate"])
    parser.add_argument("--limit-event-penalty", type=float, default=5.0)
    parser.add_argument("--k-margin", type=float, default=0.0)
    parser.add_argument("--buffer-size", type=int, default=250_000)
    parser.add_argument("--min-ent-coef", type=float, default=None)
    parser.add_argument("--tau", type=float, default=0.005)
    parser.add_argument("--lr-schedule", type=str, default="constant", choices=["constant", "linear"])
    parser.add_argument("--start-line-spawn-prob", type=float, default=0.0)
    parser.add_argument(
        "--track-limit-mode",
        type=str,
        default="strict_car",
        choices=["strict_car", "center", "f1_four_wheels"],
    )
    parser.add_argument("--track", type=str, default="tracks/Monza.csv", help="Track CSV or comma-separated tracks")
    parser.add_argument("--init-ckpt", type=Path, default=None, help="External .zip checkpoint to initialize from")
    parser.add_argument("--preload-demos", type=Path, nargs="+", default=None, help="Demo .npz files to preload into RB")
    parser.add_argument("--actor-freeze-steps", type=int, default=None, help="Override actor freeze duration")
    args = parser.parse_args()
    te: float | str = "auto" if args.target_entropy == "auto" else float(args.target_entropy)

    run_stage2_seed(
        seed=args.seed,
        total_steps=args.total_steps,
        n_envs=args.n_envs,
        lr_decay=args.lr_decay,
        run_dir_override=args.run_dir,
        resume=not args.no_resume,
        device=args.device,
        rb_save_freq=args.rb_save_freq,
        ckpt_freq=args.ckpt_freq,
        diag_1k=args.diag_1k,
        target_entropy=te,
        env_version=args.env_version,
        profile_curv_mode=args.profile_curv_mode,
        demos_path=args.demos,
        train_limit_margin_m=args.train_limit_margin_m,
        limit_penalty_mode=args.limit_penalty_mode,
        limit_event_penalty=args.limit_event_penalty,
        k_margin=args.k_margin,
        buffer_size=args.buffer_size,
        min_ent_coef=args.min_ent_coef,
        tau=args.tau,
        lr_schedule=args.lr_schedule,
        start_line_spawn_prob=args.start_line_spawn_prob,
        track_limit_mode=args.track_limit_mode,
        track=args.track,
        init_ckpt=args.init_ckpt,
        preload_demos=args.preload_demos,
        actor_freeze_steps=args.actor_freeze_steps,
    )


if __name__ == "__main__":
    main()
