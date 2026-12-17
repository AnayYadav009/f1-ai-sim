"""Phase 4b Pilot: run A2 (500k), A4 (500k), and BC-initialized SAC (200k) on Monza."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import torch
import torch.nn.functional as F
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import SubprocVecEnv

from sim.baseline_driver import BaselineDriver
from sim.env_single import F1SingleEnv, write_obs_schema
from training.eval_suite import evaluate_policy_suite
from training.train import make_env, write_run_snapshot


class PilotCallback(BaseCallback):
    """Logs learning curves every eval_freq, enforces abort criteria, and optional actor LR warmup."""

    def __init__(
        self,
        track_paths: list[str],
        env_kwargs: dict[str, Any],
        eval_freq: int,
        best_dir: Path,
        csv_path: Path,
        actor_lr_low_steps: int = 0,
        actor_lr_low: float = 1e-5,
        actor_lr_normal: float = 3e-4,
        verbose: int = 1,
    ) -> None:
        super().__init__(verbose=verbose)
        self.track_paths = track_paths
        self.env_kwargs = env_kwargs
        self.eval_freq = max(1, int(eval_freq))
        self.best_dir = Path(best_dir)
        self.csv_path = Path(csv_path)
        self.actor_lr_low_steps = int(actor_lr_low_steps)
        self.actor_lr_low = float(actor_lr_low)
        self.actor_lr_normal = float(actor_lr_normal)

        self.best_score: tuple[float, int] = (-1.0, -1)
        self.critic_losses: list[float] = []
        self.aborted_reason: str | None = None
        self.rows: list[dict[str, Any]] = []
        self._t0 = time.perf_counter()

    def _on_training_start(self) -> None:
        self._t0 = time.perf_counter()
        if self.actor_lr_low_steps > 0:
            for pg in self.model.actor.optimizer.param_groups:
                pg["lr"] = self.actor_lr_low

    def _on_step(self) -> bool:
        if self.actor_lr_low_steps > 0 and self.num_timesteps >= self.actor_lr_low_steps:
            for pg in self.model.actor.optimizer.param_groups:
                if pg["lr"] != self.actor_lr_normal:
                    pg["lr"] = self.actor_lr_normal

        if self.n_calls % self.eval_freq != 0:
            return True

        def _predict(obs):
            act, _ = self.model.predict(obs, deterministic=True)
            return act

        res = evaluate_policy_suite(
            _predict,
            self.track_paths,
            env_kwargs=self.env_kwargs,
            eval_max_steps=50_000,
        )
        surv = float(res["corner_survival_rate"])
        total_laps = int(sum(lr["laps"] for lr in res["lap_results"]))
        ep_rets = [ep["r"] for ep in self.model.ep_info_buffer]
        mean_ret = float(np.mean(ep_rets)) if ep_rets else float("nan")

        # Inspect ent_coef and critic_loss from logger
        name_to_val = getattr(self.model.logger, "name_to_value", {})
        ent_coef = float(name_to_val.get("train/ent_coef", float("nan")))
        critic_loss = float(name_to_val.get("train/critic_loss", float("nan")))
        if np.isfinite(critic_loss):
            self.critic_losses.append(critic_loss)

        elapsed = time.perf_counter() - self._t0
        sps = self.num_timesteps / max(elapsed, 1e-6)
        row = {
            "timesteps": int(self.num_timesteps),
            "wall_s": round(elapsed, 1),
            "sps": round(sps, 1),
            "mean_ep_rew": round(mean_ret, 3) if np.isfinite(mean_ret) else None,
            "corner_surv": round(surv, 4),
            "corner_survived": res["corner_survived"],
            "corner_total": res["corner_total"],
            "laps": total_laps,
            "ent_coef": round(ent_coef, 6) if np.isfinite(ent_coef) else None,
            "critic_loss": round(critic_loss, 4) if np.isfinite(critic_loss) else None,
        }
        self.rows.append(row)
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        with self.csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            writer.writeheader()
            writer.writerows(self.rows)

        if self.verbose > 0:
            print(
                f"[{self.num_timesteps:>6} | {sps:5.0f} sps] ret={row['mean_ep_rew']} "
                f"surv={res['corner_survived']}/{res['corner_total']} ({100*surv:.1f}%) "
                f"laps={total_laps} ent={row['ent_coef']} critic={row['critic_loss']}"
            )

        score = (surv, total_laps)
        if score > self.best_score:
            self.best_score = score
            self.best_dir.mkdir(parents=True, exist_ok=True)
            self.model.save(str(self.best_dir / "best_model.zip"))

        # Check abort criteria
        if np.isnan(critic_loss):
            self.aborted_reason = f"Critic loss NaN at {self.num_timesteps} steps"
            return False
        if len(self.critic_losses) >= 6 and all(
            self.critic_losses[i] < self.critic_losses[i + 1] for i in range(-6, -1)
        ) and self.critic_losses[-1] > 100.0:
            self.aborted_reason = f"Critic loss monotonic growth ({self.critic_losses[-6:]}) at {self.num_timesteps}"
            return False
        if self.num_timesteps < 100_000 and np.isfinite(ent_coef) and ent_coef < 1e-4:
            self.aborted_reason = f"Entropy coef collapsed ({ent_coef:.2e}) before 100k at {self.num_timesteps}"
            return False
        if self.num_timesteps >= 300_000 and surv == 0.0:
            self.aborted_reason = f"Eval suite pass rate == 0% at {self.num_timesteps} steps"
            return False
        return True


def diagnose_policy(
    predict_fn,
    track_path: str,
    env_kwargs: dict[str, Any],
    n_episodes: int = 20,
) -> dict[str, Any]:
    """Measure episode-end cause histogram, mean |steer rate|, and first 3 failure locations."""
    env = F1SingleEnv(track_path=track_path, **env_kwargs)
    causes = {"offtrack": 0, "heading": 0, "stall": 0, "truncated": 0}
    steer_rates: list[float] = []
    failures: list[dict[str, Any]] = []

    for ep in range(n_episodes):
        obs, _ = env.reset(seed=5000 + ep, options={"eval_mode": (ep == 0)})
        prev_delta = env.physics.state.delta
        while True:
            act = predict_fn(obs, env)
            obs, _, term, trunc, info = env.step(act)
            st = env.physics.state
            proj = env._proj
            steer_rates.append(abs(st.delta - prev_delta) / env.physics.dt)
            prev_delta = st.delta
            if term or trunc:
                if trunc:
                    causes["truncated"] += 1
                else:
                    center_off = (proj.d_center > proj.w_left + 0.5) or (proj.d_center < -(proj.w_right + 0.5))
                    if center_off:
                        causes["offtrack"] += 1
                    elif env._stall_steps > 100:
                        causes["stall"] += 1
                    else:
                        causes["heading"] += 1
                    if len(failures) < 3:
                        failures.append(
                            {
                                "ep": ep,
                                "s_m": round(float(proj.s), 1),
                                "v_kmh": round(float(st.vx * 3.6), 1),
                                "d_center": round(float(proj.d_center), 2),
                                "kappa": round(float(proj.kappa), 4),
                            }
                        )
                break

    suite = evaluate_policy_suite(
        None,
        [track_path],
        env_kwargs=env_kwargs,
        eval_max_steps=50_000,
        predict_env_fn=lambda e, o: predict_fn(o, e),
    )
    return {
        "causes": causes,
        "mean_abs_steer_rate_rads": float(np.mean(steer_rates)) if steer_rates else 0.0,
        "first_3_failures": failures,
        "eval_suite_surv": suite["corner_survival_rate"],
        "eval_suite_survived": suite["corner_survived"],
        "eval_suite_total": suite["corner_total"],
        "lap_results": suite["lap_results"],
    }


def bc_pretrain_and_preload(
    model: SAC,
    demo_npz: Path,
    epochs: int = 10,
    batch_size: int = 512,
    lr: float = 1e-3,
) -> float:
    """Pretrain SAC actor on DART demos (MSE) and preload transitions into replay_buffer."""
    data = np.load(demo_npz)
    obs = data["obs"]
    next_obs = data["next_obs"]
    act = data["action"]
    rew = data["reward"]
    done = data["done"]

    device = model.device
    actor = model.policy.actor
    opt = torch.optim.Adam(actor.parameters(), lr=lr)
    n = len(obs)
    rng = np.random.default_rng(42)

    final_mse = 0.0
    actor.train()
    for ep in range(epochs):
        perm = rng.permutation(n)
        losses = []
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            ob_t = torch.as_tensor(obs[idx], device=device)
            ac_t = torch.as_tensor(act[idx], device=device)
            pred = actor(ob_t, deterministic=True)
            loss = F.mse_loss(pred, ac_t)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))
        final_mse = float(np.mean(losses))
        print(f"  [BC epoch {ep+1}/{epochs}] MSE = {final_mse:.5f}")

    # Preload into SB3 ReplayBuffer in chunks of n_envs (up to buffer_size transitions)
    n_envs_rb = model.replay_buffer.n_envs
    cap_steps = min(n // n_envs_rb, model.replay_buffer.buffer_size)
    empty_infos = [{} for _ in range(n_envs_rb)]
    for step in range(cap_steps):
        s = step * n_envs_rb
        e = s + n_envs_rb
        model.replay_buffer.add(
            obs[s:e],
            next_obs[s:e],
            act[s:e],
            rew[s:e],
            done[s:e].astype(np.float32),
            empty_infos,
        )
    print(f"  Preloaded {cap_steps * n_envs_rb} demo transitions into SAC replay buffer.")
    return final_mse


def run_experiment(
    name: str,
    total_steps: int,
    gamma: float,
    steer_param: str,
    demo_npz: Path | None = None,
    n_envs: int = 4,
    seed: int = 42,
) -> dict[str, Any]:
    track = "tracks/Monza.csv"
    run_dir = Path("checkpoints") / f"pilot_{name}"
    best_dir = run_dir / "best"
    csv_path = Path("reports") / f"pilot_{name}.csv"
    tb_dir = Path("runs") / f"pilot_{name}"

    env_kwargs: dict[str, Any] = {
        "env_version": "v2",
        "track_smooth_sigma_m": 2.0,
        "profile_smooth_sigma_m": 6.0,
        "profile_scale": 0.70,
        "steer_param": steer_param,
        "reward_scale": 0.1,
        "overspeed_shaping_k": 0.1,
        "max_steps": 10_000,
    }
    schema_env = F1SingleEnv(track_path=track, **env_kwargs)
    write_obs_schema(run_dir / "model.zip", schema_env.get_obs_schema())
    write_run_snapshot(
        run_dir,
        seed=seed,
        config={"name": name, "total_steps": total_steps, "gamma": gamma, **env_kwargs},
    )

    vec_env = SubprocVecEnv([make_env(track, i, seed, env_kwargs=env_kwargs) for i in range(n_envs)])
    try:
        model = SAC(
            policy="MlpPolicy",
            env=vec_env,
            learning_rate=3e-4,
            buffer_size=250_000,
            learning_starts=0 if demo_npz is not None else 5_000,
            batch_size=256,
            gamma=gamma,
            tau=0.005,
            target_entropy="auto",
            policy_kwargs={"net_arch": [256, 256]},
            tensorboard_log=str(tb_dir),
            verbose=0,
            seed=seed,
            device="auto",
        )
        bc_mse = None
        if demo_npz is not None:
            print(f"\n=== Pretraining BC + preloading buffer for {name} ===")
            bc_mse = bc_pretrain_and_preload(model, demo_npz)

        cb = PilotCallback(
            track_paths=[track],
            env_kwargs=env_kwargs,
            eval_freq=max(1, 25_000 // n_envs),
            best_dir=best_dir,
            csv_path=csv_path,
            actor_lr_low_steps=20_000 if demo_npz is not None else 0,
        )
        t0 = time.perf_counter()
        print(f"\n=== Running Pilot {name}: {total_steps} steps, gamma={gamma}, steer={steer_param} ===")
        model.learn(total_timesteps=total_steps, callback=cb)
        wall_s = time.perf_counter() - t0
        model.save(str(run_dir / "final_model.zip"))
    finally:
        vec_env.close()

    eval_zip = best_dir / "best_model.zip" if (best_dir / "best_model.zip").exists() else run_dir / "final_model.zip"
    eval_model = SAC.load(str(eval_zip), device="cpu")
    diag = diagnose_policy(lambda o, _e: eval_model.predict(o, deterministic=True)[0], track, env_kwargs)
    return {
        "name": name,
        "wall_s": round(wall_s, 1),
        "sps": round(cb.rows[-1]["sps"], 1) if cb.rows else 0.0,
        "aborted": cb.aborted_reason,
        "bc_mse": bc_mse,
        "curve": cb.rows,
        "diag": diag,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--which", type=str, default="all", choices=["all", "a2", "a4", "bc", "baseline"])
    parser.add_argument("--n-envs", type=int, default=4)
    args = parser.parse_args()

    results: dict[str, Any] = {}
    if args.which in ("all", "baseline"):
        env_kw = {"env_version": "v2", "profile_scale": 0.70, "steer_param": "raw", "max_steps": 10_000}
        drivers: dict[int, BaselineDriver] = {}

        def _base_pred(_obs, env_obj: F1SingleEnv):
            k = id(env_obj.track)
            if k not in drivers:
                drivers[k] = BaselineDriver(
                    env_obj.track, car_params=env_obj.params, speed_scale=0.70, safety_factor=0.9, profile_smooth_sigma_m=6.0
                )
            st = env_obj.physics.state
            return drivers[k].act(st.x, st.y, st.psi, st.vx, env_obj._proj.s, r=st.r)

        results["baseline"] = diagnose_policy(_base_pred, "tracks/Monza.csv", env_kw)

    if args.which in ("all", "a2"):
        results["A2"] = run_experiment("A2", total_steps=500_000, gamma=0.998, steer_param="raw", n_envs=args.n_envs)
    if args.which in ("all", "a4"):
        results["A4"] = run_experiment(
            "A4", total_steps=500_000, gamma=0.995, steer_param="speed_dependent", n_envs=args.n_envs
        )
    if args.which in ("all", "bc"):
        results["BC_SAC"] = run_experiment(
            "BC_SAC",
            total_steps=200_000,
            gamma=0.995,
            steer_param="raw",
            demo_npz=Path("data/demos_monza_v2.npz"),
            n_envs=args.n_envs,
        )

    out_json = Path("reports") / f"pilot_summary_{args.which}.json"
    out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved pilot summary to {out_json}")


if __name__ == "__main__":
    main()
