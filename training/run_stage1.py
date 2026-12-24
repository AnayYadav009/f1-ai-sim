"""Stage 1 batch 1 runner (S1, S2, S3) and D3 evaluation of existing checkpoints."""

from __future__ import annotations

import argparse
import csv
import ctypes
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
from training.eval_suite import evaluate_d3
from training.train import make_env, write_run_snapshot

ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001


def _prevent_sleep(enable: bool) -> None:
    if sys.platform != "win32":
        return
    try:
        flags = (ES_CONTINUOUS | ES_SYSTEM_REQUIRED) if enable else ES_CONTINUOUS
        ctypes.windll.kernel32.SetThreadExecutionState(flags)
    except Exception:
        pass


def tag_d1_spot(s_m: float, track_name: str = "Monza.csv") -> str | None:
    if "Monza" in track_name:
        if 2500.0 <= s_m <= 2700.0:
            return "Monza_Lesmo"
        if 930.0 <= s_m <= 990.0:
            return "Monza_T1_exit"
    elif "Silverstone" in track_name:
        if 580.0 <= s_m <= 680.0:
            return "Silverstone_580_680"
    return None


class Stage1Callback(BaseCallback):
    """D3 eval every 25k steps, checkpointing, critic-warmup actor unfreeze, and 200k kill rule."""

    def __init__(
        self,
        track_path: str,
        env_kwargs: dict[str, Any],
        eval_freq_calls: int,
        run_dir: Path,
        csv_path: Path,
        actor_freeze_steps: int = 0,
        start_timesteps: int = 0,
        kill_at_steps: int = 200_000,
        kill_surv_thresh: float = 0.25,
        verbose: int = 1,
    ) -> None:
        super().__init__(verbose=verbose)
        self.track_path = track_path
        self.env_kwargs = env_kwargs
        self.eval_freq_calls = max(1, int(eval_freq_calls))
        self.run_dir = Path(run_dir)
        self.best_dir = self.run_dir / "best"
        self.ckpt_dir = self.run_dir / "ckpts"
        self.csv_path = Path(csv_path)
        self.actor_freeze_steps = int(actor_freeze_steps)
        self.start_timesteps = int(start_timesteps)
        self.kill_at_steps = int(kill_at_steps)
        self.kill_surv_thresh = float(kill_surv_thresh)

        self.best_score: tuple[int, float] = (-1, -1.0)
        self.killed_reason: str | None = None
        self.aborted_reason: str | None = None
        self.critic_losses: list[float] = []
        self.rows: list[dict[str, Any]] = []
        self._actor_frozen = False
        self._active_train_s = 0.0
        self._seg_t0 = time.perf_counter()
        self._seg_steps0 = start_timesteps
        self._load_existing_csv()

    def _load_existing_csv(self) -> None:
        if self.start_timesteps > 0 and self.csv_path.exists():
            with self.csv_path.open("r", encoding="utf-8") as f:
                self.rows = [r for r in csv.DictReader(f) if int(r["timesteps"]) <= self.start_timesteps]
            if self.rows:
                self._active_train_s = float(self.rows[-1]["active_wall_s"])
                for r in self.rows:
                    sc = (int(r["laps"]), float(r["d3_surv"]))
                    if sc > self.best_score:
                        self.best_score = sc

    def _set_actor_trainable(self, trainable: bool) -> None:
        for p in self.model.policy.actor.parameters():
            p.requires_grad = trainable
        self._actor_frozen = not trainable

    def _on_training_start(self) -> None:
        self._seg_t0 = time.perf_counter()
        self._seg_steps0 = self.num_timesteps
        if self.actor_freeze_steps > 0 and self.num_timesteps < self.actor_freeze_steps:
            self._set_actor_trainable(False)
            if self.verbose > 0:
                print(f"  [Critic warmup] Freezing actor until {self.actor_freeze_steps} steps.")

    def _on_step(self) -> bool:
        if self._actor_frozen and self.num_timesteps >= self.actor_freeze_steps:
            self._set_actor_trainable(True)
            if self.verbose > 0:
                print(f"  [Critic warmup done] Unfroze actor at {self.num_timesteps} steps.")

        if self.n_calls % self.eval_freq_calls != 0:
            return True

        now = time.perf_counter()
        seg_dt = now - self._seg_t0
        # Ignore unlikely multi-minute OS suspend spikes if one ever occurred
        if seg_dt <= 600.0:
            self._active_train_s += seg_dt
        active_steps = max(self.num_timesteps - self.start_timesteps, 1)
        active_sps = (
            (self.num_timesteps - self._seg_steps0) / max(seg_dt, 1e-6)
            if seg_dt <= 600.0
            else active_steps / max(self._active_train_s, 1e-6)
        )

        # Save resumable checkpoint
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.model.save(str(self.ckpt_dir / f"ckpt_{self.num_timesteps}.zip"))

        # Run D3 eval (exclude eval duration from active training sps)
        d3 = evaluate_d3(
            lambda o: self.model.predict(o, deterministic=True)[0],
            [self.track_path],
            env_kwargs=self.env_kwargs,
            eval_max_steps=50_000,
        )
        lr0 = d3["lap_results"][0]
        surv = float(d3["corner_survival_rate"])
        laps = int(lr0["laps"])
        ep_rets = [ep["r"] for ep in self.model.ep_info_buffer]
        mean_ret = float(np.mean(ep_rets)) if ep_rets else float("nan")

        name_to_val = getattr(self.model.logger, "name_to_value", {})
        ent_coef = float(name_to_val.get("train/ent_coef", float("nan")))
        critic_loss = float(name_to_val.get("train/critic_loss", float("nan")))
        if np.isfinite(critic_loss):
            self.critic_losses.append(critic_loss)

        row = {
            "timesteps": int(self.num_timesteps),
            "active_wall_s": round(self._active_train_s, 1),
            "active_sps": round(active_sps, 1),
            "mean_ep_rew": round(mean_ret, 3) if np.isfinite(mean_ret) else None,
            "d3_surv": round(surv, 4),
            "d3_survived": d3["corner_survived"],
            "d3_total": d3["corner_total"],
            "d3_ci_lo": d3["wilson_ci_95"][0],
            "d3_ci_hi": d3["wilson_ci_95"][1],
            "laps": laps,
            "best_lap_s": lr0["best_lap_s"],
            "lap_ratio": lr0["lap_ratio_to_baseline"],
            "speed_ratio_mean": lr0["speed_ratio_mean"],
            "speed_ratio_p10": lr0["speed_ratio_p10"],
            "speed_ratio_p90": lr0["speed_ratio_p90"],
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
                f"[{self.num_timesteps:>6} | {active_sps:5.0f} sps] ret={row['mean_ep_rew']} "
                f"D3={d3['corner_survived']}/{d3['corner_total']} ({100*surv:.1f}% CI {d3['wilson_ci_95']}) "
                f"laps={laps} best={lr0['best_lap_s']} spd={lr0['speed_ratio_mean']} "
                f"ent={row['ent_coef']} critic={row['critic_loss']}"
            )

        score = (laps, surv)
        if score > self.best_score:
            self.best_score = score
            self.best_dir.mkdir(parents=True, exist_ok=True)
            self.model.save(str(self.best_dir / "best_model.zip"))

        # Reset segment timer AFTER eval so eval doesn't pollute active training sps
        self._seg_t0 = time.perf_counter()
        self._seg_steps0 = self.num_timesteps

        # Safety / kill criteria
        if np.isnan(critic_loss):
            self.aborted_reason = f"Critic loss NaN at {self.num_timesteps}"
            return False
        if (
            len(self.critic_losses) >= 6
            and all(self.critic_losses[i] < self.critic_losses[i + 1] for i in range(-6, -1))
            and self.critic_losses[-1] > 100.0
        ):
            self.aborted_reason = f"Critic loss diverging at {self.num_timesteps}"
            return False
        if self.kill_at_steps > 0 and self.num_timesteps >= self.kill_at_steps:
            if laps == 0 and surv < self.kill_surv_thresh:
                self.killed_reason = (
                    f"Kill rule triggered at {self.num_timesteps}: laps=0 and D3={100*surv:.1f}% < {100*self.kill_surv_thresh:.0f}%"
                )
                return False
        return True


def diagnose_d3_and_episodes(
    predict_fn,
    track_path: str,
    env_kwargs: dict[str, Any],
    n_episodes: int = 20,
    predict_env_fn=None,
) -> dict[str, Any]:
    """Run full D3 protocol plus 20-episode failure histogram & steer rate."""
    d3 = evaluate_d3(
        predict_fn,
        [track_path],
        env_kwargs=env_kwargs,
        eval_max_steps=50_000,
        predict_env_fn=predict_env_fn,
    )
    env_kw = dict(env_kwargs)
    env_kw["profile_scale_sampling"] = False
    env = F1SingleEnv(track_path=track_path, **env_kw)
    causes = {"offtrack": 0, "heading": 0, "stall": 0, "truncated": 0}
    steer_rates: list[float] = []
    failures: list[dict[str, Any]] = []
    track_name = Path(track_path).name

    for ep in range(n_episodes):
        obs, _ = env.reset(seed=5000 + ep, options={"eval_mode": (ep == 0)})
        prev_delta = env.physics.state.delta
        while True:
            act = predict_env_fn(env, obs) if predict_env_fn is not None else predict_fn(obs)
            obs, _, term, trunc, _ = env.step(act)
            st = env.physics.state
            proj = env._proj
            steer_rates.append(abs(st.delta - prev_delta) / env.physics.dt)
            prev_delta = st.delta
            if term or trunc:
                if trunc:
                    causes["truncated"] += 1
                else:
                    center_off = (proj.d_center > proj.w_left + 0.5) or (proj.d_center < -(proj.w_right + 0.5))
                    cause = "offtrack" if center_off else ("stall" if env._stall_steps > 100 else "heading")
                    causes[cause] += 1
                    failures.append(
                        {
                            "ep": ep,
                            "cause": cause,
                            "s_m": round(float(proj.s), 1),
                            "v_kmh": round(float(st.vx * 3.6), 1),
                            "d_center": round(float(proj.d_center), 2),
                            "kappa": round(float(proj.kappa), 4),
                            "d1_spot": tag_d1_spot(float(proj.s), track_name),
                        }
                    )
                break

    return {
        "d3": {k: v for k, v in d3.items() if k != "corner_results"},
        "causes": causes,
        "mean_abs_steer_rate_rads": round(float(np.mean(steer_rates)), 4) if steer_rates else 0.0,
        "failures": failures,
    }


def eval_existing_d3() -> dict[str, Any]:
    """D3 re-evaluation of Baseline, A4, A2, and BC_SAC."""
    print("=== D3 Evaluation of Existing Checkpoints ===")
    track = "tracks/Monza.csv"
    out: dict[str, Any] = {}

    # Baseline (with fixed predict_env_fn!)
    base_kw = {
        "env_version": "v2",
        "track_smooth_sigma_m": 2.0,
        "profile_smooth_sigma_m": 6.0,
        "profile_scale": 0.70,
        "steer_param": "raw",
        "max_steps": 10_000,
    }
    drivers: dict[int, BaselineDriver] = {}

    def _base_env_pred(env_obj: F1SingleEnv, _obs: np.ndarray) -> np.ndarray:
        k = id(env_obj.track)
        if k not in drivers:
            drivers[k] = BaselineDriver(
                env_obj.track,
                car_params=env_obj.params,
                speed_scale=0.70,
                safety_factor=0.9,
                profile_smooth_sigma_m=6.0,
                dt=env_obj.physics.dt,
            )
        st = env_obj.physics.state
        return drivers[k].act(st.x, st.y, st.psi, st.vx, env_obj._proj.s, r=st.r)

    out["baseline"] = diagnose_d3_and_episodes(None, track, base_kw, predict_env_fn=_base_env_pred)
    print("  Baseline D3:", out["baseline"]["d3"]["corner_survived"], "/", out["baseline"]["d3"]["corner_total"],
          "laps=", out["baseline"]["d3"]["lap_results"][0]["laps"],
          "best=", out["baseline"]["d3"]["lap_results"][0]["best_lap_s"])

    for label, rel_zip, steer_param in [
        ("A4", "checkpoints/pilot_A4/best/best_model.zip", "speed_dependent"),
        ("A2", "checkpoints/pilot_A2/best/best_model.zip", "raw"),
        ("BC_SAC", "checkpoints/pilot_BC_SAC/best/best_model.zip", "raw"),
    ]:
        zp = ROOT_DIR / rel_zip
        if not zp.exists():
            continue
        kw = {
            "env_version": "v2",
            "track_smooth_sigma_m": 2.0,
            "profile_smooth_sigma_m": 6.0,
            "profile_scale": 0.70,
            "steer_param": steer_param,
            "reward_scale": 0.1,
            "overspeed_shaping_k": 0.1,
            "max_steps": 10_000,
        }
        model = SAC.load(str(zp), device="cpu")
        out[label] = diagnose_d3_and_episodes(
            lambda o, m=model: m.predict(o, deterministic=True)[0], track, kw
        )
        d3s = out[label]["d3"]
        lr0 = d3s["lap_results"][0]
        print(
            f"  {label} D3: {d3s['corner_survived']}/{d3s['corner_total']} "
            f"CI={d3s['wilson_ci_95']} laps={lr0['laps']} best={lr0['best_lap_s']} "
            f"spd={lr0['speed_ratio_mean']} ({lr0['speed_ratio_p10']}-{lr0['speed_ratio_p90']})"
        )

    out_p = ROOT_DIR / "reports" / "d3_existing.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {out_p}")
    return out


def validate_demo_track_limit_mode(demo_npz: Path, data: Any, expected_mode: str) -> None:
    """Refuse to load demo data recorded under a different track_limit_mode unless recomputed."""
    if "track_limit_mode" in data:
        demo_mode = str(data["track_limit_mode"].item())
    else:
        schema_path = demo_npz.with_name(demo_npz.stem + "_schema.json")
        demo_mode = "strict_car"
        if schema_path.exists():
            schema = json.loads(schema_path.read_text(encoding="utf-8"))
            demo_mode = str(
                schema.get("track_limit_mode")
                or schema.get("dataset", {}).get("track_limit_mode")
                or "strict_car"
            )
    if demo_mode != expected_mode:
        raise ValueError(
            f"Refusing to load demo dataset {demo_npz}: recorded under track_limit_mode={demo_mode!r}, "
            f"but current env uses {expected_mode!r}. Recompute demos under {expected_mode!r} first."
        )


def validate_replay_buffer_track_limit_mode(run_dir: Path, expected_mode: str) -> None:
    """Refuse to load replay_buffer.pkl if the saved run used a different track_limit_mode."""
    saved_mode = "strict_car"
    snap_path = run_dir / "run_snapshot.json"
    schema_path = run_dir / "obs_schema.json"
    if snap_path.exists():
        snap = json.loads(snap_path.read_text(encoding="utf-8"))
        saved_mode = str(snap.get("config", {}).get("track_limit_mode") or "strict_car")
    elif schema_path.exists():
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        saved_mode = str(schema.get("track_limit_mode") or "strict_car")
    if saved_mode != expected_mode:
        raise ValueError(
            f"Refusing to load replay buffer in {run_dir}: saved under track_limit_mode={saved_mode!r}, "
            f"but current run uses {expected_mode!r}. Recompute or start fresh under {expected_mode!r}."
        )


def preload_demos_into_replay_buffer(
    model: SAC,
    demo_npz: Path,
    expected_track_limit_mode: str = "strict_car",
) -> int:
    """Validate demo schema and append its transitions into `model.replay_buffer`."""
    data = np.load(demo_npz)
    validate_demo_track_limit_mode(demo_npz, data, expected_track_limit_mode)
    obs = data["obs"]
    next_obs = data["next_obs"]
    act = data["action"]
    rew = data["reward"]
    done = data["done"]

    n_envs_rb = model.replay_buffer.n_envs
    cap_steps = min(len(obs) // n_envs_rb, model.replay_buffer.buffer_size)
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
    added = cap_steps * n_envs_rb
    print(f"  Preloaded {added} demo transitions from {demo_npz} into SAC replay buffer.")
    return added


def bc_pretrain_and_preload(
    model: SAC,
    demo_npz: Path,
    epochs: int = 10,
    batch_size: int = 512,
    lr: float = 1e-3,
    expected_track_limit_mode: str = "strict_car",
) -> float:
    data = np.load(demo_npz)
    validate_demo_track_limit_mode(demo_npz, data, expected_track_limit_mode)
    obs = data["obs"]
    act = data["action"]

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

    preload_demos_into_replay_buffer(model, demo_npz, expected_track_limit_mode=expected_track_limit_mode)
    return final_mse


def run_stage1_config(
    name: str,
    total_steps: int,
    k: float,
    seed: int = 0,
    n_envs: int = 4,
    demo_npz: Path | None = None,
    init_ent_coef: str | float = "auto",
    actor_freeze_steps: int = 0,
    resume: bool = False,
    device: str = "auto",
    run_dir_override: Path | None = None,
) -> dict[str, Any]:
    import torch

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but torch.cuda.is_available() is False.")
    resolved_device = "cuda" if (device == "cuda" or (device == "auto" and torch.cuda.is_available())) else "cpu"
    dev_detail = torch.cuda.get_device_name(0) if resolved_device == "cuda" else "cpu"
    print(f"PyTorch device: {resolved_device} ({dev_detail})", flush=True)

    track = "tracks/Monza.csv"
    run_dir = run_dir_override if run_dir_override is not None else (ROOT_DIR / "checkpoints" / f"stage1_{name}")
    best_dir = run_dir / "best"
    ckpt_dir = run_dir / "ckpts"
    csv_path = ROOT_DIR / "reports" / f"stage1_{name}.csv"
    tb_dir = ROOT_DIR / "runs" / f"stage1_{name}"

    env_kwargs: dict[str, Any] = {
        "env_version": "v2",
        "track_smooth_sigma_m": 2.0,
        "profile_smooth_sigma_m": 6.0,
        "profile_scale": 0.70,
        "steer_param": "speed_dependent",
        "reward_scale": 0.1,
        "overspeed_shaping_k": k,
        "max_steps": 10_000,
    }
    schema_env = F1SingleEnv(track_path=track, **env_kwargs)
    write_obs_schema(run_dir / "model.zip", schema_env.get_obs_schema())
    write_run_snapshot(
        run_dir,
        seed=seed,
        config={
            "name": name,
            "total_steps": total_steps,
            "gamma": 0.995,
            "demo_npz": str(demo_npz) if demo_npz else None,
            "init_ent_coef": init_ent_coef,
            "actor_freeze_steps": actor_freeze_steps,
            "device": resolved_device,
            **env_kwargs,
        },
    )

    vec_env = SubprocVecEnv([make_env(track, i, seed, env_kwargs=env_kwargs) for i in range(n_envs)])
    bc_mse = None
    start_steps = 0
    _prevent_sleep(True)
    try:
        latest_ckpt = None
        if resume and ckpt_dir.exists():
            ckpts = sorted(ckpt_dir.glob("ckpt_*.zip"), key=lambda p: int(p.stem.split("_")[1]))
            if ckpts:
                latest_ckpt = ckpts[-1]
                start_steps = int(latest_ckpt.stem.split("_")[1])

        if latest_ckpt is not None:
            print(f"\n=== Resuming Stage 1 {name} from {latest_ckpt} ({start_steps}/{total_steps}) ===")
            model = SAC.load(str(latest_ckpt), env=vec_env, tensorboard_log=str(tb_dir), device=resolved_device)
            reset_num = False
        else:
            ent_arg = f"auto_{init_ent_coef}" if isinstance(init_ent_coef, (int, float)) else init_ent_coef
            model = SAC(
                policy="MlpPolicy",
                env=vec_env,
                learning_rate=3e-4,
                buffer_size=250_000,
                learning_starts=0 if demo_npz is not None else 5_000,
                batch_size=256,
                gamma=0.995,
                tau=0.005,
                ent_coef=ent_arg,
                target_entropy="auto",
                policy_kwargs={"net_arch": [256, 256]},
                tensorboard_log=str(tb_dir),
                verbose=0,
                seed=seed,
                device=resolved_device,
            )
            if demo_npz is not None:
                print(f"\n=== BC pretrain + preload for {name} (ent_coef={ent_arg}, freeze={actor_freeze_steps}) ===")
                bc_mse = bc_pretrain_and_preload(model, demo_npz)
            reset_num = True

        cb = Stage1Callback(
            track_path=track,
            env_kwargs=env_kwargs,
            eval_freq_calls=max(1, 25_000 // n_envs),
            run_dir=run_dir,
            csv_path=csv_path,
            actor_freeze_steps=actor_freeze_steps,
            start_timesteps=start_steps,
            kill_at_steps=200_000,
            kill_surv_thresh=0.25,
        )
        remaining = max(0, total_steps - start_steps)
        print(f"\n=== Running Stage 1 {name}: target={total_steps}, remaining={remaining}, k={k}, seed={seed} ===")
        if remaining > 0:
            model.learn(total_timesteps=remaining, callback=cb, reset_num_timesteps=reset_num)
        model.save(str(run_dir / "final_model.zip"))
    finally:
        _prevent_sleep(False)
        vec_env.close()

    eval_zip = best_dir / "best_model.zip" if (best_dir / "best_model.zip").exists() else run_dir / "final_model.zip"
    eval_model = SAC.load(str(eval_zip), device="cpu")
    diag = diagnose_d3_and_episodes(lambda o: eval_model.predict(o, deterministic=True)[0], track, env_kwargs)
    summary = {
        "name": name,
        "total_steps_target": total_steps,
        "steps_completed": int(cb.rows[-1]["timesteps"]) if cb.rows else start_steps,
        "active_wall_s": cb.rows[-1]["active_wall_s"] if cb.rows else 0.0,
        "active_sps": cb.rows[-1]["active_sps"] if cb.rows else 0.0,
        "k": k,
        "seed": seed,
        "bc_mse": bc_mse,
        "killed_reason": cb.killed_reason,
        "aborted_reason": cb.aborted_reason,
        "best_model": str(eval_zip.relative_to(ROOT_DIR)),
        "diag": diag,
    }
    out_p = ROOT_DIR / "reports" / f"stage1_summary_{name}.json"
    out_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {out_p}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--which", type=str, required=True, choices=["d3", "s1", "s2", "s3"])
    parser.add_argument("--n-envs", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--run-dir", type=Path, default=None)
    args = parser.parse_args()

    if args.which == "d3":
        eval_existing_d3()
    elif args.which == "s1":
        run_stage1_config("S1", total_steps=500_000, k=0.5, seed=0, n_envs=args.n_envs, resume=args.resume, device=args.device, run_dir_override=args.run_dir)
    elif args.which == "s2":
        run_stage1_config("S2", total_steps=500_000, k=2.0, seed=0, n_envs=args.n_envs, resume=args.resume, device=args.device, run_dir_override=args.run_dir)
    elif args.which == "s3":
        run_stage1_config(
            "S3",
            total_steps=300_000,
            k=0.5,
            seed=0,
            n_envs=args.n_envs,
            demo_npz=ROOT_DIR / "data" / "demos_monza_v2_spd.npz",
            init_ent_coef=0.05,
            actor_freeze_steps=15_000,
            resume=args.resume,
            device=args.device,
            run_dir_override=args.run_dir,
        )


if __name__ == "__main__":
    main()
