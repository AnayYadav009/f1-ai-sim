"""Offline checkpoint evaluator for Set A (selection) and Set B (held-out) metrics."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
from stable_baselines3 import SAC

from sim.env_single import F1SingleEnv, assert_obs_schema_matches
from training.eval_suite import (
    BASELINE_LAP_TIMES_S,
    find_sharpest_corners,
    spawn_at_s,
    wilson_ci,
)


def _load_env_kwargs(run_dir: Path) -> dict[str, Any]:
    snap_path = run_dir / "run_snapshot.json"
    if not snap_path.exists():
        raise FileNotFoundError(f"Missing run_snapshot.json in {run_dir}")
    snap = json.loads(snap_path.read_text(encoding="utf-8"))
    cfg = snap.get("config", {})
    return {
        "env_version": cfg.get("env_version", "v2"),
        "profile_curv_mode": cfg.get("profile_curv_mode", "sigma6"),
        "track_smooth_sigma_m": cfg.get("track_smooth_sigma_m", 2.0),
        "profile_smooth_sigma_m": cfg.get("profile_smooth_sigma_m", 6.0),
        "profile_scale": float(cfg.get("profile_scale", 0.70)),
        "profile_scale_sampling": False,
        "steer_param": cfg.get("steer_param", "speed_dependent"),
        "reward_scale": float(cfg.get("reward_scale", 0.1)),
        "overspeed_shaping_k": float(cfg.get("overspeed_shaping_k", 0.5)),
        "track_limit_mode": cfg.get("track_limit_mode", "strict_car"),
    }


def _classify_termination(env: F1SingleEnv, trunc: bool) -> str:
    if trunc:
        return "truncated"
    if env._proj is not None and env.is_center_offtrack(env._proj):
        return "offtrack"
    if env._stall_steps > 100:
        return "stall"
    return "heading"


def evaluate_checkpoint_on_set(
    ckpt_path: Path,
    track_path: Path,
    env_kwargs: dict[str, Any],
    set_name: str,
    n_jitter: int,
    n_starts: int,
    suite_seed: int,
    starts_seed: int,
    eval_max_steps: int = 50_000,
    top_n_corners: int = 10,
) -> dict[str, Any]:
    """Evaluate one SAC checkpoint on either Set A (selection) or Set B (held-out)."""
    import torch

    torch.set_num_threads(1)
    model = SAC.load(str(ckpt_path), device="cpu")
    env = F1SingleEnv(track_path=track_path, max_steps=eval_max_steps, **env_kwargs)
    assert_obs_schema_matches(ckpt_path.parent.parent / "obs_schema.json" if not (ckpt_path.parent / "obs_schema.json").exists() else ckpt_path, env)

    corners = find_sharpest_corners(env.track, top_n=top_n_corners)

    # (i) Eval suite: 20 spawns x n_jitter (clustered spawns)
    rng_suite = np.random.default_rng(suite_seed)
    n_survived = 0
    n_total = 0
    for s_corner in corners:
        for lead_m in (150.0, 250.0):
            s0 = float((s_corner - lead_m) % env.track.length)
            target_dist = lead_m + 300.0
            for _ in range(n_jitter):
                d_off = float(rng_suite.uniform(-0.75, 0.75))
                psi_off = float(rng_suite.uniform(-0.03, 0.03))
                v_mul = float(rng_suite.uniform(0.95, 1.05))

                env.reset(options={"eval_mode": True})
                vx0 = float(env._sample_profile(s0)) * v_mul
                obs = spawn_at_s(env, s0, vx0, d_offset=d_off, d_psi=psi_off)
                dist_covered = 0.0
                prev_s = env._prev_s
                survived = True
                for _ in range(3000):
                    act, _ = model.predict(obs, deterministic=True)
                    obs, _, term, trunc, _ = env.step(act)
                    ds = env._prev_s - prev_s
                    if ds < -0.5 * env.track.length:
                        ds += env.track.length
                    elif ds > 0.5 * env.track.length:
                        ds -= env.track.length
                    dist_covered += ds
                    prev_s = env._prev_s
                    if term or trunc:
                        survived = False
                        break
                    if dist_covered >= target_dist:
                        break
                n_total += 1
                if survived:
                    n_survived += 1

    ci_lo, ci_hi = wilson_ci(n_survived, n_total)

    # (ii) Full-lap eval from n_starts jittered starts (lateral +-1m, heading +-0.05rad, v 10-25 m/s)
    rng_starts = np.random.default_rng(starts_seed)
    term_counts: dict[str, int] = {
        "completed_5_laps": 0,
        "offtrack": 0,
        "heading": 0,
        "stall": 0,
        "truncated": 0,
    }
    laps_per_start: list[int] = []
    all_lap_times: list[float] = []
    all_speed_ratios: list[float] = []
    total_wheel_edge = 0
    total_strict_wheel_edge = 0
    starts_zero_wheel_edge = 0
    total_steps = 0
    brake_lt_neg05_steps = 0

    for _ in range(n_starts):
        d_off = float(rng_starts.uniform(-1.0, 1.0))
        psi_off = float(rng_starts.uniform(-0.05, 0.05))
        vx0 = float(rng_starts.uniform(10.0, 25.0))

        env.reset(options={"eval_mode": True})
        obs = spawn_at_s(env, 0.0, vx0, d_offset=d_off, d_psi=psi_off)
        prev_laps = 0
        cause = "truncated"
        for _ in range(eval_max_steps):
            act, _ = model.predict(obs, deterministic=True)
            if float(act[1]) < -0.5:
                brake_lt_neg05_steps += 1
            total_steps += 1
            obs, _, term, trunc, info = env.step(act)

            v_prof_s = max(float(env._sample_profile(env._proj.s)), 1e-3)
            all_speed_ratios.append(float(env.physics.state.vx / v_prof_s))

            if info["lap_count"] > prev_laps:
                prev_laps = int(info["lap_count"])
                if info["last_lap_time"] is not None:
                    all_lap_times.append(float(info["last_lap_time"]))

            if info["lap_count"] >= 5:
                cause = "completed_5_laps"
                break
            if term or trunc:
                cause = _classify_termination(env, trunc)
                break

        term_counts[cause] = term_counts.get(cause, 0) + 1
        laps_done = int(info["lap_count"])
        laps_per_start.append(laps_done)
        we = int(info["offtrack_count"])
        total_wheel_edge += we
        total_strict_wheel_edge += int(info.get("strict_offtrack_count", we))
        if we == 0 and laps_done >= 5:
            starts_zero_wheel_edge += 1

    total_laps = int(sum(laps_per_start))
    sr_arr = np.array(all_speed_ratios, dtype=np.float64) if all_speed_ratios else np.array([0.0])
    base_s = BASELINE_LAP_TIMES_S.get(track_path.name)
    best_lap_s = min(all_lap_times) if all_lap_times else None
    mean_lap_s = float(np.mean(all_lap_times)) if all_lap_times else None

    return {
        "set": set_name,
        "checkpoint": ckpt_path.name,
        "track_limit_mode": env.track_limit_mode,
        "suite_survived": n_survived,
        "suite_total": n_total,
        "suite_rate": round(n_survived / n_total, 4) if n_total else 0.0,
        "wilson_ci_95": [round(ci_lo, 4), round(ci_hi, 4)],
        "note": "spawns clustered (20 base corner spawns x n_jitter)",
        "n_starts": n_starts,
        "starts_5_laps": term_counts["completed_5_laps"],
        "starts_zero_wheel_edge_5_laps": starts_zero_wheel_edge,
        "total_laps": total_laps,
        "mean_laps_per_start": round(total_laps / n_starts, 3) if n_starts else 0.0,
        "laps_per_start": laps_per_start,
        "terminations_by_cause": term_counts,
        "wheel_edge_events_total": total_wheel_edge,
        "wheel_edge_events_per_lap": round(total_wheel_edge / max(total_laps, 1), 3),
        "strict_wheel_edge_events_total": total_strict_wheel_edge,
        "strict_wheel_edge_events_per_lap": round(total_strict_wheel_edge / max(total_laps, 1), 3),
        "best_lap_s": round(best_lap_s, 3) if best_lap_s is not None else None,
        "mean_lap_s": round(mean_lap_s, 3) if mean_lap_s is not None else None,
        "baseline_lap_s": base_s,
        "best_lap_ratio_vs_baseline": round(best_lap_s / base_s, 4) if (best_lap_s and base_s) else None,
        "mean_lap_ratio_vs_baseline": round(mean_lap_s / base_s, 4) if (mean_lap_s and base_s) else None,
        "speed_ratio_mean": round(float(np.mean(sr_arr)), 4),
        "speed_ratio_p10": round(float(np.percentile(sr_arr, 10)), 4),
        "speed_ratio_p90": round(float(np.percentile(sr_arr, 90)), 4),
        "frac_pedal_lt_neg05": round(brake_lt_neg05_steps / max(total_steps, 1), 4),
    }


def _step_from_name(path: Path) -> int:
    m = re.search(r"(\d+)", path.stem)
    return int(m.group(1)) if m else -1


def discover_checkpoints(run_dir: Path, steps_arg: str) -> list[tuple[int, Path]]:
    ckpt_dir = run_dir / "ckpts"
    if not ckpt_dir.exists():
        raise FileNotFoundError(f"Missing ckpts dir in {run_dir}")
    all_ckpts = sorted(ckpt_dir.glob("ckpt_*.zip"), key=_step_from_name)
    if steps_arg.lower() == "all":
        return [(_step_from_name(p), p) for p in all_ckpts]
    wanted = {int(s.strip()) for s in steps_arg.split(",") if s.strip()}
    selected = [(_step_from_name(p), p) for p in all_ckpts if _step_from_name(p) in wanted]
    missing = wanted - {s for s, _ in selected}
    if missing:
        raise FileNotFoundError(f"Requested steps not found in {ckpt_dir}: {sorted(missing)}")
    return selected


def _eval_worker(task: tuple[int, Path, str, Path, dict[str, Any], int]) -> tuple[str, dict[str, Any]]:
    step, ckpt_path, s_name, track_path, env_kwargs, eval_max_steps = task
    if s_name == "A":
        res = evaluate_checkpoint_on_set(
            ckpt_path,
            track_path,
            env_kwargs,
            set_name="A",
            n_jitter=3,
            n_starts=6,
            suite_seed=101,
            starts_seed=201,
            eval_max_steps=eval_max_steps,
        )
    else:
        res = evaluate_checkpoint_on_set(
            ckpt_path,
            track_path,
            env_kwargs,
            set_name="B",
            n_jitter=5,
            n_starts=12,
            suite_seed=2025,
            starts_seed=3025,
            eval_max_steps=eval_max_steps,
        )
    res["step"] = step
    return s_name, res


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline checkpoint evaluator (Set A & Set B).")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--track", type=Path, default=Path("tracks/Monza.csv"))
    parser.add_argument("--steps", type=str, default="all", help="Comma-separated step counts or 'all'")
    parser.add_argument("--set", dest="eval_set", type=str, default="B", choices=["A", "B", "both"])
    parser.add_argument("--eval-max-steps", type=int, default=50_000)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    env_kwargs = _load_env_kwargs(args.run_dir)
    ckpts = discover_checkpoints(args.run_dir, args.steps)
    if not ckpts:
        raise RuntimeError(f"No checkpoints found in {args.run_dir / 'ckpts'}")

    sets_to_run = ["A", "B"] if args.eval_set == "both" else [args.eval_set]
    results: dict[str, list[dict[str, Any]]] = {s: [] for s in sets_to_run}
    tasks = [
        (step, ckpt_path, s_name, args.track, env_kwargs, args.eval_max_steps)
        for step, ckpt_path in ckpts
        for s_name in sets_to_run
    ]

    t0 = time.perf_counter()
    workers = max(1, min(args.workers, len(tasks)))
    if workers == 1:
        for t in tasks:
            s_name, res = _eval_worker(t)
            results[s_name].append(res)
            print(
                f"[{s_name}] step={res['step']:>7d} | suite={res['suite_survived']:>3d}/{res['suite_total']} "
                f"({res['suite_rate']*100:5.1f}% CI {res['wilson_ci_95']}) | "
                f"5laps={res['starts_5_laps']:>2d}/{res['n_starts']} | "
                f"tot_laps={res['total_laps']:>2d} | best={res['best_lap_s']}s | "
                f"sr={res['speed_ratio_mean']:.3f} | we/lap={res['wheel_edge_events_per_lap']:.2f} | "
                f"brk<-0.5={res['frac_pedal_lt_neg05']:.3f}",
                flush=True,
            )
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_eval_worker, t) for t in tasks]
            for fut in as_completed(futs):
                s_name, res = fut.result()
                results[s_name].append(res)
                print(
                    f"[{s_name}] step={res['step']:>7d} | suite={res['suite_survived']:>3d}/{res['suite_total']} "
                    f"({res['suite_rate']*100:5.1f}% CI {res['wilson_ci_95']}) | "
                    f"5laps={res['starts_5_laps']:>2d}/{res['n_starts']} | "
                    f"tot_laps={res['total_laps']:>2d} | best={res['best_lap_s']}s | "
                    f"sr={res['speed_ratio_mean']:.3f} | we/lap={res['wheel_edge_events_per_lap']:.2f} | "
                    f"brk<-0.5={res['frac_pedal_lt_neg05']:.3f}",
                    flush=True,
                )
        for s_name in sets_to_run:
            results[s_name].sort(key=lambda r: r["step"])

    out_path = args.out or (args.run_dir / f"eval_checkpoints_{args.eval_set}.json")
    payload = {
        "run_dir": str(args.run_dir),
        "track": str(args.track),
        "env_kwargs": env_kwargs,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "results": results,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {out_path} in {payload['elapsed_s']}s")


if __name__ == "__main__":
    main()
