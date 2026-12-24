"""Fixed deterministic evaluation suite: start-line + top-10 sharpest corner approaches."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any, Callable

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
from scipy.signal import find_peaks

from sim.env_single import F1SingleEnv
from sim.track import Track


def find_sharpest_corners(track: Track, top_n: int = 10, min_sep_m: float = 25.0) -> list[float]:
    """Return arc-lengths of the top_n sharpest |kappa| peaks on `track`."""
    abs_k = np.abs(track.kappa_lut)
    min_dist = max(1, int(round(min_sep_m / track.ds_lut)))
    peaks, _ = find_peaks(abs_k, distance=min_dist, prominence=0.002)
    if peaks.size == 0:
        peaks = np.array([int(np.argmax(abs_k))])
    order = peaks[np.argsort(abs_k[peaks])[::-1]][:top_n]
    return [float(track.s_lut[i]) for i in order]


BASELINE_LAP_TIMES_S: dict[str, float] = {
    "Monza.csv": 142.54,
    "Silverstone.csv": 175.34,
}


def wilson_ci(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Return Wilson score 95% confidence interval (lo, hi) for a binomial proportion."""
    if total <= 0:
        return (0.0, 0.0)
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def spawn_at_s(
    env: F1SingleEnv,
    s0: float,
    vx0: float,
    d_offset: float = 0.0,
    d_psi: float = 0.0,
) -> np.ndarray:
    """Place the car at arc-length `s0` with optional lateral/heading jitter and speed `vx0`."""
    cx, cy, psi_track, wl0, wr0, _ = env.track.eval_centerline(s0)
    d0 = float(np.clip(d_offset, -0.75 * wr0, 0.75 * wl0))
    nx, ny = -np.sin(psi_track), np.cos(psi_track)
    x0, y0 = cx + d0 * nx, cy + d0 * ny
    env.physics.reset(x0, y0, psi_track + d_psi, vx=vx0, vy=0.0, r=0.0)
    env._proj = env.track.project(x0, y0, s_prev=None)
    env._prev_s = env._proj.s
    env._prev_delta_norm = 0.0
    env._prev_steer_cmd = 0.0
    env._prev_pedal_cmd = 0.0
    env._step_count = 0
    env._stall_steps = 0
    env._lap_count = 0
    env._lap_distance = 0.0
    env._current_lap_time = 0.0
    env._last_lap_time = None
    env._best_lap_time = None
    env._offtrack_count = 0
    env._was_offtrack = False
    env._limit_armed = True
    env._clean_limit_steps = 0
    return env._get_obs(env._proj)


def evaluate_d3(
    predict_fn: Callable[[np.ndarray], np.ndarray] | None,
    track_paths: list[str | Path],
    env_kwargs: dict[str, Any] | None = None,
    eval_max_steps: int = 50_000,
    top_n_corners: int = 10,
    n_jitter: int = 3,
    jitter_d_m: float = 0.75,
    jitter_psi_rad: float = 0.03,
    jitter_v_frac: float = 0.05,
    predict_env_fn: Callable[[F1SingleEnv, np.ndarray], np.ndarray] | None = None,
) -> dict[str, Any]:
    """D3 protocol: 3 jitter variants per corner spawn (n=60) with Wilson 95% CI + full-lap speed ratio."""
    kw = dict(env_kwargs or {})
    kw.pop("track_path", None)
    kw.pop("max_steps", None)
    # Deterministic profile_scale during D3 eval
    kw["profile_scale_sampling"] = False

    corner_results: list[dict[str, Any]] = []
    lap_results: list[dict[str, Any]] = []
    # Fixed deterministic jitter triplets (variant 0 is clean centerline)
    jitter_specs = [
        (0.0, 0.0, 1.0),
        (jitter_d_m, -jitter_psi_rad, 1.0 + jitter_v_frac),
        (-jitter_d_m, jitter_psi_rad, 1.0 - jitter_v_frac),
    ][: max(1, n_jitter)]

    for tp in track_paths:
        env = F1SingleEnv(track_path=tp, max_steps=eval_max_steps, **kw)
        corners = find_sharpest_corners(env.track, top_n=top_n_corners)

        for c_idx, s_corner in enumerate(corners):
            for lead_m in (150.0, 250.0):
                s0 = float((s_corner - lead_m) % env.track.length)
                for j_idx, (d_jit, psi_jit, v_mult) in enumerate(jitter_specs):
                    env.reset(options={"eval_mode": True})
                    vx0 = float(env._sample_profile(s0) * v_mult)
                    obs = spawn_at_s(env, s0, vx0, d_offset=d_jit, d_psi=psi_jit)

                    target_dist = lead_m + 300.0
                    dist_covered = 0.0
                    prev_s = env._prev_s
                    survived = True
                    for _ in range(3000):
                        act = predict_env_fn(env, obs) if predict_env_fn is not None else predict_fn(obs)  # type: ignore[misc]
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

                    corner_results.append(
                        {
                            "track": Path(tp).name,
                            "corner_idx": c_idx,
                            "s_corner": s_corner,
                            "lead_m": lead_m,
                            "jitter_idx": j_idx,
                            "vx0_kmh": vx0 * 3.6,
                            "survived": survived,
                            "dist_covered_m": dist_covered,
                        }
                    )

        # Full-lap eval from start line at profile_scale=0.7 (or kw profile_scale)
        obs, info = env.reset(options={"eval_mode": True})
        speed_ratios: list[float] = []
        fail_cause: str | None = None
        fail_s: float | None = None
        for _ in range(eval_max_steps):
            act = predict_env_fn(env, obs) if predict_env_fn is not None else predict_fn(obs)  # type: ignore[misc]
            obs, _, term, trunc, info = env.step(act)
            v_prof_s = max(float(env._sample_profile(env._proj.s)), 1e-3)
            speed_ratios.append(float(env.physics.state.vx / v_prof_s))
            if info["lap_count"] >= 5:
                break
            if term or trunc:
                fail_s = round(float(env._proj.s), 1)
                if trunc:
                    fail_cause = "truncated"
                else:
                    if env._proj is not None and env.is_center_offtrack(env._proj):
                        fail_cause = "offtrack"
                    elif env._stall_steps > 100:
                        fail_cause = "stall"
                    else:
                        fail_cause = "heading"
                break

        best_lap = info["best_lap_time"]
        base_s = BASELINE_LAP_TIMES_S.get(Path(tp).name)
        lap_ratio = (float(best_lap) / base_s) if (best_lap is not None and base_s) else None
        sr_arr = np.array(speed_ratios, dtype=np.float64) if speed_ratios else np.array([0.0])
        lap_results.append(
            {
                "track": Path(tp).name,
                "track_limit_mode": env.track_limit_mode,
                "laps": int(info["lap_count"]),
                "best_lap_s": round(float(best_lap), 2) if best_lap is not None else None,
                "baseline_lap_s": base_s,
                "lap_ratio_to_baseline": round(lap_ratio, 3) if lap_ratio is not None else None,
                "offtrack_count": int(info["offtrack_count"]),
                "strict_offtrack_count": int(info.get("strict_offtrack_count", info["offtrack_count"])),
                "steps": int(len(speed_ratios)),
                "fail_cause": fail_cause,
                "fail_s_m": fail_s,
                "speed_ratio_mean": round(float(np.mean(sr_arr)), 3),
                "speed_ratio_p10": round(float(np.percentile(sr_arr, 10)), 3),
                "speed_ratio_p90": round(float(np.percentile(sr_arr, 90)), 3),
            }
        )

    n_corners = len(corner_results)
    n_survived = sum(1 for r in corner_results if r["survived"])
    ci_lo, ci_hi = wilson_ci(n_survived, n_corners)
    return {
        "corner_survival_rate": float(n_survived / n_corners) if n_corners else 0.0,
        "corner_survived": n_survived,
        "corner_total": n_corners,
        "wilson_ci_95": [round(ci_lo, 4), round(ci_hi, 4)],
        "corner_results": corner_results,
        "lap_results": lap_results,
    }


def evaluate_policy_suite(
    predict_fn: Callable[[np.ndarray], np.ndarray] | None,
    track_paths: list[str | Path],
    env_kwargs: dict[str, Any] | None = None,
    eval_max_steps: int = 50_000,
    top_n_corners: int = 10,
    predict_env_fn: Callable[[F1SingleEnv, np.ndarray], np.ndarray] | None = None,
) -> dict[str, Any]:
    """Run deterministic corner-approach spawns (150m & 250m) + start-line 5-lap eval."""
    kw = dict(env_kwargs or {})
    kw.pop("track_path", None)
    kw.pop("max_steps", None)

    corner_results: list[dict[str, Any]] = []
    lap_results: list[dict[str, Any]] = []

    for tp in track_paths:
        env = F1SingleEnv(track_path=tp, max_steps=eval_max_steps, **kw)
        corners = find_sharpest_corners(env.track, top_n=top_n_corners)

        # 1. Corner-approach spawns: 150m and 250m before each corner at v = profile_scale * v_profile
        for c_idx, s_corner in enumerate(corners):
            for lead_m in (150.0, 250.0):
                s0 = float((s_corner - lead_m) % env.track.length)
                env.reset(options={"eval_mode": True})
                vx0 = float(env._sample_profile(s0))
                obs = spawn_at_s(env, s0, vx0)

                target_dist = lead_m + 300.0
                dist_covered = 0.0
                prev_s = env._prev_s
                survived = True
                for _ in range(3000):
                    act = predict_env_fn(env, obs) if predict_env_fn is not None else predict_fn(obs)  # type: ignore[misc]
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

                corner_results.append(
                    {
                        "track": Path(tp).name,
                        "corner_idx": c_idx,
                        "s_corner": s_corner,
                        "lead_m": lead_m,
                        "vx0_kmh": vx0 * 3.6,
                        "survived": survived,
                        "dist_covered_m": dist_covered,
                    }
                )

        # 2. Full-lap start-line eval (up to 5 laps or eval_max_steps)
        obs, info = env.reset(options={"eval_mode": True})
        for _ in range(eval_max_steps):
            act = predict_env_fn(env, obs) if predict_env_fn is not None else predict_fn(obs)  # type: ignore[misc]
            obs, _, term, trunc, info = env.step(act)
            if info["lap_count"] >= 5 or term or trunc:
                break
        lap_results.append(
            {
                "track": Path(tp).name,
                "track_limit_mode": env.track_limit_mode,
                "laps": int(info["lap_count"]),
                "best_lap_s": info["best_lap_time"],
                "offtrack_count": int(info["offtrack_count"]),
                "strict_offtrack_count": int(info.get("strict_offtrack_count", info["offtrack_count"])),
            }
        )

    n_corners = len(corner_results)
    n_survived = sum(1 for r in corner_results if r["survived"])
    return {
        "corner_survival_rate": float(n_survived / n_corners) if n_corners else 0.0,
        "corner_survived": n_survived,
        "corner_total": n_corners,
        "corner_results": corner_results,
        "lap_results": lap_results,
    }


def main() -> None:
    import onnxruntime as ort

    parser = argparse.ArgumentParser(description="Run T4.4 fixed evaluation suite on an ONNX model.")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--tracks", type=str, default="tracks/Monza.csv,tracks/Silverstone.csv")
    parser.add_argument("--env-version", type=str, default="v2")
    parser.add_argument("--profile-scale", type=float, default=0.70)
    parser.add_argument("--steer-param", type=str, default="raw")
    parser.add_argument("--eval-max-steps", type=int, default=50_000)
    args = parser.parse_args()

    session = ort.InferenceSession(str(args.model), providers=["CPUExecutionProvider"])

    def _predict(obs: np.ndarray) -> np.ndarray:
        return session.run(["action"], {"obs": obs.reshape(1, -1).astype(np.float32)})[0][0]

    track_list = [t.strip() for t in args.tracks.split(",") if t.strip()]
    res = evaluate_policy_suite(
        _predict,
        track_list,
        env_kwargs={
            "env_version": args.env_version,
            "profile_scale": args.profile_scale,
            "steer_param": args.steer_param,
        },
        eval_max_steps=args.eval_max_steps,
    )
    print(
        f"Corner Survival: {res['corner_survived']}/{res['corner_total']} "
        f"({100.0 * res['corner_survival_rate']:.1f}%)"
    )
    for lr in res["lap_results"]:
        print(f"  {lr['track']}: laps={lr['laps']}, best_lap={lr['best_lap_s']}, offtracks={lr['offtrack_count']}")


if __name__ == "__main__":
    main()
