"""Run BaselineDriver through F1SingleEnv (eval_mode=True) across speed-scale sweep."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np

from sim.baseline_driver import BaselineDriver
from sim.env_single import F1SingleEnv


def run_single_eval(
    track_path: Path,
    speed_scale: float,
    laps: int = 5,
    track_smooth_sigma_m: float = 2.0,
    profile_smooth_sigma_m: float = 6.0,
    delta_max_override: float | None = None,
    use_speed_steer_clamp: bool = False,
    use_stanley_damping: bool = False,
    use_traction_ellipse: bool = False,
    use_brake_ellipse: bool = False,
) -> dict:
    """Run BaselineDriver for `laps` laps on `track_path` and collect detailed telemetry."""
    env = F1SingleEnv(
        track_path=track_path,
        max_steps=100_000,
        track_smooth_sigma_m=track_smooth_sigma_m,
    )
    if delta_max_override is not None:
        from dataclasses import replace

        env.params = replace(env.params, delta_max=float(delta_max_override))
        env.physics.params = env.params

    obs, info = env.reset(options={"eval_mode": True})
    driver = BaselineDriver(
        env.track,
        car_params=env.params,
        speed_scale=speed_scale,
        safety_factor=0.9,
        profile_smooth_sigma_m=profile_smooth_sigma_m,
        dt=env.physics.dt,
        use_speed_steer_clamp=use_speed_steer_clamp,
        use_stanley_damping=use_stanley_damping,
        use_traction_ellipse=use_traction_ellipse,
        use_brake_ellipse=use_brake_ellipse,
    )

    lap_times: list[float] = []
    completed_laps = 0
    max_abs_d = 0.0
    max_delta_ratio = 0.0
    t1_max_delta_ratio = 0.0
    p_limit_steps = 0
    failure: dict | None = None

    while completed_laps < laps:
        st = env.physics.state
        proj = env._proj
        assert proj is not None
        action = driver.act(st.x, st.y, st.psi, st.vx, proj.s, r=st.r)
        obs, _, terminated, truncated, info = env.step(action)

        st = env.physics.state
        proj = env._proj
        if (proj.d_center + 0.9 > proj.w_left) or (-proj.d_center + 0.9 > proj.w_right):
            p_limit_steps += 1
        max_abs_d = max(max_abs_d, abs(proj.d_center))
        delta_ratio = abs(st.delta) / env.params.delta_max
        max_delta_ratio = max(max_delta_ratio, delta_ratio)
        if 880.0 <= proj.s <= 1020.0:
            t1_max_delta_ratio = max(t1_max_delta_ratio, delta_ratio)

        if info["lap_count"] > completed_laps:
            completed_laps = info["lap_count"]
            if info["last_lap_time"] is not None:
                lap_times.append(float(info["last_lap_time"]))

        if terminated or truncated:
            failure = {
                "reason": "terminated" if terminated else "truncated",
                "step": env._step_count,
                "lap": completed_laps + 1,
                "s_m": float(proj.s),
                "speed_kmh": float(st.vx * 3.6),
                "profile_speed_kmh": float(driver.sample_profile_speed(proj.s) * 3.6),
                "d_center_m": float(proj.d_center),
                "w_left_m": float(proj.w_left),
                "w_right_m": float(proj.w_right),
                "kappa": float(proj.kappa),
                "cmd_steer_rad": float(driver.last_delta_target),
                "achieved_delta_rad": float(st.delta),
                "delta_ratio": float(delta_ratio),
                "pedal_cmd": float(action[1]),
            }
            break

    return {
        "track": track_path.name,
        "speed_scale": speed_scale,
        "completed_laps": completed_laps,
        "clean_5_laps": completed_laps >= laps and info["offtrack_count"] == 0 and failure is None,
        "lap_times": lap_times,
        "best_lap_s": min(lap_times) if lap_times else None,
        "max_abs_d_m": max_abs_d,
        "offtrack_count": int(info["offtrack_count"]),
        "p_limit_steps": p_limit_steps,
        "max_delta_ratio": max_delta_ratio,
        "t1_max_delta_ratio": t1_max_delta_ratio,
        "failure": failure,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run BaselineDriver speed-scale sweep.")
    parser.add_argument("--laps", type=int, default=5)
    parser.add_argument("--scales", type=str, default="0.6,0.7,0.8,0.9,1.0")
    parser.add_argument("--track-smooth-sigma", type=float, default=2.0)
    parser.add_argument("--profile-smooth-sigma", type=float, default=6.0)
    parser.add_argument("--delta-max", type=float, default=None)
    parser.add_argument("--speed-steer-clamp", action="store_true")
    parser.add_argument("--stanley-damping", action="store_true")
    parser.add_argument("--traction-ellipse", action="store_true")
    parser.add_argument("--brake-ellipse", action="store_true")
    args = parser.parse_args()

    scales = [float(s.strip()) for s in args.scales.split(",") if s.strip()]
    tracks = [Path("tracks/Monza.csv"), Path("tracks/Silverstone.csv")]

    for trk in tracks:
        print(f"\n=== Baseline Sweep: {trk.name} (track_sigma={args.track_smooth_sigma}, profile_sigma={args.profile_smooth_sigma}) ===")
        print(
            f"{'Scale':>5} | {'Laps':>4} | {'OffTrk':>6} | {'Best Lap':>9} | {'Max|d|':>7} | {'Max|d|/dm':>9} | {'T1|d|/dm':>8} | {'Status'}"
        )
        print("-" * 88)
        for sc in scales:
            res = run_single_eval(
                trk,
                speed_scale=sc,
                laps=args.laps,
                track_smooth_sigma_m=args.track_smooth_sigma,
                profile_smooth_sigma_m=args.profile_smooth_sigma,
                delta_max_override=args.delta_max,
                use_speed_steer_clamp=args.speed_steer_clamp,
                use_stanley_damping=args.stanley_damping,
                use_traction_ellipse=args.traction_ellipse,
                use_brake_ellipse=args.brake_ellipse,
            )
            best_str = f"{res['best_lap_s']:.2f}s" if res["best_lap_s"] is not None else "N/A"
            status = "PASS (5 clean)" if res["clean_5_laps"] else ("DONE (offtracks)" if res["failure"] is None else "CRASH")
            print(
                f"{sc:5.2f} | {res['completed_laps']:4d} | {res['offtrack_count']:6d} | {best_str:>9} | "
                f"{res['max_abs_d_m']:6.2f}m | {res['max_delta_ratio']:9.3f} | {res['t1_max_delta_ratio']:8.3f} | {status}"
            )
            if res["failure"] is not None:
                f = res["failure"]
                print(
                    f"      FAIL @ lap {f['lap']} step {f['step']}: s={f['s_m']:.1f}m, "
                    f"v={f['speed_kmh']:.1f} (prof={f['profile_speed_kmh']:.1f}) km/h, "
                    f"d={f['d_center_m']:.2f}m (wL={f['w_left_m']:.2f}, wR={f['w_right_m']:.2f}), "
                    f"k={f['kappa']:.4f}, cmd_steer={f['cmd_steer_rad']:.3f}, "
                    f"delta={f['achieved_delta_rad']:.3f} (|d|/dm={f['delta_ratio']:.3f}), pedal={f['pedal_cmd']:.3f}"
                )


if __name__ == "__main__":
    main()
