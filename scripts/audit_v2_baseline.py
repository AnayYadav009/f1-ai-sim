"""T4.7: Audit BaselineDriver through F1SingleEnv v2 (5 laps, 52-feature stats, eval_suite)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np

from sim.baseline_driver import BaselineDriver
from sim.env_single import F1SingleEnv
from training.eval_suite import evaluate_policy_suite


def audit_5_laps_v2(track_path: Path, scale: float = 0.70) -> tuple[dict, np.ndarray, list[str]]:
    env = F1SingleEnv(
        track_path=track_path,
        env_version="v2",
        profile_scale=scale,
        max_steps=100_000,
    )
    obs, info = env.reset(options={"eval_mode": True})
    drv = BaselineDriver(
        env.track,
        car_params=env.params,
        speed_scale=scale,
        safety_factor=0.9,
        profile_smooth_sigma_m=6.0,
        dt=env.physics.dt,
    )
    obs_list = [obs.copy()]
    lap_times: list[float] = []
    completed = 0
    while completed < 5:
        st = env.physics.state
        proj = env._proj
        act = drv.act(st.x, st.y, st.psi, st.vx, proj.s, r=st.r)
        obs, _, term, trunc, info = env.step(act)
        obs_list.append(obs.copy())
        if info["lap_count"] > completed:
            completed = info["lap_count"]
            if info["last_lap_time"] is not None:
                lap_times.append(float(info["last_lap_time"]))
        if term or trunc:
            raise RuntimeError(f"Baseline terminated early on {track_path.name} at step {env._step_count}")

    obs_arr = np.vstack(obs_list)
    names = env.get_obs_schema()["names"]
    summary = {
        "track": track_path.name,
        "laps": completed,
        "best_lap_s": min(lap_times),
        "mean_lap_s": float(np.mean(lap_times)),
        "offtrack_count": int(info["offtrack_count"]),
    }
    return summary, obs_arr, names


def main() -> None:
    tracks = [Path("tracks/Monza.csv"), Path("tracks/Silverstone.csv")]
    all_obs = []
    names = []
    for tp in tracks:
        summary, obs_arr, names = audit_5_laps_v2(tp, scale=0.70)
        all_obs.append(obs_arr)
        print(
            f"{summary['track']}: laps={summary['laps']}, best={summary['best_lap_s']:.2f}s, "
            f"mean={summary['mean_lap_s']:.2f}s, offtracks={summary['offtrack_count']}"
        )

    combined = np.vstack(all_obs)
    print(f"\n=== 52-Feature Stats (Combined Monza + Silverstone, {len(combined)} steps) ===")
    print(f"{'Idx':>3} | {'Name':<20} | {'Min':>7} | {'Max':>7} | {'Mean':>7} | {'Clip%':>6} | {'Flag'}")
    print("-" * 74)
    for i, name in enumerate(names):
        col = combined[:, i]
        cmin, cmax, cmean, cstd = float(np.min(col)), float(np.max(col)), float(np.mean(col)), float(np.std(col))
        # Features in [0, 1] clip at 0 or 1; features in [-1, 1] clip at +-1
        if name.startswith("w_") or name.startswith("lidar_") or name == "brake_dist_norm":
            frac_clip = float(np.mean(col >= 0.9999))
        else:
            frac_clip = float(np.mean(np.abs(col) >= 0.9999))
        flags = []
        if frac_clip > 0.02:
            flags.append(f"CLIP>{2}%")
        if cstd < 1e-6:
            flags.append("CONST")
        flag_str = ",".join(flags)
        print(f"{i:3d} | {name:<20} | {cmin:+7.3f} | {cmax:+7.3f} | {cmean:+7.3f} | {100*frac_clip:5.1f}% | {flag_str}")

    # Run BaselineDriver as policy through eval_suite at profile_scale=0.70
    print("\n=== T4.7 eval_suite.py with BaselineDriver (profile_scale=0.70) ===")
    for tp in tracks:
        drivers: dict[int, BaselineDriver] = {}

        def _predict_baseline(env_obj: F1SingleEnv, _obs: np.ndarray) -> np.ndarray:
            key = id(env_obj.track)
            if key not in drivers:
                drivers[key] = BaselineDriver(
                    env_obj.track,
                    car_params=env_obj.params,
                    speed_scale=0.70,
                    safety_factor=0.9,
                    profile_smooth_sigma_m=6.0,
                    dt=env_obj.physics.dt,
                )
            st = env_obj.physics.state
            proj = env_obj._proj
            return drivers[key].act(st.x, st.y, st.psi, st.vx, proj.s, r=st.r)

        res = evaluate_policy_suite(
            None,
            [tp],
            env_kwargs={"env_version": "v2", "profile_scale": 0.70},
            eval_max_steps=50_000,
            predict_env_fn=_predict_baseline,
        )
        print(
            f"{tp.name}: corner_survival={res['corner_survived']}/{res['corner_total']} "
            f"({100*res['corner_survival_rate']:.1f}%), laps={res['lap_results'][0]['laps']}, "
            f"offtracks={res['lap_results'][0]['offtrack_count']}"
        )
        for cr in res["corner_results"]:
            if not cr["survived"]:
                print(
                    f"  FAIL corner_idx={cr['corner_idx']} s_corner={cr['s_corner']:.1f}m "
                    f"lead={cr['lead_m']:.0f}m vx0={cr['vx0_kmh']:.1f}km/h dist={cr['dist_covered_m']:.1f}m"
                )


if __name__ == "__main__":
    main()
