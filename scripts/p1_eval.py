"""P1 evaluation: compare profile_curv_mode ('sigma6', 'local_max', 'steer_clip') on Monza & Silverstone."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np

from sim.baseline_driver import BaselineDriver
from sim.env_single import F1SingleEnv
from sim.physics import F1CarParams
from sim.speed_profile import _solve_corner_speeds, compute_speed_profile, longest_braking_zone
from sim.track import Track
from training.eval_suite import evaluate_policy_suite

MODES = ("sigma6", "local_max", "steer_clip")
SCALES = (0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00)
TRACKS = (Path("tracks/Monza.csv"), Path("tracks/Silverstone.csv"))
D1_SPOTS = {
    "Monza.csv": [("Monza_Lesmo", 2591.7), ("Monza_T1_exit", 958.0)],
    "Silverstone.csv": [("Silverstone_628", 627.6)],
}


def _sample_lut(lut: np.ndarray, track: Track, s_m: float) -> float:
    s_mod = float(s_m % track.length)
    f_idx = s_mod / track.ds_lut
    i0 = int(np.floor(f_idx)) % len(lut)
    i1 = (i0 + 1) % len(lut)
    frac = f_idx - np.floor(f_idx)
    return float((1.0 - frac) * lut[i0] + frac * lut[i1])


def _driven_corner_speeds(track_path: Path, spots: list[tuple[str, float]]) -> dict[str, float]:
    """Run BaselineDriver at scale 0.70 to measure driven-path curvature & corner speed at D1 spots."""
    env = F1SingleEnv(
        track_path=track_path,
        max_steps=30_000,
        env_version="v2",
        track_smooth_sigma_m=2.0,
        profile_smooth_sigma_m=6.0,
        profile_scale=0.70,
        profile_scale_sampling=False,
    )
    driver = BaselineDriver(
        env.track,
        env.params,
        speed_scale=0.70,
        safety_factor=0.9,
        profile_smooth_sigma_m=6.0,
    )
    env.reset(options={"eval_mode": True})
    driver.reset()
    xs, ys, ss = [], [], []
    for _ in range(30_000):
        st = env.physics.state
        xs.append(st.x)
        ys.append(st.y)
        ss.append(env._proj.s)
        act = driver.act(st.x, st.y, st.psi, st.vx, env._proj.s, r=st.r)
        _, _, term, trunc, info = env.step(act)
        if info["lap_count"] >= 1 or term or trunc:
            break

    from scipy.ndimage import gaussian_filter1d

    x = gaussian_filter1d(np.asarray(xs, dtype=np.float64), sigma=2.0)
    y = gaussian_filter1d(np.asarray(ys, dtype=np.float64), sigma=2.0)
    s_arr = np.asarray(ss, dtype=np.float64)
    dx = np.gradient(x)
    dy = np.gradient(y)
    ddx = np.gradient(dx)
    ddy = np.gradient(dy)
    denom = np.maximum(np.hypot(dx, dy) ** 3, 1e-6)
    k_drv = np.abs(dx * ddy - dy * ddx) / denom

    out: dict[str, float] = {}
    for label, s_target in spots:
        mask = np.abs(s_arr - s_target) <= 10.0
        k_peak = float(np.max(k_drv[mask])) if np.any(mask) else float(k_drv[int(np.argmin(np.abs(s_arr - s_target)))])
        v_drv = float(_solve_corner_speeds(np.array([k_peak]), env.params, safety_factor=1.0, min_speed_ms=10.0)[0])
        out[label] = round(v_drv * 3.6, 2)
    return out


def _run_baseline_5laps(track_path: Path, mode: str, scale: float) -> dict[str, Any]:
    env = F1SingleEnv(
        track_path=track_path,
        max_steps=60_000,
        env_version="v2.1",
        track_smooth_sigma_m=2.0,
        profile_smooth_sigma_m=6.0,
        profile_scale=scale,
        profile_scale_sampling=False,
        profile_curv_mode=mode,
    )
    driver = BaselineDriver(
        env.track,
        env.params,
        speed_scale=scale,
        safety_factor=0.9,
        profile_smooth_sigma_m=6.0,
        profile_curv_mode=mode,
    )
    env.reset(options={"eval_mode": True})
    driver.reset()
    term_flag = False
    for _ in range(60_000):
        st = env.physics.state
        act = driver.act(st.x, st.y, st.psi, st.vx, env._proj.s, r=st.r)
        _, _, term, trunc, info = env.step(act)
        if info["lap_count"] >= 5:
            break
        if term or trunc:
            term_flag = True
            break
    return {
        "scale": scale,
        "laps": int(info["lap_count"]),
        "clean_5_laps": bool(info["lap_count"] >= 5 and not term_flag),
        "best_lap_s": round(float(info["best_lap_time"]), 2) if info["best_lap_time"] is not None else None,
        "wheel_edge": int(info["offtrack_count"]),
    }


def _feature_saturation_audit(track_path: Path, mode: str) -> dict[str, Any]:
    env = F1SingleEnv(
        track_path=track_path,
        max_steps=60_000,
        env_version="v2.1",
        track_smooth_sigma_m=2.0,
        profile_smooth_sigma_m=6.0,
        profile_scale=0.70,
        profile_scale_sampling=False,
        profile_curv_mode=mode,
    )
    driver = BaselineDriver(
        env.track,
        env.params,
        speed_scale=0.70,
        safety_factor=0.9,
        profile_smooth_sigma_m=6.0,
        profile_curv_mode=mode,
    )
    obs, _ = env.reset(options={"eval_mode": True})
    driver.reset()
    obs_list = [obs]
    for _ in range(60_000):
        st = env.physics.state
        act = driver.act(st.x, st.y, st.psi, st.vx, env._proj.s, r=st.r)
        obs, _, term, trunc, info = env.step(act)
        obs_list.append(obs)
        if info["lap_count"] >= 5 or term or trunc:
            break
    arr = np.asarray(obs_list, dtype=np.float64)
    names = env.get_obs_schema()["names"]
    flagged_clipped = []
    flagged_constant = []
    for i, name in enumerate(names):
        col = arr[:, i]
        clip_frac = float(np.mean(np.abs(col) >= 0.999))
        std_val = float(np.std(col))
        if clip_frac > 0.02:
            flagged_clipped.append({"idx": i, "name": name, "clip_frac": round(clip_frac, 4)})
        if std_val < 1e-6:
            flagged_constant.append({"idx": i, "name": name, "val": round(float(col[0]), 4)})
    return {
        "n_steps": int(len(arr)),
        "laps": int(info["lap_count"]),
        "flagged_clipped_gt_2pct": flagged_clipped,
        "flagged_constant": flagged_constant,
    }


def main() -> None:
    params = F1CarParams()
    results: dict[str, Any] = {"modes": {}}

    driven_speeds: dict[str, dict[str, float]] = {}
    for tp in TRACKS:
        driven_speeds[tp.name] = _driven_corner_speeds(tp, D1_SPOTS[tp.name])
    results["driven_corner_speeds_kmh"] = driven_speeds

    for mode in MODES:
        mode_res: dict[str, Any] = {}
        for tp in TRACKS:
            track = Track(tp, smooth_sigma_m=2.0)
            prof = compute_speed_profile(
                track,
                params,
                safety_factor=0.9,
                profile_smooth_sigma_m=6.0,
                use_ellipse=True,
                profile_curv_mode=mode,
            )
            lbz = longest_braking_zone(prof, ds=track.ds_lut)
            max_kin_steer = float(np.max(np.arctan(params.wheelbase * np.abs(prof.kappa_profile))))
            kin_ratio = max_kin_steer / params.delta_max

            spot_eval: dict[str, Any] = {}
            for label, s_m in D1_SPOTS[tp.name]:
                v_prof_ms = _sample_lut(prof.v_profile, track, s_m)
                v_corn_ms = _sample_lut(prof.v_corner, track, s_m)
                k_prof = abs(_sample_lut(prof.kappa_profile, track, s_m))
                v_prof_unscaled = float(
                    _solve_corner_speeds(np.array([k_prof]), params, safety_factor=1.0, min_speed_ms=10.0)[0]
                )
                v_drv_kmh = driven_speeds[tp.name][label]
                spot_eval[label] = {
                    "s_m": s_m,
                    "v_prof_unscaled_kmh": round(v_prof_unscaled * 3.6, 2),
                    "v_prof_09_kmh": round(v_prof_ms * 3.6, 2),
                    "v_driven_kmh": v_drv_kmh,
                    "overestimate_vs_driven_kmh": round(v_prof_unscaled * 3.6 - v_drv_kmh, 2),
                }

            sweep = []
            max_clean_scale = 0.0
            for sc in SCALES:
                r = _run_baseline_5laps(tp, mode, sc)
                sweep.append(r)
                if r["clean_5_laps"]:
                    max_clean_scale = sc

            mode_res[tp.name] = {
                "lap_time_est_s": round(prof.lap_time_s, 2),
                "max_kin_steer_rad": round(max_kin_steer, 4),
                "max_kin_steer_ratio_to_delta_max": round(kin_ratio, 4),
                "passes_t1_feasibility_095": bool(kin_ratio <= 0.95),
                "longest_braking_zone": lbz,
                "d1_spots": spot_eval,
                "max_clean_scale": max_clean_scale,
                "sweep": sweep,
            }
            print(
                f"[{mode}] {tp.name}: est={prof.lap_time_s:.2f}s | kin_ratio={kin_ratio:.3f} | "
                f"max_clean={max_clean_scale:.2f} | spots={spot_eval}",
                flush=True,
            )
        results["modes"][mode] = mode_res

    # Pick best mode (maximizes min(max_clean_scale across tracks), tie-break by feasibility & overestimate)
    best_mode = max(
        MODES,
        key=lambda m: (
            min(results["modes"][m]["Monza.csv"]["max_clean_scale"], results["modes"][m]["Silverstone.csv"]["max_clean_scale"]),
            1 if (results["modes"][m]["Monza.csv"]["passes_t1_feasibility_095"] and results["modes"][m]["Silverstone.csv"]["passes_t1_feasibility_095"]) else 0,
        ),
    )
    results["best_mode"] = best_mode

    # Repeat eval_suite and 52-feature saturation audit under v2.1 for best_mode
    def _baseline_env_predict(env: F1SingleEnv, _obs: np.ndarray) -> np.ndarray:
        if getattr(env, "_p1_driver", None) is None or env._p1_track_name != env.track_path.name:
            env._p1_driver = BaselineDriver(  # type: ignore[attr-defined]
                env.track,
                env.params,
                speed_scale=0.70,
                safety_factor=0.9,
                profile_smooth_sigma_m=6.0,
                profile_curv_mode=best_mode,
            )
            env._p1_track_name = env.track_path.name  # type: ignore[attr-defined]
        if env._step_count == 0:
            env._p1_driver.reset()  # type: ignore[attr-defined]
        st = env.physics.state
        return env._p1_driver.act(st.x, st.y, st.psi, st.vx, env._proj.s, r=st.r)  # type: ignore[attr-defined]

    suite_res = evaluate_policy_suite(
        predict_fn=None,
        track_paths=list(TRACKS),
        env_kwargs={
            "env_version": "v2.1",
            "track_smooth_sigma_m": 2.0,
            "profile_smooth_sigma_m": 6.0,
            "profile_scale": 0.70,
            "profile_scale_sampling": False,
            "profile_curv_mode": best_mode,
        },
        predict_env_fn=_baseline_env_predict,
    )
    sat_res = {tp.name: _feature_saturation_audit(tp, best_mode) for tp in TRACKS}
    results["v2_1_best_mode_audit"] = {
        "mode": best_mode,
        "eval_suite_pass_rate": suite_res["corner_survival_rate"],
        "eval_suite_survived": suite_res["corner_survived"],
        "eval_suite_total": suite_res["corner_total"],
        "saturation": sat_res,
    }

    out_path = Path("reports/p1_results.json")
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved {out_path}. Best mode: {best_mode}")


if __name__ == "__main__":
    main()
