"""Phase 5a diagnostics: D1 (trouble spots & A4 Lesmo traces), D2 (A2/BC+SAC stalls), D4 (pilot curves)."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter1d
from stable_baselines3 import SAC

from sim.baseline_driver import BaselineDriver
from sim.env_single import F1SingleEnv
from sim.physics import F1CarParams, GRAVITY
from sim.speed_profile import _solve_corner_speeds, compute_profile_curvature, compute_speed_profile
from sim.track import Track, wrap_to_pi

FIGS_DIR = ROOT_DIR / "reports" / "figs"
FIGS_DIR.mkdir(parents=True, exist_ok=True)


def delta_lim_at_v(v: float, p: F1CarParams) -> float:
    a_y_max = p.mu * (GRAVITY + 0.5 * p.rho * (p.clf_a + p.clr_a) * (v * v) / p.mass)
    return float(min(p.delta_max, a_y_max * p.wheelbase / (max(v, 5.0) ** 2)))


def driven_path_curvature(x: np.ndarray, y: np.ndarray, smooth_sigma_steps: float = 4.0) -> np.ndarray:
    """Signed curvature from logged (x, y) trajectory, lightly smoothed to suppress dt=0.02 noise."""
    if len(x) < 10:
        return np.zeros_like(x)
    xs = gaussian_filter1d(x, sigma=smooth_sigma_steps, mode="nearest")
    ys = gaussian_filter1d(y, sigma=smooth_sigma_steps, mode="nearest")
    dx = np.gradient(xs)
    dy = np.gradient(ys)
    ddx = np.gradient(dx)
    ddy = np.gradient(dy)
    denom = np.maximum(np.hypot(dx, dy) ** 3, 1e-6)
    return (dx * ddy - dy * ddx) / denom


def run_baseline_trace(track_path: str, speed_scale: float, max_steps: int = 12_000) -> dict[str, Any]:
    """Run BaselineDriver through F1SingleEnv v2 (track_sigma=2.0) and record trajectory."""
    env = F1SingleEnv(
        track_path=track_path,
        env_version="v2",
        track_smooth_sigma_m=2.0,
        profile_smooth_sigma_m=6.0,
        profile_scale=speed_scale,
        profile_scale_sampling=False,
        steer_param="raw",
        max_steps=max_steps,
    )
    drv = BaselineDriver(
        env.track,
        car_params=env.params,
        speed_scale=speed_scale,
        safety_factor=0.9,
        profile_smooth_sigma_m=6.0,
        dt=env.physics.dt,
        use_speed_steer_clamp=True,
        use_traction_ellipse=True,
        use_brake_ellipse=True,
    )
    obs, _ = env.reset(options={"eval_mode": True})
    xs, ys, ss, vs, ds, k_raw_l, k_trk_l, pedals, deltas = [], [], [], [], [], [], [], [], []
    term_info = None
    for step in range(max_steps):
        st = env.physics.state
        proj = env._proj
        xs.append(st.x)
        ys.append(st.y)
        ss.append(proj.s)
        vs.append(st.vx)
        ds.append(proj.d_center)
        k_trk_l.append(proj.kappa)
        deltas.append(st.delta)
        act = drv.act(st.x, st.y, st.psi, st.vx, proj.s, r=st.r)
        pedals.append(float(act[1]))
        obs, _, term, trunc, info = env.step(act)
        if term or trunc:
            if term:
                term_info = {
                    "step": step,
                    "s_m": float(env._proj.s),
                    "v_ms": float(env.physics.state.vx),
                    "v_kmh": float(env.physics.state.vx * 3.6),
                    "d_center": float(env._proj.d_center),
                    "kappa_track": float(env._proj.kappa),
                }
            break
        if info["lap_count"] >= 1:
            break

    x_arr = np.array(xs, dtype=np.float64)
    y_arr = np.array(ys, dtype=np.float64)
    return {
        "x": x_arr,
        "y": y_arr,
        "s": np.array(ss, dtype=np.float64),
        "v": np.array(vs, dtype=np.float64),
        "d_center": np.array(ds, dtype=np.float64),
        "delta": np.array(deltas, dtype=np.float64),
        "pedal": np.array(pedals, dtype=np.float64),
        "kappa_driven": driven_path_curvature(x_arr, y_arr),
        "term_info": term_info,
        "params": env.params,
        "track": env.track,
    }


def window_mask(s_arr: np.ndarray, s_lo: float, s_hi: float) -> np.ndarray:
    return (s_arr >= s_lo) & (s_arr <= s_hi)


def run_d1() -> dict[str, Any]:
    print("=== D1: Failure-location diagnosis ===")
    monza_raw = Track(ROOT_DIR / "tracks" / "Monza.csv", smooth_sigma_m=None)
    monza_trk = Track(ROOT_DIR / "tracks" / "Monza.csv", smooth_sigma_m=2.0)
    silv_raw = Track(ROOT_DIR / "tracks" / "Silverstone.csv", smooth_sigma_m=None)
    silv_trk = Track(ROOT_DIR / "tracks" / "Silverstone.csv", smooth_sigma_m=2.0)
    params = F1CarParams()

    monza_prof = compute_speed_profile(monza_trk, params, profile_smooth_sigma_m=6.0, safety_factor=0.9)
    silv_prof = compute_speed_profile(silv_trk, params, profile_smooth_sigma_m=6.0, safety_factor=0.9)

    monza_07 = run_baseline_trace("tracks/Monza.csv", 0.70)
    monza_09 = run_baseline_trace("tracks/Monza.csv", 0.90)
    silv_07 = run_baseline_trace("tracks/Silverstone.csv", 0.70)
    silv_08 = run_baseline_trace("tracks/Silverstone.csv", 0.80)

    print("  Monza 0.9 term:", monza_09["term_info"])
    print("  Silverstone 0.8 term:", silv_08["term_info"])

    spots = [
        ("monza_lesmo", "Monza Lesmo (s=2450-2750 m)", monza_raw, monza_trk, monza_prof, monza_07, monza_09, "0.9", 2450.0, 2750.0),
        ("silverstone_628", "Silverstone s=480-780 m", silv_raw, silv_trk, silv_prof, silv_07, silv_08, "0.8", 480.0, 780.0),
        ("monza_t1_exit", "Monza T1 exit (s=808-1108 m)", monza_raw, monza_trk, monza_prof, monza_07, monza_09, "0.9", 808.0, 1108.0),
    ]

    spot_summaries: dict[str, Any] = {}
    for slug, title, t_raw, t_trk, prof, tr_ok, tr_fail, fail_lbl, s_lo, s_hi in spots:
        s_grid = t_trk.s_lut
        m = window_mask(s_grid, s_lo, s_hi)
        s_w = s_grid[m]
        k_raw_w = np.interp(s_w, t_raw.s_lut, t_raw.kappa_lut)
        k_trk_w = t_trk.kappa_lut[m]
        k_prof_w = prof.kappa_profile[m]
        v_prof_w = prof.v_profile[m]
        wl_w = t_trk.w_left_lut[m]
        wr_w = t_trk.w_right_lut[m]

        fig, axes = plt.subplots(3, 1, figsize=(11, 8.5), sharex=True)
        axes[0].plot(s_w, k_raw_w, label="kappa raw (sigma=None)", alpha=0.65, lw=1.2)
        axes[0].plot(s_w, k_trk_w, label="kappa track (sigma=2.0m)", lw=1.5)
        axes[0].plot(s_w, k_prof_w, label="kappa profile (sigma=6.0m)", lw=2.0)

        m_ok = window_mask(tr_ok["s"], s_lo, s_hi)
        if np.any(m_ok):
            axes[0].plot(tr_ok["s"][m_ok], tr_ok["kappa_driven"][m_ok], "--", label="driven 0.7", lw=1.3)
        m_fl = window_mask(tr_fail["s"], s_lo, s_hi)
        if np.any(m_fl):
            axes[0].plot(tr_fail["s"][m_fl], tr_fail["kappa_driven"][m_fl], ":", label=f"driven {fail_lbl}", lw=1.8)
        axes[0].axhline(0.0, color="gray", lw=0.6)
        axes[0].set_ylabel("kappa (1/m)")
        axes[0].set_title(title)
        axes[0].legend(loc="best", fontsize=8)
        axes[0].grid(True, alpha=0.3)

        axes[1].plot(s_w, v_prof_w * 3.6, label="v_profile (1.0, sf=0.9)", lw=1.8, color="tab:blue")
        if np.any(m_ok):
            axes[1].plot(tr_ok["s"][m_ok], tr_ok["v"][m_ok] * 3.6, label="v driven 0.7", lw=1.3, color="tab:green")
        if np.any(m_fl):
            axes[1].plot(tr_fail["s"][m_fl], tr_fail["v"][m_fl] * 3.6, label=f"v driven {fail_lbl}", lw=1.5, color="tab:red")
        axes[1].set_ylabel("Speed (km/h)")
        axes[1].legend(loc="best", fontsize=8)
        axes[1].grid(True, alpha=0.3)

        axes[2].plot(s_w, wl_w, label="w_left (m)", color="black", lw=1.2)
        axes[2].plot(s_w, -wr_w, label="-w_right (m)", color="black", ls="--", lw=1.2)
        if np.any(m_ok):
            axes[2].plot(tr_ok["s"][m_ok], tr_ok["d_center"][m_ok], label="d_center 0.7", color="tab:green", lw=1.2)
        if np.any(m_fl):
            axes[2].plot(tr_fail["s"][m_fl], tr_fail["d_center"][m_fl], label=f"d_center {fail_lbl}", color="tab:red", lw=1.4)
        axes[2].set_xlabel("Arc length s (m)")
        axes[2].set_ylabel("Lateral offset / width (m)")
        axes[2].legend(loc="best", fontsize=8)
        axes[2].grid(True, alpha=0.3)

        fig.tight_layout()
        fig_path = FIGS_DIR / f"d1_{slug}.png"
        fig.savefig(fig_path, dpi=140)
        plt.close(fig)

        # Peak |kappa| and implied speeds (unscaled sf=1.0 and sf=0.9)
        idx_raw_pk = int(np.argmax(np.abs(k_raw_w)))
        idx_prof_pk = int(np.argmax(np.abs(k_prof_w)))
        k_raw_pk = float(abs(k_raw_w[idx_raw_pk]))
        k_prof_pk = float(abs(k_prof_w[idx_prof_pk]))
        k_trk_pk = float(np.max(np.abs(k_trk_w)))
        k_drv_ok_pk = float(np.max(np.abs(tr_ok["kappa_driven"][m_ok]))) if np.any(m_ok) else 0.0
        k_drv_fl_pk = float(np.max(np.abs(tr_fail["kappa_driven"][m_fl]))) if np.any(m_fl) else 0.0

        spot_summaries[slug] = {
            "window_m": [s_lo, s_hi],
            "s_peak_raw": round(float(s_w[idx_raw_pk]), 1),
            "s_peak_prof": round(float(s_w[idx_prof_pk]), 1),
            "abs_kappa_raw_peak": round(k_raw_pk, 4),
            "abs_kappa_track2_peak": round(k_trk_pk, 4),
            "abs_kappa_prof6_peak": round(k_prof_pk, 4),
            "abs_kappa_driven_07_peak": round(k_drv_ok_pk, 4),
            "abs_kappa_driven_fail_peak": round(k_drv_fl_pk, 4),
            "v_max_raw_sf1_kmh": round(float(_solve_corner_speeds(np.array([k_raw_pk]), params, 1.0, 10.0)[0] * 3.6), 1),
            "v_max_prof6_sf1_kmh": round(float(_solve_corner_speeds(np.array([k_prof_pk]), params, 1.0, 10.0)[0] * 3.6), 1),
            "v_max_driven_fail_sf1_kmh": round(
                float(_solve_corner_speeds(np.array([max(k_drv_fl_pk, 1e-4)]), params, 1.0, 10.0)[0] * 3.6), 1
            ),
            "v_prof_min_in_window_kmh": round(float(np.min(v_prof_w) * 3.6), 1),
            "v_actual_fail_at_peak_kmh": round(
                float(tr_fail["v"][m_fl][np.argmax(np.abs(tr_fail["kappa_driven"][m_fl]))] * 3.6), 1
            )
            if np.any(m_fl)
            else None,
            "fig": str(fig_path.relative_to(ROOT_DIR)),
        }

    # Detailed evaluation at exact failure points of Monza 0.9 and Silverstone 0.8
    fail_points: dict[str, Any] = {}
    for label, tr, t_raw, prof, scale in [
        ("monza_0.9", monza_09, monza_raw, monza_prof, 0.9),
        ("silverstone_0.8", silv_08, silv_raw, silv_prof, 0.8),
    ]:
        ti = tr["term_info"]
        if ti is None:
            fail_points[label] = None
            continue
        s_f = ti["s_m"]
        # Use max |kappa| in the 40 m approach before termination as well as exact point
        m_app = (tr["s"] >= s_f - 40.0) & (tr["s"] <= s_f)
        k_prof_f = float(abs(np.interp(s_f, prof.s_lut, prof.kappa_profile)))
        k_raw_f = float(abs(np.interp(s_f, t_raw.s_lut, t_raw.kappa_lut)))
        k_drv_f = float(abs(tr["kappa_driven"][-1]))
        k_drv_app_pk = float(np.max(np.abs(tr["kappa_driven"][m_app]))) if np.any(m_app) else k_drv_f
        k_raw_app_pk = float(np.max(np.abs(np.interp(np.linspace(s_f - 40.0, s_f, 41), t_raw.s_lut, t_raw.kappa_lut))))
        k_prof_app_pk = float(np.max(np.abs(np.interp(np.linspace(s_f - 40.0, s_f, 41), prof.s_lut, prof.kappa_profile))))

        v_prof_f = float(np.interp(s_f, prof.s_lut, prof.v_profile))
        v_max_prof = float(_solve_corner_speeds(np.array([max(k_prof_app_pk, 1e-4)]), params, 1.0, 10.0)[0])
        v_max_raw = float(_solve_corner_speeds(np.array([max(k_raw_app_pk, 1e-4)]), params, 1.0, 10.0)[0])
        v_max_drv = float(_solve_corner_speeds(np.array([max(k_drv_app_pk, 1e-4)]), params, 1.0, 10.0)[0])

        fail_points[label] = {
            "s_fail_m": round(s_f, 1),
            "v_actual_kmh": round(ti["v_kmh"], 1),
            "v_profile_unscaled_kmh": round(v_prof_f * 3.6, 1),
            "v_profile_scaled_kmh": round(scale * v_prof_f * 3.6, 1),
            "d_center_m": round(ti["d_center"], 2),
            "kappa_prof_at_fail": round(k_prof_f, 4),
            "kappa_raw_at_fail": round(k_raw_f, 4),
            "kappa_driven_at_fail": round(k_drv_f, 4),
            "approach_40m_max_abs_kappa_prof": round(k_prof_app_pk, 4),
            "approach_40m_max_abs_kappa_raw": round(k_raw_app_pk, 4),
            "approach_40m_max_abs_kappa_driven": round(k_drv_app_pk, 4),
            "v_corner_prof_sf1_kmh": round(v_max_prof * 3.6, 1),
            "v_corner_raw_sf1_kmh": round(v_max_raw * 3.6, 1),
            "v_corner_driven_sf1_kmh": round(v_max_drv * 3.6, 1),
            "prof_overestimate_vs_raw_kmh": round((v_max_prof - v_max_raw) * 3.6, 1),
            "prof_overestimate_vs_driven_kmh": round((v_max_prof - v_max_drv) * 3.6, 1),
        }

    # A4 pilot: 10 Lesmo failures, log 3 s (150 steps) before each
    a4_lesmo_traces: list[dict[str, Any]] = []
    a4_path = ROOT_DIR / "checkpoints" / "pilot_A4" / "best" / "best_model.zip"
    if a4_path.exists():
        env_kw = {
            "env_version": "v2",
            "track_smooth_sigma_m": 2.0,
            "profile_smooth_sigma_m": 6.0,
            "profile_scale": 0.70,
            "steer_param": "speed_dependent",
            "reward_scale": 0.1,
            "overspeed_shaping_k": 0.1,
            "max_steps": 10_000,
        }
        env = F1SingleEnv(track_path="tracks/Monza.csv", **env_kw)
        model = SAC.load(str(a4_path), device="cpu")
        for ep in range(40):
            if len(a4_lesmo_traces) >= 10:
                break
            obs, _ = env.reset(seed=5000 + ep, options={"eval_mode": (ep == 0)})
            buf: list[dict[str, float]] = []
            while True:
                act, _ = model.predict(obs, deterministic=True)
                st = env.physics.state
                proj = env._proj
                v_prof_s = float(env._sample_profile(proj.s))
                dlim = delta_lim_at_v(st.vx, env.params)
                buf.append(
                    {
                        "s": float(proj.s),
                        "v_kmh": float(st.vx * 3.6),
                        "v_prof_s_kmh": float(v_prof_s * 3.6),
                        "v_ratio": float(st.vx / max(v_prof_s, 1e-3)),
                        "d_center": float(proj.d_center),
                        "delta_ratio": float(abs(st.delta) / max(dlim, 1e-6)),
                        "pedal": float(act[1]),
                    }
                )
                obs, _, term, trunc, _ = env.step(act)
                if term or trunc:
                    if term and 2450.0 <= env._proj.s <= 2750.0:
                        win = buf[-150:]
                        a4_lesmo_traces.append(
                            {
                                "ep": ep,
                                "s_fail_m": round(float(env._proj.s), 1),
                                "d_center_fail_m": round(float(env._proj.d_center), 2),
                                "v_fail_kmh": round(float(env.physics.state.vx * 3.6), 1),
                                "mean_v_ratio_3s": round(float(np.mean([w["v_ratio"] for w in win])), 3),
                                "max_v_ratio_3s": round(float(np.max([w["v_ratio"] for w in win])), 3),
                                "max_delta_ratio_3s": round(float(np.max([w["delta_ratio"] for w in win])), 3),
                                "mean_pedal_3s": round(float(np.mean([w["pedal"] for w in win])), 3),
                                "min_pedal_3s": round(float(np.min([w["pedal"] for w in win])), 3),
                                "max_d_center_abs_3s": round(float(np.max([abs(w["d_center"]) for w in win])), 2),
                                "t_start_s": round(float(win[0]["s"]), 1),
                                "v_start_kmh": round(float(win[0]["v_kmh"]), 1),
                                "v_prof_start_kmh": round(float(win[0]["v_prof_s_kmh"]), 1),
                            }
                        )
                    break

    return {
        "spot_summaries": spot_summaries,
        "fail_points": fail_points,
        "a4_lesmo_traces": a4_lesmo_traces,
    }


def run_d2() -> dict[str, Any]:
    print("=== D2: Stall diagnosis (A2 & BC+SAC) ===")
    out: dict[str, Any] = {}
    for name, rel_zip in [
        ("A2", "checkpoints/pilot_A2/best/best_model.zip"),
        ("BC_SAC", "checkpoints/pilot_BC_SAC/best/best_model.zip"),
    ]:
        zp = ROOT_DIR / rel_zip
        if not zp.exists():
            out[name] = []
            continue
        env_kw = {
            "env_version": "v2",
            "track_smooth_sigma_m": 2.0,
            "profile_smooth_sigma_m": 6.0,
            "profile_scale": 0.70,
            "steer_param": "raw",
            "reward_scale": 0.1,
            "overspeed_shaping_k": 0.1,
            "max_steps": 10_000,
        }
        env = F1SingleEnv(track_path="tracks/Monza.csv", **env_kw)
        model = SAC.load(str(zp), device="cpu")
        stalls: list[dict[str, Any]] = []
        for ep in range(30):
            if len(stalls) >= 5:
                break
            obs, _ = env.reset(seed=5000 + ep, options={"eval_mode": (ep == 0)})
            buf: list[dict[str, float]] = []
            while True:
                act, _ = model.predict(obs, deterministic=True)
                st = env.physics.state
                proj = env._proj
                hdg_err = float(wrap_to_pi(st.psi - proj.psi_track))
                buf.append(
                    {
                        "s": float(proj.s),
                        "v_kmh": float(st.vx * 3.6),
                        "pedal": float(act[1]),
                        "steer_cmd": float(act[0]),
                        "delta": float(st.delta),
                        "hdg_err": hdg_err,
                        "yaw_rate": float(st.r),
                        "d_center": float(proj.d_center),
                        "vx": float(st.vx),
                    }
                )
                obs, _, term, trunc, _ = env.step(act)
                if term or trunc:
                    center_off = (env._proj.d_center > env._proj.w_left + 0.5) or (
                        env._proj.d_center < -(env._proj.w_right + 0.5)
                    )
                    if term and not center_off and env._stall_steps > 100:
                        win = buf[-400:]  # last 8 s
                        early = win[: min(150, len(win))]
                        late = win[-min(150, len(win)) :]
                        # Classify: voluntary brake-to-stop vs spin/trapped
                        max_hdg = float(np.max([abs(w["hdg_err"]) for w in win]))
                        max_r = float(np.max([abs(w["yaw_rate"]) for w in win]))
                        mean_pedal_early = float(np.mean([w["pedal"] for w in early]))
                        mean_pedal_late = float(np.mean([w["pedal"] for w in late]))
                        frac_brake = float(np.mean([w["pedal"] < -0.1 for w in win]))
                        stalls.append(
                            {
                                "ep": ep,
                                "s_fail_m": round(float(env._proj.s), 1),
                                "d_center_fail_m": round(float(env._proj.d_center), 2),
                                "v_start_8s_kmh": round(float(win[0]["v_kmh"]), 1),
                                "v_end_kmh": round(float(win[-1]["v_kmh"]), 1),
                                "mean_pedal_first_3s": round(mean_pedal_early, 3),
                                "mean_pedal_last_3s": round(mean_pedal_late, 3),
                                "frac_braking_8s": round(frac_brake, 3),
                                "max_abs_steer_cmd_8s": round(float(np.max([abs(w["steer_cmd"]) for w in win])), 3),
                                "mean_abs_hdg_err_rad": round(float(np.mean([abs(w["hdg_err"]) for w in win])), 3),
                                "max_abs_hdg_err_rad": round(max_hdg, 3),
                                "max_abs_yaw_rate_rads": round(max_r, 3),
                                "d_center_range_m": [
                                    round(float(np.min([w["d_center"] for w in win])), 2),
                                    round(float(np.max([w["d_center"] for w in win])), 2),
                                ],
                                "frac_vx_near_zero": round(float(np.mean([w["vx"] < 1.0 for w in win])), 3),
                            }
                        )
                    break
        out[name] = stalls
    return out


def run_d4() -> dict[str, Any]:
    print("=== D4: Pilot curves summary ===")
    out: dict[str, Any] = {}
    for name in ("A2", "A4", "BC_SAC"):
        csv_p = ROOT_DIR / "reports" / f"pilot_{name}.csv"
        if not csv_p.exists():
            continue
        with csv_p.open("r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        parsed = [
            {
                "t": int(r["timesteps"]),
                "surv": float(r["corner_surv"]),
                "ret": float(r["mean_ep_rew"]) if r["mean_ep_rew"] else None,
                "ent": float(r["ent_coef"]) if r["ent_coef"] else None,
                "critic": float(r["critic_loss"]) if r["critic_loss"] else None,
            }
            for r in rows
        ]
        peak_surv = max(p["surv"] for p in parsed)
        first_peak = next(p["t"] for p in parsed if p["surv"] == peak_surv)
        first_80 = next((p["t"] for p in parsed if p["surv"] >= 0.80), None)
        first_85 = next((p["t"] for p in parsed if p["surv"] >= 0.85), None)
        after_80 = [p["surv"] for p in parsed if first_80 is not None and p["t"] >= first_80]
        out[name] = {
            "rows": len(parsed),
            "peak_surv": peak_surv,
            "first_peak_step": first_peak,
            "first_80_step": first_80,
            "first_85_step": first_85,
            "final_surv": parsed[-1]["surv"],
            "after_80_min": min(after_80) if after_80 else None,
            "after_80_max": max(after_80) if after_80 else None,
            "after_80_std": round(float(np.std(after_80)), 4) if after_80 else None,
            "has_speed_ratio_logged": "speed_ratio" in (rows[0].keys() if rows else []),
        }
    return out


def main() -> None:
    d1 = run_d1()
    d2 = run_d2()
    d4 = run_d4()
    summary = {"D1": d1, "D2": d2, "D4": d4}
    out_p = ROOT_DIR / "reports" / "phase5a_diagnostics.json"
    out_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved diagnostics to {out_p}")


if __name__ == "__main__":
    main()
