"""T5.0: Collect DART-style BaselineDriver demonstrations in v2 observation schema."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np

from sim.baseline_driver import BaselineDriver
from sim.env_single import F1SingleEnv
from sim.physics import GRAVITY


def collect_demos(
    track_path: Path,
    out_npz: Path,
    target_samples: int = 300_000,
    scales: tuple[float, ...] = (0.5, 0.6, 0.7),
    noise_std_steer: float = 0.05,
    noise_std_pedal: float = 0.08,
    seed: int = 42,
    episode_len: int = 4000,
    steer_param: str = "raw",
    env_version: str = "v2",
    profile_curv_mode: str = "sigma6",
    track_limit_mode: str = "strict_car",
) -> Path:
    rng = np.random.default_rng(seed)
    env = F1SingleEnv(
        track_path=track_path,
        env_version=env_version,
        profile_scale=max(scales),
        profile_scale_sampling=False,
        profile_curv_mode=profile_curv_mode,
        steer_param=steer_param,
        max_steps=episode_len,
        track_limit_mode=track_limit_mode,
    )
    obs_dim = int(env.observation_space.shape[0])
    act_dim = int(env.action_space.shape[0])

    obs_buf = np.empty((target_samples, obs_dim), dtype=np.float32)
    next_obs_buf = np.empty((target_samples, obs_dim), dtype=np.float32)
    act_buf = np.empty((target_samples, act_dim), dtype=np.float32)
    rew_buf = np.empty((target_samples,), dtype=np.float32)
    done_buf = np.empty((target_samples,), dtype=np.bool_)
    ep_buf = np.empty((target_samples,), dtype=np.int32)
    scale_buf = np.empty((target_samples,), dtype=np.float32)

    drivers = {
        sc: BaselineDriver(
            env.track,
            car_params=env.params,
            speed_scale=sc,
            safety_factor=0.9,
            profile_smooth_sigma_m=6.0,
            dt=env.physics.dt,
        )
        for sc in scales
    }

    idx = 0
    ep_id = 0
    steer_clipped_count = 0
    while idx < target_samples:
        sc = float(scales[ep_id % len(scales)])
        drv = drivers[sc]
        drv.reset()
        env.set_profile_scale_cap(sc)
        env._episode_profile_scale = sc

        # Random perturbation spawn along track: offset +-1.5 m (within walls), heading +-0.1 rad
        s0 = float(rng.uniform(0.0, env.track.length))
        cx, cy, psi_track, wl0, wr0, _ = env.track.eval_centerline(s0)
        d0 = float(np.clip(rng.uniform(-1.5, 1.5), -0.8 * wr0, 0.8 * wl0))
        d_psi0 = float(rng.uniform(-0.1, 0.1))
        nx, ny = -np.sin(psi_track), np.cos(psi_track)
        x0, y0 = cx + d0 * nx, cy + d0 * ny
        psi0 = psi_track + d_psi0
        vx0 = float(rng.uniform(0.75, 1.05) * env._sample_profile(s0))

        env.reset(seed=seed + ep_id)
        env._episode_profile_scale = sc
        env.physics.reset(x0, y0, psi0, vx=vx0, vy=0.0, r=0.0)
        env._proj = env.track.project(x0, y0, s_prev=None)
        env._prev_s = env._proj.s
        obs = env._get_obs(env._proj)

        for _ in range(episode_len):
            if idx >= target_samples:
                break
            st = env.physics.state
            proj = env._proj
            clean_act_raw = drv.act(st.x, st.y, st.psi, st.vx, proj.s, r=st.r)
            if steer_param == "speed_dependent":
                p = env.params
                vx_now = st.vx
                a_y_max = p.mu * (GRAVITY + 0.5 * p.rho * (p.clf_a + p.clr_a) * (vx_now * vx_now) / p.mass)
                delta_lim = min(p.delta_max, a_y_max * p.wheelbase / (max(vx_now, 5.0) ** 2))
                delta_cmd = float(clean_act_raw[0]) * p.delta_max
                steer_unclipped = delta_cmd / max(delta_lim, 1e-6)
                if abs(steer_unclipped) > 1.0:
                    steer_clipped_count += 1
                clean_act = np.array(
                    [float(np.clip(steer_unclipped, -1.0, 1.0)), float(clean_act_raw[1])],
                    dtype=np.float32,
                )
            else:
                clean_act = clean_act_raw.astype(np.float32)

            noisy_act = clean_act + np.array(
                [rng.normal(0.0, noise_std_steer), rng.normal(0.0, noise_std_pedal)],
                dtype=np.float32,
            )
            noisy_act = np.clip(noisy_act, -1.0, 1.0).astype(np.float32)

            next_obs, reward, term, trunc, _ = env.step(noisy_act)
            obs_buf[idx] = obs
            next_obs_buf[idx] = next_obs
            act_buf[idx] = clean_act  # DART: record CLEAN action as label
            rew_buf[idx] = float(reward)
            done_buf[idx] = bool(term)
            ep_buf[idx] = ep_id
            scale_buf[idx] = sc
            idx += 1
            obs = next_obs
            if term or trunc:
                break
        ep_id += 1

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        obs=obs_buf,
        next_obs=next_obs_buf,
        action=act_buf,
        reward=rew_buf,
        done=done_buf,
        episode_id=ep_buf,
        profile_scale=scale_buf,
        track_limit_mode=np.array(track_limit_mode),
    )

    steer_clipped_frac = float(steer_clipped_count / max(target_samples, 1))
    schema_path = out_npz.with_name(out_npz.stem + "_schema.json")
    schema = env.get_obs_schema()
    schema["dataset"] = {
        "track": track_path.name,
        "track_limit_mode": track_limit_mode,
        "samples": int(target_samples),
        "episodes": int(ep_id),
        "scales": list(scales),
        "steer_param": steer_param,
        "action_space_mapping": (
            "action[0] = clip(delta_cmd / delta_lim(v), -1, 1) where "
            "delta_lim(v) = min(delta_max, a_y_max(v) * L / max(v, 5)^2); action[1] = pedal in [-1, 1]"
            if steer_param == "speed_dependent"
            else "action[0] = clip(delta_cmd / delta_max, -1, 1); action[1] = pedal in [-1, 1]"
        ),
        "steer_label_clipped_count": int(steer_clipped_count),
        "steer_label_clipped_frac": round(steer_clipped_frac, 6),
        "dart_noise_std_steer": noise_std_steer,
        "dart_noise_std_pedal": noise_std_pedal,
        "spawn_offset_m": 1.5,
        "spawn_heading_rad": 0.1,
    }
    schema_path.write_text(json.dumps(schema, indent=2) + "\n", encoding="utf-8")
    print(
        f"Saved {target_samples} demos ({ep_id} episodes, steer_param={steer_param}, "
        f"steer_clipped={100.0 * steer_clipped_frac:.4f}%) to {out_npz} and {schema_path}"
    )
    return out_npz


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect DART-style baseline demonstrations.")
    parser.add_argument("--track", type=Path, default=Path("tracks/Monza.csv"))
    parser.add_argument("--out", type=Path, default=Path("data/demos_monza_v2.npz"))
    parser.add_argument("--samples", type=int, default=300_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steer-param", type=str, default="raw", choices=["raw", "speed_dependent"])
    parser.add_argument("--env-version", type=str, default="v2", choices=["v2", "v2.1", "v2.2"])
    parser.add_argument("--profile-curv-mode", type=str, default="sigma6", choices=["sigma6", "local_max", "steer_clip"])
    parser.add_argument(
        "--track-limit-mode",
        type=str,
        default="strict_car",
        choices=["strict_car", "center", "f1_four_wheels"],
    )
    args = parser.parse_args()
    collect_demos(
        args.track,
        args.out,
        target_samples=args.samples,
        seed=args.seed,
        steer_param=args.steer_param,
        env_version=args.env_version,
        profile_curv_mode=args.profile_curv_mode,
        track_limit_mode=args.track_limit_mode,
    )


if __name__ == "__main__":
    main()
