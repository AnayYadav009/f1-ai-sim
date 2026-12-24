"""Autonomous ONNX policy replay, lap timer, and headless benchmark CLI."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import onnxruntime as ort
import pygame

from scripts.manual_drive import F1PygameRenderer
from sim.env_single import F1SingleEnv, assert_obs_schema_matches


def run_eval(
    model_path: Path,
    track_path: Path,
    laps: int = 5,
    headless: bool = False,
    track_smooth_sigma_m: float | None = None,
    env_version: str = "v1",
    profile_smooth_sigma_m: float | None = 6.0,
    profile_scale: float = 0.70,
    steer_param: str = "raw",
    profile_curv_mode: str = "sigma6",
    eval_max_steps: int = 100_000,
) -> list[dict]:
    """Run autonomous ONNX inference for target number of laps and return lap summaries."""
    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    env_kw: dict = {
        "track_path": track_path,
        "render_mode": None if headless else "human",
        "max_steps": eval_max_steps,
        "env_version": env_version,
        "profile_smooth_sigma_m": profile_smooth_sigma_m,
        "profile_scale": profile_scale,
        "profile_curv_mode": profile_curv_mode,
        "steer_param": steer_param,
    }
    if track_smooth_sigma_m is not None:
        env_kw["track_smooth_sigma_m"] = track_smooth_sigma_m
    env = F1SingleEnv(**env_kw)
    assert_obs_schema_matches(model_path, env)

    in_shape = session.get_inputs()[0].shape
    out_shape = session.get_outputs()[0].shape
    expected_obs = int(env.observation_space.shape[0])
    expected_act = int(env.action_space.shape[0])
    if len(in_shape) != 2 or in_shape[1] != expected_obs:
        raise ValueError(
            f"ONNX input shape {in_shape} does not match env obs_dim={expected_obs} for {model_path}"
        )
    if len(out_shape) != 2 or out_shape[1] != expected_act:
        raise ValueError(
            f"ONNX output shape {out_shape} does not match env action_dim={expected_act} for {model_path}"
        )

    obs, info = env.reset(options={"eval_mode": True})

    renderer = None if headless else F1PygameRenderer(title=f"F1 AI Replay — {track_path.name}")
    lap_records: list[dict] = []
    completed_laps = 0
    prev_offtrack = 0

    try:
        while completed_laps < laps:
            if renderer is not None:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT or (
                        event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
                    ):
                        return lap_records

            obs_in = obs.reshape(1, -1).astype(np.float32)
            action = session.run(["action"], {"obs": obs_in})[0][0]
            obs, _, terminated, truncated, info = env.step(action)

            if info["lap_count"] > completed_laps:
                completed_laps = info["lap_count"]
                lap_offtracks = info["offtrack_count"] - prev_offtrack
                prev_offtrack = info["offtrack_count"]
                lap_records.append(
                    {
                        "lap": completed_laps,
                        "time_s": info["last_lap_time"],
                        "offtracks": lap_offtracks,
                    }
                )

            if renderer is not None:
                if len(action) == 2:
                    pedal = float(np.clip(action[1], -1.0, 1.0))
                    throt_vis = max(0.0, pedal)
                    brake_vis = max(0.0, -pedal)
                else:
                    throt_vis = float(np.clip(action[1], 0.0, 1.0))
                    brake_vis = float(np.clip(action[2], 0.0, 1.0))
                renderer.render(
                    env,
                    throt_vis,
                    brake_vis,
                    track_path.name,
                )

            if terminated or truncated:
                print(
                    f"Episode ended early (terminated={terminated}, truncated={truncated}) "
                    f"at lap {completed_laps + 1}."
                )
                break
    finally:
        if renderer is not None:
            renderer.close()
        env.close()

    return lap_records


def print_summary(records: list[dict], track_name: str) -> None:
    print(f"\n=== Autonomous Eval Summary ({track_name}) ===")
    if not records:
        print("No completed laps recorded.")
        return
    print(f"{'Lap':>4} | {'Lap Time (s)':>12} | {'Off-Tracks':>10}")
    print("-" * 34)
    for rec in records:
        t_str = f"{rec['time_s']:.3f}" if rec["time_s"] is not None else "N/A"
        print(f"{rec['lap']:>4} | {t_str:>12} | {rec['offtracks']:>10}")
    valid_times = [r["time_s"] for r in records if r["time_s"] is not None]
    if valid_times:
        print("-" * 34)
        print(f"Best: {min(valid_times):.3f}s | Total Off-Tracks: {sum(r['offtracks'] for r in records)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay and benchmark an exported ONNX F1 driver.")
    parser.add_argument("--model", type=Path, required=True, help="Path to exported .onnx policy")
    parser.add_argument("--track", type=Path, default=Path("tracks/Silverstone.csv"))
    parser.add_argument("--laps", type=int, default=5)
    parser.add_argument("--headless", action="store_true", help="Disable Pygame window for fast benchmarking")
    parser.add_argument("--track-smooth-sigma", type=float, default=None)
    parser.add_argument("--env-version", type=str, default="v1", choices=["v1", "v2", "v2.1", "v2.2"])
    parser.add_argument("--profile-smooth-sigma", type=float, default=6.0)
    parser.add_argument("--profile-scale", type=float, default=0.70)
    parser.add_argument("--profile-curv-mode", type=str, default="sigma6", choices=["sigma6", "local_max", "steer_clip"])
    parser.add_argument("--steer-param", type=str, default="raw", choices=["raw", "speed_dependent"])
    parser.add_argument("--eval-max-steps", type=int, default=100_000)
    args = parser.parse_args()

    records = run_eval(
        args.model,
        args.track,
        laps=args.laps,
        headless=args.headless,
        track_smooth_sigma_m=args.track_smooth_sigma,
        env_version=args.env_version,
        profile_smooth_sigma_m=args.profile_smooth_sigma,
        profile_scale=args.profile_scale,
        steer_param=args.steer_param,
        profile_curv_mode=args.profile_curv_mode,
        eval_max_steps=args.eval_max_steps,
    )
    print_summary(records, args.track.name)


if __name__ == "__main__":
    main()
