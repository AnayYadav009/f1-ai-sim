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
from sim.env_single import F1SingleEnv


def run_eval(
    model_path: Path,
    track_path: Path,
    laps: int = 5,
    headless: bool = False,
) -> list[dict]:
    """Run autonomous ONNX inference for target number of laps and return lap summaries."""
    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    env = F1SingleEnv(track_path=track_path, render_mode=None if headless else "human", max_steps=100_000)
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
    args = parser.parse_args()

    records = run_eval(args.model, args.track, laps=args.laps, headless=args.headless)
    print_summary(records, args.track.name)


if __name__ == "__main__":
    main()
