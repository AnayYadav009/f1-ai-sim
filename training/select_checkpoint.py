"""Two-stage checkpoint selector: Stage 1 Set B (n=100) >= 150k, Stage 2 5-lap x 12 starts on top 8 + >=90%."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.evaluate_checkpoints import _load_env_kwargs, evaluate_checkpoint_on_set


def _extract_step(ckpt_path: Path) -> int:
    m = re.search(r"(\d+)", ckpt_path.stem)
    return int(m.group(1)) if m else -1


def _prepare_ckpts_and_env(
    run_dir: Path, min_step: int, steps_filter: set[int] | None
) -> tuple[list[Path], dict[str, Any]]:
    """Collect matching checkpoints in step order and load eval-safe env kwargs."""
    ckpt_dir = run_dir / "ckpts"
    ckpts = sorted(ckpt_dir.glob("ckpt_*.zip"), key=_extract_step)
    if steps_filter is not None:
        ckpts = [p for p in ckpts if _extract_step(p) in steps_filter]
    else:
        ckpts = [p for p in ckpts if _extract_step(p) >= min_step]
    if not ckpts:
        raise FileNotFoundError(f"No matching ckpt_*.zip files in {ckpt_dir}")

    env_kwargs = _load_env_kwargs(run_dir)
    # Force eval-safe limit settings (eval_mode=True also forces margin=0)
    env_kwargs["train_limit_margin_m"] = 0.0
    env_kwargs["limit_penalty_mode"] = "per_step"
    env_kwargs["k_margin"] = 0.0
    return ckpts, env_kwargs


def rank_checkpoint_results(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Sort checkpoint eval dicts by 5-lap completion (desc), wheel-edge/lap (asc), lap time (asc), Set B (desc)."""

    def _sort_key(r: dict[str, Any]) -> tuple[float, float, float, float]:
        five_lap = -float(r.get("starts_5_laps", 0))
        tot_laps = int(r.get("total_laps", 0))
        we_per_lap = float(r.get("wheel_edge_events_per_lap", float("inf"))) if tot_laps > 0 else float("inf")
        best_lap = float(r["best_lap_s"]) if r.get("best_lap_s") is not None else float("inf")
        setb = -float(r.get("suite_rate", 0.0))
        return (five_lap, we_per_lap, best_lap, setb)

    return sorted(results, key=_sort_key)


def select_checkpoints(
    run_dir: Path,
    track_path: Path = Path("tracks/Monza.csv"),
    out_csv: Path | None = None,
    workers: int = 4,
    suite_seed: int = 202604,
    starts_seed: int = 202605,
    min_step: int = 150_000,
    top_k_stage2: int = 8,
    setb_thresh: float = 0.90,
    steps_filter: set[int] | None = None,
) -> list[dict[str, Any]]:
    """Staged evaluation: Stage 1 Set B (n=100) for >=min_step; Stage 2 5-lap x 12 on top_k + >=setb_thresh."""
    ckpts, env_kwargs = _prepare_ckpts_and_env(run_dir, min_step, steps_filter)

    # Stage 1: Set B (n=100) only (n_starts=0), with incremental save/resume
    partial_path = (out_csv.parent if out_csv is not None else run_dir) / "select_checkpoint_partial.json"
    stage1_by_step: dict[int, dict[str, Any]] = {}
    if partial_path.exists():
        raw_partial = json.loads(partial_path.read_text(encoding="utf-8"))
        stage1_by_step = {int(k): v for k, v in raw_partial.items()}
        print(f"  Resuming from {partial_path} ({len(stage1_by_step)} steps loaded)", flush=True)

    def _save_partial() -> None:
        partial_path.parent.mkdir(parents=True, exist_ok=True)
        partial_path.write_text(
            json.dumps({str(k): v for k, v in sorted(stage1_by_step.items())}, indent=2),
            encoding="utf-8",
        )

    ckpt_by_step: dict[int, Path] = {_extract_step(c): c for c in ckpts}
    pending_s1 = [c for c in ckpts if _extract_step(c) not in stage1_by_step]
    if pending_s1:
        with ProcessPoolExecutor(max_workers=max(1, workers)) as pool:
            futs = {
                pool.submit(
                    evaluate_checkpoint_on_set,
                    ckpt,
                    track_path,
                    env_kwargs,
                    "B",
                    5,
                    0,
                    suite_seed,
                    starts_seed,
                    50_000,
                    10,
                ): _extract_step(ckpt)
                for ckpt in pending_s1
            }
            for fut in as_completed(futs):
                step = futs[fut]
                res = fut.result()
                res["step"] = step
                res["stage2_evaluated"] = False
                stage1_by_step[step] = res
                _save_partial()
                print(
                    f"  [Stage 1 step {step:>7d}] SetB={res['suite_survived']}/{res['suite_total']} "
                    f"({100.0 * res['suite_rate']:.1f}%)",
                    flush=True,
                )

    # Select candidates for Stage 2: top K by Set B, plus any >= setb_thresh
    sorted_s1 = sorted(stage1_by_step.values(), key=lambda r: (-float(r["suite_rate"]), int(r["step"])))
    stage2_steps = {int(r["step"]) for r in sorted_s1[:top_k_stage2]}
    for r in sorted_s1:
        if float(r["suite_rate"]) >= setb_thresh:
            stage2_steps.add(int(r["step"]))

    # Stage 2: 5-lap x 12 starts (using n_jitter=5, n_starts=12)
    pending_s2 = [
        step for step in sorted(stage2_steps)
        if step in ckpt_by_step and not stage1_by_step.get(step, {}).get("stage2_evaluated", False)
    ]
    if pending_s2:
        with ProcessPoolExecutor(max_workers=max(1, workers)) as pool:
            futs2 = {
                pool.submit(
                    evaluate_checkpoint_on_set,
                    ckpt_by_step[step],
                    track_path,
                    env_kwargs,
                    "B",
                    5,
                    12,
                    suite_seed,
                    starts_seed,
                    50_000,
                    10,
                ): step
                for step in pending_s2
            }
            for fut in as_completed(futs2):
                step = futs2[fut]
                res2 = fut.result()
                res2["step"] = step
                res2["stage2_evaluated"] = True
                stage1_by_step[step] = res2
                _save_partial()
                print(
                    f"  [Stage 2 step {step:>7d}] SetB={100.0 * res2['suite_rate']:.1f}% | "
                    f"5-lap={res2['starts_5_laps']}/{res2['n_starts']} | "
                    f"wheel_edge/lap={res2['wheel_edge_events_per_lap']} | best_lap={res2['best_lap_s']}",
                    flush=True,
                )

    results = rank_checkpoint_results(list(stage1_by_step.values()))
    csv_dest = out_csv or (run_dir / "select_checkpoint.csv")
    csv_dest.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "rank",
        "step",
        "checkpoint",
        "track_limit_mode",
        "stage2_evaluated",
        "starts_5_laps",
        "n_starts",
        "total_laps",
        "wheel_edge_events_total",
        "wheel_edge_events_per_lap",
        "strict_wheel_edge_events_total",
        "strict_wheel_edge_events_per_lap",
        "best_lap_s",
        "suite_survived",
        "suite_total",
        "suite_rate",
        "wilson_ci_lo",
        "wilson_ci_hi",
        "speed_ratio_mean",
        "frac_pedal_lt_neg05",
    ]
    with csv_dest.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for rank, r in enumerate(results, start=1):
            ci = r.get("wilson_ci_95", [0.0, 0.0])
            w.writerow(
                {
                    "rank": rank,
                    "step": r["step"],
                    "checkpoint": r["checkpoint"],
                    "track_limit_mode": r.get("track_limit_mode", env_kwargs.get("track_limit_mode", "strict_car")),
                    "stage2_evaluated": r.get("stage2_evaluated", False),
                    "starts_5_laps": r.get("starts_5_laps", 0),
                    "n_starts": r.get("n_starts", 0),
                    "total_laps": r.get("total_laps", 0),
                    "wheel_edge_events_total": r.get("wheel_edge_events_total", 0),
                    "wheel_edge_events_per_lap": r.get("wheel_edge_events_per_lap", 0.0),
                    "strict_wheel_edge_events_total": r.get(
                        "strict_wheel_edge_events_total", r.get("wheel_edge_events_total", 0)
                    ),
                    "strict_wheel_edge_events_per_lap": r.get(
                        "strict_wheel_edge_events_per_lap", r.get("wheel_edge_events_per_lap", 0.0)
                    ),
                    "best_lap_s": r.get("best_lap_s"),
                    "suite_survived": r["suite_survived"],
                    "suite_total": r["suite_total"],
                    "suite_rate": round(float(r["suite_rate"]), 4),
                    "wilson_ci_lo": ci[0],
                    "wilson_ci_hi": ci[1],
                    "speed_ratio_mean": r.get("speed_ratio_mean"),
                    "frac_pedal_lt_neg05": r.get("frac_pedal_lt_neg05"),
                }
            )
    print(f"Saved ranked checkpoints to {csv_dest}", flush=True)
    return results


def rank_multitrack_checkpoint_results(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Rank multi-track checkpoint rows by min-track 5-lap starts (desc), total wheel-edge (asc), mean lap (asc)."""

    def _sort_key(r: dict[str, Any]) -> tuple[int, int, int, float, float]:
        s2_flag = 0 if r.get("stage2_evaluated", True) else 1
        min_5 = -int(r.get("min_starts_5_laps", 0))
        tot_we = int(r.get("total_wheel_edge_events", 10**9))
        mean_lap = float(r["mean_lap_s"]) if r.get("mean_lap_s") is not None else float("inf")
        min_setb = -float(r.get("min_suite_rate", 0.0))
        return (s2_flag, min_5, tot_we, mean_lap, min_setb)

    return sorted(results, key=_sort_key)


def select_checkpoints_multitrack(
    run_dir: Path,
    track_paths: list[Path] | None = None,
    out_csv: Path | None = None,
    workers: int = 4,
    suite_seed: int = 202604,
    starts_seed: int = 202605,
    min_step: int = 150_000,
    top_k_stage2: int = 6,
    steps_filter: set[int] | None = None,
) -> list[dict[str, Any]]:
    """Multi-track staged selector: Stage 1 Set B per track; Stage 2 5-lap x 12 per track for top 6 by min Set B."""
    tracks = track_paths or [Path("tracks/Monza.csv"), Path("tracks/Silverstone.csv")]
    ckpts, env_kwargs = _prepare_ckpts_and_env(run_dir, min_step, steps_filter)

    ckpt_by_step: dict[int, Path] = {_extract_step(c): c for c in ckpts}
    per_step_tracks: dict[int, dict[str, dict[str, Any]]] = {s: {} for s in ckpt_by_step}

    with ProcessPoolExecutor(max_workers=max(1, workers)) as pool:
        futs = {
            pool.submit(
                evaluate_checkpoint_on_set,
                ckpt,
                tp,
                env_kwargs,
                "B",
                5,
                0,
                suite_seed,
                starts_seed,
                50_000,
                10,
            ): (_extract_step(ckpt), tp.stem)
            for ckpt in ckpts
            for tp in tracks
        }
        for fut in as_completed(futs):
            step, tname = futs[fut]
            res = fut.result()
            per_step_tracks[step][tname] = res

    agg_rows: dict[int, dict[str, Any]] = {}
    for step, tmap in per_step_tracks.items():
        min_rate = min(float(r["suite_rate"]) for r in tmap.values())
        agg_rows[step] = {
            "step": step,
            "checkpoint": ckpt_by_step[step].name,
            "track_limit_mode": env_kwargs.get("track_limit_mode", "strict_car"),
            "stage2_evaluated": False,
            "min_suite_rate": min_rate,
            "min_starts_5_laps": 0,
            "total_wheel_edge_events": 0,
            "total_strict_wheel_edge_events": 0,
            "mean_lap_s": None,
            "tracks": tmap,
        }

    top_steps = [
        r["step"]
        for r in sorted(agg_rows.values(), key=lambda x: (-float(x["min_suite_rate"]), int(x["step"])))[:top_k_stage2]
    ]

    with ProcessPoolExecutor(max_workers=max(1, workers)) as pool:
        futs2 = {
            pool.submit(
                evaluate_checkpoint_on_set,
                ckpt_by_step[step],
                tp,
                env_kwargs,
                "B",
                5,
                12,
                suite_seed,
                starts_seed,
                50_000,
                10,
            ): (step, tp.stem)
            for step in top_steps
            for tp in tracks
        }
        for fut in as_completed(futs2):
            step, tname = futs2[fut]
            per_step_tracks[step][tname] = fut.result()

    for step in top_steps:
        tmap = per_step_tracks[step]
        lap_means = [float(r["mean_lap_s"]) for r in tmap.values() if r.get("mean_lap_s") is not None]
        agg_rows[step].update(
            {
                "stage2_evaluated": True,
                "min_suite_rate": min(float(r["suite_rate"]) for r in tmap.values()),
                "min_starts_5_laps": min(int(r.get("starts_5_laps", 0)) for r in tmap.values()),
                "total_wheel_edge_events": sum(int(r.get("wheel_edge_events_total", 0)) for r in tmap.values()),
                "total_strict_wheel_edge_events": sum(
                    int(r.get("strict_wheel_edge_events_total", r.get("wheel_edge_events_total", 0)))
                    for r in tmap.values()
                ),
                "mean_lap_s": round(sum(lap_means) / len(lap_means), 3) if lap_means else None,
            }
        )

    results = rank_multitrack_checkpoint_results(list(agg_rows.values()))
    csv_dest = out_csv or (run_dir / "select_checkpoint_multitrack.csv")
    csv_dest.parent.mkdir(parents=True, exist_ok=True)
    track_names = [tp.stem for tp in tracks]
    fieldnames = [
        "rank",
        "step",
        "checkpoint",
        "track_limit_mode",
        "stage2_evaluated",
        "min_starts_5_laps",
        "total_wheel_edge_events",
        "total_strict_wheel_edge_events",
        "mean_lap_s",
        "min_suite_rate",
    ]
    for tn in track_names:
        fieldnames.extend(
            [f"{tn}_suite_rate", f"{tn}_starts_5_laps", f"{tn}_we_total", f"{tn}_strict_we_total", f"{tn}_mean_lap_s"]
        )
    with csv_dest.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for rank, r in enumerate(results, start=1):
            row: dict[str, Any] = {
                "rank": rank,
                "step": r["step"],
                "checkpoint": r["checkpoint"],
                "track_limit_mode": r.get("track_limit_mode", env_kwargs.get("track_limit_mode", "strict_car")),
                "stage2_evaluated": r["stage2_evaluated"],
                "min_starts_5_laps": r["min_starts_5_laps"],
                "total_wheel_edge_events": r["total_wheel_edge_events"],
                "total_strict_wheel_edge_events": r.get(
                    "total_strict_wheel_edge_events", r["total_wheel_edge_events"]
                ),
                "mean_lap_s": r["mean_lap_s"],
                "min_suite_rate": round(float(r["min_suite_rate"]), 4),
            }
            for tn in track_names:
                tr = r["tracks"].get(tn, {})
                row[f"{tn}_suite_rate"] = round(float(tr.get("suite_rate", 0.0)), 4)
                row[f"{tn}_starts_5_laps"] = tr.get("starts_5_laps", 0)
                row[f"{tn}_we_total"] = tr.get("wheel_edge_events_total", 0)
                row[f"{tn}_strict_we_total"] = tr.get(
                    "strict_wheel_edge_events_total", tr.get("wheel_edge_events_total", 0)
                )
                row[f"{tn}_mean_lap_s"] = tr.get("mean_lap_s")
            w.writerow(row)
    print(f"Saved multi-track ranked checkpoints to {csv_dest}", flush=True)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Staged checkpoint selector (Set B >= 150k -> 5-lap x 12 on top 8 + >=90%).")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--track", type=Path, default=Path("tracks/Monza.csv"))
    parser.add_argument("--tracks", type=str, default=None, help="Comma-separated track paths for multi-track selection")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--min-step", type=int, default=150_000)
    parser.add_argument("--steps", type=str, default=None, help="Optional comma-separated step filter")
    args = parser.parse_args()

    steps_filter = None
    if args.steps:
        steps_filter = {int(s.strip()) for s in args.steps.split(",") if s.strip()}

    if args.tracks:
        track_list = [Path(t.strip()) for t in args.tracks.split(",") if t.strip()]
        select_checkpoints_multitrack(
            run_dir=args.run_dir,
            track_paths=track_list,
            out_csv=args.out,
            workers=args.workers,
            min_step=args.min_step,
            steps_filter=steps_filter,
        )
    else:
        select_checkpoints(
            run_dir=args.run_dir,
            track_path=args.track,
            out_csv=args.out,
            workers=args.workers,
            min_step=args.min_step,
            steps_filter=steps_filter,
        )


if __name__ == "__main__":
    main()
