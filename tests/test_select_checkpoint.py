"""Unit test for select_checkpoint ranking order using synthetic rows (no simulation)."""

from __future__ import annotations

from training.select_checkpoint import rank_checkpoint_results, rank_multitrack_checkpoint_results


def test_select_checkpoint_ranking_order() -> None:
    rows = [
        {
            "step": 100_000,
            "starts_5_laps": 10,
            "total_laps": 50,
            "wheel_edge_events_per_lap": 0.0,
            "best_lap_s": 115.0,
            "suite_rate": 1.0,
        },
        {
            "step": 200_000,
            "starts_5_laps": 12,
            "total_laps": 60,
            "wheel_edge_events_per_lap": 1.13,
            "best_lap_s": 115.8,
            "suite_rate": 1.0,
        },
        {
            "step": 250_000,
            "starts_5_laps": 12,
            "total_laps": 60,
            "wheel_edge_events_per_lap": 0.0,
            "best_lap_s": 118.0,
            "suite_rate": 0.95,
        },
        {
            "step": 275_000,
            "starts_5_laps": 12,
            "total_laps": 60,
            "wheel_edge_events_per_lap": 0.0,
            "best_lap_s": 116.0,
            "suite_rate": 0.98,
        },
        {
            "step": 50_000,
            "starts_5_laps": 0,
            "total_laps": 0,
            "wheel_edge_events_per_lap": 0.0,
            "best_lap_s": None,
            "suite_rate": 0.50,
        },
    ]
    ranked = rank_checkpoint_results(rows)
    assert [r["step"] for r in ranked] == [275_000, 250_000, 200_000, 100_000, 50_000]


def test_multitrack_checkpoint_ranking_order() -> None:
    rows = [
        # Stage 1 only (should sort after Stage 2)
        {
            "step": 150_000,
            "stage2_evaluated": False,
            "min_starts_5_laps": 0,
            "total_wheel_edge_events": 0,
            "mean_lap_s": None,
            "min_suite_rate": 0.99,
        },
        # Lower min_starts_5_laps (11 < 12)
        {
            "step": 200_000,
            "stage2_evaluated": True,
            "min_starts_5_laps": 11,
            "total_wheel_edge_events": 0,
            "mean_lap_s": 130.0,
            "min_suite_rate": 1.0,
        },
        # 12/12 on both tracks, but 2 wheel-edge events
        {
            "step": 250_000,
            "stage2_evaluated": True,
            "min_starts_5_laps": 12,
            "total_wheel_edge_events": 2,
            "mean_lap_s": 125.0,
            "min_suite_rate": 1.0,
        },
        # 12/12, 0 wheel-edge, slower mean lap (132.0)
        {
            "step": 300_000,
            "stage2_evaluated": True,
            "min_starts_5_laps": 12,
            "total_wheel_edge_events": 0,
            "mean_lap_s": 132.0,
            "min_suite_rate": 0.95,
        },
        # 12/12, 0 wheel-edge, faster mean lap (128.0) -> #1
        {
            "step": 350_000,
            "stage2_evaluated": True,
            "min_starts_5_laps": 12,
            "total_wheel_edge_events": 0,
            "mean_lap_s": 128.0,
            "min_suite_rate": 0.92,
        },
    ]
    ranked = rank_multitrack_checkpoint_results(rows)
    assert [r["step"] for r in ranked] == [350_000, 300_000, 250_000, 200_000, 150_000]
