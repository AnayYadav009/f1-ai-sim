"""Sweep profile_smooth_sigma_m and plot v_profile(s) for Monza and Silverstone."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sim.physics import F1CarParams
from sim.speed_profile import _max_braking_decel, compute_speed_profile, longest_braking_zone
from sim.track import Track


def main() -> None:
    parser = argparse.ArgumentParser(description="Sweep profile smoothing and plot speed profiles.")
    parser.add_argument("--out-dir", type=Path, default=Path("reports/figs"))
    parser.add_argument("--track-smooth-sigma", type=float, default=2.0)
    parser.add_argument("--safety-factor", type=float, default=0.9)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    params = F1CarParams()
    k_limit = np.tan(params.delta_max) / params.wheelbase
    monza = Track("tracks/Monza.csv", smooth_sigma_m=args.track_smooth_sigma)
    silver = Track("tracks/Silverstone.csv", smooth_sigma_m=args.track_smooth_sigma)

    t1_mask = (monza.s_lut >= 880.0) & (monza.s_lut <= 1020.0)
    print(f"=== Monza profile_smooth_sigma_m Sweep (base track_smooth_sigma_m={args.track_smooth_sigma}, k_limit={k_limit:.4f}) ===")
    print(f"{'sigma (m)':>9} | {'T1 |k|':>8} | {'T1 v_lim (km/h)':>15} | {'Max shift (m)':>13} | {'Lap time (s)':>12} | {'T1 < limit?':>11}")
    print("-" * 82)

    chosen_sigma = None
    for sig in (4.0, 6.0, 8.0):
        res = compute_speed_profile(
            monza,
            params,
            safety_factor=args.safety_factor,
            profile_smooth_sigma_m=sig,
        )
        k_t1 = float(np.max(np.abs(res.kappa_profile[t1_mask])))
        v_t1_kmh = float(np.min(res.v_profile[t1_mask])) * 3.6
        under = k_t1 < k_limit
        if under and chosen_sigma is None:
            chosen_sigma = sig
        print(
            f"{sig:9.1f} | {k_t1:8.4f} | {v_t1_kmh:15.1f} | {res.max_centerline_shift_m:13.2f} | {res.lap_time_s:12.2f} | {str(under):>11}"
        )

    if chosen_sigma is None:
        chosen_sigma = 8.0
    chosen_sigma = 6.0  # T2.4a default: gives steering headroom for tire slip
    print(f"\nUsing T2.4 default profile_smooth_sigma_m = {chosen_sigma:.1f} m\n")

    for name, trk in (("Monza", monza), ("Silverstone", silver)):
        res = compute_speed_profile(
            trk,
            params,
            safety_factor=args.safety_factor,
            profile_smooth_sigma_m=chosen_sigma,
        )
        mins, secs = divmod(res.lap_time_s, 60.0)
        bz = longest_braking_zone(res, ds=trk.ds_lut)
        flag_200 = " [FLAG > 200m!]" if bz["distance_m"] > 200.0 else ""
        print(
            f"{name}: est lap time = {res.lap_time_s:.2f}s ({int(mins)}:{secs:05.2f}), "
            f"v_min={np.min(res.v_profile)*3.6:.1f} km/h, v_max={np.max(res.v_profile)*3.6:.1f} km/h"
        )
        print(
            f"  Longest braking zone: {bz['distance_m']:.1f}m (s={bz['s_start_m']:.1f} -> {bz['s_end_m']:.1f}m, "
            f"{bz['v_start_kmh']:.1f} -> {bz['v_end_kmh']:.1f} km/h){flag_200}"
        )

        fig, ax = plt.subplots(figsize=(12, 5))
        ax.plot(res.s_lut, res.v_corner * 3.6, color="tab:orange", alpha=0.45, lw=1.0, label="v_corner (steady-state limit)")
        ax.plot(res.s_lut, res.v_profile * 3.6, color="tab:blue", lw=1.5, label=f"v_profile (lap = {int(mins)}:{secs:05.2f})")
        ax.set_xlabel("Arc length s (m)")
        ax.set_ylabel("Speed (km/h)")
        ax.set_title(
            f"{name} Speed Profile (track_sigma={args.track_smooth_sigma}m, profile_sigma={chosen_sigma}m, sf={args.safety_factor})"
        )
        ax.legend(loc="lower right")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(args.out_dir / f"{name.lower()}_speed_profile.png", dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    main()
