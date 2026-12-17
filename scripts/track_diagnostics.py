"""Track geometry diagnostics: curvature peaks, kinematic steer limits, and corner speeds."""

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
from scipy.interpolate import CubicSpline, UnivariateSpline
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from sim.physics import F1CarParams, GRAVITY
from sim.track import Track


def solve_corner_speed(abs_kappa: float, params: F1CarParams, max_iter: int = 50) -> float:
    """Iteratively solve v = sqrt(mu * g_eff(v) / |kappa|) including aero downforce."""
    if abs_kappa < 1e-6:
        return 100.0
    cla_total = params.clf_a + params.clr_a
    v = float(np.sqrt(params.mu * GRAVITY / abs_kappa))
    for _ in range(max_iter):
        g_eff = GRAVITY + 0.5 * params.rho * cla_total * (v * v) / params.mass
        v_next = float(np.sqrt(params.mu * g_eff / abs_kappa))
        if abs(v_next - v) < 1e-4:
            return min(v_next, 120.0)
        v = min(v_next, 120.0)
    return v


def top_curvature_peaks(track: Track, params: F1CarParams, top_n: int = 10, min_sep_m: float = 25.0) -> list[dict]:
    """Return top_n distinct |kappa| local maxima separated by at least min_sep_m."""
    abs_k = np.abs(track.kappa_lut)
    min_dist = max(1, int(round(min_sep_m / track.ds_lut)))
    peaks, _ = find_peaks(abs_k, distance=min_dist, prominence=0.002)
    if peaks.size == 0:
        peaks = np.array([int(np.argmax(abs_k))])

    order = peaks[np.argsort(abs_k[peaks])[::-1]][:top_n]
    rows = []
    for idx in order:
        s_val = float(track.s_lut[idx])
        kappa_val = float(track.kappa_lut[idx])
        abs_kv = abs(kappa_val)
        radius = (1.0 / abs_kv) if abs_kv > 1e-9 else float("inf")
        delta_kin = float(np.arctan(params.wheelbase * abs_kv))
        v_est = solve_corner_speed(abs_kv, params)
        rows.append(
            {
                "s_m": s_val,
                "kappa": kappa_val,
                "abs_kappa": abs_kv,
                "R_m": radius,
                "delta_kin_rad": delta_kin,
                "exceeds_delta_max": delta_kin > params.delta_max,
                "v_est_ms": v_est,
                "v_est_kmh": v_est * 3.6,
                "w_left_m": float(track.w_left_lut[idx]),
                "w_right_m": float(track.w_right_lut[idx]),
            }
        )
    return rows


def raw_csv_arc_positions(csv_path: Path, track: Track) -> tuple[np.ndarray, np.ndarray]:
    """Project raw CSV centerline vertices onto track s and return (s_raw, spacing_m)."""
    raw = np.loadtxt(csv_path, delimiter=",", comments="#", dtype=np.float64)
    if np.hypot(raw[0, 0] - raw[-1, 0], raw[0, 1] - raw[-1, 1]) < 1e-3:
        raw = raw[:-1]
    spacing = np.hypot(np.diff(np.append(raw[:, 0], raw[0, 0])), np.diff(np.append(raw[:, 1], raw[0, 1])))
    s_vals = np.empty(len(raw), dtype=np.float64)
    s_prev = None
    for i, (x, y) in enumerate(raw[:, :2]):
        proj = track.project(float(x), float(y), s_prev=s_prev)
        s_vals[i] = proj.s
        s_prev = proj.s
    return s_vals, spacing


def plot_track_diagnostics(
    name: str,
    csv_path: Path,
    track: Track,
    params: F1CarParams,
    zoom_range: tuple[float, float] | None,
    out_dir: Path,
) -> None:
    """Generate full-lap and optional zoomed kappa(s) plots with raw CSV point spacing."""
    s_raw, spacing = raw_csv_arc_positions(csv_path, track)
    k_kin_limit = np.tan(params.delta_max) / params.wheelbase

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    ax1.plot(track.s_lut, track.kappa_lut, lw=1.0, label="kappa(s) cubic spline")
    ax1.axhline(k_kin_limit, color="r", ls="--", lw=1.0, label=f"kinematic limit (+/-{k_kin_limit:.4f} m^-1)")
    ax1.axhline(-k_kin_limit, color="r", ls="--", lw=1.0)
    ax1.set_ylabel("Curvature kappa (1/m)")
    ax1.set_title(f"{name}: Curvature Profile & Raw CSV Spacing (L={track.length:.1f}m)")
    ax1.legend(loc="upper right")
    ax1.grid(True, alpha=0.3)

    ax2.vlines(s_raw, 0.0, spacing, colors="tab:orange", lw=0.7, alpha=0.7)
    ax2.set_ylabel("CSV ds (m)")
    ax2.set_xlabel("Arc length s (m)")
    ax2.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / f"{name.lower()}_kappa_full.png", dpi=150)
    plt.close(fig)

    if zoom_range is not None:
        s_lo, s_hi = zoom_range
        mask_lut = (track.s_lut >= s_lo) & (track.s_lut <= s_hi)
        mask_raw = (s_raw >= s_lo) & (s_raw <= s_hi)
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
        ax1.plot(track.s_lut[mask_lut], track.kappa_lut[mask_lut], lw=1.4, label="kappa(s)")
        ax1.axhline(k_kin_limit, color="r", ls="--", lw=1.0, label=f"kinematic limit (+/-{k_kin_limit:.4f})")
        ax1.axhline(-k_kin_limit, color="r", ls="--", lw=1.0)
        for sr in s_raw[mask_raw]:
            ax1.axvline(sr, color="gray", alpha=0.25, lw=0.6)
        ax1.set_ylabel("Curvature kappa (1/m)")
        ax1.set_title(f"{name}: Zoomed Curvature s in [{s_lo:.0f}, {s_hi:.0f}]m (gray = raw CSV points)")
        ax1.legend(loc="upper right")
        ax1.grid(True, alpha=0.3)

        ax2.stem(s_raw[mask_raw], spacing[mask_raw], linefmt="tab:orange", markerfmt="o", basefmt=" ")
        ax2.set_ylabel("CSV ds (m)")
        ax2.set_xlabel("Arc length s (m)")
        ax2.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_dir / f"{name.lower()}_kappa_zoom.png", dpi=150)
        plt.close(fig)


def _kappa_from_xy(s_lut: np.ndarray, x: np.ndarray, y: np.ndarray, length: float) -> np.ndarray:
    """Compute curvature kappa(s) via periodic cubic spline on resampled (x, y)."""
    s_closed = np.append(s_lut, length)
    x_closed = np.append(x, x[0])
    y_closed = np.append(y, y[0])
    cs_x = CubicSpline(s_closed, x_closed, bc_type="periodic")
    cs_y = CubicSpline(s_closed, y_closed, bc_type="periodic")
    dx = cs_x(s_lut, 1)
    dy = cs_y(s_lut, 1)
    ddx = cs_x(s_lut, 2)
    ddy = cs_y(s_lut, 2)
    norm = np.hypot(dx, dy)
    return (dx * ddy - dy * ddx) / (norm ** 3)


def _smoothing_spline_kappa(track: Track, pos_rms_m: float) -> np.ndarray:
    """Fit periodic-padded UnivariateSpline with smoothing s = N * pos_rms_m^2."""
    n = track.n_lut
    pad = min(200, n // 4)
    s_ext = np.concatenate(
        [track.s_lut[-pad:] - track.length, track.s_lut, track.s_lut[:pad] + track.length]
    )
    x_ext = np.concatenate([track.x_lut[-pad:], track.x_lut, track.x_lut[:pad]])
    y_ext = np.concatenate([track.y_lut[-pad:], track.y_lut, track.y_lut[:pad]])
    s_param = len(s_ext) * (pos_rms_m ** 2)
    sp_x = UnivariateSpline(s_ext, x_ext, s=s_param)
    sp_y = UnivariateSpline(s_ext, y_ext, s=s_param)
    dx = sp_x(track.s_lut, 1)
    dy = sp_y(track.s_lut, 1)
    ddx = sp_x(track.s_lut, 2)
    ddy = sp_y(track.s_lut, 2)
    norm = np.hypot(dx, dy)
    return (dx * ddy - dy * ddx) / (norm ** 3)


def _gaussian_kappa(track: Track, sigma_m: float) -> tuple[np.ndarray, float]:
    """Apply periodic Gaussian low-pass to (x_lut, y_lut) and return (kappa, max_shift_m)."""
    sigma_idx = sigma_m / track.ds_lut
    x_sm = gaussian_filter1d(track.x_lut, sigma=sigma_idx, mode="wrap")
    y_sm = gaussian_filter1d(track.y_lut, sigma=sigma_idx, mode="wrap")
    max_shift = float(np.max(np.hypot(x_sm - track.x_lut, y_sm - track.y_lut)))
    return _kappa_from_xy(track.s_lut, x_sm, y_sm, track.length), max_shift


def run_spline_sensitivity(params: F1CarParams, out_dir: Path) -> None:
    """Compare curvature at Monza T1 and Silverstone across spline & Gaussian smoothing."""
    monza = Track("tracks/Monza.csv")
    silver = Track("tracks/Silverstone.csv")
    k_kin_limit = np.tan(params.delta_max) / params.wheelbase

    t1_mask = (monza.s_lut >= 880.0) & (monza.s_lut <= 1020.0)
    s_hairpin_mask = (silver.s_lut >= 980.0) & (silver.s_lut <= 1120.0)

    methods: list[tuple[str, np.ndarray, np.ndarray, float]] = [
        ("Periodic cubic (raw)", monza.kappa_lut, silver.kappa_lut, 0.0),
    ]
    for rms in (0.05, 0.20, 0.50):
        km = _smoothing_spline_kappa(monza, rms)
        ks = _smoothing_spline_kappa(silver, rms)
        methods.append((f"UnivariateSpline (rms={rms:.2f}m)", km, ks, float("nan")))

    for sig in (2.0, 4.0, 8.0):
        km, shift_m = _gaussian_kappa(monza, sig)
        ks, _ = _gaussian_kappa(silver, sig)
        methods.append((f"Gaussian (sigma={sig:.0f}m)", km, ks, shift_m))

    print("=== T1.2 Spline & Smoothing Sensitivity ===")
    print(f"{'Method':<30} | {'Monza T1 |k|':>12} | {'T1 atan(Lk)':>11} | {'>d_max?':>7} | {'Silver T3 |k|':>13} | {'Max CL shift':>12}")
    print("-" * 98)
    for label, km, ks, shift_m in methods:
        k_t1 = float(np.max(np.abs(km[t1_mask])))
        k_sil = float(np.max(np.abs(ks[s_hairpin_mask])))
        d_kin = float(np.arctan(params.wheelbase * k_t1))
        shift_str = f"{shift_m:.2f} m" if np.isfinite(shift_m) else "N/A"
        print(
            f"{label:<30} | {k_t1:12.4f} | {d_kin:11.4f} | {str(d_kin > params.delta_max):>7} | {k_sil:13.4f} | {shift_str:>12}"
        )

    # Plot Monza T1 comparison
    fig, ax = plt.subplots(figsize=(10, 5))
    for label, km, _, _ in methods:
        if "UnivariateSpline (rms=0.05" in label or "UnivariateSpline (rms=0.50" in label:
            continue
        ax.plot(monza.s_lut[t1_mask], km[t1_mask], lw=1.4, label=label)
    ax.axhline(k_kin_limit, color="r", ls="--", lw=1.0, label=f"kinematic limit (+/-{k_kin_limit:.4f})")
    ax.axhline(-k_kin_limit, color="r", ls="--", lw=1.0)
    ax.set_xlabel("Arc length s (m)")
    ax.set_ylabel("Curvature kappa (1/m)")
    ax.set_title("Monza Turn 1 Curvature: Raw Spline vs Smoothing Methods")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "monza_t1_smoothing_comparison.png", dpi=150)
    plt.close(fig)


def check_lut_consistency(csv_path: Path, smooth_sigma_m: float = 2.0) -> None:
    """Verify track widths at T1 and LUT boundary/segment consistency after smoothing."""
    t_raw = Track(csv_path, smooth_sigma_m=None)
    t_sm = Track(csv_path, smooth_sigma_m=smooth_sigma_m)

    # Check boundary distances match w_left_lut / w_right_lut
    dl = np.hypot(t_sm.left_bound[:, 0] - t_sm.x_lut, t_sm.left_bound[:, 1] - t_sm.y_lut)
    dr = np.hypot(t_sm.right_bound[:, 0] - t_sm.x_lut, t_sm.right_bound[:, 1] - t_sm.y_lut)
    err_l = float(np.max(np.abs(dl - t_sm.w_left_lut)))
    err_r = float(np.max(np.abs(dr - t_sm.w_right_lut)))
    seg_ok = bool(
        np.allclose(t_sm.left_seg_p1, np.roll(t_sm.left_seg_p0, -1, axis=0))
        and np.allclose(t_sm.right_seg_p1, np.roll(t_sm.right_seg_p0, -1, axis=0))
    )
    # Inner wall foldover check: max(|kappa| * w_inner) < 1.0
    w_inner = np.where(t_sm.kappa_lut >= 0.0, t_sm.w_left_lut, t_sm.w_right_lut)
    max_fold = float(np.max(np.abs(t_sm.kappa_lut) * w_inner))

    t1_mask = (t_sm.s_lut >= 880.0) & (t_sm.s_lut <= 1020.0)
    w_tot_t1 = t_sm.w_left_lut[t1_mask] + t_sm.w_right_lut[t1_mask]
    k_raw_t1 = float(np.max(np.abs(t_raw.kappa_lut[(t_raw.s_lut >= 880.0) & (t_raw.s_lut <= 1020.0)])))
    k_sm_t1 = float(np.max(np.abs(t_sm.kappa_lut[t1_mask])))

    print(f"=== T1.4 LUT & Width Consistency ({csv_path.name}, smooth_sigma_m={smooth_sigma_m}) ===")
    print(f"  Length: raw={t_raw.length:.2f}m, smoothed={t_sm.length:.2f}m")
    print(f"  T1 |kappa| peak: raw={k_raw_t1:.4f}, smoothed={k_sm_t1:.4f}")
    print(f"  T1 width range: {np.min(w_tot_t1):.2f}m .. {np.max(w_tot_t1):.2f}m (min half-width L={np.min(t_sm.w_left_lut[t1_mask]):.2f}m, R={np.min(t_sm.w_right_lut[t1_mask]):.2f}m)")
    print(f"  Boundary LUT max err: left={err_l:.2e}m, right={err_r:.2e}m, segments_closed={seg_ok}")
    print(f"  Max inner-wall fold factor |kappa|*w_inner = {max_fold:.3f} (< 1.0 means no wall foldover)\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run track geometry diagnostics.")
    parser.add_argument("--out-dir", type=Path, default=Path("reports/figs"))
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    params = F1CarParams()
    k_kin_limit = np.tan(params.delta_max) / params.wheelbase
    print(f"Kinematic steering limit: delta_max={params.delta_max} rad, L={params.wheelbase} m -> |kappa|_max = {k_kin_limit:.4f} 1/m (R_min = {1.0/k_kin_limit:.2f} m)")
    print("Corner speed formula: v = sqrt(mu * (g + 0.5*rho*(ClfA+ClrA)*v^2 / m) / |kappa|), solved iteratively.\n")

    tracks = [
        ("Monza", Path("tracks/Monza.csv"), (800.0, 1200.0)),
        ("Silverstone", Path("tracks/Silverstone.csv"), (750.0, 1150.0)),
        ("test_oval", Path("tracks/test_oval.csv"), None),
    ]

    for name, csv_path, zoom in tracks:
        track = Track(csv_path)
        peaks = top_curvature_peaks(track, params, top_n=10)
        plot_track_diagnostics(name, csv_path, track, params, zoom, args.out_dir)

        print(f"=== {name} (L={track.length:.1f} m) Top {len(peaks)} |kappa| Peaks ===")
        print(f"{'s (m)':>8} | {'kappa':>9} | {'R (m)':>7} | {'atan(L*k)':>9} | {'>d_max?':>7} | {'v_est (km/h)':>12} | {'wL / wR (m)':>13}")
        print("-" * 80)
        for p in peaks:
            print(
                f"{p['s_m']:8.1f} | {p['kappa']:+9.4f} | {p['R_m']:7.2f} | {p['delta_kin_rad']:9.4f} | "
                f"{str(p['exceeds_delta_max']):>7} | {p['v_est_kmh']:12.1f} | {p['w_left_m']:5.2f} / {p['w_right_m']:5.2f}"
            )
        print()

    run_spline_sensitivity(params, args.out_dir)
    check_lut_consistency(Path("tracks/Monza.csv"), smooth_sigma_m=2.0)
    check_lut_consistency(Path("tracks/Silverstone.csv"), smooth_sigma_m=2.0)


if __name__ == "__main__":
    main()
