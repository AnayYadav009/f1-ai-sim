# Phase 1 report
## Summary
Phase 1 (track geometry diagnostics) is complete. **Gate 1 FLAG:** Monza Turn 1 (`s = 929.5 m`) has a raw cubic-spline peak of `|kappa| = 0.1152 m^-1` (`R = 8.68 m`, kinematic steer `atan(L * |kappa|) = 0.3931 rad > delta_max = 0.35 rad`), and even after `smooth_sigma_m = 2.0 m` Gaussian smoothing its centerline peak is `|kappa| = 0.1092 m^-1` (`0.3746 rad > 0.35 rad`), which exceeds the kinematic steering limit `tan(delta_max)/L = 0.1014 m^-1` (exact) / `0.0997 m^-1` (plan threshold). All other corners on Monza (`max 0.2609 rad`) and Silverstone (`max 0.3182 rad`) are kinematically feasible on the centerline; Monza T1 is only feasible by cutting across the `8.23–9.09 m` track width to widen the effective radius, or by increasing `delta_max` / smoothing further. Per Gate 1, we did **not** change `delta_max` and are stopping for review.

## Tasks completed
- **T1.1**: Created `scripts/track_diagnostics.py` to plot `kappa(s)` + raw CSV spacing and compute the top 10 `|kappa|` peaks, kinematic steer `atan(L*kappa)`, and iterative downforce-aware corner speed `v = sqrt(mu * (g + 0.5*rho*(ClfA+ClrA)*v^2/m) / |kappa|)`. Files: `scripts/track_diagnostics.py`. Commit: `973a625`.
- **T1.2**: Added spline sensitivity analysis comparing raw periodic cubic spline, `UnivariateSpline` (`rms = 0.05, 0.20, 0.50 m`), and periodic Gaussian low-pass (`sigma = 2, 4, 8 m`). Files: `scripts/track_diagnostics.py`. Commit: `b7be918`.
- **T1.3**: Added optional `smooth_sigma_m: float | None = None` to `Track.__init__` in `sim/track.py` with arc-length re-parameterization and unit tests. Chosen candidate: `smooth_sigma_m = 2.0 m` (removes CSV discretization noise with only `0.21 m` max centerline shift, preserving corner shapes). Files: `sim/track.py`, `tests/test_track.py`. Commit: `4317f03`.
- **T1.4**: Added T1 width and LUT consistency checks (`left_bound`, `right_bound`, segment closure, and inner-wall foldover `|kappa|*w_inner < 1.0`). All 16 `pytest` tests pass. Files: `scripts/track_diagnostics.py`, `tests/test_track.py`. Commit: `89e808d`.

## Key numbers

### Monza Top 10 `|kappa|` Peaks (Raw Periodic Cubic Spline)
`delta_max = 0.35 rad`, `L = 3.60 m` $\implies$ `|kappa|_max = tan(0.35)/3.6 = 0.1014 m^-1` (`R_min = 9.86 m`).

| `s` (m) | `kappa` (1/m) | `R` (m) | `atan(L*k)` (rad) | `> delta_max`? | `v_est` (km/h) | `wL / wR` (m) |
|---:|---:|---:|---:|:---:|---:|---:|
| 929.5 | -0.1152 | 8.68 | 0.3931 | **True** | 43.5 | 4.82 / 4.03 |
| 2147.6 | +0.0742 | 13.48 | 0.2609 | False | 54.7 | 3.74 / 4.37 |
| 974.5 | +0.0719 | 13.92 | 0.2531 | False | 55.7 | 4.42 / 4.39 |
| 2192.6 | -0.0667 | 14.99 | 0.2356 | False | 57.9 | 4.68 / 3.87 |
| 3951.6 | +0.0446 | 22.40 | 0.1593 | False | 72.0 | 4.21 / 4.38 |
| 4141.6 | +0.0425 | 23.55 | 0.1517 | False | 74.0 | 4.46 / 4.94 |
| 2872.6 | -0.0290 | 34.53 | 0.1039 | False | 92.0 | 4.57 / 4.14 |
| 2602.6 | -0.0211 | 47.34 | 0.0759 | False | 111.3 | 4.27 / 4.38 |
| 5136.2 | -0.0178 | 56.03 | 0.0642 | False | 123.9 | 4.95 / 4.95 |
| 5226.2 | -0.0166 | 60.41 | 0.0595 | False | 130.2 | 5.40 / 5.14 |

### Silverstone Top 5 `|kappa|` Peaks (for comparison)
| `s` (m) | `kappa` (1/m) | `R` (m) | `atan(L*k)` (rad) | `> delta_max`? | `v_est` (km/h) | `wL / wR` (m) |
|---:|---:|---:|---:|:---:|---:|---:|
| 1044.5 | +0.0915 | 10.93 | 0.3182 | False | 49.0 | 7.00 / 7.16 |
| 5512.4 | +0.0694 | 14.40 | 0.2450 | False | 56.7 | 6.44 / 7.27 |
| 889.5 | -0.0525 | 19.04 | 0.1869 | False | 65.9 | 7.95 / 7.41 |
| 1249.5 | +0.0438 | 22.85 | 0.1563 | False | 72.8 | 6.59 / 6.74 |
| 5592.4 | -0.0432 | 23.17 | 0.1541 | False | 73.4 | 7.13 / 7.09 |

### Smoothing Comparison (Monza T1 & Silverstone T3)
| Method | Monza T1 `|kappa|` | T1 `atan(L*k)` | `> delta_max`? | Silverstone T3 `|kappa|` | Max Centerline Shift |
|---|---:|---:|:---:|---:|---:|
| Periodic cubic (raw) | 0.1152 | 0.3931 | True | 0.0915 | 0.00 m |
| `UnivariateSpline` (`rms=0.05m`) | 0.1442 | 0.4789 | True | 0.0950 | N/A |
| `UnivariateSpline` (`rms=0.20m`) | 0.0875 | 0.3051 | False | 0.0647 | N/A |
| `UnivariateSpline` (`rms=0.50m`) | 0.0886 | 0.3089 | False | 0.0630 | N/A |
| Gaussian (`sigma=2m`) | 0.1092 | 0.3746 | True | 0.0842 | 0.21 m |
| Gaussian (`sigma=4m`) | 0.1024 | 0.3531 | True | 0.0781 | 0.79 m |
| Gaussian (`sigma=8m`) | 0.0854 | 0.2982 | False | 0.0685 | 2.53 m |

### T1.4 LUT & Width Consistency (`smooth_sigma_m = 2.0 m`)
- **Monza:** length `5790.69 m` (raw) $\to$ `5789.69 m` (smoothed); T1 width `8.23–9.09 m`; boundary LUT max error `1.51e-13 m`; `segments_closed = True`; max inner-wall fold factor `|kappa|*w_inner = 0.444 < 1.0`.
- **Silverstone:** length `5887.37 m` (raw) $\to$ `5886.27 m` (smoothed); T1-area width `14.47–15.57 m`; boundary LUT max error `1.24e-13 m`; `segments_closed = True`; max inner-wall fold factor `0.589 < 1.0`.

## Plots / artifacts
- `reports/figs/monza_kappa_full.png`
- `reports/figs/monza_kappa_zoom.png`
- `reports/figs/monza_t1_smoothing_comparison.png`
- `reports/figs/silverstone_kappa_full.png`
- `reports/figs/silverstone_kappa_zoom.png`
- `reports/figs/test_oval_kappa_full.png`

## Surprises and deviations from the plan
- The exact kinematic curvature limit for `delta_max = 0.35 rad`, `L = 3.60 m` is `tan(0.35) / 3.6 = 0.1014 m^-1` (slightly higher than the `0.0997` approximate note in the plan), and Monza T1 still exceeds it under both raw (`0.1152`) and `sigma = 2.0 m` (`0.1092`) / `sigma = 4.0 m` (`0.1024`) smoothing.
- `UnivariateSpline` with `rms = 0.05 m` actually *increased* the peak to `0.1442` due to raw CSV point-spacing jitter, confirming that Gaussian low-pass (`sigma = 2.0 m`) is much cleaner.

## Open questions / decisions needed from the reviewer
1. **Gate 1 decision on Monza T1 (`|kappa| = 0.1092 > 0.1014`):** Should we:
   - Keep `delta_max = 0.35 rad` and `smooth_sigma_m = 2.0 m` (relying on cutting the `~8.8 m` chicane width in Phase 3's baseline controller / Phase 4+ RL), OR
   - Increase `delta_max` (e.g., to `0.42 rad` $\approx 24^\circ$, which F1 cars reach in tight hairpins/chicanes like Monaco/Monza T1), OR
   - Increase `smooth_sigma_m` (though `sigma = 8 m` shifts the centerline by `2.53 m`)?
2. Should `smooth_sigma_m = 2.0` be enabled by default in `F1SingleEnv` / `speed_profile` for Phase 2–3, or kept opt-in?

## Next phase: ready to start?
**Waiting for review** (per Working Rule 7 and Gate 1 flag). Ready to start Phase 2 (`sim/speed_profile.py`) as soon as you confirm the Gate 1 decision.
