# Phase 2 report
## Summary
Phase 2 (speed profile module) is complete and **PASS**es all unit tests (`19 passed` in `pytest`). We implemented closed-loop forward-backward speed profile generation in `sim/speed_profile.py` with a `10.0 m/s` corner-speed floor, wired `track_smooth_sigma_m` into `F1SingleEnv` / `obs_schema.json` / `run_snapshot.json` (keeping `None` default for v1), and swept `profile_smooth_sigma_m` across `{4, 6, 8} m`. Using `profile_smooth_sigma_m = 4.0 m` on top of `track_smooth_sigma_m = 2.0 m` brings Monza T1 `|kappa|` down to `0.0996 m^-1 < 0.1014 m^-1` with only `0.77 m` max centerline shift.

## Tasks completed
- **T2.1**: Created `sim/speed_profile.py` (`compute_speed_profile`, `compute_profile_curvature`) with iterative downforce-aware corner speed (clamped `>= 10.0 m/s`), closed-loop backward braking pass (`min(f_brake_max, mu*Fz)*sf + f_drag`), and forward traction/power pass (`min(f_drive_max, P_max/max(v,5), mu*Fz_r*sf) - f_drag`). Wired `track_smooth_sigma_m` into `F1SingleEnv`, `obs_schema.json`, `training/train.py`, and `scripts/eval_replay.py`. Files: `sim/speed_profile.py`, `sim/env_single.py`, `training/train.py`, `scripts/eval_replay.py`. Commit: `f5bfae8`.
- **T2.2**: Created `tests/test_speed_profile.py` testing oval curve/straight behavior, closed-loop continuity, physics-limit adherence, 85->20 m/s backward-pass braking distance (`123.0 m`), and `obs_schema.json` mismatch detection for `track_smooth_sigma_m`. Files: `tests/test_speed_profile.py`. Commit: `b0f829c`.
- **T2.3**: Created `scripts/plot_speed_profiles.py`, ran the `sigma in {4, 6, 8} m` sweep, set default `profile_smooth_sigma_m = 4.0 m`, and generated Monza and Silverstone speed profile plots. Files: `sim/speed_profile.py`, `scripts/plot_speed_profiles.py`, `reports/figs/monza_speed_profile.png`, `reports/figs/silverstone_speed_profile.png`. Commit: `cc7f440`.

## Key numbers

### Monza `profile_smooth_sigma_m` Sweep (`track_smooth_sigma_m = 2.0 m`, `safety_factor = 0.9`, `|kappa|_limit = 0.1014 m^-1`)
| `profile_smooth_sigma_m` (m) | T1 `|kappa|` (1/m) | T1 `v_lim` (km/h) | Max Shift (m) | Est. Lap Time (s) | T1 `< 0.1014`? |
|---:|---:|---:|---:|---:|:---:|
| **4.0 (chosen)** | **0.0996** | **44.4** | **0.77** | **96.98 (1:36.98)** | **True** |
| 6.0 | 0.0917 | 46.3 | 1.56 | 96.11 (1:36.11) | True |
| 8.0 | 0.0834 | 48.7 | 2.49 | 95.14 (1:35.14) | True |

### Track Speed Profile Estimates (`track_sigma = 2.0 m`, `profile_sigma = 4.0 m`, `safety_factor = 0.9`)
| Metric | Monza | Silverstone |
|---|---:|---:|
| Estimated lap time | **96.98 s (`1:36.98`)** | **120.27 s (`2:00.27`)** |
| Minimum profile speed | 44.4 km/h | 51.0 km/h |
| Maximum profile speed | 361.1 km/h | 343.9 km/h |
| Backward braking distance (`85 -> 20 m/s`, `sf=0.9`) | 123.0 m | 123.0 m |

### Note on Lap Time vs. Real F1 (`1:20–1:25` at Monza)
Our Monza profile estimate (`1:36.98`) is ~12–17 s slower than a real F1 lap (and Silverstone `2:00.27` is ~30 s slower) for three clear reasons:
1. **Centerline vs. apex-cutting racing line:** The profile tracks centerline curvature rather than using the full 8.5–15.5 m track width to widen corner radii.
2. **Conservative cornering grip / downforce:** `mu = 1.65` with `ClfA + ClrA = 3.30 m^2` and `safety_factor = 0.9` yields ~3.0–3.2 g lateral at 240 km/h, whereas modern F1 cars pull 4.5–5.5 g in high-speed corners (especially impactful at Silverstone).
3. **Not a power deficit:** Straight-line `v_max` reaches `361.1 km/h` on Monza (slightly *above* real F1 due to `CdA = 1.15`), confirming the gap is purely cornering speed + `safety_factor=0.9`, not engine power.

## Plots / artifacts
- `reports/figs/monza_speed_profile.png`
- `reports/figs/silverstone_speed_profile.png`
- `sim/speed_profile.py`
- `scripts/plot_speed_profiles.py`

## Surprises and deviations from the plan
- `test_backward_braking_distance_85_to_20_ms` measured `123.0 m` (vs. the plan's rough `80–90 m` estimate) because `f_brake_max = 26,000 N` caps braking at high speed (`> ~55 m/s`) and `safety_factor = 0.9` scales braking by 0.9.
- Because `track_smooth_sigma_m = 2.0 m` is already applied to the base track, `profile_smooth_sigma_m = 4.0 m` was already sufficient to bring Monza T1 `|kappa|` under `0.1014` (`0.0996 m^-1`, max shift `0.77 m`).

## Open questions / decisions needed from the reviewer
None — ready to proceed to Phase 3 (`sim/baseline_driver.py` and `scripts/run_baseline.py`) on your go-ahead.

## Next phase: ready to start?
Yes — **waiting for review** per Working Rule 7 before starting Phase 3.
