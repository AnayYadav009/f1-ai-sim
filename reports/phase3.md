# Phase 3 report
## Summary
**Gate 3 PASS:** The non-RL `BaselineDriver` completes **5 consecutive clean laps (0 off-track infractions)** on **both Monza and Silverstone** through `F1SingleEnv(eval_mode=True, track_smooth_sigma_m=2.0)` using `delta_max = 0.35 rad` (no physics changes needed). Monza passes up to **`speed_scale = 0.80`** (`124.88 s` best lap, `T1 |delta|/delta_max = 0.930`) and Silverstone passes up to **`speed_scale = 0.70`** (`175.34 s` best lap, `max |delta|/delta_max = 0.726`). At `0.90–1.00` (Monza) and `0.80–1.00` (Silverstone), the un-tuned Stanley controller saturates steering (`|delta|/delta_max = 1.000`) and spins backward near the centerline under high-speed cornering/traction, confirming that **Phase 4's speed-dependent steering parameterization and Phase 5's speed-capped curriculum (`0.70`–`0.80` start)** are well-motivated.

## Tasks completed
- **T2.4**: Updated `sim/speed_profile.py` default `profile_smooth_sigma_m = 6.0` (keeping `4.0` selectable), added combined-slip g-g ellipse coupling (`sqrt(max(0, 1 - (a_y / a_y_full)^2))` evaluated at `i_next` in backward pass and `i_curr` in forward pass, `safety_factor = 0.9` applied after ellipse), added longest braking zone helper, and added unit tests in `tests/test_speed_profile.py`. Files: `sim/speed_profile.py`, `tests/test_speed_profile.py`, `scripts/plot_speed_profiles.py`, `reports/figs/monza_speed_profile.png`, `reports/figs/silverstone_speed_profile.png`. Commit: `89fc36b`.
- **T3.1**: Implemented `BaselineDriver` and `SmoothedReferencePath` in `sim/baseline_driver.py` using the same smoothed centerline (`track_sigma=2.0`, `profile_sigma=6.0`), Stanley + curvature feedforward steering (`atan(L * kappa_ff)` with preview `clip(5 + 0.5*v, 6, 60)`), and `v * 0.3 s` lookahead longitudinal PI+FF controller with explicit pedal mapping. Files: `sim/baseline_driver.py`. Commit: `2e88292`.
- **T3.2 & T3.3**: Created `scripts/run_baseline.py` and ran the `(0.6, 0.7, 0.8, 0.9, 1.0)` speed-scale sweep for 5 laps on Monza and Silverstone. Gate 3 passed without needing `delta_max = 0.40`. Files: `scripts/run_baseline.py`. Commit: `5af7a9b`.

### Explicit Pedal Mapping (`BaselineDriver.act` $\leftrightarrow$ `F1Physics.step`)
In `sim/physics.py`:
- `pedal_cmd > 0` $\implies$ `f_drive = pedal_cmd * min(f_drive_max, p_max / max(v, 5.0))`, net `a_x = (f_drive - f_drag) / m`.
- `pedal_cmd < 0` $\implies$ `f_brake = (-pedal_cmd) * f_brake_max`, net `a_x = (-f_brake - f_drag) / m`.
Therefore, given `a_req = a_ff + 2.2 * (v_target - v) + 0.4 * integral_err` and `f_net_req = m * a_req + 0.5 * rho * cda * v^2`:
- If `f_net_req >= 0`: `pedal_cmd = clip(f_net_req / min(f_drive_max, p_max / max(v, 5.0)), 0.0, 1.0)`.
- If `f_net_req < 0`: `pedal_cmd = -clip((-f_net_req) / f_brake_max, 0.0, 1.0)`.

## Key numbers

### T2.4 Speed Profile & Longest Braking Zones (`track_sigma = 2.0 m`, `profile_sigma = 6.0 m`, `sf = 0.9`, g-g ellipse)
| Metric | Monza | Silverstone |
|---|---:|---:|
| Est. lap time (`1.0x` profile) | **100.18 s (`1:40.18`)** | **122.92 s (`2:02.92`)** |
| Profile `v_min` / `v_max` | 46.3 / 348.1 km/h | 52.8 / 331.4 km/h |
| Longest braking zone | **166.5 m** (`s=766.0 -> 932.5 m`, `348.1 -> 46.3 km/h`) | **129.0 m** (`s=4878.3 -> 5007.3 m`, `331.4 -> 137.2 km/h`) |
| Exceeds `200 m`? | **No** (`166.5 m < 200 m`) | **No** (`129.0 m < 200 m`) |
| Straight `85 -> 20 m/s` braking dist | 123.0 m | 123.0 m |

### Phase 3 Baseline Speed-Scale Sweep (5 laps, `eval_mode = True`)

#### Monza (`track_sigma = 2.0`, `profile_sigma = 6.0`)
| Scale | Laps | Off-Tracks | Best Lap (s) | Max `|d_center|` | Max `|delta|/delta_max` | T1 `|delta|/delta_max` | Status / First Failure |
|---:|---:|---:|---:|---:|---:|---:|---|
| 0.60 | 5 | 0 | 166.16 | 2.00 m | 0.898 | 0.898 | **PASS (5 clean)** |
| 0.70 | 5 | 0 | 142.54 | 2.02 m | 0.911 | 0.911 | **PASS (5 clean)** |
| **0.80** | **5** | **0** | **124.88** | **2.02 m** | **0.930** | **0.930** | **PASS (5 clean) — highest clean scale** |
| 0.90 | 0 | 0 | N/A | 2.00 m | 1.000 | 0.960 | CRASH @ lap 1 step 4208: `s=4118.6m`, `v=4.8 km/h` (prof `109.2`), `d=0.63m` (`wL=4.82, wR=4.69`), `k=-0.0038`, `cmd=0.350`, `delta=0.350` (`1.000`), `pedal=1.000` |
| 1.00 | 0 | 0 | N/A | 1.98 m | 1.000 | 1.000 | CRASH @ lap 1 step 878: `s=958.1m` (T1 exit), `v=34.8 km/h` (prof `65.2`), `d=-1.55m` (`wL=3.91, wR=4.51`), `k=0.0562`, `cmd=0.350`, `delta=0.350` (`1.000`), `pedal=0.597` |

#### Silverstone (`track_sigma = 2.0`, `profile_sigma = 6.0`)
| Scale | Laps | Off-Tracks | Best Lap (s) | Max `|d_center|` | Max `|delta|/delta_max` | Status / First Failure |
|---:|---:|---:|---:|---:|---:|---|
| 0.60 | 5 | 0 | 204.34 | 1.64 m | 0.721 | **PASS (5 clean)** |
| **0.70** | **5** | **0** | **175.34** | **1.65 m** | **0.726** | **PASS (5 clean) — highest clean scale** |
| 0.80 | 0 | 0 | N/A | 0.99 m | 1.000 | CRASH @ lap 1 step 815: `s=639.8m`, `v=11.6 km/h` (prof `137.2`), `d=0.06m` (`wL=6.73, wR=7.15`), `k=0.0114`, `cmd=-0.350`, `delta=-0.350` (`1.000`), `pedal=1.000` |
| 0.90 | 0 | 0 | N/A | 1.62 m | 1.000 | CRASH @ lap 1 step 735: `s=625.4m`, `v=5.3 km/h` (prof `170.4`), `d=-1.62m` (`wL=6.95, wR=6.77`), `k=0.0053`, `cmd=-0.350`, `delta=-0.350` (`1.000`), `pedal=1.000` |
| 1.00 | 0 | 0 | N/A | 1.27 m | 1.000 | CRASH @ lap 1 step 517: `s=435.3m`, `v=15.3 km/h` (prof `121.6`), `d=-1.27m` (`wL=7.30, wR=6.70`), `k=-0.0103`, `cmd=0.350`, `delta=0.350` (`1.000`), `pedal=1.000` |

## Plots / artifacts
- `reports/figs/monza_speed_profile.png`
- `reports/figs/silverstone_speed_profile.png`
- `sim/baseline_driver.py`
- `scripts/run_baseline.py`

## Surprises and deviations from the plan
- **No `delta_max = 0.40` needed:** Monza passed 5 clean laps at `scale = 0.80` with `T1 |delta|/delta_max = 0.930` (near the `0.9` target).
- **High-speed failures (`0.80+` on Silverstone, `0.90+` on Monza) are spin-outs, not wall hits:** Notice that at `scale=0.80` on Silverstone (`s=639.8m`), `d_center` was `0.06m` when it terminated — Stanley's un-damped `psi_err` + full `delta_max = 0.35 rad` at `137+ km/h` + full throttle (`pedal=1.0`) induces rear-axle spin (`|delta_psi| > pi/2`). This directly validates T4.2's speed-dependent steering limit `delta_lim(v) = min(delta_max, a_y_max * L / max(v, 5)^2)`.
- **Longest braking zone is `166.5 m` (< `200 m`):** No need to extend the v2 observation horizon beyond `250 m`.

## Open questions / decisions needed from the reviewer
None — Gate 3 passed. Ready to start **Phase 4** (`env_version = "v2"`, observations, speed-dependent steering, reward scaling, `training/eval_suite.py`) on your go-ahead.

## Next phase: ready to start?
Yes — **waiting for review** at Gate 3 per Working Rule 7.
