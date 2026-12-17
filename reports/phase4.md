# Phase 4 report (including T3.5)
## Summary
**T3.5** and **Phase 4** (`env_version = "v2"`) are complete and **PASS** all tests (`21 passed` in `pytest`). In T3.5, we verified that Gate 3's 5-lap passes ran in a single continuous episode (`max_steps = 100,000`, `0` wheel-edge `P_limit` events), diagnosed the `0.8`–`0.9` baseline spin-outs as **rear-axle friction-circle saturation under trail-braking** (`fc_r = 0.78–0.92`, `|beta| = 0.156`, `r_err = 0.548 rad/s`), and ran all 3 controller iterations (max clean scale remained `0.80` Monza / `0.70` Silverstone, so `profile_scale` defaults to **`0.70`**). In Phase 4, we implemented `env_version = "v2"` (52-dim obs with profile-sigma `6.0 m` curvature, speed-profile deltas, braking distance, and track widths; speed-dependent steering; `0.1x` reward scaling + overspeed shaping; `train_max_steps = 10,000`, `eval_max_steps = 50,000`; `training/eval_suite.py`; `obs_schema.json` + `run_snapshot.json` parity). **Stopping here before Phase 5 training.**

---

## Tasks completed
- **T3.5**: Audited single-episode 5-lap counting (`max_steps = 100,000`), captured 2 s failure-onset telemetry for Monza `0.9` and Silverstone `0.8`, and ran the 3-iteration controller sweep (`use_speed_steer_clamp`, `use_stanley_damping`, `use_traction_ellipse`). Files: `sim/baseline_driver.py`, `scripts/run_baseline.py`. Commit: `dfc2bba`.
- **T4.1–T4.3**: Implemented `env_version = "v2"` in `sim/env_single.py` (52-dim obs, `track_smooth_sigma_m = 2.0`, `profile_smooth_sigma_m = 6.0`, `profile_scale = 0.70`, `steer_param = "raw" | "speed_dependent"`, optional `cmd_lowpass_alpha`, `reward_scale = 0.1`, `overspeed_shaping_k = 0.1`, `max_steps = 10,000`), preserving `v1` unchanged. Files: `sim/env_single.py`. Commit: `fc7bc26`.
- **T4.4–T4.6**: Created `training/eval_suite.py` (start line + top-10 sharpest corners at `150 m` & `250 m` lead at `profile_scale * v_profile`), removed `StopTrainingOnNoModelImprovement` from default `training/train.py` (replaced with `EvalSuiteCallback`), updated `training/export_onnx.py`, `scripts/eval_replay.py`, `training/train_mvp.ipynb`, and added v2 + ONNX parity tests in `tests/test_env.py`. Commit: `0103a6a`.

---

## Key numbers

### T3.5a Lap Counting & `P_limit` Audit
- **Episode structure:** Single continuous episode (`env.reset(options={"eval_mode": True})` once, `max_steps = 100,000` = `2,000 s` $\gg$ `5 * 204.34 s = 1,021.7 s`). Laps count on forward start/finish crossing (`_prev_s > 0.7L`, `proj.s < 0.3L`, `_lap_distance >= 0.8L`).
- **`P_limit` wheel-edge events:** `0` across all passing runs (`Monza 0.6–0.8`, `Silverstone 0.6–0.7`).

### T3.5b Failure-Onset Telemetry & Diagnosed Cause
Pacejka peak slip angle: `alpha_peak = tan(pi / (2 * 1.35)) / 10.0 = 0.2318 rad` (`13.28 deg`).
- **Monza `scale = 0.90`:** First onset at step `2641` (`t = 52.82 s`, `s = 2580.1 m`, `v = 110.3 km/h`, `kappa = -0.0122`): **`|beta| = 0.156 rad`**. Over the preceding 0.6 s (`step 2612 -> 2641`), trail-braking mid-corner (`pedal = -0.17 -> -0.31`, `Fx_r_req = -3572 N`) saturated the rear friction circle (`fc_r = 0.91–0.92`), cutting `Fy_r` (`-6215 -> -5653 N`) and driving `alpha_r` from `+0.065` to `+0.201 rad` even while countersteering (`delta = +0.054 rad`).
- **Silverstone `scale = 0.80`:** First onset at step `771` (`t = 15.42 s`, `s = 604.0 m`, `v = 168.6 km/h`, `kappa = +0.0057`): **`r_err = 0.548 rad/s`**. Braking hard mid-corner (`pedal = -0.26 -> -0.60`, `Fx_r_req = -6877 N`) dropped `fc_r` to **`0.78`** (`Fy_r` cut `7022 -> 5403 N`) and doubled `|alpha_r|` (`0.062 -> 0.125 rad`), triggering a spin.
- **Diagnosed cause:** Rear friction-circle saturation during mid-corner braking (`fc_r = 0.78–0.92`) combined with un-damped Stanley yaw response.

### T3.5c Controller Iteration Results (Max Clean Scale Before vs. After)
| Track | Before T3.5 | Iter 1 (`speed_steer_clamp`) | Iter 2 (`+stanley_damping`) | Iter 3 (`+traction_ellipse`) | Max Clean Scale (Overall) |
|---|---|---|---|---|---|
| **Monza** | **0.80** (`124.88s`) | **0.80** (`124.88s`) | `< 0.80` (drifted wide at `s=1671.5m`) | `< 0.80` | **0.80** |
| **Silverstone** | **0.70** (`175.34s`) | `< 0.80` (`s=626.0m`, `|d|/dm=0.684`) | `< 0.80` | `< 0.80` | **0.70** |

Per Phase 4 adjustment: `profile_scale` default for `v2` = **`0.70`** (lowest max clean scale across tracks).

### Phase 4 `max_steps` Justification
- At `profile_scale = 0.70`, Silverstone takes `~175.34 s` (`8,767 steps` at `50 Hz`).
- **`train_max_steps = 10,000`** (`200 s`) fits a full lap at `0.70` scale with margin, and truncation remains bootstrapped (`TimeLimit.truncated = True`).
- **`eval_max_steps = 50,000`** (`1,000 s`) fits 5 consecutive laps on Silverstone (`~877 s` at `0.70` scale).

### `env_version = "v2"` Observation Schema (`obs_dim = 52`)
| Index | Feature Name | Description / Scaling |
|---:|---|---|
| `0` | `vx_norm` | `clip(vx / 100.0, -1, 1)` |
| `1` | `vy_norm` | `clip(vy / 30.0, -1, 1)` |
| `2` | `r_norm` | `clip(r / 2.5, -1, 1)` |
| `3` | `delta_norm` | `clip(delta / delta_max, -1, 1)` |
| `4` | `d_norm` | `clip(d_center / w_half, -1, 1)` |
| `5` | `sin_d_psi` | `sin(psi - psi_track)` |
| `6` | `cos_d_psi` | `cos(psi - psi_track)` |
| `7` | `prev_steer_cmd` | Previous steering command `[-1, 1]` |
| `8` | `prev_pedal_cmd` | Previous pedal command `[-1, 1]` |
| `9` | `w_left_norm` | `clip(w_left / 15.0, 0, 1)` |
| `10` | `w_right_norm` | `clip(w_right / 15.0, 0, 1)` |
| `11..25` | `lidar_-90deg` .. `lidar_+90deg` | 15 forward LiDAR rays / `220.0 m` |
| `26..45` | `curv_5m` .. `curv_250m` | 20 profile-sigma (`6.0 m`) curvature samples (`tanh(12 * kappa)`) at `{5,10,15,20,25,30,35,40,45,50,65,80,95,110,125,140,165,190,220,250} m` |
| `46..50` | `v_prof_diff_0m` .. `v_prof_diff_200m` | `(profile_scale * v_profile(s + d) - vx) / 100.0` for `d in {0, 25, 50, 100, 200} m` |
| `51` | `brake_dist_norm` | Distance ahead to first `profile_scale * v_profile < vx` / `250.0 m` (`1.0` if none) |

## Plots / artifacts
- `training/eval_suite.py`
- `reports/phase4.md`

## Surprises and deviations from the plan
- Iteration 2's `alpha_lp = 0.35` steering low-pass introduced enough phase lag to make Monza `0.80` drift wide in Curva Grande (`s = 1671.5 m`). Keeping `cmd_lowpass_alpha = None` (default off) in `v2` avoids forcing that lag on the RL policy.

## Open questions / decisions needed from the reviewer
None — ready to run Phase 5 ablations (`A0..A4` over 3 seeds) on your go-ahead.

## Next phase: ready to start?
Yes — **stopping here before Phase 5 training** for review per instructions.
