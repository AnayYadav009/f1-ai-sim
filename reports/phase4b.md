# Phase 4b report (pre-training: T3.6, T4.7–T4.9, T5.0 & Pilot)
## Summary
All pre-training follow-ups (`T3.6`, `T4.7–T4.9`, `T5.0`) and all three **Monza Pilot** runs (**A2** 500k, **A4** 500k, **BC+SAC** 200k) completed with **zero aborts** and `21 passed` in `pytest`. **A4 (`speed_dependent` steering, `gamma=0.995`) was the clear winner**: it reached **`17/20 (85.0%)` corner survival** and **`mean_ep_rew = +164.57`**, reduced `mean |steer rate|` **6×** vs. A2 (`0.273` vs `1.658 rad/s`), completely eliminated stall terminations (`0/20` vs `20/20` in both A2 and BC+SAC), survived Monza Turn 1 cleanly on all evaluated episodes, and lasted the full `10,000` steps on `9/20` episodes. **BC+SAC** hit **`16/20 (80.0%)` peak** in just 200k steps (`BC MSE = 0.00010`), proving the T5.0 demo pipeline works. **Stopping here before the full Phase 5 matrix.**

## Tasks completed
- **T3.6**: Added braking traction-ellipse cap, rear-axle friction-circle headroom cap (`fc_r >= 0.95`), and `<= 1.20 * a_ff` PI brake cap behind `use_brake_ellipse` (`--brake-ellipse`). Files: `sim/baseline_driver.py`, `scripts/run_baseline.py`. Commit: `42f6fcb`.
- **T4.7**: Created `scripts/audit_v2_baseline.py` and added `predict_env_fn` to `training/eval_suite.py`. Confirmed `BaselineDriver` at `0.70` through `v2` matches `v1` identically (`142.54 s` Monza, `175.34 s` Silverstone, `0` off-tracks), logged stats for all 52 features, and verified `eval_suite` passes **`20/20 (100.0%)`** on both tracks. Files: `scripts/audit_v2_baseline.py`, `training/eval_suite.py`. Commit: `f979b03`.
- **T4.8–T4.9**: Updated `v2` training resets in `sim/env_single.py` to use `U(0.60, 1.05)` / `U(0.70, 1.05)` × `profile_scale * v_profile(s)` (no fixed 55–88 m/s range), `+-1.0 m` / `+-0.05 rad` jitter, and per-episode `profile_scale ~ U(0.50, scale_cap)` with callback-writable `set_profile_scale_cap()`. Recorded in `run_snapshot.json`. Files: `sim/env_single.py`, `training/train.py`, `tests/test_env.py`. Commit: `0e5335a`.
- **T5.0**: Built `training/collect_demos.py` and collected **300,000 DART-style samples** each for Monza (`76 episodes`) and Silverstone (`75 episodes`) at scales `{0.5, 0.6, 0.7}` with Gaussian action noise (clean action recorded as label), perturbation spawns (`+-1.5 m`, `+-0.1 rad`), and schema JSONs in `data/` (gitignored). Commit: `a669b7d`.
- **Pilot**: Built `training/run_pilot.py` and ran **A2** (500k), **A4** (500k), **BC+SAC** (200k), and **Baseline** reference on Monza (`n_envs=4`). Results saved to `reports/pilot_*.csv` and `reports/pilot_summary_*.json`.

## Key numbers

### T3.6 Baseline Sweep (with `--speed-steer-clamp --traction-ellipse --brake-ellipse`)
| Track | `0.70` | `0.80` | `0.90` | `1.00` | Max Clean Scale |
|---|---:|---:|---:|---:|---:|
| **Monza** | PASS (`142.58s`) | **PASS (`124.94s`)** | CRASH (`s=2591.7m`) | CRASH (`s=962.2m`) | **0.80** |
| **Silverstone** | **PASS (`175.44s`)** | CRASH (`s=627.6m`) | CRASH (`s=628.5m`) | CRASH (`s=432.5m`) | **0.70** |

### T4.7 `BaselineDriver` through `F1SingleEnv v2` (`profile_scale = 0.70`, 5 continuous laps)
- **Monza:** `5/5` clean laps, `best = 142.54 s` (`v1`: `142.54 s`, **0.00% diff**), `offtracks = 0`, **`eval_suite = 20/20 (100.0%)`**.
- **Silverstone:** `5/5` clean laps, `best = 175.34 s` (`v1`: `175.34 s`, **0.00% diff**), `offtracks = 0`, **`eval_suite = 20/20 (100.0%)`**.
- **52-feature saturation audit (79,599 combined steps):** `0` constant features; `0%` clipping on `v_prof_diff_*` (`[-0.589, +0.495]`), `curv_*` (`[-0.801, +0.695]`), and `w_*_norm` (`[0.242, 0.599]`). Only 3 features exceeded 2% at `1.000` (all physically expected): `cos_d_psi` (`75.1%`, aligned with centerline), `lidar_+0deg` (`23.2%`, straights > 220 m), `brake_dist_norm` (`4.6%`, no braking point within 250 m).
- **`eval_suite` success criterion:** Survive spawn corner and `300 m` beyond (`dist_covered >= lead_m + 300 m`) with zero termination (off-track, heading, or stall) inside `3,000` steps.

### T4.8 Monza `v2` Spawn Speed Distribution (`n = 500`, `profile_scale_cap = 0.70`)
`min = 21.3`, `p25 = 85.3`, `median = 124.1`, `p75 = 159.7`, `max = 238.4 km/h`:
| Range (km/h) | `[0,50)` | `[50,100)` | `[100,150)` | `[150,200)` | `[200,250)` | `[250,300)` |
|---|---:|---:|---:|---:|---:|---:|
| Count | 30 | 136 | 175 | 134 | 25 | 0 |

### T4.9 Shaping Units & Per-Step Reward Magnitudes
In `sim/env_single.py` (`env_version="v2"`), the overspeed term is applied **before** multiplying the entire reward by `reward_scale = 0.1`:
`reward = 0.1 * (ds + R_lap - 0.05 - smooth_pen - cmd_smooth_pen - p_limit - k * max(0, v - v_prof) / 100.0 - 150.0 * terminated)`

| Term | Unscaled | Scaled (`× 0.1`) |
|---|---:|---:|
| Progress `ds` at `30 m/s` / `60 m/s` | `+0.60` / `+1.20` | `+0.060` / `+0.120` |
| Living cost | `-0.05` | `-0.005` |
| Overspeed `k = 0.1` (`+10` / `+20 m/s`) | `-0.01` / `-0.02` | `-0.001` / `-0.002` |
| Overspeed `k = 0.5` (`+10` / `+20 m/s`) | `-0.05` / `-0.10` | `-0.005` / `-0.010` |
| Overspeed `k = 2.0` (`+10` / `+20 m/s`) | `-0.20` / `-0.40` | `-0.020` / `-0.040` |
| Steer-rate penalties (at `delta_norm` step `0.1`) | `-0.0015` | `-0.00015` |
| Wheel-edge `P_limit` | `-0.35` | `-0.035` |
| Terminal penalty (`terminated=True`) | `-150.0` | `-15.0` |
| Lap completion bonus `R_lap` | `+200.0` | `+20.0` |

### Pilot Comparison (Monza, `n_envs = 4`, `v2`, `k = 0.1`, `profile_scale_cap = 0.70`)
| Run | Steps | Active `sps` | Peak `eval_suite` | Final `eval_suite` | Final `mean_ep_rew` | Laps | `ent_coef` (final) | `critic_loss` (final) | Causes (`off / hdg / stl / trunc`) | Mean `|steer rate|` | Aborted? |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|:---:|
| **Baseline (ref)** | — | — | `20/20` (T4.7) | `20/20` (T4.7) | — | 5 | — | — | `0 / 0 / 0 / 20` | `0.024 rad/s` | — |
| **A2** (`γ=0.998, raw`) | 500k | ~66–200 | `9/20 (45%)` | `7/20 (35%)` | `+89.10` | 0 | `0.0034` | `0.0255` | `0 / 0 / 20 / 0` | `1.658 rad/s` | No |
| **A4** (`γ=0.995, spd-dep`) | 500k | ~130* | **`17/20 (85%)`** | **`17/20 (85%)`** | **`+164.57`** | 0 | `0.0025` | `0.0046` | **`10 / 1 / 0 / 9`** | **`0.273 rad/s`** | No |
| **BC+SAC** (`γ=0.995, raw`) | 200k | ~186–199 | `16/20 (80%)` | `15/20 (75%)` | `+79.61` | 0 | `0.0032` | `0.0192` | `0 / 0 / 20 / 0` | `1.222 rad/s` | No |

*(`A4` ran at `130–137 sps` through 300k steps; laptop slept overnight after 300k, inflating reported average `wall_s`/`sps`.)*

### First 3 Failure Locations (from 20-episode `diagnose_policy`)
- **A2 (all stalls):** ep 0 `s=928.3m, v=0.0 km/h, d=1.19m, k=-0.0915`; ep 1 `s=925.7m, v=0.0 km/h, d=0.56m, k=-0.0597`; ep 2 `s=2111.7m, v=0.0 km/h, d=-0.59m, k=0.0008`.
- **A4 (all Lesmo 1/2 — survived T1!):** ep 0 `s=2571.1m, v=121.4 km/h, d=5.30m, k=-0.0118`; ep 2 `s=2640.3m, v=33.3 km/h, d=1.93m, k=-0.0011`; ep 6 `s=2579.1m, v=120.3 km/h, d=5.16m, k=-0.0119`.
- **BC+SAC (all stalls):** ep 0 `s=904.9m, v=0.0 km/h, d=2.01m, k=0.0001`; ep 1 `s=900.2m, v=0.0 km/h, d=1.69m, k=0.0001`; ep 2 `s=2171.5m, v=0.0 km/h, d=0.15m, k=-0.0060`.

## Plots / artifacts
- `reports/pilot_A2.csv`, `reports/pilot_A4.csv`, `reports/pilot_BC_SAC.csv`
- `reports/pilot_summary_baseline.json`, `reports/pilot_summary_a2.json`, `reports/pilot_summary_a4.json`, `reports/pilot_summary_bc.json`
- `data/demos_monza_v2.npz` + `data/demos_monza_v2_schema.json` (gitignored)
- `data/demos_silverstone_v2.npz` + `data/demos_silverstone_v2_schema.json` (gitignored)

## Surprises and deviations from the plan
1. **`raw` steering causes 100% stall terminations (`20/20`)** in both A2 (`1.658 rad/s`) and BC+SAC (`1.222 rad/s`), whereas **`speed_dependent` steering (A4)** drops `mean |steer rate|` by 6× (`0.273 rad/s`), eliminates stalls completely (`0/20`), and clears Monza T1!
2. **`BC+SAC` initial dip (`-11.22` at 25k):** SB3 initializes `ent_coef = 1.0` with `learning_starts = 0`, so early random-critic updates momentarily destabilized the BC policy (MSE `0.00010`) before it recovered to `16/20 (80%)` by 175k. Running BC+SAC with **`speed_dependent` demos + lower initial `ent_coef` (e.g. `0.05`)** is a strong Phase 5 candidate.
3. **Minor harness note:** `pilot_summary_baseline.json` showed `eval_suite_surv = 0.0` only because `diagnose_policy` passed a closure referencing its own `env` instead of `predict_env_fn`; T4.7 (`scripts/audit_v2_baseline.py`) properly verified **`20/20 (100.0%)`**.

## Open questions / decisions needed from the reviewer
1. For the full Phase 5 matrix, should we standardize on **`speed_dependent` steering** and test **`k in {0.1, 0.5, 2.0}`** (since `k = 0.1` overspeed penalty is only `-0.002` scaled at `+20 m/s` vs `+0.120` progress at `60 m/s` — tiny!)?
2. Should we also collect T5.0 demos with `steer_param = "speed_dependent"` and test **BC+SAC with `speed_dependent` + lower initial `ent_coef`**?

## Next phase: ready to start?
Yes — **stopping here before Phase 5** for review per instructions.
