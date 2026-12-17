# Phase 5a report (D1–D4 Diagnostics, Speed-Dependent BC Data & Stage 1 Batch 1)

## Summary
All four diagnostic items (**D1–D4**), the `speed_dependent` **BC demonstration regeneration** (`300,000` samples, `0.1400%` steering labels clipped), and **Stage 1 batch 1 (`S1`, `S2`, `S3` on Monza seed 0)** are complete. **D1** proved that `profile_smooth_sigma_m = 6.0` underestimates peak curvature at tight double-apex/short corners (overestimating safe corner speed by **`+43.1 km/h`** vs raw / **`+38.2 km/h`** vs driven at Silverstone `s = 627.6 m`, and **`+9.5 km/h`** vs driven at Monza Lesmo `s = 2591.7 m`), while **A4** failed all 10 Lesmo episodes because it entered **30–75% faster** than `0.70 * v_profile` (`max v/v_prof = 1.36–1.74`) with steering saturated at `100%` of `delta_lim(v)`. **D2** showed that both `A2` and `BC+SAC` (`raw` steering) **voluntarily brake to a standstill on-track** rather than spinning out, confirming stall termination receives the identical `-150.0` unscaled (`-15.0` scaled) penalty. **S3 (`BC+SAC`, `speed_dependent`, `k = 0.5`, 15k critic warm-up, initial `ent_coef = 0.05`) achieved the breakthrough: `5/5` consecutive clean laps on Monza (`best = 116.06 s`, `0.814×` baseline `142.54 s`), `D3 = 60/60 (100.0%, Wilson 95% CI [0.940, 1.000])`, and `0` terminations over `20/20` eval episodes.** Both from-scratch runs **S1** (`k = 0.5`, killed at `325k` with `D3 = 8.3%`) and **S2** (`k = 2.0`, killed at `200k` with `D3 = 5.0%`) triggered the `200k+` kill rule without completing a lap. **Stopping here before Stage 2.**

---

## Tasks completed
- **D1 (`scripts/phase5a_diagnostics.py`)**: Generated 300 m window plots ([d1_monza_lesmo.png](file:///c:/Anay/Programming/Projects/f1-ai-sim/reports/figs/d1_monza_lesmo.png), [d1_silverstone_628.png](file:///c:/Anay/Programming/Projects/f1-ai-sim/reports/figs/d1_silverstone_628.png), [d1_monza_t1_exit.png](file:///c:/Anay/Programming/Projects/f1-ai-sim/reports/figs/d1_monza_t1_exit.png)), speed-overestimate audit at Monza `0.9` / Silverstone `0.8`, and 3 s pre-failure telemetry for 10 A4 Lesmo crashes.
- **D2 (`scripts/phase5a_diagnostics.py`)**: Logged last 8 s before termination for 5 stall episodes each in `A2` and `BC+SAC`, and verified stall penalty in [env_single.py](file:///c:/Anay/Programming/Projects/f1-ai-sim/sim/env_single.py#L431-L447).
- **D3 & D4 (`training/eval_suite.py`, `training/run_pilot.py`, `training/run_stage1.py`)**: Implemented `evaluate_d3()` (`3` jitter variants per spawn, `n = 60`, Wilson 95% CI, full-lap eval at `profile_scale = 0.70`, `eval_max_steps = 50,000`, `speed_ratio` mean/p10/p90), fixed `predict_env_fn` in `diagnose_policy`, re-evaluated `Baseline`, `A4`, `A2`, `BC+SAC` ([d3_existing.json](file:///c:/Anay/Programming/Projects/f1-ai-sim/reports/d3_existing.json)), and audited Phase 4b CSVs ([phase5a_diagnostics.json](file:///c:/Anay/Programming/Projects/f1-ai-sim/reports/phase5a_diagnostics.json)).
- **BC Data (`training/collect_demos.py`)**: Added `--steer-param speed_dependent` (`delta_cmd / delta_lim(v)` clipped to `[-1, 1]`, action mapping documented in schema) and regenerated `data/demos_monza_v2_spd.npz` + `data/demos_monza_v2_spd_schema.json`.
- **Stage 1 Batch 1 (`training/run_stage1.py`)**: Ran `S1` (`k=0.5`), `S2` (`k=2.0`), and `S3` (`BC+SAC`, `k=0.5`, 15k critic warm-up, `ent_coef=0.05`) on Monza seed 0 with 25k checkpoints, Windows sleep lock, active-only `sps`, and 200k kill rule.

---

## Key numbers

### D1: Track Trouble Spots & Speed Profile Overestimate Audit
All corner speeds below use `_solve_corner_speeds(..., safety_factor=1.0)` for apples-to-apples physical limit comparison, alongside the `sf=0.9` profile speed.

| Spot (300 m window) | Peak `|kappa|` raw / trk(2m) / prof(6m) / drv(0.7) / drv(fail) | `v_max` raw / prof(6m) / drv(fail) (km/h, sf=1.0) | `v_prof` min (km/h, sf=0.9) |
|---|---|---:|---:|
| **Monza Lesmo** (`2450–2750 m`) | `0.0211 / 0.0202 / 0.0181 / 0.0165 / 0.0185` | `111.3 / 122.9 / 120.9` | `114.8` |
| **Silverstone** (`480–780 m`) | `0.0120 / 0.0115 / 0.0103 / 0.0093 / 0.0087` | `163.9 / 185.4 / 216.4` | `155.5` |
| **Monza T1 exit** (`808–1108 m`) | `0.1152 / 0.1092 / 0.0917 / 0.0886 / 0.0839` | `43.5 / 49.0 / 51.3` | `46.3` |

At the exact failing runs (evaluating max `|kappa|` over the 40 m entry approach):
- **Monza `0.9` (`s_fail = 2591.7 m`, `d_center = +1.19 m`):** `v_profile_scaled = 108.3 km/h` (`120.4` unscaled). Approach max `|kappa|` is `0.0165` (prof-6), `0.0161` (raw), `0.0185` (driven `0.9`), giving `v_corner(sf=1.0)` of `130.4` / `132.9` / `120.9 km/h`. Profile-6 overestimates safe corner speed by **`+9.5 km/h` vs driven** (`-2.5 km/h` vs raw at that point, though `+11.6 km/h` vs raw at the `s = 2602.6 m` Lesmo 2 apex).
- **Silverstone `0.8` (`s_fail = 627.6 m`, `d_center = -0.46 m`):** `v_profile_scaled = 148.8 km/h` (`186.0` unscaled). Between the two right-hand peaks (`s ≈ 595` and `640 m`), approach max `|kappa|` is `0.0074` (prof-6) vs `0.0089` (raw) and `0.0087` (driven `0.8`), giving `v_corner(sf=1.0)` of `254.6` vs `211.5` and `216.4 km/h`. Profile-6 **overestimates safe speed by `+43.1 km/h` vs raw (`+38.2 km/h` vs driven)**, causing the baseline to enter too fast and brake hard mid-transition.
- **Proposed D1 fix (report only, not applied):** Compute profile curvature as `kappa_eff(s) = sign(kappa_prof) * max(|kappa_prof(s)|, |kappa_local(s)|)` where `kappa_local` uses a smaller Gaussian smoothing (`sigma = 2.0–3.0 m`) wherever `|kappa_prof| < |kappa_local|` and the corner isn't a narrow chicane (or cap `sigma` per-corner so `max_shift <= 0.3 * half_width` and peaks are not attenuated below `0.85 * |kappa_track2|`). That preserves T1 chicane cutting (`sigma = 6 m`) while preventing `sigma = 6 m` from erasing the `s = 595/640 m` Silverstone peaks and Lesmo 2 apex.

**A4 Pilot — 10 Lesmo failures (3 s / 150-step pre-failure window):**
All 10 episodes (`ep 0, 2, 6, 7, 8, 11, 12, 13, 14, 16`) failed between `s = 2571.1–2640.3 m` with **`d_center = +4.71 to +5.30 m`** (9/10 ran wide off the left wall at `v = 107.4–121.4 km/h`), **`mean(v / v_prof_scaled) = 1.222–1.456`**, **`max(v / v_prof_scaled) = 1.363–1.744`**, and **`max |delta|/delta_lim = 0.992–1.003`** (100% steering saturation while overspeeding by 36–74%).

---

### D2: Stall Diagnosis (`A2` and `BC+SAC`, 5 stall episodes each, last 8 s)
Both `raw`-steering policies **voluntarily brake to a standstill on-track** rather than spinning out:
- **`A2` (stalls at `s = 923.9–3954.2 m`):** `v_start_8s = 40.7–115.5 → v_end = 0.0–0.5 km/h`, `frac_braking_8s = 0.422–0.595`, `max_abs_steer_cmd = 0.838–0.973`, `max_abs_hdg_err = 0.129–0.392 rad`, `max_abs_yaw_rate = 0.123–0.324 rad/s`, `d_center` inside `[-1.39, +2.38 m]`.
- **`BC+SAC` (stalls at `s = 900.2–2171.5 m`):** `v_start_8s = 40.7–247.0 → v_end = 0.0 km/h`, `mean_pedal_last_3s = -0.530 to -0.966`, `frac_braking_8s = 0.568–1.000`, `max_abs_hdg_err = 0.043–0.278 rad`, `d_center` inside `[-1.14, +3.82 m]`.
- **Penalty confirmation:** In [env_single.py](file:///c:/Anay/Programming/Projects/f1-ai-sim/sim/env_single.py#L440-L446), `stalled = self._stall_steps > 100` triggers `terminated = True` and `reward -= 150.0` before `reward *= self.reward_scale` (`-15.0` scaled), identical to off-track and heading-error terminations.

---

### D3 & Stage 1 Batch 1 Comparison (Monza, `profile_scale = 0.70`, `eval_max_steps = 50,000`)

| Run | Steer / `k` / Algo | Steps | Active `sps` | Best `D3` (`n=60`, 95% Wilson CI) | Final `D3` (`n=60`) | Laps | Best Lap (`ratio`) | `speed_ratio` mean (`p10–p90`) | Causes (`off/hdg/stl/trn`) | Mean `|steer rate|` | Kill / Status |
|---|---|---:|---:|---|---|---:|---:|---|---|---:|---|
| **Baseline (ref)** | `raw`, fixed `predict_env_fn` | — | — | **`60/60 (100%)`** `[0.940, 1.000]` | `60/60` | **5** | `142.54 s` (`1.000`) | `0.996` (`0.884–1.056`) | `0/0/0/20` | `0.025 rad/s` | Reference |
| **A4 (Pilot)** | `spd-dep`, `k=0.1`, SAC | 500k | ~130 | `50/60 (83.3%)` `[0.720, 0.907]` | `50/60` | 0 | `—` | `1.004` (`0.734–1.306`) | `19/1/0/0` | `0.153 rad/s` | 19/20 `Monza_Lesmo` |
| **A2 (Pilot)** | `raw`, `k=0.1`, SAC | 500k | ~130 | `24/60 (40.0%)` `[0.286, 0.526]` | `24/60` | 0 | `—` | `0.509` (`0.344–0.651`) | `0/0/20/0` | `1.551 rad/s` | 20/20 stalls |
| **BC+SAC (Pilot)** | `raw`, `k=0.1`, BC+SAC | 200k | ~190 | `48/60 (80.0%)` `[0.682, 0.882]` | `48/60` | 0 | `—` | `0.732` (`0.085–1.015`) | `0/0/20/0` | `1.254 rad/s` | 20/20 stalls |
| **S1** | `spd-dep`, `k=0.5`, SAC | 325k | `56.1` | `40/60 (66.7%)` `[0.541, 0.773]` | `5/60 (8.3%)` | 0 | `—` | `0.633` (`0.092–0.929`) | `12/1/7/0` | `0.399 rad/s` | **Killed at 325k** |
| **S2** | `spd-dep`, `k=2.0`, SAC | 200k | `51.3` | `20/60 (33.3%)` `[0.227, 0.459]` | `3/60 (5.0%)` | 0 | `—` | `0.641` (`0.440–0.995`) | `11/9/0/0` | `0.667 rad/s` | **Killed at 200k** |
| **S3** | `spd-dep`, `k=0.5`, BC+SAC* | 300k | `53.8` | **`60/60 (100%)`** `[0.940, 1.000]` | `53/60 (88.3%)` | **5** | **`116.06 s` (`0.814`)** | `1.218` (`0.911–1.449`) | **`0/0/0/20`** | `0.269 rad/s` | **5/5 LAPS (275k)** |

*\*S3: BC MSE `0.00017` on `demos_monza_v2_spd.npz`, 15k critic warm-up (actor frozen), initial `ent_coef = 0.05`. Over 5 laps (`29,234` steps), `S3` had `6` wheel-edge `P_limit` events and `0` center-offtrack terminations.*

- **Note on Phase 4b `diagnose_policy` settings:** Phase 4b used `profile_scale = 0.70`, `max_steps = 10,000` for the 20-episode cause rollout and `eval_max_steps = 50,000` for `evaluate_policy_suite` (`n = 20`). Fixed `predict_env_fn` in [run_pilot.py](file:///c:/Anay/Programming/Projects/f1-ai-sim/training/run_pilot.py#L195-L200) so baseline reference is now `60/60 (100%)`.
- **Stage 1 failure locations:** `S1` best (`200k`) failed `12×` off-track at Parabolica (`s ≈ 5148 m`), `7×` stall at T1 entry (`s ≈ 892 m`), `1×` heading (`s = 3910 m`). `S2` best (`100k`) failed at T1 entry (`s ≈ 900–910 m`), Ascari/Variante (`s ≈ 2147–2159 m`), and `s ≈ 2891 m`. `S3` best (`275k`) had **`0` failures**.

---

### D4: Pilot Curves Audit (`pilot_A4.csv`, `pilot_BC_SAC.csv`, `pilot_A2.csv`)
- **`pilot_A4.csv`:** First hit `80%` (`16/20`) at `250k`, first hit `85%` (`17/20`) at **`500k`**. It was **not flat** after `250k`: it oscillated between `35%` (`375k`) and `85%` (`500k`) (`std = 0.1585`).
- **`pilot_BC_SAC.csv`:** Peaked at `80%` (`16/20`) at **`175k`** (never reached `85%`), dipped to `25%` at `125k`, finished `75%` at `200k`.
- **Speed ratio in Phase 4b:** Not logged in the Phase 4b CSVs; now logged at every 25k step in `reports/stage1_*.csv`.

---

### BC Data (`data/demos_monza_v2_spd.npz`)
- `300,000` samples (`76` episodes, scales `{0.5, 0.6, 0.7}`, DART noise `steer=0.05, pedal=0.08`).
- `steer_param = "speed_dependent"`: `action[0] = clip(delta_cmd / delta_lim(v), -1, 1)`, `action[1] = pedal`.
- **Steering labels clipped:** `420 / 300,000` (**`0.1400%`**). Action-space mapping documented in `data/demos_monza_v2_spd_schema.json`.

---

### S3 Learning Curve (`reports/stage1_S3.csv`)
| Steps | `mean_ep_rew` | `D3` (`n=60`) | 95% CI | Laps | `best_lap_s` | `speed_ratio` (`p10–p90`) | `ent_coef` | `critic_loss` |
|---:|---:|---|---:|---:|---:|---|---:|---:|
| 25k | `+3.64` | `0/60 (0.0%)` | `[0.000, 0.060]` | 0 | — | `0.258` (`0.213–0.287`) | `0.0086` | `0.0051` |
| 100k | `+26.98` | `15/60 (25.0%)` | `[0.158, 0.372]` | 0 | — | `1.091` (`0.491–1.577`) | `0.0022` | `0.0187` |
| 150k | `+48.40` | `48/60 (80.0%)` | `[0.682, 0.882]` | 0 | — | `1.049` (`0.507–1.277`) | `0.0022` | `0.0107` |
| 200k | `+73.40` | `31/60 (51.7%)` | `[0.393, 0.638]` | 0 | — | `0.332` (`0.264–0.407`) | `0.0023` | `0.0242` |
| 250k | `+111.15` | `48/60 (80.0%)` | `[0.682, 0.882]` | 0 | — | `0.327` (`0.264–0.400`) | `0.0025` | `0.0147` |
| **275k** | **`+127.14`** | **`60/60 (100.0%)`** | **`[0.940, 1.000]`** | **5** | **`116.06 s`** | **`1.218` (`0.911–1.449`)** | `0.0023` | `0.0148` |
| 300k | `+160.15` | `53/60 (88.3%)` | `[0.778, 0.942]` | 0 | — | `1.206` (`0.933–1.475`) | `0.0023` | `0.0151` |

---

## Plots / artifacts
- Plots: [d1_monza_lesmo.png](file:///c:/Anay/Programming/Projects/f1-ai-sim/reports/figs/d1_monza_lesmo.png), [d1_silverstone_628.png](file:///c:/Anay/Programming/Projects/f1-ai-sim/reports/figs/d1_silverstone_628.png), [d1_monza_t1_exit.png](file:///c:/Anay/Programming/Projects/f1-ai-sim/reports/figs/d1_monza_t1_exit.png)
- Data/logs: `reports/phase5a_diagnostics.json`, `reports/d3_existing.json`, `reports/stage1_{S1,S2,S3}.csv`, `reports/stage1_summary_{S1,S2,S3}.json`
- Best model so far: `checkpoints/stage1_S3/best/best_model.zip` (`275k` checkpoint, `5/5` Monza laps)

## Surprises and deviations from the plan
1. **Why `S3` succeeded where `S1`/`S2` failed:** From-scratch SAC with `k >= 0.5` struggled to discover sustained high-speed lap progress before `ent_coef` decayed (`~0.003`), whereas `S3` (`speed_dependent` DART demos + 15k critic warm-up + `ent_coef = 0.05`) preserved the baseline's driving prior long enough for the critic to stabilize and then accelerated past the baseline (`116.06 s` vs `142.54 s`).
2. **Server restart during `S1`:** Resumed cleanly from `ckpt_275000.zip` via `--resume` without data loss.

## Open questions / decisions needed from the reviewer
1. **Stage 2 go-ahead:** Should Stage 2 run **seeds 1 and 2 of `S3`** (the only config completing `>= 3/5` laps at `0.70`, hitting `5/5` at `275k`), plus `A4` seeds 1 & 2 (`k = 0.1`)?
2. **Silverstone BC demos + ONNX export:** Should we also regenerate `demos_silverstone_v2_spd.npz` (`speed_dependent`) and test `S3` multi-seed / Silverstone transfer toward **Gate 5**?
3. **D1 profile curvature fix:** Should we keep `profile_smooth_sigma_m = 6.0` unchanged for Stage 2 consistency, or apply the `max(|kappa_prof|, |kappa_local|)` fix after Monza Stage 2?

## Next phase: ready to start?
Yes — **stopping here before Stage 2** for reviewer review.
