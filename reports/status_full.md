# f1-ai-sim — Full Project Status Report

Generated: 2026-12-17 | Branch: `review-fixes` (`e3e9623` above `main` `9319ccd`, with uncommitted working-tree changes)

---

## 1. Task Ledger

| ID | Status | Files Touched | Test Coverage | Commit / Proposed Commit | Notes |
|---|---|---|---|---|---|
| **T0.1** | **DONE** | `training/train_mvp.ipynb` | Verified env obs dim alignment | `e3e9623` | Dummy input reads env obs dim instead of hardcoded `(1, 25)` |
| **T0.2** | **DONE** | `sim/env_single.py`, `tests/test_env.py` | `test_truncation_vs_termination_and_bootstrap` | `e3e9623` | `max_steps` returns `truncated=True, terminated=False` |
| **T0.3** | **DONE** | `sim/env_single.py`, `training/export_onnx.py`, `scripts/eval_replay.py`, `tests/test_env.py` | `test_obs_schema_generation_and_mismatch_assert` | `e3e9623` | Writes `obs_schema.json` next to models/ONNX; asserts on load |
| **T0.4** | **DONE** | `training/train.py`, `training/run_pilot.py`, `training/run_stage1.py`, `tests/test_env.py` | `test_run_snapshot_recorded` | `e3e9623` | Records `run_snapshot.json` (git hash, seed, config) |
| **T1.1–T1.4** | **DONE** | `scripts/track_diagnostics.py`, `sim/track.py`, `tests/test_track.py` | `tests/test_track.py` (4 tests) | `e3e9623` | `Track(..., smooth_sigma_m=None)` default; `2.0` explicit in v2 |
| **T2.1–T2.4** | **DONE** | `sim/speed_profile.py`, `scripts/plot_speed_profiles.py`, `tests/test_speed_profile.py` | `tests/test_speed_profile.py` (4 tests) | `e3e9623` | Default `profile_smooth_sigma_m=6.0`, g-g ellipse, `safety_factor=0.9`, `10 m/s` floor |
| **T3.1–T3.6** | **DONE** | `sim/baseline_driver.py`, `scripts/run_baseline.py` | Verified via `run_baseline.py` & `p1_eval.py` | `e3e9623` | Gate 3 PASS: 5/5 clean laps Monza `0.85` (`117.62s`), Silverstone `0.75` (v2.0) / `0.80` (v2.1 `steer_clip`) |
| **T4.1–T4.6** | **DONE** | `sim/env_single.py`, `training/eval_suite.py`, `training/export_onnx.py`, `scripts/eval_replay.py`, `tests/test_env.py` | `test_v2_env_features_steer_reward_eval_suite_and_onnx_parity` | `e3e9623` | `env_version="v2"` (52-dim obs, `speed_dependent` steer, `reward_scale=0.1`, ONNX parity `< 1e-5`) |
| **T4.7–T4.9** | **DONE** | `scripts/audit_v2_baseline.py`, `sim/env_single.py`, `reports/phase4b.md` | `test_v2_env_features_steer_reward_eval_suite_and_onnx_parity` | `e3e9623` | Baseline v2 audit (`40/40`), `U(0.5, cap)` scale sampling, shaping units documented |
| **T5.0 (BC Data)** | **DONE** | `training/collect_demos.py`, `data/demos_monza_v2_spd.npz` | Schema verified on load | `e3e9623` | 300k Monza samples (`speed_dependent`), `420/300,000 = 0.14%` steer labels clipped |
| **D1–D4** | **DONE** | `scripts/phase5a_diagnostics.py`, `training/eval_suite.py`, `reports/phase5a.md` | Verified via JSON/plots | `e3e9623` | Diagnosed `sigma=6.0` corner overestimates, A2/BC stalls, D3 Wilson-CI protocol |
| **Stage 1 (Batch 1)** | **DONE** | `training/run_stage1.py`, `reports/stage1_S{1,2,3}.csv` | Smoke-checked via `run_stage1.py` | `e3e9623` | S1 & S2 killed at 325k/200k; S3 (`BC+SAC, k=0.5`) reached `5/5` Monza laps at `275k` |
| **V1 (S3 Robustness)** | **DONE** | `scripts/evaluate_checkpoints.py`, `reports/v1_s3_setB.json`, `reports/v1_wheel_edge_events.json`, `checkpoints/stage1_S3/s3_best.onnx` | `eval_replay.py` + `export_onnx.py` parity (`1.79e-06`) | Proposed: `V1: add offline Set A/B evaluator and verify S3 ONNX replay` | S3 `275k` holds up on Set B: `100/100` suite, `12/12` 5-lap starts (`115.8s`); ONNX replay `116.22s`, `6` wheel-edge events (`s=27.6m`, `2128m` x5) |
| **P1 (v2.1 Curv Fix)** | **DONE** | `sim/speed_profile.py`, `sim/baseline_driver.py`, `sim/env_single.py`, `scripts/p1_eval.py`, `tests/test_speed_profile.py`, `tests/test_env.py`, `reports/p1_results.json` | `test_profile_curv_modes_valid_and_bounded`, `test_v21_profile_curv_mode_schema_check` | Proposed: `P1: add profile_curv_mode and env_version v2.1` | `steer_clip` best (`0.85` Monza, `0.80` Silverstone, `kin_ratio=0.860 <= 0.95`, `40/40` eval suite) |
| **Stage 2 (S3 Seeds 0–2)** | **PARTIAL** | `training/run_stage2.py`, `reports/stage2_s3_seed0_eval.json` | Runs verified (`seed 0` to `500k`) | Proposed: `Stage 2: add multi-seed S3 runner and Colab portability` | `seed 0` finished `500k` & evaluated (`>25` pt oscillations after `300k` -> triggers `lr_decay` follow-up); `seed 1` & `seed 2` running in background (`~430k`/`370k`) |
| **T5.1–T5.4 (Full Matrix / Silverstone / Multi-track)** | **NOT STARTED** | — | — | — | Explicitly deferred until Stage 2 & Phase 5b review complete |
| **T6.1–T6.6 (Phase 6)** | **NOT STARTED** | — | — | — | Blocked on Gate 5 (5 clean laps on Monza & Silverstone) |

---

## 2. Git State

- **Current branch:** `review-fixes`
- **Commits on `review-fixes` above `main` (`9319ccd`):**
  - `e3e9623` — `Phases 0-5a: hygiene, track/speed diagnostics, BaselineDriver, env v2, BC demos, and Stage 1 batch 1`
- **Uncommitted working-tree changes (`git status -s` / `git diff --stat`):**
  - Modified (6 files, `+91 / -14` lines):
    - `sim/baseline_driver.py` (`+2`)
    - `sim/env_single.py` (`+27 / -11`)
    - `sim/speed_profile.py` (`+29 / -3`)
    - `tests/test_env.py` (`+17`)
    - `tests/test_speed_profile.py` (`+11`)
    - `training/export_onnx.py` (`+5`)
  - New / Untracked code & Colab files:
    - `scripts/evaluate_checkpoints.py`, `scripts/p1_eval.py`, `training/run_stage2.py`, `requirements-colab.txt`, `colab/train_colab.ipynb`, `colab/f1_ai_sim_bundle.zip` (bundle should remain untracked/gitignored)
  - New / Untracked reports:
    - `reports/p1_results.json`, `reports/v1_s3_setB.json`, `reports/v1_wheel_edge_events.json`, `reports/stage2_s3_seed0_eval.json`, `reports/stage2_S3_seed{0,1,2}.csv`, `reports/status_full.md`, `reports/colab_readiness.md`
- **Gitignored / untracked artifact directories:** `data/` (~350 MB), `checkpoints/` (~500+ MB across legacy + Stage 1/2), `runs/` (TensorBoard logs). `models/` directory does not exist.

---

## 3. Test State

- Command: `.\.venv\Scripts\python.exe -m pytest`
- Result: **`23 passed, 6 warnings in 46.28s`** (exit code `0`)
- Breakdown: `tests/test_env.py` (8), `tests/test_physics.py` (4), `tests/test_sensors.py` (2), `tests/test_speed_profile.py` (5), `tests/test_track.py` (4).
- Warnings: 6 PyTorch legacy TorchScript ONNX export / TracerWarning deprecations in `training/export_onnx.py`.

---

## 4. Current Best Results

| Config / Run | Track | Eval Set | Checkpoint | Suite Pass Rate (95% Wilson CI) | 5-Lap Starts | Best Lap (s) | Speed Ratio (mean) | Wheel-Edge Events / Lap | Notes |
|---|---|---|---|---|---|---|---|---|---|
| **Baseline (`v2.0`, `sigma6`)** | Monza | Deterministic D3 | N/A | 40/40 (100%) | 1/1 (5 laps) | 142.54 (`0.70`) / 117.62 (`0.85`) | 1.000 | 0.00 | Max clean scale `0.85` |
| **Baseline (`v2.0`, `sigma6`)** | Silverstone | Deterministic D3 | N/A | 40/40 (100%) | 1/1 (5 laps) | 175.34 (`0.70`) | 1.000 | 0.00 | Max clean scale `0.75` |
| **Baseline (`v2.1`, `steer_clip`)** | Monza / Silverstone | Deterministic D3 | N/A | 40/40 (100%) | 5/5 laps | Max clean `0.85` / `0.80` | — | 0.00 | `kin_ratio=0.860 <= 0.95` |
| **A4 (`k=0.1`, scratch)** | Monza | D3 (`n=60`) | `best_model.zip` | 50/60 (83.3% `[0.720, 0.907]`) | 0/1 (0 laps) | — | 1.004 | — | **Flagged:** selected on same D3 set |
| **S1 (`k=0.5`, scratch)** | Monza | D3 (`n=60`) | `200k` (killed `325k`) | 40/60 (66.7% `[0.541, 0.773]`) | 0/1 (0 laps) | — | — | — | **Flagged:** same-set selection |
| **S2 (`k=2.0`, scratch)** | Monza | D3 (`n=60`) | `100k` (killed `200k`) | 20/60 (33.3% `[0.227, 0.459]`) | 0/1 (0 laps) | — | — | — | **Flagged:** same-set selection |
| **S3 (`BC+SAC`, `k=0.5`, seed 0)** | Monza | **Set A (sel)** | `275k` | 60/60 (100.0% `[0.940, 1.000]`) | 6/6 (30 laps) | 115.84 | 1.219 | 1.13 | Selection set |
| **S3 (`BC+SAC`, `k=0.5`, seed 0)** | Monza | **Set B (held-out)** | `275k` | **100/100 (100.0% `[0.963, 1.000]`)** | **12/12 (60 laps)** | **115.80** (`0.812x` base) | **1.218** | **1.13** | Held-out verification; `300k` drops to `0/12` |
| **S3 (`s3_best.onnx`)** | Monza | `eval_replay.py` (5 laps) | `best_model.zip` (`275k`) | — | 1/1 (5 laps) | **116.22** | — | 1.20 (`6` total) | Parity `1.79e-06`; events at `s=27.6m`, `2128m` (x5) |

---

## 5. Open Issues and Known Weaknesses

1. **Policy oscillation across checkpoints (Stage 2 seed 0):** After `300k`, Set B suite survival swings by `>25` percentage points between adjacent 10k checkpoints (`300k`: 90% -> `310k`: 67% -> `320k`: 20% -> `370k`: 23% -> `380k`: 81% -> `440k`: 83% -> `500k`: 13%). `300k–500k` completed `0/12` 5-lap runs on seed 0. This triggers the reviewer's `lr_decay` (`3e-4 -> 5e-5`) stability experiment on seeds 1 and 2.
2. **Crawl-vs-drive instability:** Several intermediate checkpoints exhibit high heavy-braking fractions (`frac_pedal_lt_neg05` = `0.33–0.96`, `speed_ratio_mean` = `0.06–0.39`).
3. **Wheel-edge (`P_limit`) kerb cutting:** Even S3 `275k` triggers `6` wheel-edge events over 5 laps (`1` at launch `s=27.6m`, `d=-4.88m`; `5` at Variante della Roggia apex `s=2128.0–2128.4m`, `d=+3.27–3.30m`). Gate 5 requires `0` wheel-edge events.
4. **Profile curvature overestimates (`v2.0` `sigma6`):** `sigma6` overestimates Monza T1 exit (`s=958m`) by `+10.75 km/h` vs driven path; P1 (`v2.1` `steer_clip`) reduces this to `+3.70 km/h` and raises Silverstone max clean scale from `0.75` to `0.80`, but Silverstone `s=627.6m` (`v_corner` unscaled `317 km/h`) is governed by the forward-pass acceleration envelope (`172.37 km/h` at `0.9` safety factor).
5. **Stale / legacy artifacts:** `checkpoints/sac_f1_*`, `checkpoints/monza_v2`, `checkpoints/pilot_*`, `checkpoints/stage1_S1`, `checkpoints/stage1_S2` are superseded; `models/` does not exist.
6. **Code TODOs / flaky tests:** 0 `TODO`/`FIXME` comments in `sim/`, `training/`, `scripts/`, `tests/`. No flaky tests observed (`23/23` deterministic pass).
7. **Plan deviations:** Commits on `review-fixes` were squashed into `e3e9623` per user request; Stage 2 `seed 1` & `seed 2` are mid-run locally (`~430k` & `~370k`) and Colab handoff is prepared before running the `lr_decay` follow-up.

---

## 6. Inventory of Artifacts

- **Datasets (`data/`, gitignored, reproducible via `training/collect_demos.py`):**
  - `data/demos_monza_v2_spd.npz` (`117.2 MB`, `300,000` samples, `v2` `speed_dependent` schema `data/demos_monza_v2_spd_schema.json`) — **Active S3 dataset**.
  - `data/demos_monza_v2.npz` (`116.8 MB`), `data/demos_silverstone_v2.npz` (`116.2 MB`) — Legacy `raw`-steer demos.
- **Active Checkpoints & ONNX (`checkpoints/stage1_S3/`, reproducible with `run_stage1.py`/`run_stage2.py`):**
  - `checkpoints/stage1_S3/best/best_model.zip`, `ckpts/ckpt_25000..500000.zip` (`~3.58 MB` each, `v2` 52-dim `speed_dependent`, `obs_schema.json`).
  - `checkpoints/stage1_S3/s3_best.onnx` (`~300 KB`, opset 17, `v2` schema, parity `1.79e-06`).
  - `checkpoints/stage2_S3_seed1/ckpts/ckpt_*.zip`, `checkpoints/stage2_S3_seed2/ckpts/ckpt_*.zip` (in-progress runs).
- **Reports & Figures (`reports/`, `reports/figs/`):**
  - `reports/phase0.md` .. `reports/phase5a.md`, `reports/v1_s3_setB.json`, `reports/v1_wheel_edge_events.json`, `reports/p1_results.json`, `reports/stage2_s3_seed0_eval.json`, `reports/d3_existing.json`, `reports/phase5a_diagnostics.json`, plus 11 PNG plots in `reports/figs/`.

---

## 7. Pending Decisions & Recommended Next Steps

1. **Approve `lr_decay` (`3e-4 -> 5e-5`) Stage 2 re-run on Colab GPU** for `S3` seeds 1 and 2 (triggered by `>25`-point oscillations after `300k` on seed 0).
2. **Approve adopting `v2.1` (`profile_curv_mode="steer_clip"`)** for Silverstone demo generation and RL training (improves Silverstone baseline max clean scale `0.75 -> 0.80` while preserving Monza `0.85` and `<= 0.95*delta_max`).
3. **Next steps:** Upload `colab/f1_ai_sim_bundle.zip` to Google Drive, run `colab/train_colab.ipynb` smoke test + Stage 2 `lr_decay` runs on Colab, evaluate checkpoints on Set A/B, and proceed to Silverstone/multi-track toward Gate 5.

---

## 8. Reproducibility

- **OS & Python:** Windows (`Microsoft Windows NT 10.0.26300.0`), Python `3.13.15`
- **Packages:** `torch==2.15.0+cpu`, `stable-baselines3==2.9.2`, `gymnasium==1.4.0`, `numpy==2.5.5`, `scipy==1.18.1`, `onnx==1.23.2`, `onnxruntime==1.32.0`, `pygame==2.6.1`, `matplotlib==3.11.2`
- **Exact Commands:**
  - Baseline sweep (P1): `.\.venv\Scripts\python.exe -u scripts\p1_eval.py`
  - BC demo generation: `.\.venv\Scripts\python.exe training\collect_demos.py --track tracks\Monza.csv --out data\demos_monza_v2_spd.npz --steer-param speed_dependent`
  - Stage 1 S3 (seed 0, 0–300k): `.\.venv\Scripts\python.exe training\run_stage1.py --which s3 --n-envs 4`
  - Stage 2 S3 (seed 0–2, 500k): `.\.venv\Scripts\python.exe -u training\run_stage2.py --seed <0|1|2> --total-steps 500000 --n-envs 4`
  - Offline checkpoint eval (V1 / Stage 2): `.\.venv\Scripts\python.exe -u scripts\evaluate_checkpoints.py --run-dir checkpoints\stage1_S3 --steps 200000,250000,275000,300000 --set B --workers 4 --out reports\v1_s3_setB.json`
  - ONNX export + replay: `.\.venv\Scripts\python.exe training\export_onnx.py --model checkpoints\stage1_S3\best\best_model.zip --output checkpoints\stage1_S3\s3_best.onnx --env-version v2 --track-smooth-sigma 2.0 --profile-smooth-sigma 6.0 --profile-scale 0.70 --steer-param speed_dependent` followed by `.\.venv\Scripts\python.exe scripts\eval_replay.py --model checkpoints\stage1_S3\s3_best.onnx --track tracks\Monza.csv --laps 5 --headless --env-version v2 --track-smooth-sigma 2.0 --profile-smooth-sigma 6.0 --profile-scale 0.70 --steer-param speed_dependent --eval-max-steps 50000`
