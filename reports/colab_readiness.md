# Colab GPU Readiness Report

## Summary (PASS — Ready for Colab)
The `f1-ai-sim` repository has been profiled, audited for Linux/Colab portability, and packaged into `colab/f1_ai_sim_bundle.zip` (`41` files, `118.14 MB`) alongside `colab/train_colab.ipynb` and `requirements-colab.txt`. Profiling shows that on CPU, S3 training (`n_envs=4`, `train_freq=1, gradient_steps=1`) is **~80–90% bottlenecked by SAC gradient updates** (`6.2–50 grad_steps/s` vs `1004.9 sps` env-only), so a Colab T4 GPU will meaningfully accelerate training up to the 2-core CPU env ceiling. A clean-venv dry run on this machine verified bundle extraction, dependency installation, 2,000-step env execution (`710.4 sps`), and 5,000-step SAC training (`430 sps`); `--device cuda` and Google Drive mounting remain unverified locally due to no local CUDA GPU.

---

## 1. Profiling Breakdown (S3 Recipe, `n_envs=4`)

Measured on Windows 11 (`16` logical cores, `torch 2.15.0+cpu`, with background Stage 2 jobs active):

| Component | Configuration | Measured Throughput | Time / Step | Notes |
|---|---|---|---|---|
| **(a) Env stepping only** | `SubprocVecEnv(4)` (`2,000` steps) | **`1004.9 sps`** | `0.995 ms/step` | Includes Pacejka physics, 15-ray LiDAR, speed-profile lookup |
| **(a) Env stepping only** | `DummyVecEnv(4)` (`2,000` steps) | `343.7 sps` | `2.910 ms/step` | Single-process overhead `2.9x` slower than `SubprocVecEnv(4)` |
| **(b) SAC gradient updates** | `SAC.train(500, bs=256, cpu)` | **`6.2 grad_steps/s`** | `160.7 ms/grad` | Contended CPU; uncontended Stage 1 S3 achieved `~50–110 sps` |
| **(b) SAC gradient updates** | `SAC.train(500, bs=512, cpu)` | `5.4 grad_steps/s` | `185.8 ms/grad` | Larger batch costs ~15% more per update on CPU |
| **(a+b) Full SAC loop** | `SubprocVecEnv(4)`, `train_freq=1, gs=1, bs=256, cpu` | `18.4 sps` (contended) / `50–110 sps` (clean) | `9–54 ms/step` | Gradient updates dominate wall time on CPU |
| **(a+b) Full SAC loop** | `DummyVecEnv(4)`, `train_freq=1, gs=1, bs=256, cpu` | `18.9 sps` (contended) | `52.9 ms/step` | Bottlenecked by CPU gradient step, not env IPC |
| **(c) Eval overhead** | Stage 1 inline `evaluate_d3` (25k freq) | `~150–180 s` per eval | — | Stage 2 removes inline eval (`evaluate_checkpoints.py` runs offline) |

**Will GPU help?**
**Yes, moderately, on the gradient-update side — up to the CPU env ceiling.** SAC with 2x256 MLPs is small, so GPU kernel-launch overhead limits pure GPU speedup; however, because S3 runs `1` gradient update per env step (`train_freq=1, gradient_steps=1`), CPU gradient updates currently consume `~80–90%` of wall-clock time (`~50–110 sps` vs `1004.9 sps` env-only). Moving gradient updates to a Colab T4 GPU will shift the bottleneck back to the NumPy env (`~250–500 sps` on 2 Colab CPU cores, ~3–5x faster than local contended CPU). Raising `gradient_steps` or `batch_size` (e.g. `train_freq=4, gradient_steps=4, batch_size=512`) would utilize the GPU much better without changing total updates/step, though we keep S3 hyperparameters unchanged per instructions.

**Colab CPU cores & `n_envs`:**
Free Colab T4 runtimes typically provide **2 logical CPU cores** (`os.cpu_count() == 2`, checked in Cell 2 of `train_colab.ipynb`). On 2 cores, **`n_envs=2` or `n_envs=4` with `SubprocVecEnv`** is sensible (4 workers over 2 cores hides Python/NumPy GIL overhead during resets).

---

## 2. Portability Audit & Fixes

| Issue | Location | Fix Applied | Verification |
|---|---|---|---|
| Windows sleep-lock `ctypes.windll` | `training/run_stage1.py`, `training/run_stage2.py` | Already guarded by `if sys.platform != "win32": return` | Code inspection |
| Missing `ROOT_DIR` `sys.path` | `training/export_onnx.py` | Added `ROOT_DIR` `sys.path.insert(0, ...)` | Verified `export_onnx.py` runs from repo root |
| Hardcoded `device="auto"` | `training/train.py`, `run_stage1.py`, `run_stage2.py` | Added `--device {auto,cpu,cuda}` + explicit device logging | Verified `--device cpu` in dry run; `pytest` passes |
| Non-configurable Stage 1/2 output dir | `training/run_stage1.py`, `training/run_stage2.py` | Added `--run-dir` override (can point to Drive); `run_stage2.py` writes CSV/TB inside `run_dir` | Verified in `run_stage2.py` |
| Case-sensitive paths / backslashes | All `sim/`, `training/`, `scripts/` | Uses `pathlib.Path` and forward slashes (`tracks/Monza.csv`) | `pytest` (`23 passed`) |

---

## 3. Dependencies (`requirements-colab.txt`)

- Pinned in `requirements-colab.txt`: `torch==2.15.0`, `stable-baselines3==2.9.2`, `gymnasium==1.4.0`, `numpy==2.5.5`, `scipy==1.18.1`, `onnx==1.23.2`, `onnxruntime==1.32.0`, `pygame==2.6.1`, `matplotlib==3.11.2`, `pytest==9.2.0`.
- **Colab preinstall conflict note:** Colab preinstalls CUDA-enabled `torch` and `numpy` (often on Python 3.10/3.11). Running `pip install -r requirements-colab.txt` on Colab could overwrite Colab's CUDA `torch` or trigger `numpy` binary mismatches. Therefore, `colab/train_colab.ipynb` Cell 5 installs only `stable-baselines3==2.9.2 gymnasium==1.4.0 onnx==1.23.2 onnxruntime==1.32.0 pytest==9.2.0` on top of Colab's preinstalled CUDA `torch` & `numpy`.

---

## 4. Resumability on Colab

- **What checkpoints save:** `SAC.save()` stores policy/actor/critic/target weights, Adam optimizers, `log_ent_coef` + entropy optimizer, `num_timesteps`, and `lr_schedule`. `obs_schema.json` and `run_snapshot.json` are written to `run_dir`.
- **Replay buffer:** At `250,000` transitions, `model.save_replay_buffer()` writes **`103.95 MB`** in **`0.241 s`** (measured locally).
- **Disconnect survival:** `training/run_stage2.py` saves model checkpoints every `10,000` steps (`~3.58 MB` each) and `replay_buffer.pkl` every `50,000` steps (`--rb-save-freq 50000`) directly to `DRIVE_RUN_DIR`. On `--resume` (default in `run_stage2.py`), it loads the latest `ckpt_*.zip` and `replay_buffer.pkl` automatically.

---

## 5. Data & Artifacts to Ship

- **Shipped in `colab/f1_ai_sim_bundle.zip` (`41` files, `118.14 MB`):**
  - Source: `sim/*.py`, `training/*.py`, `scripts/*.py`, `tests/*.py`
  - Tracks: `tracks/*.csv` (`Monza.csv`, `Silverstone.csv`, `test_oval.csv`)
  - Configs: `requirements-colab.txt`
  - BC Demos: `data/demos_monza_v2_spd.npz` (`111.8 MB`, `300,000` samples) + `data/demos_monza_v2_spd_schema.json` (included in bundle so Colab does not need to spend ~3 min regenerating it)
  - S3 Checkpoints: `checkpoints/stage1_S3/ckpts/ckpt_275000.zip`, `ckpt_300000.zip`, `obs_schema.json`, `run_snapshot.json`, `s3_best.onnx`
- **Excluded:** `.git/`, `.venv/`, `__pycache__/`, `.pytest_cache/`, `reports/figs/`, `runs/`, legacy checkpoints.

---

## 6. Dry Run Results

Simulated in a clean temporary directory (`%TEMP%\f1_colab_dryrun`) with a fresh Python `3.13.15` venv installed from `requirements-colab.txt`:
- **Bundle extraction + venv + `pip install`:** Passed.
- **2,000-step env smoke test (`Monza.csv`, `v2`):** **PASS** (`2.82 s`, `710.4 sps`).
- **5,000-step SAC smoke test (`test_oval.csv`, `n_envs=2`, `--device cpu`):** **PASS** (`430 sps`, saved `smoke_sac.zip`).
- **First dry-run catch & fix:** `pytest` was initially missing from `requirements-colab.txt`, causing `No module named pytest` in the dry run; added `pytest==9.2.0` to `requirements-colab.txt` and `colab/train_colab.ipynb` and rebuilt `colab/f1_ai_sim_bundle.zip`.
- **Cannot be verified locally:** `--device cuda` (no local NVIDIA GPU; local PyTorch is `2.15.0+cpu`), `google.colab.drive.mount`, and Linux `SubprocVecEnv` `forkserver` behavior.

---

## 7. Surprises and Open Questions

- **Surprise:** On CPU, SAC gradient updates (`6.2 grad_steps/s` contended, `~50–110 sps` clean) are ~10x slower than env stepping (`1004.9 sps`), making GPU acceleration worthwhile even for 2x256 MLPs.
- **Open question:** Whether Colab's preinstalled `numpy` (`1.26` or `2.x` on Python 3.10/3.11) is compatible with `stable-baselines3==2.9.2` without upgrading `numpy` (Cell 5 can be switched to `pip install -r requirements-colab.txt` if needed).

---

## Ready for Colab?
**Yes** — the bundle, notebook, cross-platform `--device` / `--run-dir` flags, and 10k/50k Drive checkpointing are in place and smoke-tested in a clean venv; only `--device cuda` and Google Drive mounting remain to be verified on Colab itself.

### Manual Steps Checklist for Colab
1. Create folder `MyDrive/f1-ai-sim/` in Google Drive.
2. Upload `colab/f1_ai_sim_bundle.zip` to `MyDrive/f1-ai-sim/f1_ai_sim_bundle.zip`.
3. Open `colab/train_colab.ipynb` in Google Colab (`Runtime -> Change runtime type -> T4 GPU`).
4. Set `RUN_NAME`, `SEED` (`1` or `2`), and `N_ENVS` (`2` or `4`) in Cell 1 (add `--lr-decay` in Cell 7 if running the `lr_decay` stability set).
5. Run Cells 1–6 (smoke test) first, then Cell 7 (background training) and Cell 8 (`tail` monitor).

### Files Changed & Proposed Commit Messages
- `V1: add offline Set A/B evaluator and verify S3 ONNX replay`
  - `scripts/evaluate_checkpoints.py`, `reports/v1_s3_setB.json`, `reports/v1_wheel_edge_events.json`
- `P1: add profile_curv_mode and env_version v2.1`
  - `sim/speed_profile.py`, `sim/baseline_driver.py`, `sim/env_single.py`, `scripts/p1_eval.py`, `tests/test_speed_profile.py`, `tests/test_env.py`, `reports/p1_results.json`
- `Stage 2 & Colab: add run_stage2, --device/--run-dir flags, and Colab handoff package`
  - `training/run_stage2.py`, `training/train.py`, `training/run_stage1.py`, `training/export_onnx.py`, `requirements-colab.txt`, `colab/train_colab.ipynb`, `reports/status_full.md`, `reports/colab_readiness.md` (do NOT commit `colab/f1_ai_sim_bundle.zip`)
