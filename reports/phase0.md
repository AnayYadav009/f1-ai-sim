# Phase 0 report
## Summary
Phase 0 (hygiene and safety checks) is complete and **PASS**es all exit criteria. We fixed the stale ONNX verification shape in `training/train_mvp.ipynb`, verified `max_steps` truncation vs. termination and SB3 `TimeLimit.truncated` bootstrapping, added `obs_schema.json` generation with strict mismatch assertions in `export_onnx.py` and `eval_replay.py`, and added `run_snapshot.json` reproducibility logging in `training/train.py`. All 15 `pytest` tests pass.

## Tasks completed
- **T0.1**: Updated `training/train_mvp.ipynb` cell 6 to read `obs_dim` dynamically from `F1SingleEnv().observation_space.shape[0]` instead of hardcoding `(1, 25)`. Files: `training/train_mvp.ipynb`. Commit: `a6b5dab`.
- **T0.2**: Audited `sim/env_single.py` (`truncated = bool(not terminated and self._step_count >= self.max_steps)` with no `-150.0` terminal penalty on truncation) and added `test_truncation_vs_termination_and_sb3_bootstrap` asserting `TimeLimit.truncated=True` and `terminal_observation` in SB3 `DummyVecEnv`. Files: `tests/test_env.py`. Commit: `1002d64`.
- **T0.3**: Added `env_version = "v1"`, `F1SingleEnv.get_obs_schema()`, `write_obs_schema()`, and `assert_obs_schema_matches()`. Wired into `training/train.py`, `training/export_onnx.py`, and `scripts/eval_replay.py` (which also asserts ONNX input/output tensor shapes). Added `test_obs_schema_generation_and_mismatch_assert`. Files: `sim/env_single.py`, `training/export_onnx.py`, `training/train.py`, `scripts/eval_replay.py`, `tests/test_env.py`. Commit: `8d50bc0`.
- **T0.4**: Added `write_run_snapshot()` to `training/train.py` recording `timestamp_utc`, `git_hash`, `git_dirty`, `seed`, and full `config` to `run_snapshot.json` in `checkpoint_dir` and `save_path.parent`. Added `test_run_snapshot_creation`. Files: `training/train.py`, `tests/test_env.py`. Commit: `3e592f3`.

## Key numbers
| Metric | Before | After |
|---|---|---|
| `pytest` passing tests | 12 | 15 |
| `train_mvp.ipynb` ONNX check obs dim | 25 (stale) | 29 (dynamic from env) |
| Schema & snapshot artifacts per run | 0 | `obs_schema.json` + `run_snapshot.json` |

## Plots / artifacts
- `reports/phase0.md`

## Surprises and deviations from the plan
None.

## Open questions / decisions needed from the reviewer
None for Phase 0.

## Next phase: ready to start?
Yes — proceeding automatically to Phase 1 (Track geometry diagnostics) per Working Rule 7.
