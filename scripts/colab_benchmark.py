"""Self-contained Colab & local hardware benchmark for f1-ai-sim (works from bundle, no git)."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import gymnasium as gym
import numpy as np
import onnx
import onnxruntime as ort
import scipy
import stable_baselines3 as sb3
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from sim.env_single import F1SingleEnv
from training.export_onnx import DeterministicSACActor


def _get_ram_gb() -> float | None:
    try:
        if sys.platform == "win32":
            class _MEMSTAT(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]
            ms = _MEMSTAT()
            ms.dwLength = ctypes.sizeof(_MEMSTAT)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))
            return round(ms.ullTotalPhys / (1024 ** 3), 2)
        if Path("/proc/meminfo").exists():
            for line in Path("/proc/meminfo").read_text().splitlines():
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    return round(kb / (1024 ** 2), 2)
    except Exception:
        pass
    return None


def _make_monza_env(seed: int = 0):
    def _init():
        env = F1SingleEnv(
            track_path="tracks/Monza.csv",
            env_version="v2.2",
            profile_curv_mode="steer_clip",
            steer_param="speed_dependent",
            max_steps=10_000,
        )
        env.reset(seed=seed)
        return env
    return _init


def bench_single_env(n_steps: int = 5_000) -> dict[str, Any]:
    t_init0 = time.perf_counter()
    env = _make_monza_env(0)()
    init_s = time.perf_counter() - t_init0

    act = np.array([0.0, 0.5], dtype=np.float32)
    t0 = time.perf_counter()
    for _ in range(n_steps):
        _, _, term, trunc, _ = env.step(act)
        if term or trunc:
            env.reset()
    dt = time.perf_counter() - t0
    return {
        "init_plus_reset_s": round(init_s, 4),
        "steps": n_steps,
        "elapsed_s": round(dt, 4),
        "steps_per_sec": round(n_steps / max(dt, 1e-9), 1),
        "ms_per_step": round(1000.0 * dt / n_steps, 4),
    }


def bench_subproc_vec_env(n_envs_list: list[int], steps_per_env: int = 1_000) -> list[dict[str, Any]]:
    rows = []
    for n_envs in n_envs_list:
        t0 = time.perf_counter()
        vec = SubprocVecEnv([_make_monza_env(i) for i in range(n_envs)])
        vec.reset()
        startup_s = time.perf_counter() - t0

        acts = np.tile(np.array([[0.0, 0.5]], dtype=np.float32), (n_envs, 1))
        t1 = time.perf_counter()
        for _ in range(steps_per_env):
            vec.step(acts)
        step_dt = time.perf_counter() - t1
        vec.close()
        total_steps = n_envs * steps_per_env
        rows.append(
            {
                "n_envs": n_envs,
                "startup_s": round(startup_s, 4),
                "total_steps": total_steps,
                "step_elapsed_s": round(step_dt, 4),
                "steps_per_sec": round(total_steps / max(step_dt, 1e-9), 1),
            }
        )
    return rows


def bench_sac_grad_steps(devices: list[str], grad_steps: int = 200) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for dev in devices:
        if dev == "cuda" and not torch.cuda.is_available():
            continue
        vec = DummyVecEnv([_make_monza_env(0)])
        model = SAC(
            "MlpPolicy",
            vec,
            learning_rate=3e-4,
            buffer_size=10_000,
            learning_starts=0,
            batch_size=256,
            gamma=0.995,
            tau=0.005,
            ent_coef="auto_0.05",
            policy_kwargs={"net_arch": [256, 256]},
            verbose=0,
            device=dev,
        )
        obs = vec.reset()
        for _ in range(512):
            act = np.array([[0.0, 0.5]], dtype=np.float32)
            nobs, rew, done, infos = vec.step(act)
            model.replay_buffer.add(obs, nobs, act, rew, done, infos)
            obs = nobs

        # Warmup (initialize SB3 logger & schedule via _setup_learn)
        model._setup_learn(total_timesteps=grad_steps + 10)
        model.train(gradient_steps=5, batch_size=256)
        if dev == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        model.train(gradient_steps=grad_steps, batch_size=256)
        if dev == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        vec.close()
        out[dev] = {
            "grad_steps": grad_steps,
            "batch_size": 256,
            "elapsed_s": round(dt, 4),
            "ms_per_grad_step": round(1000.0 * dt / grad_steps, 4),
            "grad_steps_per_sec": round(grad_steps / max(dt, 1e-9), 1),
        }
    return out


def bench_policy_inference(n_iters: int = 5_000, tmp_dir: Path | None = None) -> dict[str, Any]:
    torch.set_num_threads(1)
    vec = DummyVecEnv([_make_monza_env(0)])
    model = SAC(
        "MlpPolicy",
        vec,
        policy_kwargs={"net_arch": [256, 256]},
        verbose=0,
        device="cpu",
    )
    model.policy.set_training_mode(False)
    obs_1 = np.zeros((1, 54), dtype=np.float32)
    obs_flat = np.zeros((54,), dtype=np.float32)

    # 1) SB3 model.predict
    t0 = time.perf_counter()
    for _ in range(n_iters):
        model.predict(obs_flat, deterministic=True)
    dt_sb3 = time.perf_counter() - t0

    # 2) Direct PyTorch actor forward
    wrapper = DeterministicSACActor(model).eval()
    with torch.no_grad():
        obs_t = torch.from_numpy(obs_1)
        t0 = time.perf_counter()
        for _ in range(n_iters):
            _ = wrapper(obs_t).numpy()
    dt_pt = time.perf_counter() - t0

    # 3) ONNXRuntime CPU
    onnx_dir = tmp_dir or (ROOT_DIR / "reports" / "_bench_tmp")
    onnx_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = onnx_dir / "bench_actor.onnx"
    torch.onnx.export(
        wrapper,
        (obs_t,),
        str(onnx_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["obs"],
        output_names=["action"],
        dynamo=False,
    )
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    t0 = time.perf_counter()
    for _ in range(n_iters):
        sess.run(["action"], {"obs": obs_1})
    dt_ort = time.perf_counter() - t0

    # 4) Raw NumPy MLP forward (2x256 ReLU + linear mu + tanh + unscale)
    sd = model.policy.actor.state_dict()
    w0 = sd["latent_pi.0.weight"].numpy().T
    b0 = sd["latent_pi.0.bias"].numpy()
    w1 = sd["latent_pi.2.weight"].numpy().T
    b1 = sd["latent_pi.2.bias"].numpy()
    w2 = sd["mu.weight"].numpy().T
    b2 = sd["mu.bias"].numpy()
    low = model.action_space.low
    scale = 0.5 * (model.action_space.high - low)

    t0 = time.perf_counter()
    for _ in range(n_iters):
        h = np.maximum(0.0, obs_1 @ w0 + b0)
        h = np.maximum(0.0, h @ w1 + b1)
        a = np.tanh(h @ w2 + b2)
        _ = low + scale * (a + 1.0)
    dt_np = time.perf_counter() - t0

    try:
        onnx_path.unlink()
        onnx_dir.rmdir()
    except Exception:
        pass
    vec.close()

    return {
        "n_iters": n_iters,
        "sb3_predict_us": round(1e6 * dt_sb3 / n_iters, 2),
        "torch_forward_us": round(1e6 * dt_pt / n_iters, 2),
        "onnxruntime_us": round(1e6 * dt_ort / n_iters, 2),
        "numpy_mlp_us": round(1e6 * dt_np / n_iters, 2),
    }


def _eval_one_worker_dummy(n_steps: int) -> float:
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    env = _make_monza_env(0)()
    act = np.array([0.0, 0.5], dtype=np.float32)
    for _ in range(n_steps):
        _, _, term, trunc, _ = env.step(act)
        if term or trunc:
            env.reset()
    return time.perf_counter() - t0


def bench_eval_workers(workers_list: list[int], n_tasks: int = 4, steps_per_task: int = 3_000) -> list[dict[str, Any]]:
    rows = []
    for w in workers_list:
        t0 = time.perf_counter()
        with ProcessPoolExecutor(max_workers=w) as pool:
            list(pool.map(_eval_one_worker_dummy, [steps_per_task] * n_tasks))
        dt = time.perf_counter() - t0
        rows.append(
            {
                "workers": w,
                "n_tasks": n_tasks,
                "steps_per_task": steps_per_task,
                "wall_s": round(dt, 3),
                "agg_steps_per_sec": round((n_tasks * steps_per_task) / max(dt, 1e-9), 1),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Hardware & workload benchmark for f1-ai-sim.")
    parser.add_argument("--n-envs-list", type=str, default="1,2,4,8")
    parser.add_argument("--eval-workers-list", type=str, default="1,2,4")
    parser.add_argument("--grad-steps", type=int, default=200)
    parser.add_argument("--out", type=Path, default=ROOT_DIR / "reports" / "colab_benchmark.json")
    args = parser.parse_args()

    n_envs_list = [int(x.strip()) for x in args.n_envs_list.split(",") if x.strip()]
    workers_list = [int(x.strip()) for x in args.eval_workers_list.split(",") if x.strip()]

    info = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "ram_gb": _get_ram_gb(),
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "versions": {
            "torch": torch.__version__,
            "stable_baselines3": sb3.__version__,
            "gymnasium": gym.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "onnx": onnx.__version__,
            "onnxruntime": ort.__version__,
        },
    }
    print("System:", json.dumps(info, indent=2), flush=True)

    single_env = bench_single_env()
    print("Single env:", single_env, flush=True)

    vec_env = bench_subproc_vec_env(n_envs_list)
    print("SubprocVecEnv:", vec_env, flush=True)

    grad = bench_sac_grad_steps(["cpu", "cuda"], grad_steps=args.grad_steps)
    print("SAC grad steps:", grad, flush=True)

    infer = bench_policy_inference()
    print("Policy inference:", infer, flush=True)

    eval_w = bench_eval_workers(workers_list)
    print("Eval workers:", eval_w, flush=True)

    payload = {
        "system": info,
        "single_env": single_env,
        "subproc_vec_env": vec_env,
        "sac_grad_steps": grad,
        "policy_inference": infer,
        "eval_workers": eval_w,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved benchmark JSON to {args.out}", flush=True)


if __name__ == "__main__":
    main()
