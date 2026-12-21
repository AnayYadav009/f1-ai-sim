"""Export trained Stable-Baselines3 SAC actor policy to standalone ONNX and verify parity."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
from stable_baselines3 import SAC

from sim.env_single import F1SingleEnv, assert_obs_schema_matches, write_obs_schema


class DeterministicSACActor(nn.Module):
    """Wraps SB3 SAC actor with deterministic forward pass and action unscaling."""

    def __init__(self, model: SAC) -> None:
        super().__init__()
        self.actor = model.policy.actor
        low = torch.as_tensor(model.action_space.low, dtype=torch.float32)
        high = torch.as_tensor(model.action_space.high, dtype=torch.float32)
        self.register_buffer("action_low", low)
        self.register_buffer("action_scale", 0.5 * (high - low))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        scaled_action = self.actor(obs, deterministic=True)
        return self.action_low + self.action_scale * (scaled_action + 1.0)


def export_sac_to_onnx(
    model_path: str | Path,
    onnx_path: str | Path,
    opset_version: int = 17,
    verify_samples: int = 16,
    env_kwargs: dict | None = None,
) -> float:
    """Export an SB3 SAC .zip checkpoint to ONNX and return max absolute diff vs PyTorch/SB3."""
    model_path = Path(model_path)
    onnx_path = Path(onnx_path)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)

    model = SAC.load(str(model_path), device="cpu")
    model.policy.set_training_mode(False)

    env = F1SingleEnv(**(env_kwargs or {}))
    assert_obs_schema_matches(model_path, env)
    if model.observation_space.shape != env.observation_space.shape:
        raise ValueError(
            f"Model observation_space {model.observation_space.shape} does not match "
            f"env observation_space {env.observation_space.shape} for {model_path}"
        )
    if model.action_space.shape != env.action_space.shape:
        raise ValueError(
            f"Model action_space {model.action_space.shape} does not match "
            f"env action_space {env.action_space.shape} for {model_path}"
        )

    wrapper = DeterministicSACActor(model).eval()
    obs_dim = int(model.observation_space.shape[0])
    dummy_obs = torch.zeros((1, obs_dim), dtype=torch.float32)

    torch.onnx.export(
        wrapper,
        (dummy_obs,),
        str(onnx_path),
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=["obs"],
        output_names=["action"],
        dynamo=False,
    )
    write_obs_schema(onnx_path, env.get_obs_schema())

    # Verify numerical parity between PyTorch/SB3 and onnxruntime
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(42)
    max_diff = 0.0
    for _ in range(verify_samples):
        obs_np = rng.uniform(-1.0, 1.0, size=(1, obs_dim)).astype(np.float32)
        with torch.no_grad():
            pt_out = wrapper(torch.from_numpy(obs_np)).numpy()
        sb3_out, _ = model.predict(obs_np, deterministic=True)
        ort_out = session.run(["action"], {"obs": obs_np})[0]

        diff_pt = float(np.max(np.abs(pt_out - ort_out)))
        diff_sb3 = float(np.max(np.abs(sb3_out - ort_out)))
        max_diff = max(max_diff, diff_pt, diff_sb3)

    if max_diff >= 1e-5:
        raise RuntimeError(f"ONNX parity check failed: max_abs_diff={max_diff:.2e} >= 1e-5")

    print(f"Exported {onnx_path} (opset {opset_version}). Parity verified: max_abs_diff={max_diff:.2e}")
    return max_diff


def main() -> None:
    parser = argparse.ArgumentParser(description="Export SB3 SAC checkpoint to ONNX.")
    parser.add_argument("--model", type=Path, required=True, help="Path to SB3 SAC .zip file")
    parser.add_argument("--output", type=Path, required=True, help="Output .onnx file path")
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--env-version", type=str, default="v1", choices=["v1", "v2", "v2.1", "v2.2"])
    parser.add_argument("--track-smooth-sigma", type=float, default=None)
    parser.add_argument("--profile-smooth-sigma", type=float, default=6.0)
    parser.add_argument("--profile-scale", type=float, default=0.70)
    parser.add_argument("--profile-curv-mode", type=str, default="sigma6", choices=["sigma6", "local_max", "steer_clip"])
    parser.add_argument("--steer-param", type=str, default="raw", choices=["raw", "speed_dependent"])
    args = parser.parse_args()
    kw = {
        "env_version": args.env_version,
        "profile_smooth_sigma_m": args.profile_smooth_sigma,
        "profile_scale": args.profile_scale,
        "profile_curv_mode": args.profile_curv_mode,
        "steer_param": args.steer_param,
    }
    if args.track_smooth_sigma is not None:
        kw["track_smooth_sigma_m"] = args.track_smooth_sigma
    export_sac_to_onnx(args.model, args.output, opset_version=args.opset, env_kwargs=kw)


if __name__ == "__main__":
    main()
