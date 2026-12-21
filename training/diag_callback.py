"""Phase 1/3 diagnostic helpers, 1k-step training callback, and 50k Q-vs-MC probe."""

from __future__ import annotations

import csv
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback

from sim.env_single import F1SingleEnv
from training.eval_suite import spawn_at_s


def build_monza_edge_batch(env_kwargs: dict[str, Any] | None = None) -> np.ndarray:
    """Build a deterministic batch of high-speed near-limit edge states into T1, Roggia, and Lesmo."""
    kw = dict(env_kwargs or {})
    kw.pop("track_path", None)
    kw.pop("max_steps", None)
    kw["profile_scale_sampling"] = False
    env = F1SingleEnv(track_path="tracks/Monza.csv", max_steps=10_000, **kw)
    env.reset(options={"eval_mode": True})

    s_groups = [
        np.linspace(760.0, 920.0, 10),
        np.linspace(1980.0, 2130.0, 10),
        np.linspace(2420.0, 2590.0, 10),
    ]
    obs_list: list[np.ndarray] = []
    for s_arr in s_groups:
        for s0 in s_arr:
            _, _, _, wl, wr, _ = env.track.eval_centerline(float(s0))
            v_prof = float(env._sample_profile(float(s0)))
            for side in (-1.0, 1.0):
                w_side = wr if side < 0 else wl
                for margin in (0.95, 0.50):
                    d_off = side * max(0.0, w_side - margin)
                    vx0 = float(np.clip(v_prof * 1.05, 15.0, 95.0))
                    obs = spawn_at_s(env, float(s0), vx0, d_offset=d_off, d_psi=0.0)
                    obs_list.append(obs.astype(np.float32))
    return np.stack(obs_list, axis=0)


@torch.no_grad()
def evaluate_q_and_entropy(
    model: Any,
    obs_batch: np.ndarray,
) -> dict[str, float]:
    """Compute mean Q1, Q2, and policy entropy on `obs_batch` using the SAC actor and critic."""
    device = model.device
    obs_t = torch.as_tensor(obs_batch, dtype=torch.float32, device=device)
    actions, log_prob = model.actor.action_log_prob(obs_t)
    q_vals = model.critic(obs_t, actions)
    q1_mean = float(q_vals[0].mean().item())
    q2_mean = float(q_vals[1].mean().item())
    policy_entropy = float((-log_prob).mean().item())
    return {
        "q1_mean": q1_mean,
        "q2_mean": q2_mean,
        "policy_entropy": policy_entropy,
    }


def _classify_terminal_obs(term_obs: np.ndarray) -> str:
    """Classify termination cause from v2/v2.1/v2.2 observation without modifying env."""
    vx_ms = float(term_obs[0]) * 100.0
    if vx_ms < 1.05:
        return "stall"
    heading_err = abs(math.atan2(float(term_obs[5]), float(term_obs[6])))
    if heading_err > (math.pi / 2.0 - 0.05):
        return "heading"
    return "offtrack"


class Stage3DiagCallback(BaseCallback):
    """Log Q1/Q2, entropy, replay buffer composition, action stats (1k) and Q-vs-MC probe (50k >= 200k)."""

    def __init__(
        self,
        csv_path: Path,
        env_kwargs: dict[str, Any],
        log_freq_steps: int = 1_000,
        replay_sample_size: int = 2_000,
        seed: int = 0,
        probe_csv_path: Path | None = None,
        probe_start_step: int = 200_000,
        probe_freq_steps: int = 50_000,
        probe_horizon: int = 4_000,
        probe_timeout_s: float = 120.0,
        meta_path: Path | None = None,
    ) -> None:
        super().__init__(verbose=0)
        self.csv_path = Path(csv_path)
        self.env_kwargs = dict(env_kwargs)
        self.log_freq_steps = int(log_freq_steps)
        self.replay_sample_size = int(replay_sample_size)
        self.rng = np.random.default_rng(seed)
        self.probe_csv_path = probe_csv_path or self.csv_path.with_name(self.csv_path.stem + "_probe.csv")
        self.probe_start_step = int(probe_start_step)
        self.probe_freq_steps = int(probe_freq_steps)
        self.probe_horizon = int(probe_horizon)
        self.probe_timeout_s = float(probe_timeout_s)
        self._last_probe_step = 0
        self._probe_disabled = False

        self.edge_batch = build_monza_edge_batch(self.env_kwargs)
        self._fixed_replay_obs: np.ndarray | None = None
        self._last_log_step = 0

        # Parallel ring-buffer metadata for replay buffer composition
        self.meta_path = Path(meta_path) if meta_path is not None else (self.csv_path.parent / "replay_buffer_meta.npz")
        self._meta_cap: int = 0
        self._meta_pos: int = 0
        self._meta_size: int = 0
        self._meta_is_demo: np.ndarray | None = None
        self._meta_term_cause: np.ndarray | None = None  # 0=none, 1=offtrack, 2=heading, 3=stall
        self._meta_valid: bool = True
        self._meta_loaded: bool = False

        # Rolling action/speed stats over the last 1k steps
        self._pedals: list[float] = []
        self._speed_ratios: list[float] = []

        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.csv_path.exists():
            with self.csv_path.open("w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(
                    [
                        "steps",
                        "q1_replay_mean",
                        "q2_replay_mean",
                        "q1_edge_mean",
                        "q2_edge_mean",
                        "critic_loss",
                        "actor_loss",
                        "ent_coef",
                        "policy_entropy",
                        "rb_size",
                        "rb_term_frac_total",
                        "rb_term_frac_offtrack",
                        "rb_term_frac_heading",
                        "rb_term_frac_stall",
                        "demo_fraction_in_buffer",
                        "frac_pedal_lt_neg05",
                        "mean_speed_ratio",
                    ]
                )

    def save_metadata(self, path: Path | None = None) -> None:
        """Persist replay-buffer demo/termination metadata alongside replay_buffer.pkl."""
        if not self._meta_valid or self._meta_is_demo is None or self._meta_term_cause is None:
            return
        dest = Path(path) if path is not None else self.meta_path
        dest.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            dest,
            cap=np.array([self._meta_cap], dtype=np.int64),
            pos=np.array([self._meta_pos], dtype=np.int64),
            size=np.array([self._meta_size], dtype=np.int64),
            is_demo=self._meta_is_demo,
            term_cause=self._meta_term_cause,
        )

    def load_metadata(self, path: Path | None = None) -> bool:
        """Load replay-buffer metadata if present; return False if missing or incompatible."""
        src = Path(path) if path is not None else self.meta_path
        if not src.exists():
            return False
        try:
            with np.load(src) as data:
                self._meta_cap = int(data["cap"][0])
                self._meta_pos = int(data["pos"][0])
                self._meta_size = int(data["size"][0])
                self._meta_is_demo = np.array(data["is_demo"], dtype=np.bool_)
                self._meta_term_cause = np.array(data["term_cause"], dtype=np.int8)
            self._meta_valid = True
            self._meta_loaded = True
            return True
        except Exception:
            return False

    def _on_training_start(self) -> None:
        rb = self.model.replay_buffer
        cap = int(rb.buffer_size)
        n_envs = int(rb.n_envs)
        init_pos = int(rb.pos)
        init_size = int(rb.size())

        if self._meta_loaded and self._meta_is_demo is not None and self._meta_is_demo.shape == (cap, n_envs):
            self._meta_valid = True
        elif init_size > 0 and int(self.num_timesteps) > 0:
            if not self.load_metadata(self.meta_path) or self._meta_is_demo is None or self._meta_is_demo.shape != (cap, n_envs):
                # Resumed without matching metadata: skip demo_frac & term_frac updates rather than fabricating 1.0
                self._meta_is_demo = None
                self._meta_term_cause = None
                self._meta_valid = False
        else:
            self._meta_cap = cap
            self._meta_is_demo = np.zeros((cap, n_envs), dtype=np.bool_)
            self._meta_term_cause = np.zeros((cap, n_envs), dtype=np.int8)
            if init_size > 0:
                # Fresh run with preloaded BC demos at step 0
                if rb.full:
                    self._meta_is_demo[:, :] = True
                else:
                    self._meta_is_demo[:init_pos, :] = True
            self._meta_pos = init_pos
            self._meta_size = init_size
            self._meta_valid = True
        self._last_log_step = int(self.num_timesteps)
        self._last_probe_step = (int(self.num_timesteps) // self.probe_freq_steps) * self.probe_freq_steps

    @torch.no_grad()
    def _run_q_vs_mc_probe(self, steps: int) -> None:
        t0 = time.perf_counter()
        kw = dict(self.env_kwargs)
        kw.pop("track_path", None)
        kw.pop("max_steps", None)
        kw["profile_scale_sampling"] = False
        kw["train_limit_margin_m"] = 0.0
        env = F1SingleEnv(track_path="tracks/Monza.csv", max_steps=self.probe_horizon, **kw)
        gamma = float(getattr(self.model, "gamma", 0.995))

        rng = np.random.default_rng(202605)
        start_indices = {0, 2, 4, 6, 8, 10}
        q_s0_list: list[float] = []
        mc_s0_list: list[float] = []

        for idx in range(12):
            if idx == 0:
                obs, _ = env.reset(options={"eval_mode": True})
            else:
                s0 = float(rng.uniform(0.0, env.track.length))
                _, _, _, wl0, wr0, _ = env.track.eval_centerline(s0)
                d0 = float(np.clip(rng.uniform(-1.0, 1.0), -0.75 * wr0, 0.75 * wl0))
                dpsi0 = float(rng.uniform(-0.05, 0.05))
                vx0 = float(env._sample_profile(s0))
                env.reset(options={"eval_mode": True})
                obs = spawn_at_s(env, s0, vx0, d_offset=d0, d_psi=dpsi0)

            if idx not in start_indices:
                continue

            act0, _ = self.model.predict(obs, deterministic=True)
            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.model.device).unsqueeze(0)
            act_t = torch.as_tensor(act0, dtype=torch.float32, device=self.model.device).unsqueeze(0)
            q1, q2 = self.model.critic(obs_t, act_t)
            q_s0_list.append(0.5 * float(q1.item() + q2.item()))

            mc_ret = 0.0
            disc = 1.0
            for _ in range(self.probe_horizon):
                act, _ = self.model.predict(obs, deterministic=True)
                obs, rew, term, trunc, _ = env.step(act)
                mc_ret += disc * float(rew)
                disc *= gamma
                if term or trunc:
                    break
            mc_s0_list.append(mc_ret)

        elapsed = time.perf_counter() - t0
        q_m = float(np.mean(q_s0_list))
        mc_m = float(np.mean(mc_s0_list))
        gap_m = q_m - mc_m

        self.logger.record("diag/probe_q_s0", q_m)
        self.logger.record("diag/probe_mc_s0", mc_m)
        self.logger.record("diag/probe_gap_s0", gap_m)

        if not self.probe_csv_path.exists():
            with self.probe_csv_path.open("w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(["steps", "q_s0_mean", "mc_return_mean", "gap_s0_mean", "elapsed_s"])
        with self.probe_csv_path.open("a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([steps, round(q_m, 4), round(mc_m, 4), round(gap_m, 4), round(elapsed, 2)])

        if elapsed > self.probe_timeout_s:
            print(f"  [Probe] Disabled after {steps} steps (took {elapsed:.1f}s > {self.probe_timeout_s}s)", flush=True)
            self._probe_disabled = True

    def _on_step(self) -> bool:
        steps = int(self.num_timesteps)

        dones = self.locals.get("dones")
        infos = self.locals.get("infos")
        actions = self.locals.get("actions")
        new_obs = self.locals.get("new_obs")

        if actions is not None:
            acts = np.asarray(actions)
            self._pedals.extend(acts[:, 1].tolist())
        if new_obs is not None:
            obs_arr = np.asarray(new_obs)
            vx = obs_arr[:, 0] * 100.0
            v_prof = np.maximum((obs_arr[:, 46] + obs_arr[:, 0]) * 100.0, 1.0)
            self._speed_ratios.extend((vx / v_prof).tolist())

        if dones is not None and infos is not None and self._meta_is_demo is not None and self._meta_term_cause is not None:
            n_envs = len(dones)
            for i in range(n_envs):
                cause_code = 0
                if bool(dones[i]) and not bool(infos[i].get("TimeLimit.truncated", False)):
                    t_obs = infos[i].get("terminal_observation")
                    if t_obs is not None:
                        cause = _classify_terminal_obs(np.asarray(t_obs))
                        cause_code = {"offtrack": 1, "heading": 2, "stall": 3}[cause]
                    else:
                        cause_code = 1
                self._meta_is_demo[self._meta_pos, i] = False
                self._meta_term_cause[self._meta_pos, i] = cause_code
            self._meta_pos = (self._meta_pos + 1) % self._meta_cap
            if self._meta_size < self._meta_cap:
                self._meta_size += 1

        if (
            not self._probe_disabled
            and steps >= self.probe_start_step
            and steps - self._last_probe_step >= self.probe_freq_steps
        ):
            self._last_probe_step = (steps // self.probe_freq_steps) * self.probe_freq_steps
            self._run_q_vs_mc_probe(steps)

        if steps - self._last_log_step < self.log_freq_steps:
            return True
        self._last_log_step = steps

        rb = self.model.replay_buffer
        rb_size = int(rb.size())

        if self._fixed_replay_obs is None and rb_size >= self.replay_sample_size:
            idxs = self.rng.choice(rb_size, size=self.replay_sample_size, replace=False)
            self._fixed_replay_obs = rb.observations[idxs, 0, :].copy()

        if self._fixed_replay_obs is not None:
            rq = evaluate_q_and_entropy(self.model, self._fixed_replay_obs)
        elif rb_size > 0:
            rq = evaluate_q_and_entropy(self.model, rb.observations[:rb_size, 0, :])
        else:
            rq = {"q1_mean": float("nan"), "q2_mean": float("nan"), "policy_entropy": float("nan")}

        eq = evaluate_q_and_entropy(self.model, self.edge_batch)

        logger_vals = getattr(self.model.logger, "name_to_value", {})
        c_loss = logger_vals.get("train/critic_loss", float("nan"))
        a_loss = logger_vals.get("train/actor_loss", float("nan"))
        ent_c = logger_vals.get("train/ent_coef", float("nan"))

        if (
            self._meta_valid
            and self._meta_size > 0
            and self._meta_term_cause is not None
            and self._meta_is_demo is not None
        ):
            causes = self._meta_term_cause[: self._meta_size]
            demo_arr = self._meta_is_demo[: self._meta_size]
            term_off = float(np.mean(causes == 1))
            term_hdg = float(np.mean(causes == 2))
            term_stl = float(np.mean(causes == 3))
            term_tot = term_off + term_hdg + term_stl
            demo_frac = float(np.mean(demo_arr))
        elif not self._meta_valid:
            term_off = term_hdg = term_stl = term_tot = demo_frac = float("nan")
        else:
            term_off = term_hdg = term_stl = term_tot = demo_frac = 0.0

        frac_neg05 = float(np.mean(np.asarray(self._pedals) < -0.5)) if self._pedals else 0.0
        mean_sr = float(np.mean(self._speed_ratios)) if self._speed_ratios else 0.0
        self._pedals.clear()
        self._speed_ratios.clear()

        self.logger.record("diag/q1_replay_mean", rq["q1_mean"])
        self.logger.record("diag/q2_replay_mean", rq["q2_mean"])
        self.logger.record("diag/q1_edge_mean", eq["q1_mean"])
        self.logger.record("diag/q2_edge_mean", eq["q2_mean"])
        self.logger.record("diag/policy_entropy", rq["policy_entropy"])
        self.logger.record("diag/rb_term_frac_total", term_tot)
        self.logger.record("diag/rb_term_frac_offtrack", term_off)
        self.logger.record("diag/rb_term_frac_heading", term_hdg)
        self.logger.record("diag/rb_term_frac_stall", term_stl)
        self.logger.record("diag/demo_fraction_in_buffer", demo_frac)
        self.logger.record("diag/frac_pedal_lt_neg05", frac_neg05)
        self.logger.record("diag/mean_speed_ratio", mean_sr)

        with self.csv_path.open("a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(
                [
                    steps,
                    round(rq["q1_mean"], 4),
                    round(rq["q2_mean"], 4),
                    round(eq["q1_mean"], 4),
                    round(eq["q2_mean"], 4),
                    c_loss,
                    a_loss,
                    ent_c,
                    round(rq["policy_entropy"], 4),
                    rb_size,
                    round(term_tot, 6),
                    round(term_off, 6),
                    round(term_hdg, 6),
                    round(term_stl, 6),
                    round(demo_frac, 6),
                    round(frac_neg05, 4),
                    round(mean_sr, 4),
                ]
            )
        return True
