"""Single-agent F1 Gymnasium environment wrapping Track, F1Physics, and F1Sensors."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from sim.physics import F1CarParams, F1Physics, GRAVITY
from sim.sensors import F1Sensors, LIDAR_ANGLES_DEG
from sim.speed_profile import SpeedProfileResult, compute_speed_profile
from sim.track import Track, TrackProjection, wrap_to_pi

V2_CURVATURE_OFFSETS_M = np.array(
    [5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0, 45.0, 50.0, 65.0, 80.0, 95.0, 110.0, 125.0, 140.0, 165.0, 190.0, 220.0, 250.0],
    dtype=np.float64,
)
V2_SPEED_LOOKAHEAD_M = np.array([0.0, 25.0, 50.0, 100.0, 200.0], dtype=np.float64)
_SENTINEL = object()
CAR_HALF_WIDTH_M = 0.9

# mode -> (car_offset_m, term_offset_m):
# Penalty triggers when d_center + car_offset_m > w_left_eff or -d_center + car_offset_m > w_right_eff.
# Termination triggers when d_center > w_left + term_offset_m or d_center < -(w_right + term_offset_m).
TRACK_LIMIT_MODES: dict[str, tuple[float, float]] = {
    "strict_car": (CAR_HALF_WIDTH_M, 0.5),
    "center": (0.0, 0.9),
    "f1_four_wheels": (-CAR_HALF_WIDTH_M, 1.4),
}


class F1SingleEnv(gym.Env):
    """2.5D Formula 1 autonomous racing Gymnasium environment (50 Hz)."""

    env_version = "v1"
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 50}

    def __init__(
        self,
        track_path: str | Path | Sequence[str | Path] = "tracks/test_oval.csv",
        render_mode: str | None = None,
        max_steps: int | None = None,
        track_smooth_sigma_m: Any = _SENTINEL,
        env_version: str = "v1",
        profile_smooth_sigma_m: float | None = 6.0,
        profile_scale: float = 0.70,
        profile_scale_min: float = 0.50,
        profile_scale_sampling: bool | None = None,
        steer_param: str = "raw",
        cmd_lowpass_alpha: float | None = None,
        reward_scale: float | None = None,
        overspeed_shaping_k: float | None = None,
        profile_curv_mode: str = "sigma6",
        train_limit_margin_m: float = 0.0,
        limit_penalty_mode: str = "per_step",
        limit_event_penalty: float = 5.0,
        limit_rearm_steps: int = 25,
        k_margin: float = 0.0,
        m0: float = 1.0,
        start_line_spawn_prob: float = 0.0,
        track_limit_mode: str = "strict_car",
    ) -> None:
        super().__init__()
        if env_version not in ("v1", "v2", "v2.1", "v2.2"):
            raise ValueError(f"Unsupported env_version={env_version!r}; expected 'v1', 'v2', 'v2.1', or 'v2.2'.")
        if steer_param not in ("raw", "speed_dependent"):
            raise ValueError(f"Unsupported steer_param={steer_param!r}; expected 'raw' or 'speed_dependent'.")
        if profile_curv_mode not in ("sigma6", "local_max", "steer_clip"):
            raise ValueError(
                f"Unsupported profile_curv_mode={profile_curv_mode!r}; expected 'sigma6', 'local_max', or 'steer_clip'."
            )
        if limit_penalty_mode not in ("per_step", "event", "terminate"):
            raise ValueError(
                f"Unsupported limit_penalty_mode={limit_penalty_mode!r}; expected 'per_step', 'event', or 'terminate'."
            )
        if track_limit_mode not in TRACK_LIMIT_MODES:
            raise ValueError(
                f"Unsupported track_limit_mode={track_limit_mode!r}; expected one of {tuple(TRACK_LIMIT_MODES)}."
            )

        is_v2_plus = env_version in ("v2", "v2.1", "v2.2")
        self.env_version = env_version
        self.profile_curv_mode = profile_curv_mode
        self.train_limit_margin_m = float(train_limit_margin_m)
        self.limit_penalty_mode = limit_penalty_mode
        self.limit_event_penalty = float(limit_event_penalty)
        self.limit_rearm_steps = int(limit_rearm_steps)
        self.k_margin = float(k_margin)
        self.m0 = float(m0)
        self.start_line_spawn_prob = float(start_line_spawn_prob)
        self.track_limit_mode = track_limit_mode
        self._limit_car_offset_m, self._limit_term_offset_m = TRACK_LIMIT_MODES[track_limit_mode]
        if track_smooth_sigma_m is _SENTINEL:
            resolved_track_sigma: float | None = 2.0 if is_v2_plus else None
        else:
            resolved_track_sigma = None if track_smooth_sigma_m is None else float(track_smooth_sigma_m)

        if max_steps is None:
            max_steps = 10_000 if is_v2_plus else 6000
        if reward_scale is None:
            reward_scale = 0.1 if is_v2_plus else 1.0
        if overspeed_shaping_k is None:
            overspeed_shaping_k = 0.1 if is_v2_plus else 0.0

        if isinstance(track_path, (str, Path)):
            raw_parts = [p.strip() for p in str(track_path).split(",") if p.strip()]
            track_paths = [Path(p) for p in raw_parts]
        else:
            track_paths = [Path(p) for p in track_path]
        if not track_paths:
            raise ValueError("At least one track path must be provided.")

        self.track_paths = track_paths
        self.track_path = track_paths[0]
        self.track_smooth_sigma_m = resolved_track_sigma
        self.profile_smooth_sigma_m = None if profile_smooth_sigma_m is None else float(profile_smooth_sigma_m)
        self.profile_scale = float(profile_scale)
        self.profile_scale_cap = float(profile_scale)
        self.profile_scale_min = float(profile_scale_min)
        if profile_scale_sampling is None:
            self.profile_scale_sampling = is_v2_plus
        else:
            self.profile_scale_sampling = bool(profile_scale_sampling)
        self._episode_profile_scale = self.profile_scale_cap
        self.steer_param = steer_param
        self.cmd_lowpass_alpha = None if cmd_lowpass_alpha is None else float(cmd_lowpass_alpha)
        self.reward_scale = float(reward_scale)
        self.overspeed_shaping_k = float(overspeed_shaping_k)

        self.params = F1CarParams()
        self._tracks = [Track(p, smooth_sigma_m=self.track_smooth_sigma_m) for p in track_paths]
        self._sensors_list = [F1Sensors(t) for t in self._tracks]
        self._braking_s_list = [self._compute_braking_approaches(t) for t in self._tracks]
        self._profiles_list: list[SpeedProfileResult] = [
            compute_speed_profile(
                t,
                self.params,
                safety_factor=0.9,
                profile_smooth_sigma_m=self.profile_smooth_sigma_m,
                use_ellipse=True,
                profile_curv_mode=self.profile_curv_mode,
            )
            for t in self._tracks
        ]
        self.track = self._tracks[0]
        self.physics = F1Physics(params=self.params, dt=0.02, substeps=2)
        self.sensors = self._sensors_list[0]
        self._profile = self._profiles_list[0]
        self.render_mode = render_mode
        self.max_steps = int(max_steps)

        obs_dim = 54 if env_version == "v2.2" else (52 if is_v2_plus else 29)
        self.observation_space = spaces.Box(low=-1.0, high=1.0, shape=(obs_dim,), dtype=np.float32)
        self.action_space = spaces.Box(
            low=np.array([-1.0, -1.0], dtype=np.float32),
            high=np.array([1.0, 1.0], dtype=np.float32),
            dtype=np.float32,
        )

        # Episode state
        self._proj: TrackProjection | None = None
        self._prev_s: float = 0.0
        self._prev_delta_norm: float = 0.0
        self._prev_steer_cmd: float = 0.0
        self._prev_pedal_cmd: float = 0.0
        self._step_count: int = 0
        self._stall_steps: int = 0
        self._lap_count: int = 0
        self._lap_distance: float = 0.0
        self._current_lap_time: float = 0.0
        self._last_lap_time: float | None = None
        self._best_lap_time: float | None = None
        self._offtrack_count: int = 0
        self._was_offtrack: bool = False
        self._strict_wheel_offtrack_count: int = 0
        self._was_strict_wheel_offtrack: bool = False
        self._eval_mode: bool = False
        self._limit_armed: bool = True
        self._clean_limit_steps: int = 0

    @staticmethod
    def _compute_braking_approaches(track: Track) -> np.ndarray:
        """Return arc-lengths 120-260m before sharp corners (|kappa| > 0.025)."""
        s_grid = np.arange(0.0, track.length, 5.0, dtype=np.float64)
        kappas = np.abs(track.sample_curvature(s_grid))
        sharp_s = s_grid[kappas > 0.025]
        if sharp_s.size == 0:
            return np.empty(0, dtype=np.float64)
        lead_offsets = np.arange(120.0, 265.0, 15.0, dtype=np.float64)
        candidates = (sharp_s[:, None] - lead_offsets[None, :]).ravel() % track.length
        return np.unique(np.round(candidates, 1))

    def set_profile_scale_cap(self, cap: float) -> None:
        """Update the upper bound of per-episode profile_scale sampling (for curriculum callbacks)."""
        self.profile_scale_cap = float(cap)
        self.profile_scale = float(cap)

    def _sample_profile(self, s_query: np.ndarray | float) -> np.ndarray:
        """Sample scaled speed profile (m/s) at arc-length(s) using periodic linear interpolation."""
        prof = self._profile
        s_mod = np.mod(s_query, self.track.length)
        f_idx = s_mod / self.track.ds_lut
        i0 = np.floor(f_idx).astype(np.int64) % len(prof.v_profile)
        i1 = (i0 + 1) % len(prof.v_profile)
        frac = f_idx - np.floor(f_idx)
        return ((1.0 - frac) * prof.v_profile[i0] + frac * prof.v_profile[i1]) * self._episode_profile_scale

    def _sample_profile_kappa(self, s_query: np.ndarray) -> np.ndarray:
        """Sample profile-smoothed curvature kappa_profile at arc-length(s)."""
        prof = self._profile
        s_mod = np.mod(s_query, self.track.length)
        f_idx = s_mod / self.track.ds_lut
        i0 = np.floor(f_idx).astype(np.int64) % len(prof.kappa_profile)
        i1 = (i0 + 1) % len(prof.kappa_profile)
        frac = f_idx - np.floor(f_idx)
        return (1.0 - frac) * prof.kappa_profile[i0] + frac * prof.kappa_profile[i1]

    def _get_obs(self, proj: TrackProjection) -> np.ndarray:
        st = self.physics.state
        w_half = proj.w_left if proj.d_center >= 0.0 else proj.w_right
        d_norm = float(np.clip(proj.d_center / max(w_half, 1.0), -1.0, 1.0))
        d_psi = float(wrap_to_pi(st.psi - proj.psi_track))

        ego = np.array(
            [
                np.clip(st.vx / 100.0, -1.0, 1.0),
                np.clip(st.vy / 30.0, -1.0, 1.0),
                np.clip(st.r / 2.5, -1.0, 1.0),
                np.clip(st.delta / self.params.delta_max, -1.0, 1.0),
                d_norm,
                np.sin(d_psi),
                np.cos(d_psi),
                self._prev_steer_cmd,
                self._prev_pedal_cmd,
            ],
            dtype=np.float32,
        )
        lidar = self.sensors.sense_lidar(st.x, st.y, st.psi, proj.s)
        if self.env_version == "v1":
            curv = self.sensors.sense_curvature(proj.s)
            obs = np.concatenate([ego, lidar, curv]).astype(np.float32)
            return np.clip(obs, -1.0, 1.0)

        half_widths = np.array(
            [
                np.clip(proj.w_left / 15.0, 0.0, 1.0),
                np.clip(proj.w_right / 15.0, 0.0, 1.0),
            ],
            dtype=np.float32,
        )
        kappas_v2 = self._sample_profile_kappa(proj.s + V2_CURVATURE_OFFSETS_M)
        curv_v2 = np.tanh(self.sensors.curvature_scale * kappas_v2).astype(np.float32)
        v_ahead = self._sample_profile(proj.s + V2_SPEED_LOOKAHEAD_M)
        v_deltas = np.clip((v_ahead - st.vx) / 100.0, -1.0, 1.0).astype(np.float32)

        d_grid = np.arange(0.0, 251.0, 2.0, dtype=np.float64)
        v_grid = self._sample_profile(proj.s + d_grid)
        below = np.where(v_grid < st.vx)[0]
        brake_dist_norm = float(d_grid[below[0]] / 250.0) if below.size > 0 else 1.0
        brake_feat = np.array([np.clip(brake_dist_norm, 0.0, 1.0)], dtype=np.float32)

        parts = [ego, half_widths, lidar, curv_v2, v_deltas, brake_feat]
        if self.env_version == "v2.2":
            margin_feats = np.array(
                [
                    np.clip((proj.w_left - proj.d_center - 0.9) / max(proj.w_left, 1e-6), -1.0, 1.0),
                    np.clip((proj.w_right + proj.d_center - 0.9) / max(proj.w_right, 1e-6), -1.0, 1.0),
                ],
                dtype=np.float32,
            )
            parts.append(margin_feats)
        obs = np.concatenate(parts).astype(np.float32)
        return np.clip(obs, -1.0, 1.0)

    def _get_info(self) -> dict[str, Any]:
        return {
            "lap_count": self._lap_count,
            "current_lap_time": self._current_lap_time,
            "last_lap_time": self._last_lap_time,
            "best_lap_time": self._best_lap_time,
            "offtrack_count": self._offtrack_count,
            "strict_offtrack_count": self._strict_wheel_offtrack_count,
            "track_limit_mode": self.track_limit_mode,
            "speed_kmh": float(self.physics.state.vx * 3.6),
        }

    def is_wheel_offtrack(
        self, proj: TrackProjection, margin: float = 0.0, car_offset_m: float | None = None
    ) -> bool:
        """Return True if the car violates the track-limit penalty threshold."""
        offset = self._limit_car_offset_m if car_offset_m is None else float(car_offset_m)
        w_left_eff = proj.w_left - margin
        w_right_eff = proj.w_right - margin
        return bool((proj.d_center + offset > w_left_eff) or (-proj.d_center + offset > w_right_eff))

    def is_center_offtrack(self, proj: TrackProjection) -> bool:
        """Return True if the car exceeds the hard termination boundary for the active mode."""
        return bool(
            (proj.d_center > proj.w_left + self._limit_term_offset_m)
            or (proj.d_center < -(proj.w_right + self._limit_term_offset_m))
        )

    def get_obs_schema(self) -> dict[str, Any]:
        """Return observation schema metadata for reproducibility and model compatibility checks."""
        ego_names = [
            "vx_norm",
            "vy_norm",
            "r_norm",
            "delta_norm",
            "d_norm",
            "sin_d_psi",
            "cos_d_psi",
            "prev_steer_cmd",
            "prev_pedal_cmd",
        ]
        lidar_names = [f"lidar_{int(deg):+d}deg" for deg in LIDAR_ANGLES_DEG]
        if self.env_version == "v1":
            curv_names = [f"curv_band_{i}" for i in range(5)]
            names = ego_names + lidar_names + curv_names
        else:
            width_names = ["w_left_norm", "w_right_norm"]
            curv_names = [f"curv_{int(m)}m" for m in V2_CURVATURE_OFFSETS_M]
            v_names = [f"v_prof_diff_{int(m)}m" for m in V2_SPEED_LOOKAHEAD_M]
            names = ego_names + width_names + lidar_names + curv_names + v_names + ["brake_dist_norm"]
            if self.env_version == "v2.2":
                names = names + ["margin_left", "margin_right"]

        schema = {
            "env_version": self.env_version,
            "obs_dim": int(self.observation_space.shape[0]),
            "action_dim": int(self.action_space.shape[0]),
            "track_smooth_sigma_m": self.track_smooth_sigma_m,
            "profile_smooth_sigma_m": self.profile_smooth_sigma_m,
            "profile_scale": self.profile_scale,
            "steer_param": self.steer_param,
            "names": names,
            "scaling": {
                "vx": 100.0,
                "vy": 30.0,
                "r": 2.5,
                "delta": float(self.params.delta_max),
                "d_norm": "w_half",
                "w_half_norm": 15.0,
                "lidar_max_range": float(self.sensors.max_range),
                "curvature_scale": float(self.sensors.curvature_scale),
                "v_prof_diff": 100.0,
                "brake_dist": 250.0,
            },
        }
        if self.env_version in ("v2.1", "v2.2"):
            schema["profile_curv_mode"] = self.profile_curv_mode
        schema["track_limit_mode"] = self.track_limit_mode
        return schema

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)

        eval_mode = bool(options and options.get("eval_mode", False))
        self._eval_mode = eval_mode
        if eval_mode:
            self.track = self._tracks[0]
            self.sensors = self._sensors_list[0]
            self._profile = self._profiles_list[0]
            self.track_path = self.track_paths[0]
            self._episode_profile_scale = self.profile_scale_cap
            s0 = 0.0
            d0 = 0.0
            d_psi0 = 0.0
            vx0 = 15.0
        else:
            idx = 0
            if len(self._tracks) > 1:
                idx = int(self.np_random.integers(len(self._tracks)))
                self.track = self._tracks[idx]
                self.sensors = self._sensors_list[idx]
                self._profile = self._profiles_list[idx]
                self.track_path = self.track_paths[idx]
            if self.profile_scale_sampling:
                lo = min(self.profile_scale_min, self.profile_scale_cap)
                self._episode_profile_scale = float(self.np_random.uniform(lo, self.profile_scale_cap))
            else:
                self._episode_profile_scale = self.profile_scale_cap

            braking_s = self._braking_s_list[idx]
            if self.start_line_spawn_prob > 0.0 and self.np_random.random() < self.start_line_spawn_prob:
                s0 = 0.0
                d0 = 0.0
                d_psi0 = 0.0
                vx0 = 15.0
            else:
                is_braking_spawn = bool(braking_s.size > 0 and self.np_random.random() < 0.40)
                if is_braking_spawn:
                    s0 = float(braking_s[int(self.np_random.integers(braking_s.size))])
                else:
                    s0 = float(self.np_random.uniform(0.0, self.track.length))
                _, _, _, wl0, wr0, kappa0 = self.track.eval_centerline(s0)

                if self.env_version in ("v2", "v2.1", "v2.2"):
                    d0 = float(np.clip(self.np_random.uniform(-1.0, 1.0), -0.8 * wr0, 0.8 * wl0))
                    d_psi0 = float(self.np_random.uniform(-0.05, 0.05))
                    v_prof0 = float(self._sample_profile(s0))
                    if is_braking_spawn:
                        vx0 = float(self.np_random.uniform(0.70, 1.05) * v_prof0)
                    else:
                        vx0 = float(self.np_random.uniform(0.60, 1.05) * v_prof0)
                else:
                    d0 = float(self.np_random.uniform(-0.3 * wr0, 0.3 * wl0))
                    d_psi0 = float(self.np_random.uniform(-0.15, 0.15))
                    if abs(kappa0) < 0.003:
                        vx0 = float(self.np_random.uniform(55.0, 88.0))
                    else:
                        vx0 = float(self.np_random.uniform(20.0, 45.0))

        cx, cy, psi_track, _, _, _ = self.track.eval_centerline(s0)
        nx = -np.sin(psi_track)
        ny = np.cos(psi_track)
        x0 = cx + d0 * nx
        y0 = cy + d0 * ny
        psi0 = float(wrap_to_pi(psi_track + d_psi0))

        self.physics.reset(x0, y0, psi0, vx=vx0, vy=0.0, r=0.0)
        self._proj = self.track.project(x0, y0, s_prev=None)
        self._prev_s = self._proj.s
        self._prev_delta_norm = 0.0
        self._prev_steer_cmd = 0.0
        self._prev_pedal_cmd = 0.0
        self._step_count = 0
        self._stall_steps = 0
        self._lap_count = 0
        self._lap_distance = 0.0
        self._current_lap_time = 0.0
        self._last_lap_time = None
        self._best_lap_time = None
        self._offtrack_count = 0
        self._was_offtrack = False
        self._strict_wheel_offtrack_count = 0
        self._was_strict_wheel_offtrack = False
        self._limit_armed = True
        self._clean_limit_steps = 0

        return self._get_obs(self._proj), self._get_info()

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        act = np.asarray(action, dtype=np.float32)
        steer_cmd = float(np.clip(act[0], -1.0, 1.0))
        pedal_cmd = float(np.clip(act[1], -1.0, 1.0))

        if self.cmd_lowpass_alpha is not None:
            a = self.cmd_lowpass_alpha
            steer_cmd = a * steer_cmd + (1.0 - a) * self._prev_steer_cmd
            pedal_cmd = a * pedal_cmd + (1.0 - a) * self._prev_pedal_cmd

        if self.steer_param == "speed_dependent":
            p = self.params
            vx_now = self.physics.state.vx
            a_y_max = p.mu * (GRAVITY + 0.5 * p.rho * (p.clf_a + p.clr_a) * (vx_now * vx_now) / p.mass)
            delta_lim = min(p.delta_max, a_y_max * p.wheelbase / (max(vx_now, 5.0) ** 2))
            steer_physics = steer_cmd * (delta_lim / p.delta_max)
        else:
            steer_physics = steer_cmd

        throttle_cmd = max(0.0, pedal_cmd)
        brake_cmd = max(0.0, -pedal_cmd)

        state = self.physics.step(steer_physics, throttle_cmd, brake_cmd)
        self._step_count += 1
        self._current_lap_time += self.physics.dt

        proj = self.track.project(state.x, state.y, s_prev=self._prev_s)
        self._proj = proj

        # Arc-length progress with wrap-around across s = L -> 0
        ds = proj.s - self._prev_s
        if ds < -0.5 * self.track.length:
            ds += self.track.length
        elif ds > 0.5 * self.track.length:
            ds -= self.track.length

        self._lap_distance += ds

        # Detect start/finish line crossing forward
        lap_bonus = 0.0
        if ds > 0.0 and self._prev_s > 0.7 * self.track.length and proj.s < 0.3 * self.track.length:
            if self._lap_distance >= 0.995 * self.track.length:
                self._lap_count += 1
                lap_bonus = 200.0
                self._last_lap_time = self._current_lap_time
                if self._best_lap_time is None or self._current_lap_time < self._best_lap_time:
                    self._best_lap_time = self._current_lap_time
            self._current_lap_time = 0.0
            self._lap_distance = proj.s

        self._prev_s = proj.s

        # Track limits & wheel-edge penalty (eval always uses margin 0)
        eff_margin = 0.0 if self._eval_mode else self.train_limit_margin_m
        w_left_eff = proj.w_left - eff_margin
        w_right_eff = proj.w_right - eff_margin
        wheel_offtrack_true = self.is_wheel_offtrack(proj, margin=0.0)
        if wheel_offtrack_true and not self._was_offtrack:
            self._offtrack_count += 1
        self._was_offtrack = wheel_offtrack_true

        strict_wheel_offtrack = self.is_wheel_offtrack(proj, margin=0.0, car_offset_m=CAR_HALF_WIDTH_M)
        if strict_wheel_offtrack and not self._was_strict_wheel_offtrack:
            self._strict_wheel_offtrack_count += 1
        self._was_strict_wheel_offtrack = strict_wheel_offtrack

        wheel_offtrack_train = self.is_wheel_offtrack(proj, margin=eff_margin)
        p_limit = 0.35 if wheel_offtrack_train else 0.0

        limit_event_pen = 0.0
        if self.limit_penalty_mode == "event":
            if wheel_offtrack_train:
                self._clean_limit_steps = 0
                if self._limit_armed:
                    limit_event_pen = self.limit_event_penalty / max(self.reward_scale, 1e-9)
                    self._limit_armed = False
            else:
                self._clean_limit_steps += 1
                if self._clean_limit_steps >= self.limit_rearm_steps:
                    self._limit_armed = True

        margin_pen = 0.0
        if self.k_margin > 0.0:
            clearance = min(
                w_left_eff - proj.d_center - self._limit_car_offset_m,
                w_right_eff + proj.d_center - self._limit_car_offset_m,
            )
            if clearance < self.m0:
                margin_pen = self.k_margin * ((self.m0 - clearance) / max(self.m0, 1e-9)) ** 2

        delta_norm = float(state.delta / self.params.delta_max)
        smooth_penalty = 0.10 * (delta_norm - self._prev_delta_norm) ** 2
        cmd_smooth_penalty = 0.05 * (steer_cmd - self._prev_steer_cmd) ** 2
        self._prev_delta_norm = delta_norm
        self._prev_steer_cmd = steer_cmd
        self._prev_pedal_cmd = pedal_cmd

        overspeed_penalty = 0.0
        if self.overspeed_shaping_k > 0.0:
            v_prof_now = float(self._sample_profile(proj.s))
            overspeed_penalty = self.overspeed_shaping_k * max(0.0, state.vx - v_prof_now) / 100.0

        reward = float(
            ds
            + lap_bonus
            - 0.05
            - smooth_penalty
            - cmd_smooth_penalty
            - p_limit
            - limit_event_pen
            - margin_pen
            - overspeed_penalty
        )

        # Stall counter
        if state.vx < 1.0:
            self._stall_steps += 1
        else:
            self._stall_steps = 0

        # Termination checks
        center_offtrack = self.is_center_offtrack(proj)
        heading_err = abs(float(wrap_to_pi(state.psi - proj.psi_track)))
        spun_backward = heading_err > (np.pi / 2.0)
        stalled = self._stall_steps > 100

        limit_term = (self.limit_penalty_mode == "terminate") and wheel_offtrack_train
        terminated = bool(center_offtrack or spun_backward or stalled or limit_term)
        if terminated:
            reward -= 150.0

        reward *= self.reward_scale
        truncated = bool(not terminated and self._step_count >= self.max_steps)

        return self._get_obs(proj), reward, terminated, truncated, self._get_info()


def write_obs_schema(artifact_path: Path, schema: dict[str, Any]) -> Path:
    """Write obs_schema.json next to a saved model or ONNX export."""
    schema_path = Path(artifact_path).parent / "obs_schema.json"
    schema_path.parent.mkdir(parents=True, exist_ok=True)
    schema_path.write_text(json.dumps(schema, indent=2) + "\n", encoding="utf-8")
    return schema_path


def assert_obs_schema_matches(artifact_path: Path, env: F1SingleEnv) -> None:
    """Verify obs_schema.json next to artifact_path matches env (if present)."""
    schema_path = Path(artifact_path).parent / "obs_schema.json"
    if not schema_path.exists():
        return
    saved = json.loads(schema_path.read_text(encoding="utf-8"))
    expected = env.get_obs_schema()
    mismatches = []
    for key in ("env_version", "obs_dim", "action_dim", "track_smooth_sigma_m", "names", "scaling"):
        if saved.get(key) != expected.get(key):
            mismatches.append(f"{key}: saved={saved.get(key)!r} != env={expected.get(key)!r}")
    if expected.get("env_version") in ("v2", "v2.1", "v2.2"):
        for key in ("profile_smooth_sigma_m", "profile_scale", "steer_param"):
            if saved.get(key) != expected.get(key):
                mismatches.append(f"{key}: saved={saved.get(key)!r} != env={expected.get(key)!r}")
    if expected.get("env_version") in ("v2.1", "v2.2"):
        if saved.get("profile_curv_mode") != expected.get("profile_curv_mode"):
            mismatches.append(
                f"profile_curv_mode: saved={saved.get('profile_curv_mode')!r} != env={expected.get('profile_curv_mode')!r}"
            )
    if mismatches:
        raise ValueError(
            f"Observation schema mismatch for {artifact_path} ({schema_path}):\n  "
            + "\n  ".join(mismatches)
        )
