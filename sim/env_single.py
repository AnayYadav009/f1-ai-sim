"""Single-agent F1 Gymnasium environment wrapping Track, F1Physics, and F1Sensors."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from sim.physics import F1CarParams, F1Physics
from sim.sensors import F1Sensors
from sim.track import Track, TrackProjection, wrap_to_pi


class F1SingleEnv(gym.Env):
    """2.5D Formula 1 autonomous racing Gymnasium environment (50 Hz)."""

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 50}

    def __init__(
        self,
        track_path: str | Path | Sequence[str | Path] = "tracks/test_oval.csv",
        render_mode: str | None = None,
        max_steps: int = 6000,
    ) -> None:
        super().__init__()
        if isinstance(track_path, (str, Path)):
            raw_parts = [p.strip() for p in str(track_path).split(",") if p.strip()]
            track_paths = [Path(p) for p in raw_parts]
        else:
            track_paths = [Path(p) for p in track_path]
        if not track_paths:
            raise ValueError("At least one track path must be provided.")

        self.track_paths = track_paths
        self.track_path = track_paths[0]
        self._tracks = [Track(p) for p in track_paths]
        self._sensors_list = [F1Sensors(t) for t in self._tracks]
        self._braking_s_list = [self._compute_braking_approaches(t) for t in self._tracks]
        self.track = self._tracks[0]
        self.params = F1CarParams()
        self.physics = F1Physics(params=self.params, dt=0.02, substeps=2)
        self.sensors = self._sensors_list[0]
        self.render_mode = render_mode
        self.max_steps = int(max_steps)

        self.observation_space = spaces.Box(low=-1.0, high=1.0, shape=(29,), dtype=np.float32)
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
        curv = self.sensors.sense_curvature(proj.s)
        obs = np.concatenate([ego, lidar, curv]).astype(np.float32)
        return np.clip(obs, -1.0, 1.0)

    def _get_info(self) -> dict[str, Any]:
        return {
            "lap_count": self._lap_count,
            "current_lap_time": self._current_lap_time,
            "last_lap_time": self._last_lap_time,
            "best_lap_time": self._best_lap_time,
            "offtrack_count": self._offtrack_count,
            "speed_kmh": float(self.physics.state.vx * 3.6),
        }

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)

        eval_mode = bool(options and options.get("eval_mode", False))
        if eval_mode:
            self.track = self._tracks[0]
            self.sensors = self._sensors_list[0]
            self.track_path = self.track_paths[0]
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
                self.track_path = self.track_paths[idx]
            braking_s = self._braking_s_list[idx]
            if braking_s.size > 0 and self.np_random.random() < 0.40:
                s0 = float(braking_s[int(self.np_random.integers(braking_s.size))])
            else:
                s0 = float(self.np_random.uniform(0.0, self.track.length))
            _, _, _, wl0, wr0, kappa0 = self.track.eval_centerline(s0)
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

        return self._get_obs(self._proj), self._get_info()

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        act = np.asarray(action, dtype=np.float32)
        steer_cmd = float(np.clip(act[0], -1.0, 1.0))
        pedal_cmd = float(np.clip(act[1], -1.0, 1.0))
        throttle_cmd = max(0.0, pedal_cmd)
        brake_cmd = max(0.0, -pedal_cmd)

        state = self.physics.step(steer_cmd, throttle_cmd, brake_cmd)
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
            if self._lap_distance >= 0.8 * self.track.length:
                self._lap_count += 1
                lap_bonus = 200.0
                self._last_lap_time = self._current_lap_time
                if self._best_lap_time is None or self._current_lap_time < self._best_lap_time:
                    self._best_lap_time = self._current_lap_time
            self._current_lap_time = 0.0
            self._lap_distance = proj.s

        self._prev_s = proj.s

        # Track limits & wheel-edge penalty
        wheel_offtrack = (proj.d_center + 0.9 > proj.w_left) or (-proj.d_center + 0.9 > proj.w_right)
        if wheel_offtrack and not self._was_offtrack:
            self._offtrack_count += 1
        self._was_offtrack = wheel_offtrack
        p_limit = 0.35 if wheel_offtrack else 0.0

        delta_norm = float(state.delta / self.params.delta_max)
        smooth_penalty = 0.10 * (delta_norm - self._prev_delta_norm) ** 2
        cmd_smooth_penalty = 0.05 * (steer_cmd - self._prev_steer_cmd) ** 2
        self._prev_delta_norm = delta_norm
        self._prev_steer_cmd = steer_cmd
        self._prev_pedal_cmd = pedal_cmd

        reward = float(ds + lap_bonus - 0.05 - smooth_penalty - cmd_smooth_penalty - p_limit)

        # Stall counter
        if state.vx < 1.0:
            self._stall_steps += 1
        else:
            self._stall_steps = 0

        # Termination checks
        center_offtrack = (proj.d_center > proj.w_left + 0.5) or (proj.d_center < -(proj.w_right + 0.5))
        heading_err = abs(float(wrap_to_pi(state.psi - proj.psi_track)))
        spun_backward = heading_err > (np.pi / 2.0)
        stalled = self._stall_steps > 100

        terminated = bool(center_offtrack or spun_backward or stalled)
        if terminated:
            reward -= 150.0

        truncated = bool(not terminated and self._step_count >= self.max_steps)

        return self._get_obs(proj), reward, terminated, truncated, self._get_info()
