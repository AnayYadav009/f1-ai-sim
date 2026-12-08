"""Pygame manual keyboard driving debugger & live telemetry HUD (1280x800, 50 Hz)."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import pygame

from sim.env_single import F1SingleEnv
from sim.physics import GRAVITY
from sim.sensors import LIDAR_ANGLES_RAD
from sim.track import Track


class F1PygameRenderer:
    """Shared 1280x800 camera-following Pygame renderer for F1SingleEnv."""

    def __init__(self, width: int = 1280, height: int = 800, title: str = "F1 2.5D Simulator") -> None:
        pygame.init()
        self.width = width
        self.height = height
        self.screen = pygame.display.set_mode((width, height))
        pygame.display.set_caption(title)
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("consolas", 18)
        self.font_large = pygame.font.SysFont("consolas", 28, bold=True)
        self.ppm = 7.5  # pixels per meter (camera zoom)

    def _world_to_screen(self, pts: np.ndarray, cam_x: float, cam_y: float) -> list[tuple[int, int]]:
        sx = self.width * 0.5 + (pts[:, 0] - cam_x) * self.ppm
        sy = self.height * 0.5 - (pts[:, 1] - cam_y) * self.ppm
        return list(zip(sx.astype(int).tolist(), sy.astype(int).tolist()))

    def _pt_to_screen(self, x: float, y: float, cam_x: float, cam_y: float) -> tuple[int, int]:
        sx = int(self.width * 0.5 + (x - cam_x) * self.ppm)
        sy = int(self.height * 0.5 - (y - cam_y) * self.ppm)
        return sx, sy

    @staticmethod
    def _estimate_gear(speed_kmh: float) -> str:
        if speed_kmh < 5.0:
            return "N"
        thresholds = [75, 115, 155, 195, 235, 275, 310]
        for idx, th in enumerate(thresholds, start=1):
            if speed_kmh < th:
                return str(idx)
        return "8"

    def render(
        self,
        env: F1SingleEnv,
        throttle: float,
        brake: float,
        track_name: str,
        fps_override: int = 50,
    ) -> None:
        st = env.physics.state
        track: Track = env.track
        cam_x, cam_y = st.x, st.y

        self.screen.fill((22, 28, 24))  # dark grass/tarmac surround

        # Draw local track window (+-180m) for fast 50+ FPS rendering
        s_now = env._proj.s if env._proj is not None else 0.0
        center_idx = int(round((s_now % track.length) / track.ds_lut)) % track.n_lut
        half_idx = min(track.n_lut // 2, int(180.0 / track.ds_lut))
        idx = (center_idx + np.arange(-half_idx, half_idx + 1)) % track.n_lut

        left_pts = self._world_to_screen(track.left_bound[idx], cam_x, cam_y)
        right_pts = self._world_to_screen(track.right_bound[idx], cam_x, cam_y)
        center_pts = self._world_to_screen(
            np.column_stack([track.x_lut[idx], track.y_lut[idx]]), cam_x, cam_y
        )

        # Asphalt polygon
        poly_pts = left_pts + right_pts[::-1]
        if len(poly_pts) >= 3:
            pygame.draw.polygon(self.screen, (52, 54, 58), poly_pts)

        # White boundary lines & dashed-style centerline
        if len(left_pts) >= 2:
            pygame.draw.lines(self.screen, (235, 235, 235), False, left_pts, 3)
            pygame.draw.lines(self.screen, (235, 235, 235), False, right_pts, 3)
        if len(center_pts) >= 2:
            pygame.draw.lines(self.screen, (95, 98, 104), False, center_pts, 1)

        # Start/finish line
        sf_left = self._pt_to_screen(track.left_bound[0, 0], track.left_bound[0, 1], cam_x, cam_y)
        sf_right = self._pt_to_screen(track.right_bound[0, 0], track.right_bound[0, 1], cam_x, cam_y)
        pygame.draw.line(self.screen, (255, 215, 0), sf_left, sf_right, 4)

        # 15 LiDAR rays (green far -> red close)
        lidar_dists = env.sensors.sense_lidar_raw(st.x, st.y, st.psi, s_now)
        car_scr = self._pt_to_screen(st.x, st.y, cam_x, cam_y)
        for angle_offset, dist in zip(LIDAR_ANGLES_RAD, lidar_dists):
            ray_ang = st.psi + angle_offset
            ex = st.x + dist * math.cos(ray_ang)
            ey = st.y + dist * math.sin(ray_ang)
            end_scr = self._pt_to_screen(ex, ey, cam_x, cam_y)
            ratio = float(np.clip(dist / env.sensors.max_range, 0.0, 1.0))
            color = (int(255 * (1.0 - ratio)), int(220 * ratio + 35), 40)
            pygame.draw.line(self.screen, color, car_scr, end_scr, 1)

        # Car chassis (approx 5.2m x 2.0m F1 footprint)
        half_len = 2.6
        half_wid = 0.95
        corners_local = np.array(
            [
                [half_len, half_wid],
                [half_len, -half_wid],
                [-half_len, -half_wid],
                [-half_len, half_wid],
            ],
            dtype=np.float64,
        )
        c_psi, s_psi = math.cos(st.psi), math.sin(st.psi)
        rot = np.array([[c_psi, -s_psi], [s_psi, c_psi]])
        corners_world = corners_local @ rot.T + np.array([st.x, st.y])
        car_poly = self._world_to_screen(corners_world, cam_x, cam_y)
        pygame.draw.polygon(self.screen, (220, 32, 32), car_poly)
        pygame.draw.polygon(self.screen, (255, 255, 255), car_poly, 2)

        # Front wheel steering angle indicator
        wheel_angle = st.psi + st.delta
        for side in (-0.85, 0.85):
            wx = st.x + env.params.l_f * c_psi - side * s_psi
            wy = st.y + env.params.l_f * s_psi + side * c_psi
            dx_w = 0.65 * math.cos(wheel_angle)
            dy_w = 0.65 * math.sin(wheel_angle)
            p1 = self._pt_to_screen(wx - dx_w, wy - dy_w, cam_x, cam_y)
            p2 = self._pt_to_screen(wx + dx_w, wy + dy_w, cam_x, cam_y)
            pygame.draw.line(self.screen, (20, 20, 20), p1, p2, 4)

        # Telemetry HUD panel
        self._draw_hud(env, throttle, brake, track_name)

        pygame.display.flip()
        self.clock.tick(fps_override)

    def _draw_hud(self, env: F1SingleEnv, throttle: float, brake: float, track_name: str) -> None:
        st = env.physics.state
        speed_kmh = st.vx * 3.6
        lat_g = st.ay_last / GRAVITY
        gear = self._estimate_gear(speed_kmh)

        panel = pygame.Surface((330, 290), pygame.SRCALPHA)
        panel.fill((12, 14, 18, 200))
        self.screen.blit(panel, (16, 16))

        lines = [
            (f"TRACK: {track_name}", self.font, (220, 220, 220)),
            (f"{speed_kmh:5.1f} km/h  |  GEAR {gear}", self.font_large, (255, 255, 255)),
            (f"LAT G: {lat_g:+5.2f} g", self.font, (180, 220, 255)),
            (f"Fz F/R: {st.fz_f:6.0f} / {st.fz_r:6.0f} N", self.font, (255, 210, 140)),
            (f"LAP: {env._lap_count}   TIME: {env._current_lap_time:6.2f}s", self.font, (160, 255, 160)),
            (
                f"BEST: {env._best_lap_time:6.2f}s" if env._best_lap_time is not None else "BEST: --.--s",
                self.font,
                (255, 230, 110),
            ),
            (f"OFF-TRACK: {env._offtrack_count}", self.font, (255, 140, 140)),
        ]
        y_off = 26
        for text, font, color in lines:
            surf = font.render(text, True, color)
            self.screen.blit(surf, (28, y_off))
            y_off += 32 if font is self.font_large else 24

        # Throttle & Brake bars
        bar_x, bar_w, bar_h = 28, 280, 14
        pygame.draw.rect(self.screen, (50, 50, 55), (bar_x, 235, bar_w, bar_h))
        pygame.draw.rect(self.screen, (40, 210, 90), (bar_x, 235, int(bar_w * throttle), bar_h))
        self.screen.blit(self.font.render("THR", True, (200, 255, 200)), (bar_x + bar_w + 6, 233))

        pygame.draw.rect(self.screen, (50, 50, 55), (bar_x, 260, bar_w, bar_h))
        pygame.draw.rect(self.screen, (230, 50, 50), (bar_x, 260, int(bar_w * brake), bar_h))
        self.screen.blit(self.font.render("BRK", True, (255, 200, 200)), (bar_x + bar_w + 6, 258))

        fps_text = self.font.render(f"FPS: {self.clock.get_fps():4.1f}  [WASD/Arrows | R:Reset | Tab:Track]", True, (200, 200, 200))
        self.screen.blit(fps_text, (16, self.height - 30))

    def close(self) -> None:
        pygame.quit()


def discover_tracks(tracks_dir: Path) -> list[Path]:
    tracks = sorted(tracks_dir.glob("*.csv"))
    if not tracks:
        raise FileNotFoundError(f"No track CSV files found in {tracks_dir}")
    return tracks


def main() -> None:
    parser = argparse.ArgumentParser(description="Manual keyboard driving & telemetry debugger.")
    parser.add_argument("--track", type=Path, default=None, help="Initial track CSV path")
    parser.add_argument("--tracks-dir", type=Path, default=Path("tracks"))
    args = parser.parse_args()

    available_tracks = discover_tracks(args.tracks_dir)
    if args.track is not None:
        track_idx = 0
        for i, p in enumerate(available_tracks):
            if p.resolve() == args.track.resolve():
                track_idx = i
                break
        else:
            available_tracks.insert(0, args.track)
    else:
        track_idx = 0

    env = F1SingleEnv(track_path=available_tracks[track_idx], render_mode="human")
    env.reset(options={"eval_mode": True})
    renderer = F1PygameRenderer(title="F1 2.5D Simulator — Manual Drive")

    running = True
    try:
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key == pygame.K_r:
                        env.reset(options={"eval_mode": True})
                    elif event.key == pygame.K_TAB:
                        track_idx = (track_idx + 1) % len(available_tracks)
                        env = F1SingleEnv(track_path=available_tracks[track_idx], render_mode="human")
                        env.reset(options={"eval_mode": True})

            keys = pygame.key.get_pressed()
            throttle = 1.0 if (keys[pygame.K_w] or keys[pygame.K_UP]) else 0.0
            brake = 1.0 if (keys[pygame.K_s] or keys[pygame.K_DOWN]) else 0.0
            steer = 0.0
            if keys[pygame.K_a] or keys[pygame.K_LEFT]:
                steer += 1.0
            if keys[pygame.K_d] or keys[pygame.K_RIGHT]:
                steer -= 1.0

            action = np.array([steer, throttle, brake], dtype=np.float32)
            _, _, terminated, truncated, _ = env.step(action)
            if terminated or truncated:
                env.reset(options={"eval_mode": True})

            renderer.render(env, throttle, brake, available_tracks[track_idx].name)
    finally:
        renderer.close()


if __name__ == "__main__":
    main()
