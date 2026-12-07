"""Download Monza and Silverstone tracks from TUMFTM/racetrack-database and generate test_oval.csv."""

from __future__ import annotations

import argparse
import math
import urllib.request
from pathlib import Path

import numpy as np

BASE_URL = "https://raw.githubusercontent.com/TUMFTM/racetrack-database/master/tracks/"
TRACK_FILES = ("Monza.csv", "Silverstone.csv")
DEFAULT_TRACKS_DIR = Path(__file__).resolve().parent.parent / "tracks"


def download_track(filename: str, tracks_dir: Path) -> Path:
    """Download a single track CSV from TUMFTM/racetrack-database."""
    tracks_dir.mkdir(parents=True, exist_ok=True)
    dest = tracks_dir / filename
    url = f"{BASE_URL}{filename}"
    print(f"Downloading {url} -> {dest}")
    urllib.request.urlretrieve(url, dest)
    return dest


def generate_test_oval(
    dest: Path,
    target_length: float = 1200.0,
    width: float = 14.0,
    radius: float = 100.0,
    num_points: int = 400,
) -> Path:
    """Generate a smooth 1,200 m stadium oval with 14 m total width (7 m half-widths)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    straight_len = (target_length - 2.0 * math.pi * radius) / 2.0
    if straight_len <= 0.0:
        raise ValueError("Radius too large for target_length.")

    half_s = straight_len / 2.0
    arc_len = math.pi * radius
    half_w = width / 2.0

    # Parameterize uniformly by arc length s in [0, target_length)
    s_vals = np.linspace(0.0, target_length, num_points, endpoint=False)
    xs = np.empty(num_points, dtype=np.float64)
    ys = np.empty(num_points, dtype=np.float64)

    # Start at bottom straight midpoint (x=0, y=-radius) heading +x
    # Segment 1: bottom straight from x=0 to x=half_s (len = half_s)
    # Segment 2: right semicircle center (half_s, 0), angle -pi/2 to +pi/2 (len = arc_len)
    # Segment 3: top straight from x=half_s to x=-half_s (len = straight_len)
    # Segment 4: left semicircle center (-half_s, 0), angle +pi/2 to +3pi/2 (len = arc_len)
    # Segment 5: bottom straight from x=-half_s to x=0 (len = half_s)
    s1 = half_s
    s2 = s1 + arc_len
    s3 = s2 + straight_len
    s4 = s3 + arc_len

    for i, s in enumerate(s_vals):
        if s < s1:
            xs[i] = s
            ys[i] = -radius
        elif s < s2:
            theta = -math.pi / 2.0 + (s - s1) / radius
            xs[i] = half_s + radius * math.cos(theta)
            ys[i] = radius * math.sin(theta)
        elif s < s3:
            xs[i] = half_s - (s - s2)
            ys[i] = radius
        elif s < s4:
            theta = math.pi / 2.0 + (s - s3) / radius
            xs[i] = -half_s + radius * math.cos(theta)
            ys[i] = radius * math.sin(theta)
        else:
            xs[i] = -half_s + (s - s4)
            ys[i] = -radius

    w_arr = np.full(num_points, half_w, dtype=np.float64)
    data = np.column_stack([xs, ys, w_arr, w_arr])
    header = " x_m,y_m,w_tr_right_m,w_tr_left_m"
    np.savetxt(dest, data, delimiter=",", fmt="%.6f", header=header, comments="#")
    print(f"Generated {dest} ({num_points} points, L={target_length:.1f} m, W={width:.1f} m)")
    return dest


def main() -> None:
    parser = argparse.ArgumentParser(description="Download F1 tracks and generate test_oval.csv.")
    parser.add_argument("--tracks-dir", type=Path, default=DEFAULT_TRACKS_DIR)
    parser.add_argument("--skip-download", action="store_true", help="Only generate test_oval.csv")
    args = parser.parse_args()

    if not args.skip_download:
        for fname in TRACK_FILES:
            download_track(fname, args.tracks_dir)

    generate_test_oval(args.tracks_dir / "test_oval.csv")


if __name__ == "__main__":
    main()
