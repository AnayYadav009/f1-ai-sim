# Product Requirements Document (PRD): F1 2.5D Autonomous Racing Simulator — Phase 0 (MVP)

## 1. Objective & Product Vision
Build the foundational **Phase 0 Minimum Viable Product (MVP)** of a 2.5D top-down Formula 1 physics and reinforcement learning (RL) simulator. 

The MVP must deliver:
1. A deterministic, high-speed **2.5D vehicle dynamics and track geometry engine** written in vectorized Python (`NumPy` / `SciPy`) running at `50 Hz`.
2. A standard **Gymnasium RL environment** (`sim/env_single.py`) where a single F1 car with a fixed baseline mechanical/aerodynamic setup learns to drive autonomously around real F1 circuits (Monza and Silverstone) using continuous steering, throttle, and brake controls.
3. A **local Pygame interactive debugger & replay viewer** so the developer can test the physics manually via keyboard and visually inspect trained AI laps on Windows.
4. A **Google Colab training pipeline** (`training/`) using `Stable-Baselines3` (`SAC`) with Google Drive checkpointing and `.onnx` model export so heavy RL training runs in the cloud while inference runs lightweight locally.

---

## 2. Explicit Scope Boundaries

### In-Scope (Phase 0 MVP)
* **Track Ingestion:** Parsing real F1 track centerlines and track widths (Monza, Silverstone) plus a synthetic test oval for unit tests.
* **2.5D Physics Engine:** Dynamic bicycle model with aerodynamic downforce/drag, longitudinal weight transfer, Pacejka lateral tire curves, and friction-circle force clamping.
* **Sensors & RL Interface:** 15-ray forward boundary LiDAR, 5-point upcoming curvature lookahead, continuous 3D action space, shaped progress/smoothness reward, and `Gymnasium` compliance.
* **Local Tools:** Track downloader script, Pygame manual-drive physics tester, and `.onnx` policy replay visualizer.
* **Cloud Training:** Modular training script + ready-to-run Google Colab `.ipynb` notebook with Drive persistence and ONNX export.

### Out-of-Scope (Deferred to Milestones 1–5 — Do NOT Implement Now)
* Tunable car setup sliders (wing angles, brake bias, suspension, differential, gear ratios, tire compounds) or domain randomization.
* Multi-agent racing, opponent radar, slipstream, dirty air, or `PettingZoo` environments.
* Tire degradation, fuel burn, DRS zones, or pit stops.
* `FastAPI` WebSocket backend, `React` / TypeScript frontend, or `Optuna` hyperparameter/setup optimization.

---

## 3. Repository Structure

Create and adhere to the following directory layout:

```text
f1-ai-sim/
├── PRD.md
├── requirements.txt             # Local Windows dependencies (numpy, scipy, gymnasium, pygame, onnxruntime, pytest)
├── requirements-colab.txt       # Colab training dependencies (stable-baselines3[extra], torch, onnx, onnxscript)
├── tracks/                      # Track CSV files (monza.csv, silverstone.csv, test_oval.csv)
├── sim/
│   ├── __init__.py
│   ├── track.py                 # Periodic cubic spline geometry, 0.5m arc-length LUT, boundary ray intersection
│   ├── physics.py               # 2.5D dynamic bicycle model, weight transfer, aero, Pacejka tire forces
│   ├── sensors.py               # Vectorized 15-ray LiDAR & 5-point lookahead curvature sampler
│   └── env_single.py            # Gymnasium environment wrapping track, physics, sensors, and reward logic
├── scripts/
│   ├── download_tracks.py       # Downloads Monza & Silverstone CSVs from TUMFTM/racetrack-database + generates test_oval.csv
│   ├── manual_drive.py          # Pygame manual keyboard driving & telemetry debug HUD
│   └── eval_replay.py           # Pygame autonomous replay & lap timer using exported .onnx policy
├── training/
│   ├── train.py                 # Reusable SB3 SAC training CLI entrypoint (works locally or inside Colab)
│   ├── train_mvp.ipynb          # Google Colab notebook mounting Drive, running curriculum training, exporting ONNX
│   └── export_onnx.py           # Exports trained SB3 SAC actor network to standalone .onnx file
└── tests/
    ├── test_track.py            # Spline closure, arc-length projection, boundary containment tests
    ├── test_physics.py          # Straight-line acceleration, braking weight transfer, cornering stability, no-NaN checks
    ├── test_sensors.py          # LiDAR distance accuracy & lookahead curvature validation
    └── test_env.py              # Gymnasium env_checker compliance & multi-step rollout stability
```

---

## 4. Technical & Mathematical Specifications

### 4.1 Track Geometry Module (`sim/track.py`)
* **Data Format:** Compatible with `TUMFTM/racetrack-database` CSV files, which use the header `# x_m,y_m,w_tr_right_m,w_tr_left_m` (note the leading `#` comment character on line 1).
* **Spline Parameterization:**
  * Fit a closed periodic cubic spline (`scipy.interpolate.CubicSpline(..., bc_type='periodic')`) over cumulative Euclidean chord length, then re-parameterize by true arc length $s \in [0, L_{\text{track}})$.
  * Precompute a dense Lookup Table (LUT) at $\Delta s_{\text{lut}} = 0.5\text{ m}$ intervals storing:
    * Centerline coordinates $(x(s), y(s))$
    * Unit tangent vector $(\cos\psi_{\text{track}}, \sin\psi_{\text{track}})$ and unit left-normal vector $(-\sin\psi_{\text{track}}, \cos\psi_{\text{track}})$
    * Signed curvature $\kappa(s) = \frac{x'y'' - y'x''}{(x'^2 + y'^2)^{3/2}}$
    * Left and right track half-widths $w_L(s), w_R(s)$
    * Explicit left and right boundary polyline vertices for fast vectorized ray intersection.
* **Spatial Queries ($O(1)$ / Local Search):**
  * Given vehicle position $(x, y)$ and previous arc-length estimate $s_{\text{prev}}$, search a local window around $s_{\text{prev}}$ (falling back to global nearest-neighbor on `reset()`) to return exact arc length $s$, signed lateral offset from centerline $d_{\text{center}}$ (positive = left of centerline), and heading error $\Delta\psi = \text{wrap\_to\_pi}(\psi - \psi_{\text{track}}(s))$.
  * **Track Limits Check:** Car is within track limits if $-w_R(s) \le d_{\text{center}} \le w_L(s)$.

### 4.2 2.5D Vehicle Physics Engine (`sim/physics.py`)
* **Integration Timestep:** Fixed $\Delta t = 0.02\text{ s}$ ($50\text{ Hz}$), using 2 substeps of $0.01\text{ s}$ per step for numerical stability at high speeds.
* **State Vector:** $[x, y, \psi, v_x, v_y, r]$
  * $(x, y)$: Global position ($\text{m}$)
  * $\psi$: Yaw angle ($\text{rad}$)
  * $v_x$: Body-frame longitudinal velocity ($\text{m/s}$)
  * $v_y$: Body-frame lateral velocity ($\text{m/s}$)
  * $r$: Yaw angular velocity ($\text{rad/s}$)
* **Baseline F1 Car Constants (Fixed for MVP):**
  * Mass $m = 798.0\text{ kg}$
  * Yaw moment of inertia $I_z = 1150.0\text{ kg}\cdot\text{m}^2$
  * Wheelbase $L = 3.60\text{ m}$ ($l_f = 1.65\text{ m}$ front axle to CG, $l_r = 1.95\text{ m}$ rear axle to CG)
  * CG height $h_{\text{cg}} = 0.30\text{ m}$
  * Max steering angle $\delta_{\max} = 0.35\text{ rad}$ ($\approx 20^\circ$), steering slew rate $\dot{\delta}_{\max} = 1.8\text{ rad/s}$
  * Air density $\rho = 1.225\text{ kg/m}^3$
  * Aero coefficients: $C_D A = 1.15\text{ m}^2$, $C_{L,f} A = 1.45\text{ m}^2$, $C_{L,r} A = 1.85\text{ m}^2$
  * Max engine power $P_{\max} = 735\text{ kW}$ ($\approx 985\text{ hp}$), max drive force $F_{\text{drive,max}} = 12,500\text{ N}$, max brake force $F_{\text{brake,max}} = 26,000\text{ N}$, brake bias $\beta_{\text{front}} = 0.56$
  * Pacejka Tire Parameters (Dry Medium baseline): $B = 10.0$, $C = 1.35$, peak friction $\mu = 1.65$
* **Step Equations:**
  1. **Aerodynamic Forces:**
     $$F_{\text{drag}} = \frac{1}{2} \rho (C_D A) v_x^2, \quad F_{\text{down},f} = \frac{1}{2} \rho (C_{L,f} A) v_x^2, \quad F_{\text{down},r} = \frac{1}{2} \rho (C_{L,r} A) v_x^2$$
  2. **2.5D Dynamic Axle Normal Loads ($F_{z,f}, F_{z,r}$):**
     Using previous step's longitudinal acceleration $a_{x,\text{prev}}$ (clamped to $[-5g, +3g]$):
     $$\Delta F_z = \frac{m \cdot a_{x,\text{prev}} \cdot h_{\text{cg}}}{L}$$
     $$F_{z,f} = \max\left(500.0, \; m g \frac{l_r}{L} + F_{\text{down},f} - \Delta F_z\right)$$
     $$F_{z,r} = \max\left(500.0, \; m g \frac{l_f}{L} + F_{\text{down},r} + \Delta F_z\right)$$
  3. **Longitudinal Tire Forces ($F_{x,f}, F_{x,r}$):**
     * Throttle force (RWD): $F_{\text{drive}} = u_{\text{th}} \cdot \min\left(F_{\text{drive,max}}, \frac{P_{\max}}{\max(v_x, 5.0)}\right)$
     * Braking force (4WD split): $F_{\text{brake},f} = u_{\text{br}} \cdot \beta_{\text{front}} F_{\text{brake,max}}$, $F_{\text{brake},r} = u_{\text{br}} \cdot (1 - \beta_{\text{front}}) F_{\text{brake,max}}$
     * Net longitudinal requests: $F_{x,f,\text{req}} = -F_{\text{brake},f}$ (when $v_x > 0$), $F_{x,r,\text{req}} = F_{\text{drive}} - F_{\text{brake},r}$.
  4. **Slip Angles & Pacejka Lateral Forces ($F_{y,f}, F_{y,r}$):**
     * Low-speed singularity guard $v_{x,\text{eff}} = \max(v_x, 1.5\text{ m/s})$:
       $$\alpha_f = \arctan2(v_y + l_f r, v_{x,\text{eff}}) - \delta, \quad \alpha_r = \arctan2(v_y - l_r r, v_{x,\text{eff}})$$
     * Pacejka lateral force:
       $$F_{y,i,\text{req}} = -\mu F_{z,i} \sin\left(C \arctan(B \alpha_i)\right), \quad i \in \{f, r\}$$
  5. **Friction Circle Clamping:**
     For each axle $i \in \{f, r\}$, total horizontal force cannot exceed $F_{\max,i} = \mu F_{z,i}$:
     $$\text{If } \sqrt{F_{x,i,\text{req}}^2 + F_{y,i,\text{req}}^2} > F_{\max,i}, \text{ scale both } F_{x,i}, F_{y,i} \text{ proportionally by } \frac{F_{\max,i}}{\sqrt{F_{x,i,\text{req}}^2 + F_{y,i,\text{req}}^2}}.$$
  6. **Rigid-Body Integration:**
     $$a_x = \frac{F_{x,f}\cos\delta - F_{y,f}\sin\delta + F_{x,r} - F_{\text{drag}}}{m} + r v_y$$
     $$a_y = \frac{F_{x,f}\sin\delta + F_{y,f}\cos\delta + F_{y,r}}{m} - r v_x$$
     $$\dot{r} = \frac{l_f(F_{x,f}\sin\delta + F_{y,f}\cos\delta) - l_r F_{y,r}}{I_z}$$
     Update $(v_x, v_y, r)$ and rotate into global $(\dot{x}, \dot{y}, \dot{\psi})$ via semi-implicit Euler integration. Clamp $v_x \ge 0.0$ so braking to a halt does not induce reverse velocity.

### 4.3 Sensors Module (`sim/sensors.py`)
* **15-Ray Forward LiDAR:**
  * Cast 15 rays originating at the car's CG across angles $[-90^\circ, -75^\circ, -60^\circ, -45^\circ, -32^\circ, -20^\circ, -10^\circ, 0^\circ, +10^\circ, +20^\circ, +32^\circ, +45^\circ, +60^\circ, +75^\circ, +90^\circ]$ relative to car yaw $\psi$.
  * Intersect rays against local track left/right boundary segments (within $\pm 150\text{ m}$ of current $s$ for $O(1)$ speed) using vectorized 2D line-segment intersection.
  * Clip distances to $d_{\max} = 120.0\text{ m}$ and normalize to $[0, 1]$ via $d / d_{\max}$.
* **5-Point Curvature Lookahead:**
  * Sample signed centerline curvature $\kappa(s + \Delta s_k)$ at $\Delta s_k \in [20, 45, 75, 110, 150]\text{ m}$ ahead, normalized via $\tanh(25.0 \cdot \kappa)$.

### 4.4 Gymnasium Environment (`sim/env_single.py`)
* **Observation Space:** `gymnasium.spaces.Box(low=-1.0, high=1.0, shape=(25,), dtype=np.float32)`
  * `[0]`: $v_x / 100.0$ (normalized longitudinal speed)
  * `[1]`: $v_y / 30.0$ (normalized lateral slip velocity)
  * `[2]`: $r / 2.5$ (normalized yaw rate)
  * `[3]`: $\delta / \delta_{\max}$ (normalized current steering angle)
  * `[4]`: $\text{clip}(d_{\text{center}} / w_{\text{half}}, -1.0, 1.0)$ (normalized lateral offset from centerline)
  * `[5:20]`: 15 normalized LiDAR ray distances
  * `[20:25]`: 5 normalized lookahead curvature values
* **Action Space:** `gymnasium.spaces.Box(low=np.array([-1.0, 0.0, 0.0]), high=np.array([1.0, 1.0, 1.0]), dtype=np.float32)`
  * `action[0]`: Target steering command $\in [-1, 1]$
  * `action[1]`: Throttle command $\in [0, 1]$
  * `action[2]`: Brake command $\in [0, 1]$
* **Reset Behavior:**
  * If `options={"eval_mode": True}`, spawn cleanly at $s = 0.0$ (start/finish line), $d_{\text{center}} = 0$, $\Delta\psi = 0$, $v_x = 15.0\text{ m/s}$.
  * Otherwise (training mode), spawn at a random arc-length $s \in [0, L_{\text{track}})$ with small lateral jitter ($d_{\text{center}} \in [-0.3 w, +0.3 w]$), heading jitter ($\Delta\psi \in [-0.15, +0.15]\text{ rad}$), and initial speed $v_x \in [15.0, 45.0]\text{ m/s}$ so the agent experiences all corners evenly from step 1.
* **Reward Function:**
  $$R_t = \Delta s - 0.05 - 0.10 (\delta_{\text{norm},t} - \delta_{\text{norm},t-1})^2 - P_{\text{limit}}$$
  * $\Delta s$: Arc-length progress ($\text{m}$) along the track spline (handling wrap-around across $s = L_{\text{track}} \to 0$).
  * $P_{\text{limit}} = 1.5$ if any wheel edge exceeds track width ($|d_{\text{center}}| + 0.9\text{ m} > w_{\text{limit}}$), else $0.0$.
* **Termination & Truncation:**
  * `terminated = True` (with $-50.0$ terminal penalty) if the car center completely leaves the track ($|d_{\text{center}}| > w_{\text{limit}} + 0.5\text{ m}$), if the car spins backward ($|\Delta\psi| > \frac{\pi}{2}$), or if it stalls ($v_x < 1.0\text{ m/s}$ for more than $50$ consecutive steps).
  * `truncated = True` after $6,000$ steps ($120\text{ seconds}$ of simulated time, enough for $\sim 1.5$–$2$ full laps).
* **Info Dictionary:** Must expose `lap_count`, `current_lap_time`, `last_lap_time`, `best_lap_time`, `offtrack_count`, and `speed_kmh`.

---

## 5. Scripts, Colab Training & Visualization Deliverables

1. **`scripts/download_tracks.py`:**
   * Downloads `Monza.csv` and `Silverstone.csv` from `https://raw.githubusercontent.com/TUMFTM/racetrack-database/master/tracks/` into `tracks/`.
   * Generates `tracks/test_oval.csv` programmatically (a smooth $1,200\text{ m}$ stadium oval with $14\text{ m}$ width) so unit tests work offline with zero network dependency.
2. **`scripts/manual_drive.py`:**
   * Opens a `1280x800` `Pygame` window rendering the track asphalt, white boundary lines, centerline, car chassis (rotated rectangle with front wheel steering angle indicator), 15 LiDAR rays (color-coded green-to-red by proximity), and a live telemetry HUD (Speed in km/h, Gear/Throttle/Brake bars, Front/Rear Normal Load $F_{z,f}/F_{z,r}$ showing weight transfer, Lateral G-force, and Lap Timer).
   * Supports `W/Up` (throttle), `S/Down` (brake), `A/D` or `Left/Right` (steer), `R` (reset car), and `Tab` (switch track).
3. **`training/train.py` & `training/train_mvp.ipynb`:**
   * Uses `Stable-Baselines3` `SAC` (`MlpPolicy`, `net_arch=[256, 256]`, `learning_rate=3e-4`, `buffer_size=300_000`, `batch_size=256`, `gamma=0.99`, `tau=0.005`) wrapped in `SubprocVecEnv` (4–8 workers).
   * `train_mvp.ipynb` mounts Google Drive (`/content/drive/MyDrive/f1_ai_sim_mvp/`), installs `requirements-colab.txt`, trains Stage 1 on `Monza.csv` (`500,000` steps), continues training Stage 2 on `Silverstone.csv` (`1,000,000` steps), saves checkpoints every `100,000` steps, and automatically exports `f1_mvp_driver.onnx`.
4. **`training/export_onnx.py`:**
   * Extracts the deterministic actor policy from a saved SB3 `SAC` `.zip` checkpoint and exports it via `torch.onnx.export` (opset 17) with input `obs` (`float32[1, 25]`) and output `action` (`float32[1, 3]`), verifying numerical parity (`max_abs_diff < 1e-5`) between PyTorch and `onnxruntime`.
5. **`scripts/eval_replay.py`:**
   * CLI tool (`python scripts/eval_replay.py --model path/to/model.onnx --track tracks/Silverstone.csv --laps 5`) that runs autonomous inference via `onnxruntime`, renders the live lap in Pygame (with `--headless` option for fast benchmarking), and prints a summary table of lap times and off-track infractions.

---

## 6. Automated Test Suite (`tests/`)

Write and pass a full `pytest` suite before concluding MVP development:
* `tests/test_track.py`: Verifies periodic spline closure ($C^2$ continuity at $s=0$), arc-length LUT monotonicity, accurate $(x, y) \to (s, d_{\text{center}})$ projection, and inside/outside track limit classification.
* `tests/test_physics.py`: Verifies straight-line acceleration reaches realistic F1 top speeds ($310$–$345\text{ km/h}$), heavy braking increases $F_{z,f}$ and decreases $F_{z,r}$ (weight transfer), steady-state steering produces bounded yaw rate without `NaN`/`Inf`, and friction-circle clamping holds under combined full brake + full steer.
* `tests/test_sensors.py`: Verifies LiDAR rays return exact half-width distances when spawned at the centerline of `test_oval.csv` and curvature lookahead matches analytical oval curvature ($1/R$).
* `tests/test_env.py`: Runs `stable_baselines3.common.env_checker.check_env` on `F1SingleEnv` and executes a 1,000-step random policy rollout verifying clean resets and finite observations/rewards.

---

## 7. Definition of Done (MVP Exit Gates)

1. `python scripts/download_tracks.py` populates `tracks/Monza.csv`, `tracks/Silverstone.csv`, and `tracks/test_oval.csv`.
2. `pytest` passes 100% of unit and environment compliance tests locally.
3. `python scripts/manual_drive.py` runs smoothly at 50+ FPS with responsive steering, visible weight transfer under braking, and accurate LiDAR visualization.
4. `training/train.py --track tracks/test_oval.csv --total-timesteps 5000` runs cleanly locally without errors, and `training/export_onnx.py` produces a verified `.onnx` file.
5. `training/train_mvp.ipynb` is ready for one-click execution in Google Colab to train the full Monza $\to$ Silverstone policy capable of completing **5 consecutive clean laps** on both circuits.