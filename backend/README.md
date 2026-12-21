# FIRELINE AI — Backend Simulation & ML Foundation

Offline synthetic-data, cellular-automata wildfire simulation, dataset adapter, and Random Forest prototyping pipeline for **OOTY HACKS 2026**.

> **Important Disclaimer:** Everything generated in this foundation uses **synthetic data** and an **explicit, unvalidated approximation** of fire spread. Model metrics measure how well a Random Forest recovers transitions of our synthetic simulator on held-out synthetic scenarios—they are **NOT** validated against real wildfires and must not be presented as real-world prediction accuracy.

---

## Architecture & Module Separation

```text
backend/
├── README.md                        # This documentation
├── requirements.txt                 # numpy, pandas, scikit-learn, joblib, python-dateutil
├── run_pipeline.py                  # Offline CLI runner: verify -> generate -> train
├── data/
│   ├── adapter.py                   # StandardizedEnvironment, EnvironmentDatasetAdapter, OfficialDatasetAdapter
│   └── synthetic_generator.py       # Pure-NumPy spatially correlated 64x64 generator & SyntheticDatasetAdapter
└── simulation/
    ├── config.py                    # Grid constants, enums, configurable dataclasses & scenario specs
    ├── fire_simulator.py            # Cellular-automata simulator (states 0, 1, 2, 3)
    ├── scenario_runner.py           # Runs 12 reproducible scenarios and writes CSV/NPZ/JSON outputs
    └── train_model.py               # Random Forest pipeline with strict scenario-level splitting

data/synthetic/
├── environment.csv                  # Canonical base 64x64 environment grid (4,096 cells)
├── fire_training.csv                # Cell-level supervised transition dataset
└── scenarios/
    ├── scenarios_index.csv          # Summary index across all scenarios
    ├── <scenario_id>.npz            # Full compressed trajectory [T+1, 64, 64] + env arrays
    ├── <scenario_id>_summary.csv    # Per-timestep state counts and affected area (ha)
    └── <scenario_id>_metadata.json  # Exact seed, configs, ignition & containment metadata

models/
├── fire_spread_rf.joblib            # Trained Random Forest artifact + feature list & metadata
├── metrics.json                     # Honest evaluation metrics on held-out test scenarios
└── feature_importances.csv          # Feature importances from the trained Random Forest
```

---

## Mandatory Environment Parameters

| Parameter | Value |
| --- | --- |
| Grid dimensions | `64 × 64` cells (`4,096` cells total) |
| Cell resolution | `100 m × 100 m` (`1 ha` per cell; `6.4 km × 6.4 km` domain) |
| Simulation timestep | `10 minutes` |
| Execution mode | Fully offline (no external datasets or network calls required) |
| Reproducibility | Fixed NumPy / scikit-learn integer seeds across terrain, weather, fire spread, sampling, and splits |

### Coordinate & Wind Conventions

- **Grid indexing:** `[row, col]` from top-left origin (`row` increases Southward, `col` increases Eastward).
- **Metric coordinates:** `x_m = col * 100.0`, `y_m = row * 100.0`.
- **Wind direction (`wind_direction_deg`):** Meteorological **blowing-FROM** angle clockwise from North (`0°` = from North blowing South, `90°` = from East blowing West, `180°` = from South blowing North, `270°` = from West blowing East).
- **Vector wind components (`wind_u_ms`, `wind_v_ms`):** Velocity components wind is **blowing TOWARD** (`+u` East, `+v` North), avoiding the `0° / 360°` angle wrap discontinuity for ML models:
  - `wind_u_ms = -wind_speed_ms * sin(radians(wind_direction_deg))`
  - `wind_v_ms = -wind_speed_ms * cos(radians(wind_direction_deg))`

---

## Synthetic-Data Assumptions

1. **Spatial correlation:** Elevation, vegetation density, fuel moisture, temperature, humidity, wind speed, and wind direction are generated using pure-NumPy multi-scale separable Gaussian smoothing (`_fractal_noise_2d`) with reflect padding—adjacent cells are strongly correlated rather than independently sampled.
2. **Terrain slope:** Computed from elevation gradients at the actual `100 m` cell spacing using `numpy.gradient`.
3. **Coherent fuels & canopy:** Fuel classes derive from smoothed vegetation density so cells form contiguous patches:
   - `0`: `non_burnable` (water/rock/cleared, zero vegetation density, spread multiplier `0.0`)
   - `1`: `grassland`
   - `2`: `shrubland`
   - `3`: `forest`
   - `4`: `dense_timber`
4. **Weather & moisture coupling:** Temperature decreases smoothly with elevation (simple lapse rate); humidity is inversely related to temperature anomalies; baseline fuel moisture correlates modestly with elevation and vegetation cover before scenario offsets.
5. **Distinct scenario landscapes:** The 12 default scenarios use different terrain seeds, weather seeds, ignition points, wind regimes, and moisture/temperature regimes. `data/synthetic/environment.csv` stores the canonical baseline landscape (`scenario_00_baseline`, `terrain_seed=42`). Three scenarios include scheduled containment firebreak lines (state `3`).

---

## Fire Simulation Model (Explicit Approximation)

### States

| Code | State | Description |
| --- | --- | --- |
| `0` | `unburned` | Eligible to ignite if burnable (`fuel_type != 0`) |
| `1` | `burning` | Actively burning; spreads to Moore neighbours and burns out to `2` after `burn_duration_steps` (default: `3` steps = `30 min`) |
| `2` | `burned` | Consumed fuel; cannot reignite or spread |
| `3` | `contained` | Firebreak or suppressed barrier; cannot ignite or spread |

### Spread Probability Formula

For each unburned cell `j` and each currently burning 8-connected (Moore) neighbour `i`:

```text
p(i -> j) = clip(
    base_spread_prob
    * distance_factor(i, j)
    * fuel_multiplier(fuel_j)
    * (veg_min_factor + veg_density_weight * vegetation_density_j)
    * exp(-moisture_decay * fuel_moisture_j)
    * weather_factor(temperature_j, humidity_j)
    * wind_factor(wind_toward_j, unit_step_ij)
    * slope_factor((elevation_j - elevation_i) / distance_ij),
    0.0,
    max_pairwise_prob,
)
```

Assuming independent ignition attempts from all currently burning neighbours `N_b(j)` during one 10-minute timestep:

```text
P(ignite_j) = 1 - prod_{i in N_b(j)} (1 - p(i -> j))
```

All parameters live in `SpreadModelConfig` (`backend/simulation/config.py`) and can be adjusted without editing simulation logic.

---

## Feature & Label Definitions (`data/synthetic/fire_training.csv`)

### Identifiers
- `scenario_id`, `timestep`, `time_minutes`, `row`, `col`, `x_m`, `y_m`

### Environmental Features (at cell `j`)
- `elevation_m`: Terrain elevation (m)
- `slope_deg`: Local terrain slope magnitude (degrees)
- `vegetation_density`: Normalized vegetation cover (`0.0–1.0`)
- `fuel_type`: Categorical integer code (`0–4`)
- `fuel_moisture`: Normalized fuel moisture fraction (`0.0–1.0`)
- `temperature_c`: Air temperature (°C)
- `humidity_pct`: Relative humidity (`0–100%`)
- `wind_speed_ms`: Wind speed (m/s)
- `wind_direction_deg`: Wind blowing-FROM direction (`0–360°`)
- `wind_u_ms`, `wind_v_ms`: Blowing-TOWARD wind velocity components (m/s)

### Current-Timestep Fire Context Features (zero future leakage)
- `current_state`: Fire state at timestep `t` (`0–3`). Retained in `FEATURE_COLUMNS` for schema consistency with `frontier_only=False`; when `frontier_only=True` (default), every row has `current_state == 0` (constant feature, zero tree-split importance).
- `burning_neighbors_count`: Total burning Moore neighbours at `t` (`0–8`)
- `burning_cardinal_count`: Burning cardinal neighbours at `t` (`0–4`)
- `burning_diagonal_count`: Burning diagonal neighbours at `t` (`0–4`)
- `burned_neighbors_count`: Burned neighbours at `t` (`0–8`)
- `contained_neighbors_count`: Contained neighbours at `t` (`0–8`)
- `max_uphill_burning_slope`: Maximum directional elevation grade `(elev_j - elev_i) / dist_ij` across burning neighbours (`0.0` if none)
- `max_downwind_alignment`: Maximum cosine alignment between wind-toward unit vector and burning-neighbour-to-cell unit vector (`0.0` if none)

### Target Labels
- `next_state`: Discrete state at timestep `t + 1` (`0–3`)
- `next_step_ignited`: Binary label — `1` if `current_state == 0` and `next_state == 1`, otherwise `0`

### Sampling & Leakage Prevention
- **Saved CSV sampling:** Default mode (`frontier_plus_background`) saves **100%** of active spread frontier cells (`current_state == 0` and `burning_neighbors_count > 0`) plus a reproducible `1.5%` random sample of all remaining cell-steps so file size stays manageable while full trajectories remain lossless in `data/synthetic/scenarios/*.npz`. Pass `--sampling-mode full` to export every cell-step to CSV.
- **ML evaluation filtering:** `train_model.py` trains and evaluates on active frontier cells (`current_state == 0` and `burning_neighbors_count > 0`), because non-frontier cells are deterministically `0` under cellular-automata rules without spotting; including them would artificially inflate accuracy.
- **Non-burnable cell treatment (`fuel_type == 0`):** Adjacent non-burnable cells (water/rock/cleared, `vegetation_density == 0.0`, fuel multiplier `0.0`) remain **included** in the active frontier set when `current_state == 0` and `burning_neighbors_count > 0`. They always receive ignition probability `0.0` and label `next_step_ignited == 0`, allowing the classifier to learn to reject unburnable barriers alongside burnable fuels.
- **Scenario-level split:** `GroupShuffleSplit` holds out **complete scenarios** (default `25%`) so no cells or timesteps from a test scenario ever appear in training.

---

## Model Limitations

1. **Unvalidated synthetic physics:** Spread weights are intuitive approximations—not Rothermel, FARSITE, or empirically fitted wildfire equations.
2. **No spotting / ember transport:** Fire only spreads to immediate 8-connected neighbours.
3. **Static per-scenario weather:** Weather varies spatially across the grid but does not evolve dynamically over time within a scenario in this baseline.
4. **Uniform burn duration:** Burning cells transition to `burned` after a fixed number of timesteps regardless of fuel load or fire intensity.
5. **No real-world validation:** No historical fire perimeter, satellite, or station dataset was used. Metrics reflect surrogate fidelity to the synthetic simulator only.
6. **Containment simplicity:** Containment lines are instant idealized barriers; real suppression resource logistics, break-over probabilities, and response times are not modeled yet.

---

## Replacing Synthetic Data with the Official Organiser Dataset

Use `backend/data/adapter.py` and `backend/data/synthetic_generator.py` to keep the simulator and ML pipeline unchanged:

- `SyntheticDatasetAdapter` (in `backend/data/synthetic_generator.py`): Default offline source wrapping `SyntheticEnvironmentGenerator` or `data/synthetic/environment.csv`.
- `OfficialDatasetAdapter`: Unconfigured template with **no hardcoded assumptions** about future file format, column names, units, or fuel encodings. When the official dataset arrives, pass either:
  1. `source_path`, `column_mapping`, and optional `fuel_type_mapping` / `unit_converters` for tabular CSV inputs, or
  2. `source_path` and a `custom_loader(path) -> dict[str, np.ndarray]` returning `64 × 64` arrays matching `REQUIRED_ENV_FIELDS`.

Both adapters return a validated `StandardizedEnvironment` instance (shape, finiteness, and value bounds enforced).

---

## How to Run Offline

From the repository root (`<repo-root>`):

### 1. Create virtual environment and install dependencies (one-time)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r backend/requirements.txt
```

### 2. Run the full offline pipeline (verify → generate → train)

```powershell
.\.venv\Scripts\python.exe -m backend.run_pipeline --stage all
```

### 3. Run individual stages

```powershell
# Simulation, reproducibility, wind, slope, moisture, containment & adapter checks
.\.venv\Scripts\python.exe -m backend.run_pipeline --stage verify

# Generate data/synthetic/environment.csv, scenarios/, and fire_training.csv
.\.venv\Scripts\python.exe -m backend.run_pipeline --stage generate

# Validate labels and train/evaluate Random Forest into models/
.\.venv\Scripts\python.exe -m backend.run_pipeline --stage train
```

### Optional Flags

```powershell
.\.venv\Scripts\python.exe -m backend.run_pipeline --stage generate --num-steps 24 --sampling-mode frontier_plus_background --background-fraction 0.015
.\.venv\Scripts\python.exe -m backend.run_pipeline --stage generate --sampling-mode full
.\.venv\Scripts\python.exe -m backend.run_pipeline --stage train --test-size 0.25 --random-state 42
```

---

## API Integration Notes

- **Branch:** Work on the `backend` branch (see [../CONTRIBUTING.md](../CONTRIBUTING.md)).
- **API Contract:** Keep backend endpoints aligned with [../docs/api-contract.md](../docs/api-contract.md).
- **Architecture:** Refer to [../docs/solution-architecture.md](../docs/solution-architecture.md).
- **Next step after dataset release:** Implement schema mapping in `OfficialDatasetAdapter`, regenerate real-data scenarios/records, and re-run `train_model.py` without changing `fire_simulator.py`.
