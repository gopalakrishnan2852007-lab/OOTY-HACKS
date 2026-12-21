# FIRELINE AI — Backend Architecture & Reference

Python 3.12 backend for **FIRELINE AI** (OOTY HACKS 2026), combining a spatially correlated synthetic environment generator, a cellular-automata wildfire simulator, multi-agent firefighting coordination strategies (`CONV` and `V1`–`V2.4`), a 10-stage autonomous dataset intelligence engine, a synthetic-data-trained ML baseline with a fail-safe inference sidecar, and a FastAPI + WebSocket API.

> **Important Disclaimer:** All terrain, fuel, weather, simulation trajectories, and ML evaluations in this repository use **synthetic data** and an **explicit, unvalidated approximation** of wildfire spread. **Real-world wildfire validation has NOT been performed.** Outputs are for prototyping and advisory decision support only — not operational emergency response.

---

## 1. Project Overview

FIRELINE AI provides:
- **Offline simulation & dataset foundation:** Reproducible `64 × 64` cell (`100 m` resolution, `10-minute` timestep) synthetic wildfire scenarios and cell-level transition records.
- **Multi-agent containment coordination:** Deterministic comparison of `no_intervention`, `conventional_nearest`, and six iterative predictive interception strategies (`predictive_interception` V1 through `predictive_interception_v2_4`).
- **Autonomous dataset intelligence:** A 10-stage pipeline that ingests, profiles, infers schemas for, validates, analyzes, and generates decision-support reports for unfamiliar tabular or spatial datasets.
- **Synthetic ML baseline & safe sidecar:** A 12-fold Leave-One-Scenario-Out (LOGO) CV benchmark (`gb_regularized` selected) paired with a lazy-loading, fail-soft sidecar (`backend/ml/inference.py`) that never crashes physics simulations when ML runtime loading is blocked.
- **REST + WebSocket API:** FastAPI service (`0.3.0`) exposing health, capability discovery, autonomous analysis, background simulation jobs, final results, and bounded WebSocket trajectory replay.

---

## 2. Backend Architecture & Module Responsibilities

```text
backend/
├── README.md                          # This documentation
├── requirements.txt                   # Core, ML, and FastAPI/WebSocket dependencies
├── run_pipeline.py                    # Offline CLI runner: verify -> generate -> train (legacy RF)
├── api/
│   ├── app.py                         # FastAPI app factory (v0.3.0), CORS, error handlers & routes
│   ├── schemas.py                     # Pydantic v2 request/response contract schemas
│   ├── services.py                    # Safe path-scoped adapters, health checks, strategy registry
│   ├── simulation_manager.py          # Thread-safe background job runner & 512-event deque buffer
│   └── ws_events.py                   # Contract-compliant WebSocket event envelope & delta builders
├── data/
│   ├── adapter.py                     # StandardizedEnvironment & OfficialDatasetAdapter
│   ├── official_schema_template.json  # Template JSON mapping for future organiser datasets
│   ├── profiler.py                    # Standalone dataset profiler (zero sklearn imports)
│   ├── schema_mapping.py              # Configurable schema mapping loader & applier
│   └── synthetic_generator.py         # Pure-NumPy correlated 64x64 generator & SyntheticDatasetAdapter
├── intelligence/
│   ├── decision_engine.py             # Evidence-based resource allocation & advisory decisions
│   ├── ingestion.py                   # Multi-format ingestion (CSV, JSON, JSONL, GeoJSON, optional XLSX)
│   ├── model_selector.py              # Safe method selection, risk index, CA comparison & clustering
│   ├── orchestrator.py                # 10-stage AutonomousIntelligenceOrchestrator + CLI
│   ├── report_generator.py            # JSON and Markdown report exporter
│   ├── schema_inference.py            # Confidence-scored semantic schema inference
│   └── task_identifier.py             # Automatic wildfire task identification & ambiguity checks
├── ml/
│   ├── __init__.py                    # Lazy package exports (zero eager sklearn/joblib imports)
│   └── inference.py                   # Fail-safe IgnitionProbabilitySidecar (p_physics vs p_ml)
├── simulation/
│   ├── config.py                      # Grid constants, enums, SpreadModelConfig & scenario specs
│   ├── fire_simulator.py              # Cellular-automata FireSimulator (states 0, 1, 2, 3)
│   ├── metrics.py                     # Binary classification metrics (precision, recall, F1, PR-AUC)
│   ├── multi_agent.py                 # MultiAgentCoordinator (CONV, V1–V2.4) & strategy comparison
│   ├── scenario_runner.py             # Reproducible multi-scenario runner (CSV/NPZ/JSON exports)
│   ├── train_baselines.py             # 12-fold LOGO CV benchmark for 8 pipelines -> selected artifact
│   └── train_model.py                 # Earlier RF prototyping script (lazy-imported by run_pipeline.py)
└── tests/
    ├── agent_compatibility_client.py  # Generic external AI-agent compatibility test client
    ├── test_agent_end_to_end.py       # 5 tests: discovery, E2E workflow, WS parity & error handling
    ├── test_api_phase1.py             # 7 tests: /health, /capabilities, /analyze, validation
    ├── test_api_phase2.py             # 7 tests: /simulate, /status, /result, isolation, failures
    ├── test_api_phase3.py             # 7 tests: WS streaming, deltas, ordering, disconnects
    ├── test_intelligence.py           # 15 tests: 10-stage orchestrator, mapping, boundaries
    ├── test_ml_inference.py           # 7 tests: lazy load, WDAC fail-soft, schema, masking
    └── test_multi_agent.py            # 41 tests: CONV, V1–V2.4, barriers, gating, determinism

data/synthetic/
├── environment.csv                    # Canonical base 64x64 environment grid (4,096 rows, 380,524 B)
└── fire_training.csv                  # Active-frontier + background transitions (30,965 rows, 28 cols)

models/
├── fire_spread_baseline_selected.joblib  # Selected gb_regularized pipeline (216,794 B, synthetic-trained)
└── fire_spread_baseline_metadata.json    # Feature order, SHA provenance, CV metrics & disclaimers
```

### Mandatory Environment Parameters & Conventions

| Parameter | Value |
| --- | --- |
| Grid dimensions | `64 × 64` cells (`4,096` cells total) |
| Cell resolution | `100 m × 100 m` (`1 ha` per cell; `6.4 km × 6.4 km` domain) |
| Simulation timestep | `10 minutes` |
| Execution mode | Offline-capable (no external API calls or internet required) |
| Reproducibility | Fixed integer seeds (`np.random.default_rng(seed)`) across terrain, weather, fire spread, and unit evaluation |

- **Grid indexing:** `[row, col]` from top-left origin (`row` increases Southward, `col` increases Eastward). Metric coordinates: `x_m = col * 100.0`, `y_m = row * 100.0`.
- **Wind direction (`wind_direction_deg`):** Meteorological **blowing-FROM** angle clockwise from North (`0°` = from North blowing South, `90°` = from East blowing West, `180°` = from South blowing North, `270°` = from West blowing East).
- **Vector wind components (`wind_u_ms`, `wind_v_ms`):** Blowing-TOWARD velocity components (`+u` East, `+v` North), computed via `env.wind_toward_vectors()`:
  - `wind_u_ms = -wind_speed_ms * sin(radians(wind_direction_deg))`
  - `wind_v_ms = -wind_speed_ms * cos(radians(wind_direction_deg))`

---

## 3. Cellular Automata Fire Simulation

Implemented in `backend/simulation/fire_simulator.py` and configured through `SpreadModelConfig` (`backend/simulation/config.py`).

### Cell States (`FireState`)

| Code | State | Description |
| --- | --- | --- |
| `0` | `unburned` | Eligible to ignite if burnable (`fuel_type != 0`) |
| `1` | `burning` | Actively burning; spreads to 8-connected Moore neighbours and burns out to `2` after `burn_duration_steps` (default: `3` steps = `30 min`) |
| `2` | `burned` | Consumed fuel; cannot reignite or spread |
| `3` | `contained` | Firebreak or suppressed barrier; cannot ignite or spread |

### Spread Probability Approximation

For each unburned cell `j` and each currently burning 8-connected neighbour `i`:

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

### Synthetic Environment Assumptions
- **Spatial correlation:** Pure-NumPy multi-scale separable Gaussian smoothing (`_fractal_noise_2d`) generates correlated elevation, vegetation density, fuel moisture, temperature, humidity, wind speed, and wind direction.
- **Terrain slope:** Computed from elevation gradients at `100 m` spacing using `numpy.gradient`.
- **Fuel classes:** `0` (`non_burnable`, zero spread multiplier), `1` (`grassland`), `2` (`shrubland`), `3` (`forest`), `4` (`dense_timber`).
- **Weather coupling:** Temperature decreases smoothly with elevation; humidity tracks temperature anomalies inversely; static weather per scenario.

---

## 4. Multi-Agent Firefighting Strategies (`CONV` and `V1`–`V2.4`)

Implemented in `backend/simulation/multi_agent.py` via `FirefightingUnit`, `UnitStatus`, `MultiAgentCoordinator`, and `compare_strategies()`. All strategies reuse `FireSimulator` directly; unit clustering, movement, tie-breaking, and suppression are 100% deterministic.

### Unit Lifecycle States (`UnitStatus`)
- `AVAILABLE`, `MOVING`, `FIGHTING`, `COOLDOWN`, `RETURNING` (enforced via `VALID_STATUS_TRANSITIONS`).
- Each unit tracks coordinates, movement speed (`speed_cells_per_step`), suppression capacity / remaining capacity, operating range, cooldown remaining, assigned target/role/reason/utility, cells suppressed, and travel distance (cells and metres).

### Registered Strategies (`AVAILABLE_STRATEGIES` + Baseline)

| Strategy ID | Description |
| --- | --- |
| `no_intervention` | Uncontrolled `FireSimulator` baseline (no firefighting units deployed). |
| `conventional_nearest` (`CONV`) | Nearest-active-fire direct attack respecting capacity, movement speed, operating range, and cooldown. |
| `predictive_interception` (`V1`) | Pure lookahead interception targeting high-probability future fire-front cells. |
| `predictive_interception_v2` (`V2`) | Hybrid direct attack + predictive containment, target commitment hysteresis (`reassignment_margin`), and 4-connected perpendicular firebreak planning (`plan_contiguous_firebreak`). |
| `predictive_interception_v2_1` (`V2.1`) | Incident-specific persistent barrier plans (`IncidentBarrierPlan`), corrected hysteresis utility baselines, direct-attack backfilling, and unified reassignment accounting. |
| `predictive_interception_v2_2` (`V2.2`) | Downwind-nose-first barrier construction (`_barrier_nose_priority`) derived from actual incident propagation direction, plus verified breach-penetration invalidation (`detect_barrier_penetration`). |
| `predictive_interception_v2_3` (`V2.3`) | Configurable resource-aware direct-attack priority gate (`evaluate_direct_attack_gate`) preventing premature diversion from active fire cores. |
| `predictive_interception_v2_4` (`V2.4`) | Normalized fire-front threat, continuous front-weighted wind threat, utility-safe gate overrides, stronger hysteresis, and per-incident independent gating (`evaluate_per_incident_gates`). |

---

## 5. Autonomous Intelligence Engine

Implemented in `backend/intelligence/orchestrator.py` as `AutonomousIntelligenceOrchestrator`, with each stage independently callable and testable:

1. **Data ingestion (`ingestion.py`):** Structural inspection of CSV, JSON, JSONL, GeoJSON, and optional Excel (if dependency installed).
2. **Profiling (`backend/data/profiler.py`):** Column types, missing values, duplicates, class/scenario distributions (zero `sklearn` imports).
3. **Schema inference (`schema_inference.py`):** Confidence-scored semantic mapping to canonical wildfire fields with explicit ambiguity warnings.
4. **Data validation:** Checks required grid/environment invariants without fabricating missing values.
5. **Task identification (`task_identifier.py`):** Detects candidate tasks (e.g., `fire_spread_forecasting`) and reports competing target-column ambiguities.
6. **Method selection (`model_selector.py`):** Selects transparent risk scoring, CA containment comparison, or unsupervised grouping; supervised ML training is **OFF by default** (`allow_ml_training=False`).
7. **Analysis / simulation:** Runs actual `FireSimulator` comparisons when a valid grid environment exists.
8. **Decision generation (`decision_engine.py`):** Produces regional team allocations (rejects negative team counts) and advisory firebreak recommendations.
9. **Evaluation (`backend/simulation/metrics.py`):** Computes precision, recall, F1, confusion matrix, PR-AUC, and always-negative baseline beside heuristic metrics on the documented subset.
10. **Report generation (`report_generator.py`):** Exports structured JSON and Markdown reports.

CLI invocation:

```powershell
.\.venv\Scripts\python.exe -m backend.intelligence.orchestrator `
  --input data/synthetic/environment.csv `
  --data-source synthetic `
  --available-teams 4 `
  --sim-steps 12 `
  --seed 42
```

---

## 6. Dataset Ingestion & Schema Adaptation

- **`SyntheticDatasetAdapter`** (`backend/data/synthetic_generator.py`): Wraps `SyntheticEnvironmentGenerator` or `data/synthetic/environment.csv`.
- **`OfficialDatasetAdapter`** (`backend/data/adapter.py`): Template interface with zero hardcoded assumptions about future organiser datasets. Accepts either `source_path` + `column_mapping` (+ optional `fuel_type_mapping` / `unit_converters`) or a `custom_loader(path) -> dict[str, np.ndarray]` returning `64 × 64` arrays for `REQUIRED_ENV_FIELDS`.
- **`StandardizedEnvironment`:** Validates shape, finiteness, coordinate uniqueness/bounds, and value ranges before entering `FireSimulator`.
- **`schema_mapping.py` & `official_schema_template.json`:** Configurable JSON-driven column mapping usable by both the orchestrator (`--schema-mapping`) and `POST /analyze` (`schema_mapping_ref`).
- **`profiler.py`:** Standalone profiling module keeping synthetic and official dataset processing strictly separated (zero `sklearn` imports).

---

## 7. ML Training, Selected Model & Inference Sidecar

### Selected Baseline Model (Synthetic Data Only)

Trained and evaluated by `backend/simulation/train_baselines.py` on `data/synthetic/fire_training.csv` (`30,965` rows, `28` columns; target: `next_step_ignited`) using **12-fold Leave-One-Scenario-Out (`LeaveOneGroupOut` by `scenario_id`)** cross-validation across `8` ML pipelines plus `always_negative_baseline`:

- **Selected model ID:** `gb_regularized` (`GradientBoostingClassifier(n_estimators=100, learning_rate=0.05, max_depth=3, min_samples_leaf=15, subsample=0.8, random_state=42)`)
- **Artifact path:** `models/fire_spread_baseline_selected.joblib` (`216,794` B)
- **Metadata path:** `models/fire_spread_baseline_metadata.json` (`5,958` B)
- **Selection rule:** Lowest out-of-fold Brier score, tie-broken by highest PR-AUC, highest ROC-AUC, and lowest log-loss (never accuracy alone).
- **Verified burnable-frontier OOF metrics (`n = 13,389`, `4,266` pos, `9,123` neg, `thr = 0.50`):**
  - **Brier:** `0.1463` (vs always-negative baseline `0.3186`)
  - **PR-AUC:** `0.7376` | **ROC-AUC:** `0.8327` | **Log-loss:** `0.4550` | **ECE (10-bin):** `0.0191`
  - **Precision:** `0.7389` | **Recall:** `0.5328` | **F1:** `0.6192` (`TN=8,320`, `FP=803`, `FN=1,993`, `TP=2,273`)
- **Masked full-frontier metrics (`n = 13,507`, `118` `fuel_type == 0` rows forced to `0.0`):** `Brier=0.1450`, `PR-AUC=0.7376`, `ROC-AUC=0.8348`.
- **Feature contract (`16` exact features, zero leakage):** `15` numeric (`elevation_m`, `slope_deg`, `vegetation_density`, `fuel_moisture`, `temperature_c`, `humidity_pct`, `wind_speed_ms`, `wind_u_ms`, `wind_v_ms`, `burning_cardinal_count`, `burning_diagonal_count`, `burned_neighbors_count`, `contained_neighbors_count`, `max_uphill_burning_slope`, `max_downwind_alignment`) + `fuel_type` (one-hot `[1, 2, 3, 4]`). Forbidden columns (`next_state`, `next_step_ignited`, IDs, coordinates, `current_state`, `wind_direction_deg`, `burning_neighbors_count`) are excluded and explicitly rejected at inference.
- **Note on `backend/simulation/train_model.py`:** Retained only as an earlier Random Forest prototyping module lazy-imported by `backend/run_pipeline.py --stage train`. It is **not** the current selected model pipeline.

See [../reports/ml_completion_report.md](../reports/ml_completion_report.md) and [../reports/ml_baseline_training_report.md](../reports/ml_baseline_training_report.md) for full fold-by-fold results and calibration trade-offs.

### Fail-Safe Inference Sidecar (`backend/ml/inference.py`)

`IgnitionProbabilitySidecar` guarantees:
1. **Zero eager ML imports:** Importing `backend.ml` or `backend.ml.inference` does **not** import `scikit-learn` or `joblib`.
2. **Lazy loading & fail-soft handling:** Validates metadata JSON first, enforces `model_id == "gb_regularized"` (no silent substitution), and catches `ImportError` / `OSError` during `joblib.load()`. On this Windows host, Application Control blocks `_csr_polynomial_expansion`, so the sidecar cleanly returns `available=False`, `status="unavailable"`, `reason="sklearn_dll_blocked_by_os_policy"`, `p_ml=None`, `probability_mode="physics_only"`.
3. **Deterministic masking outside the classifier:** Forces `0.0` on non-burnable (`fuel_type == 0`), non-frontier (`burning_neighbors_count == 0`), and non-unburned (`state != 0`) cells.
4. **Independent probability outputs:** Keeps `p_physics`, `p_ml`, and `p_combined` strictly separate. Blending (`blend_enabled=True`) raises `NotImplementedError` until evaluated offline.
5. **Physics unaffected:** `FireSimulator`, `MultiAgentCoordinator`, and all FastAPI simulation endpoints remain fully operational when ML is unavailable.

Exact lossless JSON export (`models/fire_spread_baseline_export.json`) and pure-NumPy inference (`backend/ml/numpy_inference.py`) are **deferred** until export and `sklearn.predict_proba` parity verification can run on an approved host without the Windows DLL restriction. See [../reports/ml_inference_report.md](../reports/ml_inference_report.md).

---

## 8. FastAPI Endpoints & WebSocket Behavior

Defined in `backend/api/app.py` (`FIRELINE AI API` `0.3.0`). CORS defaults to `http://localhost:3000`, `http://127.0.0.1:3000`, `http://localhost:5173`, `http://127.0.0.1:5173` and is configurable via `FIRELINE_CORS_ORIGINS`.

### Implemented Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Overall status, `simulator`, `intelligence`, and `ml_model` artifact health (`validated_on_real_wildfires: false`). |
| `GET` | `/capabilities` | Grid metadata, supported input formats, implemented vs planned endpoints, `available_simulation_strategies`, ML status, and limitations. |
| `POST` | `/analyze` | Runs `AutonomousIntelligenceOrchestrator` on a relative dataset reference inside `data/` (no ML training inside API). |
| `POST` | `/simulate` | Validates request, creates an isolated background job (`202 Accepted`), runs `FireSimulator` / `MultiAgentCoordinator`, returns `simulation_id`, `status_url`, and `result_url`. |
| `GET` | `/simulation/{simulation_id}/status` | Polls actual job status (`queued`, `running`, `completed`, `failed`) and step progress. |
| `GET` | `/simulation/{simulation_id}/result` | Returns final `64 × 64` grid state, affected area, containment, unit stats, and simulation metrics (`409` if incomplete). |
| `WS` | `/ws/simulation/{simulation_id}` | Streams ordered JSON envelopes with `type`, `simulation_id`, `seq`, `timestep`, `time_minutes`, `timestamp`, and `payload`. |

### Planned (Not Yet Implemented)
- `POST /predict`: Optional ML sidecar inference endpoint (returns `404`).
- Backend multipart dataset file upload endpoint (not implemented; `POST /analyze` and `POST /simulate` accept relative paths within `data/` only).

### WebSocket Delivery & Event Types
- **Post-run trajectory replay:** `SimulationManager` stores events in a bounded per-job `deque(maxlen=512)` derived strictly from actual `FireSimulator` / `MultiAgentCoordinator` outputs. Currently, most or all events are delivered as **post-run trajectory replay** after the simulation finishes (backend E2E measurement: `arrived_while_running=1`, `arrived_after_completed=38` of `39` events) rather than genuine mid-step streaming.
- **Event types:** `initial_state`, `grid_delta` (sparse changed-cell tuples), `front_prediction` (top-K physics-based probabilities; `p_ml = null`), `unit_move`, `unit_status`, `simulation_completed`, `simulation_error`.
- **Error envelope:** Structured JSON (`error_code`, `message`, `details`) without exposing local absolute filesystem paths.

See [../docs/api-contract.md](../docs/api-contract.md) for full request/response schemas and error codes.

---

## 9. Python 3.12 Installation & Startup

Run all commands from the repository root.

### 1. Create virtual environment & install dependencies

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r backend/requirements.txt
```

Dependencies in `backend/requirements.txt`: `numpy`, `pandas`, `scikit-learn`, `joblib`, `python-dateutil`, `fastapi`, `uvicorn`, `pydantic`, `websockets`.

### 2. Start the FastAPI backend server

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.api.app:app --host 127.0.0.1 --port 8000
```

Interactive OpenAPI docs are available at `http://127.0.0.1:8000/docs` while running.

### 3. Run offline simulation CLI stages

```powershell
# Verification checks (simulation, reproducibility, wind/slope/moisture, containment & adapter)
.\.venv\Scripts\python.exe -m backend.run_pipeline --stage verify

# Generate synthetic datasets (optional — existing data/synthetic/ files are already committed)
.\.venv\Scripts\python.exe -m backend.run_pipeline --stage generate --num-steps 24 --sampling-mode frontier_plus_background --background-fraction 0.015
```

*(Note: `--stage train` in `run_pipeline.py` runs the earlier Random Forest script `train_model.py` and requires `scikit-learn` DLLs to be permitted by the OS; the selected `gb_regularized` baseline was produced by `backend/simulation/train_baselines.py`.)*

---

## 10. Testing Instructions

Run the complete backend unit, API, WebSocket, intelligence, multi-agent, external agent E2E, and ML sidecar suite:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s backend/tests -v
```

### Verified Test Result

Latest verified run (recorded in [../reports/ml_inference_report.md](../reports/ml_inference_report.md)):

```text
Ran 89 tests in 13.823s

OK
```

| Test Module | Tests | Coverage |
| --- | ---: | --- |
| `test_multi_agent.py` | 41 | `CONV`, `V1`–`V2.4`, barrier connectivity, penetration, gating, determinism |
| `test_intelligence.py` | 15 | 10-stage orchestrator, schema mapping, ambiguities, allocation bounds |
| `test_api_phase1.py` | 7 | `GET /health`, `GET /capabilities`, `POST /analyze`, safe errors |
| `test_api_phase2.py` | 7 | `POST /simulate`, status polling, results, isolation, failure handling |
| `test_api_phase3.py` | 7 | WebSocket streaming, sparse deltas, monotonic `seq`, disconnects |
| `test_ml_inference.py` | 7 | Lazy loading, WDAC fail-soft, 16-feature validation, masking |
| `test_agent_end_to_end.py` | 5 | Generic external agent workflow, challenge scenarios, WS vs `/result` parity |
| **Total** | **89** | **89 / 89 PASS** |

To confirm zero eager `scikit-learn` / `joblib` imports when loading the ML sidecar:

```powershell
.\.venv\Scripts\python.exe -c "import sys, backend.ml.inference; print('SKLEARN:', 'sklearn' in sys.modules, 'JOBLIB:', 'joblib' in sys.modules)"
```

Expected output: `SKLEARN: False JOBLIB: False`.

---

## 11. Known Limitations

1. **Synthetic-data-only training & zero real-wildfire validation:** Both the simulator and `gb_regularized` baseline are built and evaluated solely on synthetic data (`12` scenarios). Do not cite synthetic metrics as real-world wildfire accuracy.
2. **Windows Application Control ML restriction:** On this Windows host, Application Control blocks `sklearn.preprocessing._csr_polynomial_expansion` during `joblib.load()`. Live ML inference is unavailable (`available=False`, `p_ml=null`), and exact portable JSON export / pure-NumPy inference remain deferred until executed on an approved host where `sklearn` runs. **Physics-only simulation remains fully operational.**
3. **WebSocket post-run replay:** `/ws/simulation/{id}` currently replays buffered events (`deque(maxlen=512)`) after job completion rather than emitting genuine mid-step live updates during execution.
4. **No live ML wiring or probability blending:** `POST /simulate` and WebSocket `front_prediction` run in `physics_only` mode (`p_ml = null`); `POST /predict` is planned and `p_combined` blending is disabled (`NotImplementedError`).
5. **No backend multipart file upload:** `POST /analyze` and `POST /simulate` only resolve relative file paths inside `data/`.
6. **Simplified cellular-automata physics:** Unvalidated spread weights, no ember spotting beyond 8-connected neighbours, static per-scenario weather, uniform burn duration, and idealized containment cells.
7. **Low-prevalence ML threshold trade-off:** At a fixed `0.50` binary cutoff, `gb_regularized` misses many positives on mild/humid scenarios (`0–4.7%` recall) despite solid ranking (`ROC-AUC 0.72–0.87`), and slightly under-predicts in the `0.9–1.0` probability bin.

---

## Related Documentation
- Root overview: [../README.md](../README.md)
- Frontend integration: [../frontend/README.md](../frontend/README.md)
- System architecture: [../docs/solution-architecture.md](../docs/solution-architecture.md)
- API & WebSocket contract: [../docs/api-contract.md](../docs/api-contract.md)
- Research & ML evaluation: [../docs/research.md](../docs/research.md)
- Contributing guidelines: [../CONTRIBUTING.md](../CONTRIBUTING.md)
