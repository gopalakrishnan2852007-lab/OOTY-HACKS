# Solution Architecture

## System Architecture

FIRELINE AI separates data ingestion, simulation, multi-agent coordination, ML inference, HTTP/WebSocket serving, and visualization into independent modules so official datasets can replace synthetic inputs without modifying core algorithms.

```mermaid
flowchart TB
    subgraph Client["Frontend (frontend/)"]
        UI["React 19 + TypeScript + Vite 8\n6 Pages · Live Mode vs Demo Mode"]
    end

    subgraph API["Backend API (backend/api/)"]
        FastAPI["FastAPI App (app.py)\nCORS · Validation · Error Envelope"]
        SimMgr["SimulationManager\nThreadPoolExecutor · Bounded 512-Event Buffer"]
        WSEv["ws_events.py\nSparse Deltas · Physics Front · Unit Events"]
    end

    subgraph Core["Simulation, Intelligence & ML"]
        DataMod["backend/data/\nSynthetic Generator · StandardizedEnvironment\nProfiler · Schema Mapping"]
        Intel["backend/intelligence/\n10-Stage Autonomous Orchestrator"]
        Sim["backend/simulation/fire_simulator.py\n64x64 CA · 100m · 10-min Timestep"]
        MA["backend/simulation/multi_agent.py\nCONV + Predictive V1-V2.4"]
        ML["backend/ml/inference.py\nFail-Soft Lazy Sidecar (WDAC-Safe)"]
    end

    subgraph Artifacts["Local Storage (Offline)"]
        CSV["data/synthetic/\nenvironment.csv · fire_training.csv · 12 scenarios"]
        Model["models/\nfire_spread_baseline_selected.joblib + metadata.json"]
    end

    UI <-->|"REST JSON"| FastAPI
    UI <-->|"WS /ws/simulation/{id}"| FastAPI
    FastAPI --> Intel
    FastAPI --> SimMgr
    SimMgr --> DataMod
    SimMgr --> Sim
    SimMgr --> MA
    SimMgr --> WSEv
    Sim -->|"p_physics + neighbor features"| ML
    CSV --> DataMod
    CSV --> Intel
    Model -.->|"lazy joblib load"| ML
```

## Technology Selection

| Layer | Selection | Rationale |
| --- | --- | --- |
| **Frontend** | React `19`, TypeScript, Vite `8`, Tailwind CSS v4, Recharts | Fast HMR, crisp dark command-centre UI, cached HTML5 Canvas `64 × 64` grid rendering, typed API contracts |
| **Backend API** | Python `3.12`, FastAPI, Uvicorn, Pydantic v2, WebSockets | Typed validation, automatic OpenAPI docs, async WebSocket streaming, background job isolation |
| **Simulation & Data** | NumPy, Pandas, `python-dateutil` | Vectorized `64 × 64` CA spread math, offline deterministic execution, clean tabular profiling |
| **ML Pipeline** | scikit-learn, joblib (lazy-loaded) | Reproducible pipelines, 12-fold LOGO CV, inner-CV sigmoid calibration, zero eager runtime DLL imports |
| **Storage** | Local CSV / NPZ / JSON / Joblib | Zero external database setup; fully offline hackathon execution |
| **Testing** | Python `unittest` (`89` tests), `tsc --noEmit`, `vite build`, Chrome CDP | Comprehensive regression, API contract, WebSocket delta reconstruction, and real browser checks |

## Component Descriptions

1. **Data Ingestion & Grid Construction (`backend/data/`):**
   - `synthetic_generator.py`: Generates spatially correlated `64 × 64` terrain/fuel fields (elevation, slope, vegetation density, fuel type `0–4`, fuel moisture, temperature, humidity, wind speed/direction) with fixed seeds.
   - `adapter.py`: Defines `StandardizedEnvironment` with coordinate uniqueness/bounds validation, `wind_toward_vectors()`, and CSV loading so future official datasets enter the simulator through one contract.
   - `profiler.py` & `schema_mapping.py`: Standalone dataset profiling (missing values, duplicates, class/scenario distributions) and configurable schema mapping (`official_schema_template.json`).

2. **Fire Simulation (`backend/simulation/fire_simulator.py`):**
   - Mandatory `64 × 64` grid (`4,096` cells), `100 m` cell resolution, `10 min` timestep.
   - Cell states: `0 = unburned`, `1 = burning`, `2 = burned`, `3 = contained`.
   - Explicit configurable approximation combining base probability, distance factor (cardinal vs diagonal), fuel multiplier, vegetation density, moisture exponential decay, temperature/humidity scaling, directional wind projection, and uphill slope grade.
   - Provides `compute_ignition_probabilities(state)` (`p_physics`) and leak-free `compute_neighbor_features(state)`.
   - **Not** scientifically validated against real-world wildfires.

3. **Autonomous Intelligence Engine (`backend/intelligence/`):**
   - 10-stage pipeline orchestrated by `orchestrator.py`: `ingestion` → profiling → `schema_inference` (confidence scores + ambiguity preservation) → validation → `task_identifier` (detects competing targets, gates supervised feasibility) → `model_selector` → execution (simulation/risk scoring) → `decision_engine` (high-risk regions, positional indexing, integer team allocation with negative-count guard, boundary clipping notices) → evaluation (frontier subset + always-negative baseline) → `report_generator` (JSON + Markdown).

4. **Multi-Agent Coordination (`backend/simulation/multi_agent.py`):**
   - Models `FirefightingUnit` instances (`AVAILABLE`, `MOVING`, `FIGHTING`, `COOLDOWN`, `RETURNING`) respecting grid bounds, movement speed (no teleportation), operating range, suppression capacity, cooldown, and base return.
   - Strategies: `conventional_nearest`, `predictive_interception` (V1), `v2` (hybrid + hysteresis + connected barrier), `v2_1` (persistent per-incident plans + utility-cliff fix + backfill + consistent reassignment accounting), `v2_2` (downwind-nose-first 4-connected barriers + breach-penetration invalidation), `v2_3` (resource-aware direct-attack-first gating), and `v2_4` (normalized front threat + utility-safe overrides + continuous wind threat + stronger hysteresis + per-incident gating).

5. **Safe ML Inference Sidecar (`backend/ml/inference.py`):**
   - Lazy-loads `models/fire_spread_baseline_selected.joblib` with zero eager `sklearn`/`joblib` imports.
   - Validates exact 16 training features & ordering, rejects leakage columns (`next_state`, `current_state`, IDs, coordinates) and non-finite inputs, and deterministically masks non-burnable (`fuel_type == 0`), non-frontier, and non-unburned cells to `0.0`.
   - Returns `HybridPredictionResult` keeping `p_physics`, `p_ml`, and `p_combined` (`None` — blending disabled) strictly separate. Fails soft cleanly when Windows Application Control blocks scikit-learn DLLs.

6. **FastAPI REST & WebSocket Layer (`backend/api/`):**
   - `app.py`: Wires 7 implemented routes, `CORSMiddleware` (default origins `localhost:3000`, `127.0.0.1:3000`, `localhost:5173`, `127.0.0.1:5173`; configurable via `FIRELINE_CORS_ORIGINS`), and safe redacted error envelopes (no local filesystem paths or stack traces).
   - `simulation_manager.py`: Thread-safe `ThreadPoolExecutor` pool (isolated per-job state, timeout enforcement, bounded `512`-event deque preserving `initial_state` and terminal event).
   - `ws_events.py`: Converts actual `FireSimulator` / `MultiAgentCoordinator` trajectories into contract-compliant envelopes (`initial_state`, sparse `grid_delta`, physics-only `front_prediction`, `unit_move`, `unit_status`, `simulation_completed`, `simulation_error`).

7. **Frontend Integration (`frontend/`):**
   - Central config (`src/services/api.ts`), zero-mock live simulation/WS client (`src/services/liveSimulationClient.ts`), and dynamic `/analyze` adapter (`src/services/liveDatasetService.ts`).
   - Strict isolation between **Live Mode** (real backend, explicit error states, never falls back to mocks) and **Demo Mode** (offline `src/data/mock*.ts` fixtures).
   - Reconstructs the `64 × 64` canvas directly from `initial_state` + sparse `grid_delta` tuples and verifies parity against `GET /simulation/{id}/result`.

## Data Flow

### Simulation & Trajectory Replay Flow
1. User configures strategy, ignition coordinates, steps, and seed on **Live Simulation** (or clicks a cell on the `64 × 64` canvas).
2. Frontend submits `POST /simulate` (with duplicate-submit guard); backend validates bounds/path safety and returns `202` with `simulation_id`.
3. `SimulationManager` loads `StandardizedEnvironment` inside a worker thread, executes `FireSimulator` / `MultiAgentCoordinator`, builds ordered event envelopes in the bounded job buffer, and stores the authoritative result.
4. Frontend polls `GET /simulation/{id}/status` for job state/`progress_pct` and streams `WS /ws/simulation/{id}` with monotonic `seq` deduplication (**post-run trajectory replay** — see [api-contract.md](api-contract.md)).
5. On `simulation_completed`, frontend fetches `GET /simulation/{id}/result`, verifies `WS == /result` final grid equality, and unlocks the trajectory scrubber, Firefighting Units trails, Prediction & Risk frontier table, and Performance Analysis metrics.

### Autonomous Dataset Analysis Flow
1. User selects an approved server dataset reference (e.g., `synthetic/environment.csv` or `synthetic/fire_training.csv`) on **Dataset Explorer**.
2. Frontend calls `POST /analyze`; `services.py` validates the relative path strictly inside `data/`.
3. `AutonomousIntelligenceOrchestrator` runs offline profiling, schema inference, task identification, decision analysis, and returns path-redacted JSON (dynamic columns, ambiguity warnings, quality summary, recommended actions). No supervised ML training is triggered inside `/analyze`.

## External Services and APIs

| Service / API | Purpose | Env Variable Name(s) | Notes |
| --- | --- | --- | --- |
| **None (offline-first)** | Core simulation, analysis, API, and UI run completely locally without third-party cloud APIs | `VITE_API_BASE_URL`, `VITE_WS_BASE_URL`, `VITE_DATA_MODE`, `FIRELINE_CORS_ORIGINS` | Zero API keys required; `frontend/.env.example` contains local dev defaults only |
