# FIRELINE AI — ML Integration Readiness & Agent API Design

**Status:** Architecture & compatibility design **only**. **NO** endpoint, WebSocket handler, hybrid mode, or `backend/ml/inference.py` module is implemented yet. No existing source files, training scripts, datasets, or simulation strategies were modified.  
**Winning ML model:** *TBD — intentionally left unspecified until the running 12-fold Leave-One-Scenario-Out baseline experiment finishes and is reviewed.*

---

## 1. Current Architecture (Verified on Disk)

| Component | Path | Key Verified Interfaces | Notes |
|---|---|---|---|
| **CA Wildfire Simulator** | `backend/simulation/fire_simulator.py` | `compute_ignition_probabilities(state) -> ndarray(64,64)`, `compute_neighbor_features(state) -> Dict[str, ndarray]`, `create_initial_state(ignitions, initial_contained)`, `apply_containment(state, burn_age, action)`, `step(state, burn_age, rng) -> (next_state, next_burn_age, ignition_prob, newly_ignited)`, `run(...)` | Pure NumPy; states `0=UNBURNED, 1=BURNING, 2=BURNED, 3=CONTAINED`; `64×64`, `100 m`, `10 min`. **Already computes every spatial feature needed for ML inference with zero leakage.** |
| **Multi-Agent Engine** | `backend/simulation/multi_agent.py` | `identify_fire_targets(sim, state, lookahead_steps=2)`, `MultiAgentCoordinator(sim).run(initial_state, units, num_steps, strategy=..., seed=...)` | Strategies: `conventional_nearest`, `predictive_interception`, `predictive_interception_v2`, `predictive_interception_v2_1`, `predictive_interception_v2_2`, `predictive_interception_v2_3`, `predictive_interception_v2_4`. Produces `MultiAgentResult` (`states`, `step_logs`, `final_units`, `summary`). |
| **Legacy RF Trainer** | `backend/simulation/train_model.py` | `train_and_evaluate(...)`, `FEATURE_COLUMNS` (18 incl. `current_state`, `burning_neighbors_count`) | Uses single `GroupShuffleSplit` (`test_size=0.25, seed=42`). Superseded for baseline comparison by the in-flight 12-fold LOGO experiment (`backend/simulation/train_baselines.py`). |
| **Autonomous Intelligence** | `backend/intelligence/orchestrator.py` | `AutonomousIntelligenceOrchestrator`: `stage_1_ingest` … `stage_10_export`, `run(...)` | Offline 10-stage pipeline (CSV/JSON/JSONL/GeoJSON/guarded Excel) → JSON & Markdown reports. |
| **Frontend & API Contract** | `frontend/README.md`, `docs/api-contract.md` | Placeholder docs only (`[TBD]`) | **No frontend app, HTTP server, or WebSocket server exists yet.** |
| **Runtime Dependencies** | `backend/requirements.txt` | Installed: `numpy`, `pandas`, `scikit-learn`, `joblib`, `python-dateutil` | **NOT installed:** `fastapi`, `uvicorn`, `pydantic`, `websockets`, `starlette`. |

---

## 2. Proposed Target Architecture & Data Flow

```mermaid
flowchart LR
    Agent["AI Agent / Frontend Client"] -->|"REST (JSON)"| API["backend/api/app.py (FastAPI — Proposed)"]
    Agent <-->|"WebSocket (Live Frames)"| WS["/ws/simulation/{id} (Proposed)"]
    API --> Orch["AutonomousIntelligenceOrchestrator"]
    API --> JobMgr["In-Memory Job Runner (Proposed)"]
    JobMgr --> Sim["FireSimulator (Unchanged)"]
    JobMgr --> Coord["MultiAgentCoordinator (Unchanged)"]
    JobMgr --> Inf["backend/ml/inference.py (Proposed)"]
    Sim -->|"state + neighbor_features + env"| Inf
    Sim -->|"p_physics (64x64)"| Hyb["Hybrid Probability View (Proposed)"]
    Inf -->|"p_ml (64x64) + metadata"| Hyb
    Hyb -->|"p_physics | p_ml | p_combined (opt-in)"| WS
    Models["models/fire_spread_baseline_selected.joblib + metadata.json"] --> Inf
```

**Design principle:** Keep `FireSimulator` and `MultiAgentCoordinator` completely intact. `backend/ml/inference.py` acts as a pure, read-only probability sidecar; hybrid blending is strictly opt-in and never silently replaces physics probabilities.

---

## 3. Proposed ML Inference Interface (`backend/ml/inference.py`)

### Responsibilities
1. **Safe artifact loading:** Load model bundle (`pipeline` + `metadata`) from configurable path (`models/fire_spread_baseline_selected.joblib` + `models/fire_spread_baseline_metadata.json`). If missing or corrupt, raise a typed `ModelUnavailableError` (or return `status="unavailable"` when queried by `/capabilities`) — never crash the API or silently substitute random values.
2. **Feature schema validation:** Verify incoming feature DataFrame/grid contains the exact `metadata["feature_columns"]` (16 clean columns; **reject** `next_state` if mistakenly passed), finite numeric values, and valid `fuel_type` codes.
3. **Active-frontier scoping:** Compute ML probabilities **only** on burnable active-frontier cells (`state == 0 & burning_neighbors_count > 0 & fuel_type != 0`) using `FireSimulator.compute_neighbor_features(state)` + `environment` fields.
4. **Deterministic masking:** Force `p_ml = 0.0` for:
   - `fuel_type == 0` (non-burnable water/rock/urban),
   - cells with `state != 0` (already burning, burned, or contained), and
   - unburned cells with `burning_neighbors_count == 0` (CA-unreachable in 1 step).
5. **Output contract (`MLPredictionResult`):**
   - `probability_grid: np.ndarray` — shape `(64, 64)`, `float64`, values clipped to `[0.0, 1.0]`
   - `active_frontier_mask: np.ndarray` — `bool (64, 64)`
   - `model_name: str`, `model_version: str`, `model_family: str`
   - `is_synthetic: bool` (`True`), `validated_on_real_wildfires: bool` (`False`)
   - `disclaimer: str` (explicit synthetic-training notice)
   - `inference_ms: float`, `cells_scored: int`, `cells_masked_non_burnable: int`

### Proposed Public Signature
```python
class IgnitionProbabilityPredictor:
    @classmethod
    def from_artifacts(
        cls,
        model_path: Path = Path("models/fire_spread_baseline_selected.joblib"),
        metadata_path: Path = Path("models/fire_spread_baseline_metadata.json"),
    ) -> "IgnitionProbabilityPredictor": ...

    def build_feature_frame(
        self, sim: FireSimulator, state: np.ndarray
    ) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]: ...

    def predict_grid(
        self, sim: FireSimulator, state: np.ndarray
    ) -> MLPredictionResult: ...
```

---

## 4. Proposed Hybrid Simulation Interface (Physics + ML)

Keep **three distinct probability views** independently accessible without altering `FireSimulator.compute_ignition_probabilities()`:

| View | Key | Definition | Availability |
|---|---|---|---|
| Physics-only | `p_physics` | `sim.compute_ignition_probabilities(state)` (exact existing CA rule) | Always |
| ML-only | `p_ml` | `predictor.predict_grid(sim, state).probability_grid` | When model artifact loaded |
| Combined (opt-in) | `p_combined` | `clip(w_phys * p_physics + w_ml * p_ml, 0, 1)` (or log-odds blend) **ONLY after offline ablation validates `(w_phys, w_ml)`** | Disabled by default (`mode="physics_only"`) |

**Compatibility rules:**
- `probability_mode` enum: `"physics_only"` (default), `"ml_only"`, `"hybrid_compare"` (computes both side-by-side without altering state transitions), `"hybrid_blend"` (future, gated behind benchmark validation).
- For any non-burnable or non-frontier cell, **all three grids are deterministically `0.0`**.
- **Calibration prerequisite:** Only combine `p_physics` and `p_ml` once the ML baseline report confirms acceptable Brier score / ECE on held-out scenarios. Note that because the current training data is *synthetic and generated by `FireSimulator` itself*, blending `p_ml` back into `FireSimulator` only tests **pipeline plumbing**, not accuracy gain over physics — true hybrid value arrives once the official organiser dataset is available.

---

## 5. Proposed AI-Agent-Facing FastAPI Contract

> **Base URL (proposed):** `http://localhost:8000/api/v1` | **Content-Type:** `application/json` | **Auth:** None for local hackathon demo (add API key header before any public deployment).

### 5.1 Endpoint Overview

| Method | Path | Purpose | Status |
|---|---|---|---|
| `GET` | `/health` | Liveness, runtime status, dataset/model availability | Planned (not implemented) |
| `GET` | `/capabilities` | Advertise supported strategies, probability modes, grid constraints, loaded ML model | Planned (not implemented) |
| `POST` | `/analyze` | Run `AutonomousIntelligenceOrchestrator` on a dataset path or uploaded payload | Planned (not implemented) |
| `POST` | `/simulate` | Queue/start a deterministic fire + multi-agent simulation job; returns `simulation_id` | Planned (not implemented) |
| `GET` | `/simulation/{id}/status` | Poll job state, progress (`current_step / num_steps`), active strategy, WS URL | Planned (not implemented) |
| `GET` | `/simulation/{id}/result` | Full machine-readable summary, risk regions, front, unit allocation, metrics | Planned (not implemented) |

### 5.2 Key Request / Response Examples

#### `GET /health`
```json
{
  "status": "ok",
  "service": "fireline-ai-api",
  "version": "0.1.0-draft",
  "ml_model_loaded": false,
  "ml_model_status": "not_configured",
  "synthetic_env_available": true,
  "validated_on_real_wildfires": false
}
```

#### `GET /capabilities`
```json
{
  "grid": { "rows": 64, "cols": 64, "cell_size_m": 100.0, "timestep_minutes": 10 },
  "strategies": [
    "conventional_nearest",
    "predictive_interception",
    "predictive_interception_v2",
    "predictive_interception_v2_1",
    "predictive_interception_v2_2",
    "predictive_interception_v2_3",
    "predictive_interception_v2_4"
  ],
  "probability_modes": ["physics_only", "ml_only", "hybrid_compare"],
  "ml_model": {
    "loaded": false,
    "model_id": null,
    "is_synthetic": null,
    "disclaimer": "Model metadata populated once baseline artifact is registered."
  }
}
```

#### `POST /analyze`
Request:
```json
{
  "dataset_path": "data/synthetic/environment.csv",
  "data_source": "synthetic",
  "schema_mapping_path": null,
  "available_teams": 3
}
```
Response (`200 OK`):
```json
{
  "analysis_id": "anl_01HXYZ",
  "data_source": "synthetic",
  "primary_task": "fire_spread_forecasting",
  "confidence": 0.88,
  "selected_method": "physics_informed_ca_simulation",
  "ml_training_executed": false,
  "risk_regions": [
    { "region": "SW", "mean_relative_risk": 0.61, "p90_relative_risk": 0.78, "recommended_teams": 1 }
  ],
  "warnings": ["Synthetic dataset input: NOT validated against real-world wildfires."],
  "limitations": ["No road network, water source, or crew GPS logistics data provided."],
  "report_paths": { "json": "reports/intelligence/...", "markdown": "reports/intelligence/..." }
}
```

#### `POST /simulate`
Request:
```json
{
  "environment_source": "data/synthetic/environment.csv",
  "ignition_points": [[32, 32]],
  "initial_contained": [],
  "units": [
    { "unit_id": "ENG-1", "row": 26, "col": 36, "speed_cells_per_step": 2.0, "suppression_capacity": 4, "cooldown_steps": 2, "operating_range_cells": 1.5 }
  ],
  "strategy": "predictive_interception_v2_3",
  "probability_mode": "hybrid_compare",
  "num_steps": 18,
  "seed": 42
}
```
Response (`202 Accepted`):
```json
{
  "simulation_id": "sim_20261221_001",
  "status": "queued",
  "num_steps": 18,
  "websocket_url": "/ws/simulation/sim_20261221_001",
  "status_url": "/api/v1/simulation/sim_20261221_001/status",
  "result_url": "/api/v1/simulation/sim_20261221_001/result"
}
```

#### `GET /simulation/{id}/status`
```json
{
  "simulation_id": "sim_20261221_001",
  "status": "running",
  "current_step": 7,
  "total_steps": 18,
  "progress_pct": 38.9,
  "strategy": "predictive_interception_v2_3",
  "probability_mode": "hybrid_compare",
  "error": null
}
```

#### `GET /simulation/{id}/result`
```json
{
  "simulation_id": "sim_20261221_001",
  "status": "completed",
  "method_metadata": {
    "strategy_requested": "predictive_interception_v2_3",
    "probability_mode": "hybrid_compare",
    "physics_model": "FireSimulator (synthetic approximation — unvalidated)",
    "ml_model_id": null,
    "is_synthetic": true,
    "validated_on_real_wildfires": false,
    "confidence_note": "Heuristic/CA simulation outputs — advisory decision support only."
  },
  "simulation_metrics": {
    "final_affected_area_ha": 0.0,
    "final_burning_cells": 0,
    "final_burned_cells": 0,
    "final_contained_cells": 0,
    "total_cells_suppressed": 0,
    "total_travel_distance_cells": 0.0,
    "target_reassignments": 0,
    "zero_action_steps": 0,
    "containment_time_step": null
  },
  "risk_regions": [{ "region": "NW", "burning_cells": 0, "mean_p_physics": 0.0, "mean_p_ml": null }],
  "predicted_fire_front": [{ "row": 32, "col": 33, "p_physics": 0.42, "p_ml": null }],
  "unit_allocation": [
    { "unit_id": "ENG-1", "final_row": 28, "final_col": 34, "status": "AVAILABLE", "remaining_capacity": 3, "cells_suppressed": 1 }
  ],
  "containment_recommendations": [
    { "cell": [32, 33], "priority": "high", "reason": "downwind_active_front", "confidence": "advisory_only" }
  ],
  "warnings": ["Synthetic environment — not validated against real-world wildfires."]
}
```

#### Standard Error Format (`400`, `404`, `422`, `500`, `503`)
```json
{
  "error_code": "INVALID_IGNITION_CELL",
  "message": "Ignition point (10, 12) is on a non-burnable cell (fuel_type=0).",
  "details": { "field": "ignition_points[0]", "value": [10, 12] },
  "simulation_id": null
}
```
Validation rules: `0 <= row, col < 64`, `fuel_type != 0` for ignitions, `1 <= num_steps <= 240`, unique `unit_id`, `suppression_capacity >= 1`, `speed_cells_per_step > 0`, valid strategy name, path-traversal protection on `dataset_path` / `environment_source`.

---

## 6. WebSocket Message Contract (`ws://localhost:8000/ws/simulation/{id}`)

Every frame uses a common envelope: `type`, `simulation_id`, `seq` (monotonic int), `timestep` (int), `time_minutes` (int), `timestamp_utc` (ISO-8601), `payload`.

### 6.1 Initial Grid State (`initial_state`)
```json
{
  "type": "initial_state",
  "simulation_id": "sim_20261221_001",
  "seq": 0,
  "timestep": 0,
  "time_minutes": 0,
  "payload": {
    "rows": 64,
    "cols": 64,
    "cell_size_m": 100.0,
    "encoding": "0=unburned,1=burning,2=burned,3=contained",
    "burning_cells": [[32, 32]],
    "contained_cells": [],
    "non_burnable_cells_count": 199,
    "units": [{ "unit_id": "ENG-1", "row": 26, "col": 36, "status": "AVAILABLE", "remaining_capacity": 4 }]
  }
}
```

### 6.2 Sparse Grid Update (`grid_delta`)
Send **only changed cells** per step (typically 1–40 tuples instead of 4,096 cells — >95% bandwidth reduction):
```json
{
  "type": "grid_delta",
  "simulation_id": "sim_20261221_001",
  "seq": 1,
  "timestep": 1,
  "time_minutes": 10,
  "payload": {
    "changes": [[32, 33, 0, 1], [31, 32, 0, 1]],
    "change_tuple_schema": ["row", "col", "prev_state", "new_state"],
    "summary": { "burning": 3, "burned": 0, "contained": 0, "affected_area_ha": 3.0 }
  }
}
```

### 6.3 Fire-Front Predictions (`front_prediction`)
```json
{
  "type": "front_prediction",
  "simulation_id": "sim_20261221_001",
  "seq": 2,
  "timestep": 1,
  "time_minutes": 10,
  "payload": {
    "probability_mode": "hybrid_compare",
    "model_id": null,
    "is_synthetic": true,
    "top_k": 25,
    "cells": [
      { "row": 32, "col": 34, "p_physics": 0.48, "p_ml": null, "p_combined": null }
    ]
  }
}
```

### 6.4 Firefighting Unit Movement (`unit_move`)
```json
{
  "type": "unit_move",
  "simulation_id": "sim_20261221_001",
  "seq": 3,
  "timestep": 1,
  "time_minutes": 10,
  "payload": {
    "moves": [
      { "unit_id": "ENG-1", "from": [26, 36], "to": [28, 35], "step_dist_cells": 2.236, "assigned_target": [32, 32], "assigned_role": "direct_attack", "assigned_reason": "..." }
    ]
  }
}
```

### 6.5 Unit Status Change (`unit_status`)
```json
{
  "type": "unit_status",
  "simulation_id": "sim_20261221_001",
  "seq": 4,
  "timestep": 4,
  "time_minutes": 40,
  "payload": {
    "changes": [
      { "unit_id": "ENG-1", "prev_status": "FIGHTING", "new_status": "COOLDOWN", "remaining_capacity": 0, "cooldown_remaining": 2 }
    ]
  }
}
```

### 6.6 Completion & Errors (`simulation_completed` / `simulation_error`)
```json
{
  "type": "simulation_completed",
  "simulation_id": "sim_20261221_001",
  "seq": 40,
  "timestep": 18,
  "time_minutes": 180,
  "payload": { "summary_ref": "/api/v1/simulation/sim_20261221_001/result", "containment_time_step": null, "final_affected_area_ha": 12.0 }
}
```
```json
{
  "type": "simulation_error",
  "simulation_id": "sim_20261221_001",
  "seq": 12,
  "timestep": 5,
  "time_minutes": 50,
  "payload": { "error_code": "MODEL_UNAVAILABLE", "message": "Requested ml_only mode but model artifact failed to load.", "recoverable": false }
}
```

---

## 7. Risks & Dependencies

| Risk / Gap | Impact | Mitigation |
|---|---|---|
| **Missing API dependencies** (`fastapi`, `uvicorn`, `pydantic`, `websockets`) | Blocks server startup | Add pinned versions to `backend/requirements.txt` only when user approves server implementation. |
| **Synthetic-only ML model** | Cannot claim real-world wildfire accuracy | Enforce `is_synthetic=True` and `validated_on_real_wildfires=False` on every API/WS response. |
| **Schema mismatch when official dataset arrives** | Inference fails if column names/units differ | Route official inputs through `backend/data/schema_mapping.py` + `OfficialDatasetAdapter` before `build_feature_frame`. |
| **Windows Application Control (`sklearn` DLLs)** | Previously blocked `_argkmin` (though current session imported cleanly) | Lazy-import `backend.ml.inference` inside API startup/mode handler so physics-only simulation always works. |
| **In-memory job store** | Jobs lost on restart; unbounded memory for many runs | Cap stored jobs (LRU / TTL) for hackathon demo; move to SQLite/Redis if persistence is required. |
| **Arbitrary file path in `/analyze` / `/simulate`** | Path traversal risk | Restrict paths strictly to allow-listed workspace roots (`data/`, `reports/`). |

---

## 8. Recommended Implementation Sequence

1. **Wait for 12-fold LOGO baseline training to complete** → review `reports/ml_baseline_training_report.md` and confirm the winning model + calibration quality.
2. **Implement `backend/ml/inference.py` + unit tests** (safe missing-model handling, schema check, `fuel_type == 0` masking, `64×64` output shape, parity check against offline predictions).
3. **Add optional `probability_mode="hybrid_compare"` adapter wrapper** (no changes to `FireSimulator` or `multi_agent.py`) that emits side-by-side `p_physics` and `p_ml` grids.
4. **Install `fastapi`, `uvicorn`, `pydantic`, `websockets`** (with user approval) and scaffold `backend/api/` with the 6 REST endpoints + `ws://.../ws/simulation/{id}` using the existing `MultiAgentCoordinator.step_logs`.
5. **Update `docs/api-contract.md`** to lock the finalized contract for the `frontend/` team and add FastAPI `TestClient` + WebSocket integration tests.
6. **Evaluate `hybrid_blend` only after the official organiser dataset is available** and real-world held-out calibration is verified.
