# API Contract

Shared contract between `frontend/` and `backend/` (implemented in `backend/api/app.py`, `schemas.py`, `services.py`, `simulation_manager.py`, and `ws_events.py`).

- **Default Local Base URL:** `http://127.0.0.1:8000` (or `http://localhost:8000`)
- **Default WebSocket Base URL:** `ws://127.0.0.1:8000` (auto-derived from `VITE_API_BASE_URL` if `VITE_WS_BASE_URL` is blank)
- **Content Format:** `application/json` (REST) and JSON text frames (WebSocket)
- **Authentication:** None (local offline hackathon prototype)
- **CORS Allowed Origins (default):** `http://localhost:3000`, `http://127.0.0.1:3000`, `http://localhost:5173`, `http://127.0.0.1:5173` (configurable via `FIRELINE_CORS_ORIGINS`)

---

## Endpoint Summary

| Endpoint | Method | Purpose | Status |
| --- | --- | --- | --- |
| `/health` | `GET` | Service, simulator, intelligence, and ML artifact health | **Implemented** |
| `/capabilities` | `GET` | Grid specs, supported formats, strategies, implemented vs planned routes, limitations | **Implemented** |
| `/analyze` | `POST` | Execute autonomous dataset intelligence orchestrator (no ML training) | **Implemented** |
| `/simulate` | `POST` | Queue isolated background `FireSimulator` / `MultiAgentCoordinator` job (`202`) | **Implemented** |
| `/simulation/{simulation_id}/status` | `GET` | Poll actual execution status, timestep, progress, duration, and error | **Implemented** |
| `/simulation/{simulation_id}/result` | `GET` | Retrieve final `64 × 64` grid, containment info, unit stats, and metrics | **Implemented** |
| `/ws/simulation/{simulation_id}` | `WS` | Stream ordered trajectory replay events for queued, running, or completed jobs | **Implemented** |
| `/predict` | `POST` | Standalone ML sidecar inference endpoint | **Planned (returns `404` — NOT operational)** |

> Note: Backend multipart file upload is **not** implemented. `POST /analyze` and `POST /simulate` accept relative references inside the approved `data/` directory only (absolute paths and `..` traversal are rejected).

---

## Implemented REST Endpoints

### 1. `GET /health`
Returns `200 OK`:
```json
{
  "status": "ok",
  "service": "fireline-ai-api",
  "version": "0.1.0",
  "simulator": { "available": true, "status": "ready_offline", "details": { "grid": { "rows": 64, "cols": 64, "cell_size_m": 100.0, "timestep_minutes": 10 } } },
  "ml_model": { "available": true, "status": "synthetic_artifact_present", "details": { "model_id": "gb_regularized", "is_synthetic": true, "validated_on_real_wildfires": false } },
  "intelligence": { "available": true, "status": "ready", "details": { "ml_training_enabled": false } },
  "validated_on_real_wildfires": false
}
```
> Note: `ml_model.status = "synthetic_artifact_present"` indicates validated artifact + metadata files exist on disk; **live ML inference is NOT wired into `/simulate` or WebSocket streaming yet**, and unpickling via `joblib` is currently blocked by Windows Application Control on the local Windows `.venv`.

### 2. `GET /capabilities`
Returns `200 OK` describing:
- `grid`: `{ rows: 64, cols: 64, cell_size_m: 100.0, timestep_minutes: 10 }`
- `supported_input_formats`: `["csv", "json", "jsonl", "geojson", "xlsx (if dependency installed)"]`
- `implemented_endpoints` (the 7 active routes above) vs `planned_endpoints` (`POST /predict`)
- `available_simulation_strategies`: `no_intervention`, `conventional_nearest`, `predictive_interception`, `predictive_interception_v2`, `predictive_interception_v2_1`, `predictive_interception_v2_2`, `predictive_interception_v2_3`, `predictive_interception_v2_4`
- `ml_status` and `limitations`

### 3. `POST /analyze`
**Request body** (`extra="forbid"`):
```json
{
  "dataset_ref": "synthetic/environment.csv",
  "data_source": "synthetic",
  "schema_mapping_ref": null,
  "available_teams": null
}
```
- `dataset_ref` (required): relative path inside `data/`.
- `data_source`: `"synthetic"` or `"official"`.
- `schema_mapping_ref` (optional): relative mapping filename inside `backend/data/`.
- `available_teams` (optional): integer `0..1000`.

**Response (`200 OK`):** Path-redacted report containing `record_count`, `column_count`, `file_type`, `primary_task`, `task_confidence`, `recommended_strategy`, `supervised_learning_possible`, `target_label_confirmed`, `selected_method`, `ml_training_executed` (always `false`), `quality_summary`, `detected_mappings`, `target_ambiguities`, `risk_regions`, `resource_allocation`, `recommended_actions`, `evaluation_summary`, `warnings`, `limitations`, and `disclaimer`.

### 4. `POST /simulate`
**Request body** (`extra="forbid"`):
```json
{
  "environment_ref": "synthetic/environment.csv",
  "data_source": "synthetic",
  "ignition_points": [[26, 24]],
  "initial_contained": [],
  "units": [
    {
      "unit_id": "U1",
      "row": 24,
      "col": 20,
      "speed_cells_per_step": 2.0,
      "suppression_capacity": 5,
      "cooldown_steps": 2,
      "operating_range_cells": 1.5
    }
  ],
  "strategy": "predictive_interception_v2_3",
  "num_steps": 18,
  "seed": 42,
  "timeout_seconds": 30.0
}
```
- Constraints: `ignition_points` (`1..64` `[row, col]` pairs within `0..63`), `num_steps` (`1..240`), `timeout_seconds` (`0.1..120.0`), unique `unit_id` values, and `len(units) >= 1` when `strategy != "no_intervention"`.

**Response (`202 Accepted`):** Status snapshot plus `status_url` (`/simulation/{id}/status`) and `result_url` (`/simulation/{id}/result`).

### 5. `GET /simulation/{simulation_id}/status`
Returns `200 OK` (or `404` if unknown) with: `simulation_id`, `status` (`queued | running | completed | failed | timed_out`), `strategy`, `environment_ref`, `data_source`, `current_step`, `total_steps`, `progress_pct`, `seed`, `timeout_seconds`, timestamps, `duration_ms`, and `error`.

### 6. `GET /simulation/{simulation_id}/result`
Returns `200 OK` when completed (`404` if unknown, `409` if queued/running/failed/timed_out) with:
- `metadata` (strategy, seed, grid specs, `is_synthetic`, `validated_on_real_wildfires: false`, `ml_model_used: false`, `metric_classification`, `duration_ms`)
- `final_grid_state` (`64 × 64` `int[][]`, `0=unburned,1=burning,2=burned,3=contained`)
- `affected_area_ha`
- `containment_info` (`contained_cells`, `total_cells_suppressed`, `containment_time_step`, `containment_time_minutes`, `action_type_counts`)
- `unit_statistics` (per-unit final position, status, capacity, cells suppressed, travel distance, cooldown)
- `simulation_metrics` (`final_unburned_cells`, `final_burning_cells`, `final_burned_cells`, `final_contained_cells`, `final_affected_area_ha`, `total_travel_distance_cells`, `total_travel_distance_m`, `target_reassignments`, `zero_action_steps`, `fallback_steps`)
- `heuristic_notes` and `disclaimer`

---

## WebSocket Contract (`WS /ws/simulation/{simulation_id}`)

### Delivery Behavior (Important Limitation)
Events are **replayed from a bounded per-job buffer (`512` events max)** derived strictly from actual `FireSimulator` and `MultiAgentCoordinator` outputs. In backend E2E timing measurements, `1` event arrived while `running` and `38` of `39` events arrived after `completed` (`span_ms = 94–125 ms`). This is **post-run trajectory replay**, not mid-step live streaming.

- Unknown `simulation_id`: emits `simulation_error` (`SIMULATION_NOT_FOUND`) and closes with code `4404`.
- Supports connecting while `queued`, `running`, or after `completed` (replays full buffer), plus multiple concurrent observer clients.
- Client disconnection does not interrupt simulation execution.

### Envelope Schema
```json
{
  "type": "grid_delta",
  "simulation_id": "sim_aeb5a6897261",
  "seq": 1,
  "timestep": 1,
  "time_minutes": 10,
  "timestamp_utc": "2026-12-21T03:09:20.000000+00:00",
  "payload": {}
}
```

### Event Types
| `type` | Payload Summary |
| --- | --- |
| `initial_state` | Grid dims, `cell_size_m`, encoding, `burning_cells`, `contained_cells`, `non_burnable_cells_count`, initial `units` (`seq = 0`) |
| `grid_delta` | Sparse `changes: [[row, col, prev_state, new_state], ...]` + `summary` (`burning`, `burned`, `contained`, `affected_area_ha`) |
| `front_prediction` | Top-K unburned burnable frontier cells: `{ row, col, p_physics, p_ml: null, p_combined: null }`, `probability_mode: "physics_only"`, `model_id: null`, `is_synthetic: true` |
| `unit_move` | Actual position updates: `from`, `to`, `step_dist_cells`, `assigned_target`, `assigned_role`, `assigned_reason` |
| `unit_status` | Actual status transitions: `prev_status`, `new_status`, `remaining_capacity`, `cooldown_remaining` |
| `simulation_completed` | `summary_ref`, `containment_time_step`, `final_affected_area_ha`, `total_events_emitted` |
| `simulation_error` | `error_code`, `message`, `recoverable: false` |

---

## Error Handling

All REST errors return a standardized, path-redacted envelope (never leaking absolute paths or stack traces):
```json
{
  "error_code": "VALIDATION_ERROR",
  "message": "Request payload failed validation.",
  "details": { "errors": [] }
}
```

| Status Code | Meaning | Example |
| --- | --- | --- |
| `400` | Bad Request | Unsupported environment format, invalid relative reference, path traversal (`..`), analysis input error |
| `404` | Not Found | Unknown `simulation_id`, missing dataset file, unimplemented `POST /predict` |
| `409` | Conflict | Calling `/simulation/{id}/result` while job is `queued`, `running`, `failed`, or `timed_out` |
| `422` | Validation Error | Out-of-bounds grid coordinate, duplicate `unit_id`, extra unexpected JSON field |
| `500` | Internal Server Error | Unexpected unhandled server error (redacted message only) |
