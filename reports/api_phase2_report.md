# FIRELINE AI — Backend API Phase 2 Report: Simulation Execution

**Date:** 2026-12-21  
**Scope:** Implemented background execution of the real `FireSimulator` and `MultiAgentCoordinator` via FastAPI (`POST /simulate`, `GET /simulation/{id}/status`, `GET /simulation/{id}/result`).  
**Non-goals respected:** No WebSocket endpoints implemented in Phase 2 (`WS /ws/simulation/{id}` remains planned); no ML model wired into `/simulate`; zero changes made to `FireSimulator`, `MultiAgentCoordinator`, datasets, or existing strategy behavior.

---

## 1. Files Created / Modified

| File | Action | Purpose |
|---|---|---|
| `backend/api/simulation_manager.py` | Created | Thread-safe `SimulationManager` (`ThreadPoolExecutor(max_workers=4)`, `Lock`, bounded LRU retention `max_jobs=128`, wall-clock timeout handling, isolated per-job state). Directly wraps `StandardizedEnvironment.load_csv`, `FireSimulator`, and `MultiAgentCoordinator`. |
| `backend/api/schemas.py` | Updated | Added `UnitSpec`, `SimulationRequest`, `SimulationStatusResponse`, `SimulationAcceptedResponse`, `SimulationResultResponse` with strict `64×64` bounds, unique `unit_id`, non-empty `units` for multi-agent strategies, path-traversal rejection, and `timeout_seconds` validation. |
| `backend/api/app.py` | Updated | Wired `POST /simulate` (`202 Accepted`), `GET /simulation/{simulation_id}/status`, and `GET /simulation/{simulation_id}/result`. Updated `GET /capabilities` so `implemented_endpoints` lists all 6 REST endpoints and `planned_endpoints` lists only `WS /ws/simulation/{id}`. |
| `backend/tests/test_api_phase2.py` | Created | 7 automated endpoint tests covering execution, polling, result retrieval, validation errors, unknown IDs, failure on non-burnable ignition, concurrent isolation, and timeout handling. |
| `backend/tests/test_api_phase1.py` | Updated (2 assertions) | Updated `test_3` (Phase 2 endpoints now implemented while `/ws/simulation/{id}` remains planned) and `test_7` (checks `/ws/simulation/abc` returns `404` instead of `/simulate`). All core Phase 1 `/health`, `/capabilities`, `/analyze`, and security tests remain unchanged. |

---

## 2. Implemented Endpoints (Phase 2)

| Method | Path | Status Codes | Behavior |
|---|---|---|---|
| `POST` | `/simulate` | `202`, `400`, `404`, `422` | Validates request and relative `environment_ref` (inside `data/`), generates unique `sim_<12-hex>` ID, submits isolated background job, returns initial status plus `status_url` and `result_url`. |
| `GET` | `/simulation/{id}/status` | `200`, `404` | Returns actual job state (`queued` \| `running` \| `completed` \| `failed` \| `timed_out`), `current_step`, `total_steps`, `progress_pct`, timestamps, `duration_ms`, and sanitized `error` (never exposes stack traces or local paths). |
| `GET` | `/simulation/{id}/result` | `200`, `404`, `409` | Returns `200` **only** when completed with actual `64×64` `final_grid_state`, `affected_area_ha`, `containment_info`, `unit_statistics`, `simulation_metrics`, strategy/scenario `metadata` (`ml_model_used: false`, `validated_on_real_wildfires: false`), and `heuristic_notes`. Returns `409` when `queued`/`running`/`failed`/`timed_out` (never fabricates placeholder results). |

### Progress & Metric Honesty
- Because `FireSimulator.run()` and `MultiAgentCoordinator.run()` are preserved **unmodified**, `current_step` reports `0` while running and `num_steps` (`100.0%`) upon completion — no fake intermediate progress is synthesized.
- `simulation_metrics` reports exact computed CA and multi-agent outputs, while `heuristic_notes` and `disclaimer` explicitly distinguish computed simulation counts from unvalidated synthetic spread/barrier approximations.

---

## 3. Actual Test Results (`14 / 14 passed`)

```text
.\.venv\Scripts\python.exe -m unittest backend.tests.test_api_phase1 backend.tests.test_api_phase2 -v
test_1_health_reports_simulator_and_ml_unavailable_without_artifact ... ok
test_2_health_reports_ml_available_only_when_valid_artifact_exists ... ok
test_3_capabilities_distinguishes_implemented_vs_planned ... ok
test_4_analyze_synthetic_environment_connects_orchestrator ... ok
test_5_analyze_synthetic_training_preserves_ambiguity ... ok
test_6_analyze_validation_errors_and_path_traversal_blocked ... ok
test_7_websocket_endpoint_not_exposed_in_phase2 ... ok
test_1_successful_multi_agent_simulation_and_result ... ok
test_2_successful_no_intervention_simulation ... ok
test_3_invalid_requests_rejected ... ok
test_4_unknown_simulation_id_returns_404 ... ok
test_5_simulation_failure_on_non_burnable_ignition ... ok
test_6_multiple_independent_concurrent_simulations ... ok
test_7_timeout_handling_marks_job_timed_out ... ok

Ran 14 tests in 1.423s
OK
```

Verified guarantees:
- Real `predictive_interception_v2_3` and `no_intervention` runs complete with `64×64` final grid state, matching `affected_area_ha`, unit stats, and `ml_model_used=false`.
- Concurrent requests receive distinct IDs with isolated environments/states (`conventional_nearest` achieved strictly lower affected area than `no_intervention` under identical seed `42`).
- Ignition on a non-burnable cell (`fuel_type == 0`) fails cleanly (`status="failed"`, `error_code="SIMULATION_INPUT_ERROR"`, `/result` returns `409`).
- Timeout enforcement transitions slow jobs cleanly to `status="timed_out"` (`409 SIMULATION_TIMED_OUT` on `/result`).
- No response leaks local filesystem paths (`C:\` or `OneDrive`).

---

## 4. Next Steps (Deferred to Phase 3)

- Implement `WS /ws/simulation/{id}` using the message contract in `reports/ml_simulation_integration_design.md`.
- Implement read-only `backend/ml/inference.py` sidecar wrapping `models/fire_spread_baseline_selected.joblib` (synthetic-tagged) for side-by-side `p_physics` vs `p_ml` display.
