# FIRELINE AI — Backend API Phase 3 Report: Real-Time WebSocket Streaming

**Date:** 2026-12-21  
**Scope:** Implemented WebSocket streaming endpoint `WS /ws/simulation/{simulation_id}` matching the documented message contract in `reports/ml_simulation_integration_design.md`.  
**Non-goals respected:** Zero modifications to `FireSimulator`, `MultiAgentCoordinator`, datasets, or strategy algorithms; no ML model wired into WebSocket predictions (`p_ml` and `p_combined` are strictly `null` with `probability_mode: "physics_only"`).

---

## 1. Files Created / Modified

| File | Action | Purpose |
|---|---|---|
| `backend/api/ws_events.py` | Created | Contract-compliant event builder (`initial_state`, sparse `grid_delta`, physics-only `front_prediction`, `unit_move`, `unit_status`, `simulation_completed`, `simulation_error`). |
| `backend/api/simulation_manager.py` | Updated | Added bounded per-job event buffer (`deque(maxlen=512)`), preserved `initial_event` and `terminal_event`, `get_events_snapshot(simulation_id, after_seq=...)`, and error event emission on failure/timeout. |
| `backend/api/app.py` | Updated | Added `WS /ws/simulation/{simulation_id}` endpoint with per-client `last_seq` cursor, safe disconnect handling, unknown-ID error + close code `4404`, and updated `GET /capabilities` discovery. |
| `backend/tests/test_api_phase3.py` | Created | 7 automated WebSocket tests via an in-process ASGI WebSocket harness (no extra client dependencies). |
| `backend/tests/test_api_phase1.py` | Updated (2 assertions) | Updated `test_3` (`/ws/simulation/{id}` now in `implemented_endpoints`, `/predict` in `planned_endpoints`) and `test_7` (checks unimplemented `POST /predict` returns `404`). |

**Unchanged:** `backend/simulation/fire_simulator.py`, `backend/simulation/multi_agent.py`, `backend/intelligence/*`, `backend/data/*`, `data/synthetic/*`.

---

## 2. Actual-Data Instrumentation Note (Zero Simulator Edits)

- Both `FireSimulator.run()` and `MultiAgentCoordinator.run()` already return **complete actual per-timestep trajectories** (`states: ndarray(num_steps + 1, 64, 64)` and `step_logs` containing actual unit positions, statuses, assigned targets, reasons, remaining capacities, and cooldowns).
- Therefore, Phase 3 required **zero changes** to simulator or multi-agent source code: `ws_events.py` emits events **strictly from those real computed arrays and logs**, and computes `front_prediction` directly from `sim.compute_ignition_probabilities(next_state)`.
- **Transparency on timing:** Events are appended into the job's bounded buffer immediately when `run()` completes (post-run trajectory replay for queued/running/completed observers). A typical 18-step `64×64` run completes in well under `1s`, so observers receive the full ordered stream right away without delaying simulation execution.
- **Proposed minimal observer interface (only needed later if mid-step live emission is required for very long horizons):**
  ```python
  # Optional non-invasive callback signature for FireSimulator.run / MultiAgentCoordinator.run
  on_step: Optional[Callable[[int, np.ndarray, np.ndarray, Optional[Dict[str, Any]]], None]] = None
  ```
  Calling `on_step(step_idx, prev_state, next_state, step_log)` after state update would allow mid-run emission with zero effect on RNG draws, fire spread math, or strategy decisions.

---

## 3. Implemented WebSocket Contract (`/ws/simulation/{simulation_id}`)

Every frame uses the exact envelope from `reports/ml_simulation_integration_design.md`:
`type`, `simulation_id`, `seq` (strictly monotonic int), `timestep`, `time_minutes`, `timestamp_utc` (ISO-8601), `payload`.

| Event Type | Delivery & Key Payload Fields |
|---|---|
| `initial_state` | Sent **once** at `seq=0`: `rows`, `cols`, `cell_size_m`, `encoding`, `burning_cells`, `contained_cells`, `non_burnable_cells_count`, `units`. |
| `grid_delta` | Sparse tuples **only**: `changes: [[row, col, prev_state, new_state], ...]`, `change_tuple_schema`, `summary` (`burning`, `burned`, `contained`, `affected_area_ha`). |
| `front_prediction` | Top-25 actual physics-only probabilities from `next_state`: `probability_mode: "physics_only"`, `model_id: null`, `is_synthetic: true`, `cells: [{row, col, p_physics, p_ml: null, p_combined: null}]`. |
| `unit_move` | Emitted only when a unit actually moves (`moves`: `unit_id`, `from`, `to`, `step_dist_cells`, `assigned_target`, `assigned_role`, `assigned_reason`). |
| `unit_status` | Emitted only on actual status transitions (`changes`: `unit_id`, `prev_status`, `new_status`, `remaining_capacity`, `cooldown_remaining`). |
| `simulation_completed` | Terminal frame: `summary_ref`, `containment_time_step`, `final_affected_area_ha`, `total_events_emitted`. Closes with code `1000` (`simulation_completed`). |
| `simulation_error` | Emitted on unknown ID (`error_code: "SIMULATION_NOT_FOUND"`, close `4404`), failed job (`SIMULATION_INPUT_ERROR` / `SIMULATION_FAILED`, close `1000`), or timeout (`SIMULATION_TIMED_OUT`). |

### Efficiency & Lifecycle Guarantees
- **Multiple observers:** Each WebSocket connection holds its own local `last_seq` cursor over the lock-protected job buffer — slow clients or early disconnects never block other clients or interfere with simulation execution.
- **Bounded memory:** Per-job event queue is capped at `deque(maxlen=512)` with `initial_event` and `terminal_event` pinned separately so start/end frames are never evicted.
- **Queued / running / completed support:** Clients connecting at any lifecycle stage receive ordered replay from `seq=0` through the terminal event (and poll with `0.02s` backoff while running).
- **Updated `/capabilities`:** Lists all 7 implemented endpoints (`/health`, `/capabilities`, `/analyze`, `/simulate`, `/simulation/{id}/status`, `/simulation/{id}/result`, `WS /ws/simulation/{id}`); only `POST /predict` remains planned.

---

## 4. Actual Test Results (`21 / 21 passed`)

```text
.\.venv\Scripts\python.exe -m unittest backend.tests.test_api_phase1 backend.tests.test_api_phase2 backend.tests.test_api_phase3 -v
test_1_health_reports_simulator_and_ml_unavailable_without_artifact ... ok
test_2_health_reports_ml_available_only_when_valid_artifact_exists ... ok
test_3_capabilities_distinguishes_implemented_vs_planned ... ok
test_4_analyze_synthetic_environment_connects_orchestrator ... ok
test_5_analyze_synthetic_training_preserves_ambiguity ... ok
test_6_analyze_validation_errors_and_path_traversal_blocked ... ok
test_7_unimplemented_predict_endpoint_returns_404 ... ok
test_1_successful_multi_agent_simulation_and_result ... ok
test_2_successful_no_intervention_simulation ... ok
test_3_invalid_requests_rejected ... ok
test_4_unknown_simulation_id_returns_404 ... ok
test_5_simulation_failure_on_non_burnable_ignition ... ok
test_6_multiple_independent_concurrent_simulations ... ok
test_7_timeout_handling_marks_job_timed_out ... ok
test_1_unknown_simulation_id_returns_error_and_closes_4404 ... ok
test_2_initial_grid_deltas_reconstruct_exact_final_state ... ok
test_3_unit_events_and_physics_front_predictions ... ok
test_4_failed_simulation_emits_simulation_error ... ok
test_5_client_disconnect_does_not_affect_simulation ... ok
test_6_multiple_clients_receive_identical_ordered_stream ... ok
test_7_connect_after_completion_replays_full_trajectory ... ok

Ran 21 tests in 2.261s
OK
```

Verified guarantees:
- **Exact sparse delta reconstruction:** Replaying `initial_state` + all `grid_delta` tuples reproduces the exact `64×64` `final_grid_state` from `GET /simulation/{id}/result` (`np.array_equal` passed).
- **Monotonic sequence & envelope compliance:** Every event includes all 7 contract fields with strictly increasing `seq` and zero local filesystem paths (`C:\`).
- **Actual unit & front data:** Real `unit_move` / `unit_status` transitions verified; `front_prediction` strictly reports `probability_mode="physics_only"` with `p_ml=None` and `p_combined=None`.
- **Resilience:** Unknown ID returns `simulation_error` + close `4404`; failed non-burnable ignition emits `simulation_error`; early disconnect does not affect simulation completion; concurrent dual clients receive identical ordered streams; connecting after completion replays the full trajectory cleanly.
