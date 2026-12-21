# FIRELINE AI — Backend API Foundation Report (Phase 1)

**Date:** 2026-12-21  
**Scope:** Phase 1 FastAPI foundation (`GET /health`, `GET /capabilities`, `POST /analyze`).  
**Non-goals respected:** No simulation (`/simulate`, `/simulation/{id}/*`) or WebSocket (`/ws/simulation/{id}`) endpoints implemented in this phase; no changes made to `FireSimulator`, `MultiAgentCoordinator`, datasets, or existing CLI behavior.

---

## 1. Environment & Dependency Changes

Installed **only** the four requested API dependencies inside `.venv` (Python `3.12.10`):

| Package | Installed Version | `backend/requirements.txt` Constraint |
|---|---:|---|
| `fastapi` | `0.168.3` | `fastapi>=0.115,<1.0` |
| `uvicorn` | `0.58.0` | `uvicorn>=0.30,<1.0` |
| `pydantic` | `2.14.4` | `pydantic>=2.7,<3.0` |
| `websockets` | `17.4` | `websockets>=12.0,<18.0` |

*(No extra `httpx` dependency was added; automated endpoint tests use a lightweight in-process ASGI test helper.)*

---

## 2. Files Created / Modified

| File | Action | Purpose |
|---|---|---|
| `backend/api/__init__.py` | Created | Package exports (`app`, `create_app`). |
| `backend/api/schemas.py` | Created | Strict Pydantic v2 schemas (`extra="forbid"`, path-traversal & absolute-path rejection, standardized `ErrorResponse`). |
| `backend/api/services.py` | Created | Safe directory-scoped dataset resolution, separate simulator/intelligence/ML readiness checks, path-redacted adapter to `AutonomousIntelligenceOrchestrator`. |
| `backend/api/app.py` | Created | FastAPI app factory with global safe exception handlers (`400`/`404`/`422`/`500`) and Phase 1 endpoints. |
| `backend/tests/test_api_phase1.py` | Created | 7 automated in-process ASGI endpoint tests. |
| `backend/requirements.txt` | Updated | Added `fastapi`, `uvicorn`, `pydantic`, `websockets`. |

**Unchanged:** `backend/simulation/*` (all strategies `CONV` + `V1`–`V2.4`), `backend/intelligence/*`, `backend/data/*`, `backend/run_pipeline.py`, and `data/synthetic/*`.

---

## 3. Implemented Endpoints (Phase 1)

| Method | Path | Behavior |
|---|---|---|
| `GET` | `/health` | Returns overall status (`ok`/`degraded`), simulator module availability, intelligence orchestrator availability, and ML availability checked **strictly** from valid model artifact + metadata JSON on disk (never claims ML is available when missing or corrupt; reports `validated_on_real_wildfires: false`). |
| `GET` | `/capabilities` | Advertises `64×64` (`100 m`, `10 min`) grid, supported input formats, available simulation strategies, **explicitly separated** `implemented_endpoints` vs `planned_endpoints`, ML status, and synthetic-data limitations. |
| `POST` | `/analyze` | Validates `dataset_ref` (relative inside `data/` only; rejects `..`, absolute paths, drive letters, null bytes, extra fields, negative team counts), executes `AutonomousIntelligenceOrchestrator.run(..., allow_ml_training=False, output_dir=None)`, and returns sanitized structured JSON with **no absolute filesystem paths, secrets, or fabricated predictions**. |

**Intentionally not exposed in Phase 1 (returns `404`):** `POST /simulate`, `GET /simulation/{id}/status`, `GET /simulation/{id}/result`, `WS /ws/simulation/{id}`.

---

## 4. Verification & Actual Test Results

### 4.1 Phase 1 API Tests (`7 / 7 passed`)
```text
.\.venv\Scripts\python.exe -m unittest backend.tests.test_api_phase1 -v
test_1_health_reports_simulator_and_ml_unavailable_without_artifact ... ok
test_2_health_reports_ml_available_only_when_valid_artifact_exists ... ok
test_3_capabilities_distinguishes_implemented_vs_planned ... ok
test_4_analyze_synthetic_environment_connects_orchestrator ... ok
test_5_analyze_synthetic_training_preserves_ambiguity ... ok
test_6_analyze_validation_errors_and_path_traversal_blocked ... ok
test_7_simulation_and_websocket_endpoints_not_exposed_in_phase1 ... ok

Ran 7 tests in 1.080s
OK
```

Verified guarantees:
- `/health` reports `ml_model.available = false` (`not_available`) when no artifact exists, `invalid_artifact` when metadata JSON is corrupt, and `synthetic_artifact_present` **only** when both non-empty artifact and valid metadata JSON exist.
- `/analyze` returns `4,096 × 15` (`grid_simulation_ready=true`) for `synthetic/environment.csv` and `30,965` rows (`target_label_confirmed=false`, competing target ambiguity preserved, `ml_training_executed=false`) for `synthetic/fire_training.csv`.
- No response contains `C:\` or `OneDrive` local paths.
- Path traversal (`../backend/README.md`), absolute paths (`C:/Windows/...`), unknown payload fields, and negative `available_teams` return clean `422 VALIDATION_ERROR`; missing files return `404 DATASET_NOT_FOUND`.
- Existing CLI (`backend.run_pipeline --help`) remains operational.

### 4.2 Local Startup Command (Phase 1)
```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.api.app:app --host 127.0.0.1 --port 8000
```

---

## 5. Known Limitations

- Simulation and WebSocket live-stream endpoints are intentionally deferred to Phase 2.
- All datasets and simulation parameters remain **synthetic / unvalidated on real-world wildfires**.
- In-memory analysis runs synchronously; for very large official datasets, consider moving `POST /analyze` to a background job queue.
