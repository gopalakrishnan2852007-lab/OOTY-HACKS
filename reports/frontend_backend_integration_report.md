# FIRELINE AI — Frontend & Backend Integration Report

**Date:** 2026-12-21  
**Backend:** FastAPI (`backend/api/app.py`, `http://127.0.0.1:8000`)  
**Frontend:** React 19 + TypeScript + Vite 8 (`frontend/`, `http://localhost:3000`)  
**Overall Status:** Code integration, TypeScript check, production build, backend tests, and live HTTP/CORS/WebSocket contract tests **PASS**. Interactive browser click-through & live screenshots are **PENDING** Chrome remote debugging (`DevToolsActivePort` not found).

---

## 1. Summary of Changes

Preserved the existing dark theme (`#0b0e14`), sidebar navigation, header, canvas grid renderer, and 6-page dashboard layout without redesigning the UI. Zero modifications were made to `FireSimulator`, `MultiAgentCoordinator`, or any firefighting strategy algorithm (`no_intervention`, `conventional_nearest`, `predictive_interception` V1–V2.4).

### Backend (minimal CORS addition only)
- [`backend/api/app.py`](../backend/api/app.py)
  - Added `CORSMiddleware` allowing `http://localhost:3000`, `http://127.0.0.1:3000`, `http://localhost:5173`, `http://127.0.0.1:5173` (configurable via `FIRELINE_CORS_ORIGINS` env var).
  - Updated stale docstring/title/version metadata to `FIRELINE AI API` `0.3.0`.

### Frontend configuration, types, and zero-mock live services
- [`frontend/.env.example`](../frontend/.env.example) — Documents `VITE_DATA_MODE`, `VITE_API_BASE_URL`, optional `VITE_WS_BASE_URL`, `VITE_DEFAULT_ENVIRONMENT_REF`, and `VITE_DEFAULT_DATASET_REF`.
- [`frontend/src/types/index.ts`](../frontend/src/types/index.ts) — Added exact FastAPI REST and WebSocket contract types (`ApiHealthResponse`, `ApiCapabilitiesResponse`, `ApiAnalyzeRequest`/`Response`, `ApiSimulationRequest`/`AcceptedResponse`/`StatusResponse`/`ResultResponse`, `WsSimulationEvent` union, `LiveRunParams`, `LiveSimulationState`, `LiveTrajectoryStep`).
- [`frontend/src/services/api.ts`](../frontend/src/services/api.ts) — Central API client targeting the 7 real FastAPI routes (`GET /health`, `GET /capabilities`, `POST /analyze`, `POST /simulate`, `GET /simulation/{id}/status`, `GET /simulation/{id}/result`, `WS /ws/simulation/{id}`), automatic `http→ws` / `https→wss` derivation, structured `422`/HTTP/network/timeout error parsing, **zero mock imports**.
- [`frontend/src/services/liveSimulationClient.ts`](../frontend/src/services/liveSimulationClient.ts) — Dedicated zero-mock live simulation controller:
  - Duplicate-submission guard (`submitInFlight`).
  - Status polling for authoritative backend `progress_pct` and job status (never invents intermediate percentages).
  - WebSocket streaming with monotonic `seq` deduplication, bounded reconnects while non-terminal, cleanup on unmount/reset.
  - Applies `initial_state` and sparse `grid_delta` tuples onto `Uint8Array(4096)`.
  - Tracks real `unit_move` and `unit_status` transitions and movement history.
  - Verifies reconstructed WS final grid matches `GET /simulation/{id}/result` (`gridMatchesResult`).
  - Supports honest post-run replay tracking (`eventsReplayedAfterCompletion / eventsReceived`).
  - Supports real side-by-side 3-strategy comparisons (`no_intervention`, `conventional_nearest`, target predictive strategy).
- [`frontend/src/services/liveDatasetService.ts`](../frontend/src/services/liveDatasetService.ts) — Dedicated zero-mock adapter for `POST /analyze` returning dynamic inferred schema columns (no hardcoded 15-column assumption).
- [`frontend/src/services/simulationService.ts`](../frontend/src/services/simulationService.ts) & [`frontend/src/services/datasetService.ts`](../frontend/src/services/datasetService.ts) — Stripped live-mode coupling so demo fixtures stay isolated for Demo Mode only.

### Components & 6 Dashboard Pages
- [`frontend/src/components/BackendSettingsModal.tsx`](../frontend/src/components/BackendSettingsModal.tsx) — Switch cleanly between Demo Mode and Live Mode, configure HTTP/WS URLs, inspect live `/health` component statuses (`simulator`, `intelligence`, `ml_model`, `validated_on_real_wildfires`).
- [`frontend/src/components/BackendUnavailableState.tsx`](../frontend/src/components/BackendUnavailableState.tsx) & [`frontend/src/components/backendLabels.ts`](../frontend/src/components/backendLabels.ts) — Explicit `LIVE MODE · MOCK DATA DISABLED` error state.
- [`frontend/src/components/DatasetUploadPanel.tsx`](../frontend/src/components/DatasetUploadPanel.tsx) — Removed call to unimplemented backend upload endpoint; keeps client-side CSV/JSON preview clearly labelled.
- [`frontend/src/components/FireGrid.tsx`](../frontend/src/components/FireGrid.tsx), [`frontend/src/components/EnvironmentPanel.tsx`](../frontend/src/components/EnvironmentPanel.tsx), [`frontend/src/components/PredictionPanel.tsx`](../frontend/src/components/PredictionPanel.tsx) — Gracefully handle live runs where per-cell terrain/weather scalars are server-side only (no fabricated values).
- [`frontend/src/App.tsx`](../frontend/src/App.tsx) — Strict `dataMode` separation (`demo` vs `live`), `liveCtrlRef` cleanup on unmount, automatic `/health` + `/capabilities` checks in live mode, automatic `/analyze` on opening Dataset Explorer in live mode.
- [`frontend/src/pages/Overview.tsx`](../frontend/src/pages/Overview.tsx) — Live backend health, job status, timestep, affected area, burned/contained counts, available/active units, WS event feed, ML/validation honesty status.
- [`frontend/src/pages/LiveSimulation.tsx`](../frontend/src/pages/LiveSimulation.tsx) — Real controls wired to `POST /simulate` (strategy dropdown from `/capabilities`, ignition row/col or click-on-grid, steps, seed, duplicate-submit guard), WS trajectory scrubber, visible error banner for failed jobs, completion verification banner (`WS == /result grid match`), physics-only notice.
- [`frontend/src/pages/PredictionRisk.tsx`](../frontend/src/pages/PredictionRisk.tsx) — Displays real physics-based `front_prediction` cells (`p_physics`); explicitly marks `p_ml = null` as **Unavailable** (never shows fake ML probabilities).
- [`frontend/src/pages/FirefightingUnits.tsx`](../frontend/src/pages/FirefightingUnits.tsx) — Real unit coordinates, statuses, assigned targets/roles, remaining capacity, cooldown, cells suppressed, travel distance, and movement history.
- [`frontend/src/pages/PerformanceAnalysis.tsx`](../frontend/src/pages/PerformanceAnalysis.tsx) — Real completed run metrics, per-unit statistics, WS affected-area curves, and button to execute a real 3-strategy comparison via `POST /simulate`.
- [`frontend/src/pages/DatasetExplorer.tsx`](../frontend/src/pages/DatasetExplorer.tsx) — Live `POST /analyze` form for approved server datasets (`synthetic/environment.csv`, `synthetic/fire_training.csv`, or custom relative ref) rendering dynamic columns and ambiguity warnings, plus local CSV/JSON preview.

---

## 2. Contract Mapping

| Frontend Action | Backend Route | Method |
|---|---|---|
| Connection health & ML status | `/health` | `GET` |
| Strategies & implemented endpoint discovery | `/capabilities` | `GET` |
| Dynamic dataset schema & intelligence analysis | `/analyze` | `POST` |
| Start isolated wildfire/multi-agent simulation | `/simulate` | `POST` (`202`) |
| Poll authoritative step progress & status | `/simulation/{id}/status` | `GET` |
| Retrieve final grid & metrics | `/simulation/{id}/result` | `GET` |
| Replay initial state, sparse deltas, front, unit events | `/ws/simulation/{id}` | `WS` |

---

## 3. Verification Results

### A. Static & Build Checks
- **Mock-isolation scan** (`Select-String` across `api.ts`, `liveSimulationClient.ts`, `liveDatasetService.ts`): **PASS** — zero `mock*` imports (only doc-comment references).
- **Dependency installation** (`npm --prefix frontend install --legacy-peer-deps` + `react-is@^19.0.0`): **PASS** — 221 packages audited, 0 vulnerabilities.
  - Note: Initial `npm install` hit an upstream peer conflict between `vite@8.4.4` (`peerOptional esbuild@"^0.27.0 || ^0.28.0"`) and `frontend/package.json` (`esbuild@"^0.25.0"`), plus `recharts` required `react-is`. Resolved cleanly with `--legacy-peer-deps` and adding `react-is`.
- **TypeScript check** (`npm --prefix frontend run lint` → `tsc --noEmit`): **PASS** — exit code `0`, 0 errors.
- **Production build** (`npm --prefix frontend run build` → `vite build`): **PASS** — built in `1.82s` (`dist/assets/index-hj_JNb2r.js 903.88 kB`).

### B. Backend Automated Test Suite
Command: `.\.venv\Scripts\python.exe -m unittest discover -s backend/tests -v`
- Result: **`Ran 82 tests in 13.424s — OK`** (zero regressions after adding CORS middleware).
- Streaming measurement reported by E2E test: `total_events=39 deltas=15 arrived_while_running=1 arrived_after_completed=38 span_ms=125.00` (honestly labelled as post-run trajectory replay in UI).

### C. Live HTTP / CORS / WebSocket Integration Check
Executed against live `uvicorn backend.api.app:app` (`http://127.0.0.1:8000`) and live Vite dev server (`http://localhost:3000`):

- **Vite server:** `HTTP 200`, `has_title = True`
- **CORS preflight** (`OPTIONS /simulate`, `Origin: http://localhost:3000`): `HTTP 200`, `access-control-allow-origin: http://localhost:3000`
- **`GET /health`:** `HTTP 200`, `status = ok`, `simulator = ready_offline`, `ml_model = synthetic_artifact_present`, `validated_on_real_wildfires = False`
- **`GET /capabilities`:** `HTTP 200`, `7` implemented endpoints, `8` strategies (`no_intervention`, `conventional_nearest`, `predictive_interception`, `v2`, `v2_1`, `v2_2`, `v2_3`, `v2_4`)
- **`POST /analyze`** (`synthetic/environment.csv`): `HTTP 200`, `4096` records, `15` columns, `11` inferred canonical mappings, `primary_task = fire_spread_forecasting`
- **3-Strategy Live Runs** (`seed=42`, `ignition=[26, 24]`, `num_steps=18`, 3 units):

| Strategy | Simulation ID | Affected (ha) | Burning | Burned | Contained | Suppressed | Travel (m) | Reassign. | WS Events | Moves | Status Changes | `WS == /result` | `p_ml` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `no_intervention` | `sim_93425a2a6ff2` | 95.0 | 30 | 65 | 0 | 0 | 0.0 | 0 | 38 | 0 | 0 | `True` | `None` |
| `conventional_nearest` | `sim_ab7c7d971279` | 1.0 | 0 | 1 | 14 | 14 | 2882.84 | 0 | 53 | 15 | 11 | `True` | `None` |
| `predictive_interception_v2_3` | `sim_f4a305b0cdb1` | 0.0 | 0 | 0 | 3 | 3 | 941.42 | 0 | 43 | 5 | 7 | `True` | `None` |

- **Failed Simulation Error** (`ignition=[0, 21]`, verified `fuel_type == 0`):
  - `status = failed`, `err_code = SIMULATION_INPUT_ERROR`, `ws_err = SIMULATION_INPUT_ERROR`
  - Message: `Ignition point (0, 21) is on a non-burnable cell (fuel_type=0)`

---

## 4. Verification Checklist (8 Required Checks)

| # | Check | Status | Evidence |
|---|---|---|---|
| 1 | Frontend connects to backend | **PASS (API/CORS)** / **PENDING (Browser UI)** | Vite serves `200`, CORS preflight returns `ACAO: http://localhost:3000`, `/health` & `/capabilities` return `200`. |
| 2 | Simulation can be started from UI | **PASS (Contract)** / **PENDING (Browser UI)** | `LiveSimulation.tsx` calls `POST /simulate` with duplicate-submit guard; live `POST /simulate` verified `202`. |
| 3 | Grid updates correctly | **PASS (WS Delta)** / **PENDING (Browser UI)** | Sparse `grid_delta` reconstruction matches `/result` `final_grid_state` identically (`True` for all 3 strategies). |
| 4 | Firefighting units move correctly | **PASS (WS Events)** / **PENDING (Browser UI)** | `conventional_nearest` emitted `15` moves / `11` status changes; `v2_3` emitted `5` moves / `7` status changes. |
| 5 | Completed results match backend results | **PASS** | `ws_eq_result = True` across all 3 runs; UI checks `gridMatchesResult` and displays it in completion banner. |
| 6 | Failed simulation displays an error | **PASS (Contract)** / **PENDING (Browser UI)** | Non-burnable `[0, 21]` produces `SIMULATION_INPUT_ERROR` via both `/status` and `WS`; UI renders visible error banner. |
| 7 | Demo mode still works independently | **PASS (Build/Isolation)** / **PENDING (Browser UI)** | Demo fixtures preserved in `simulationService.ts` & `datasetService.ts`; isolated behind `dataMode === 'demo'`. |
| 8 | Live mode never silently uses mock data | **PASS** | Zero `mock*` imports in `api.ts`, `liveSimulationClient.ts`, `liveDatasetService.ts`; disconnected state renders `BackendUnavailableState`. |

---

## 5. Screenshots Status & Next Step

The `browser` subagent could **not** connect to Chrome because remote debugging is not enabled:
> `Could not find DevToolsActivePort for chrome at %LOCALAPPDATA%\Google\Chrome\User Data\DevToolsActivePort (ENOENT)`

**No screenshots were fabricated or substituted.** Both servers remain running:
- FastAPI backend: `http://127.0.0.1:8000`
- Vite frontend: `http://localhost:3000`

To capture real live screenshots and complete the interactive browser walkthrough:
1. Open Google Chrome and navigate to `chrome://inspect/#remote-debugging`.
2. Enable remote debugging and allow the connection prompt.
3. Ask to re-run the browser verification and screenshot capture pass.

---

## 6. Known Limitations (Honestly Reported)

- **Post-run trajectory replay:** `WS /ws/simulation/{id}` currently replays events from a bounded per-job buffer after simulation completion (`arrived_after_completed=38/39` in the backend E2E measurement). The UI explicitly labels this as post-run replay rather than mid-step live streaming.
- **ML inference unavailable in live simulation:** Although a synthetic baseline artifact exists on disk (`models/fire_spread_baseline_selected.joblib`, `is_synthetic=true`, `validated_on_real_wildfires=false`), `POST /simulate` and `WS` operate in `physics_only` mode with `p_ml = null`.
- **Synthetic approximation disclaimer:** All terrain/fuel parameters and spread probabilities are synthetic approximations and are **not** validated on real-world wildfires.
- **Dataset Explorer live rows:** `POST /analyze` returns dynamic schema metadata, quality findings, ambiguity warnings, and recommendations — not raw paginated preview rows. Client-side CSV/JSON upload preview remains available for inspecting arbitrary local files.
