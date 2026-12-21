# FIRELINE AI — Interactive Browser Verification Report

**Date:** 2026-12-21  
**Browser:** Google Chrome `159.0.8154.108` via user-provided CDP endpoint (`http://127.0.0.1:9222`)  
**Viewport:** `1440 × 900` desktop  
**Frontend URL:** `http://localhost:3000`  
**Backend URL:** `http://127.0.0.1:8000`  
**Verdict:** **12 / 12 PASS** (zero unexpected console errors, zero unexpected network failures across 128 monitored requests)

---

## 1. Execution Method

Because the `chrome_devtools` MCP wrapper expects `%LOCALAPPDATA%\Google\Chrome\User Data\DevToolsActivePort` and does not accept a custom endpoint flag, interactive verification ran directly against the user-confirmed Chrome DevTools Protocol endpoint `http://127.0.0.1:9222` using Python `websockets` (zero modifications to host/Chrome state, zero new packages installed). All 12 screenshots were captured directly from Chrome via `Page.captureScreenshot` and visually inspected.

---

## 2. 12-Point Verification Results

| # | Check | Status | Exact Observed Evidence |
|---|---|---|---|
| 1 | Navigation between all 6 pages | **PASS** | All 6 sidebar routes (`Overview`, `Live Simulation`, `Prediction & Risk`, `Firefighting Units`, `Performance Analysis`, `Dataset Explorer`) navigated and rendered cleanly. |
| 2 | Backend connection & health indicators | **PASS** | Connection Settings modal (`01_connection_settings_live.png`): `Connection: connected`, `7 / 7 endpoints integrated`, `Simulator: ready_offline`, `Intelligence: ready`, `ML artifact: synthetic_artifact_present`, `Real-world validated: false`. Live Overview shows `Status: Connected · FastAPI Backend (IDLE)` (`02_overview_live_idle.png`). |
| 3 | Live simulation submission | **PASS** | Strategy dropdown populated dynamically from `/capabilities` with all 8 real strategies (`no_intervention`, `conventional_nearest`, `predictive_interception`, `v2`, `v2_1`, `v2_2`, `v2_3`, `v2_4`). Duplicate-submit guard verified: button entered `Running...` disabled state immediately after submit (`btn_disabled_mid_run_observed: true`). |
| 4 | Actual `64×64` grid rendering | **PASS** | Canvas rendered `735×600` (`aria-label="64 by 64 wildfire grid canvas showing 4096 cells"`). Trajectory slider scrubbed `Step 18 / 18` → `Step 0 / 18` → `Step 18 / 18` cleanly (`scrub_ok: true`). |
| 5 | WebSocket event handling & grid reconstruction | **PASS** | `predictive_interception_v2_3` (`sim_aeb5a6897261`): `Affected: 0 ha`, `Contained: 3`, `Suppressed: 3`, `Events: 43`, **`WS == /result grid match: true`**. `conventional_nearest` (`sim_477950ef6c93`): `Affected: 1 ha`, `Contained: 14`, `Suppressed: 14`, `Events: 53`, **`WS == /result grid match: true`**. |
| 6 | Firefighting unit movement & status updates | **PASS** | On `05_firefighting_units_live.png` (after `conventional_nearest`): `U1` (`[24, 20]`, `Suppressed: 5 · CD: 0`, `0.8 km`, trail `T+00:00 [24,20]` → `[24,22]` → `[24,24]` → `[24,22]` → `[24,20]`), `U2` (`[28, 28]`, `Suppressed: 5`, `1.1 km`), `U3` (`[24, 24]`, `Suppressed: 4`, `20%` capacity remaining, `1.0 km`). |
| 7 | Prediction & risk labels | **PASS** | On `06_prediction_risk_live.png`: amber banner clearly states `Physics-Based Fire-Front Probabilities Only — ML Unavailable in Live Simulation`, `Mode: physics_only · Synthetic: true`, `p_ml = null`, zero fake ML probabilities rendered. |
| 8 | Performance metrics | **PASS** | Clicked **Run 3-Strategy Comparison** (`seed=42`, `ignition=[26,24]`, `18` steps). Full curve climbs to `95 ha` at `T+03:00` (`07_performance_analysis_live.png`). Exact table rows: see Section 3. |
| 9 | Dataset exploration & upload | **PASS** | Dynamically analyzed two different schemas via `POST /analyze`: `synthetic/environment.csv` (`4,096` rows, **`15`** cols, `11` mapped/inferred, `fire_spread_forecasting`) and `synthetic/fire_training.csv` (`30,965` rows, **`28`** cols, `15` mapped/inferred, `4` ambiguity warnings including `multiple_competing_columns`, `3 ambiguous schema mapping(s) detected`). Client-side `.csv/.json` upload panel present and clearly notes backend upload is unimplemented. |
| 10 | Backend disconnection & error handling | **PASS** | Non-burnable ignition `[0, 21]` (`09_simulation_error_banner.png`) displayed red error banner + WS event log: `Ignition point (0, 21) is on a non-burnable cell (fuel_type=0)`. Unreachable backend `http://127.0.0.1:9999` (`10_backend_disconnected.png`) displayed `LIVE MODE · MOCK DATA DISABLED` + `NETWORK_ERROR` on `GET /health` with **zero mock fallback**. Restored to `http://localhost:8000` (`ready_offline`). |
| 11 | Demo mode independent of live mode | **PASS** | Clean `localStorage` load opened in Demo Mode (`11_demo_mode_overview.png`): `Status: Demo · Offline Local Fixtures`, demo 64×64 canvas, demo Performance chart, and demo Dataset Explorer preview table all worked without touching the live backend. |
| 12 | Browser console errors & failed network requests | **PASS** | **`0` unexpected console errors** and **`0` unexpected network failures** across `128` local requests. Only the 4 intentional `ERR_CONNECTION_REFUSED` requests to `http://127.0.0.1:9999` during Check 10b occurred. |

---

## 3. Live 3-Strategy Comparison Table (Observed in Browser UI)

`seed=42`, `ignition=[26, 24]`, `num_steps=18`, 3 units (`U1`, `U2`, `U3`):

| Strategy | Affected (ha) | Burning | Burned | Contained | Suppressed | Cont. Time | Travel (m) | Reassign. | Zero-Act |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `predictive_interception_v2_3` | 0.00 | 0 | 0 | 3 | 3 | 20 min | 941 | 0 | 16 |
| `conventional_nearest` | 1.00 | 0 | 1 | 14 | 14 | 50 min | 2883 | 0 | 13 |
| `no_intervention` | 95.00 | 30 | 65 | 0 | 0 | Not contained | 0 | 0 | 18 |

Per-unit statistics (`conventional_nearest`):
- `U1`: final `[24, 20]`, `AVAILABLE`, `5` suppressed, `5 / 5` cap, `800 m`
- `U2`: final `[28, 28]`, `AVAILABLE`, `5` suppressed, `5 / 5` cap, `1083 m`
- `U3`: final `[24, 24]`, `AVAILABLE`, `4` suppressed, `1 / 5` cap, `1000 m`

---

## 4. Defects Found on Pass 1 & Fixed Before Final Pass 2

Visual inspection of the first Chrome verification pass identified **4 minor defects**, all fixed immediately without touching any simulation or strategy algorithms:

1. **`favicon.ico` 404 (caused 2 unexpected console/network errors on Pass 1):** Added inline flame SVG `<link rel="icon">` to [`frontend/index.html`](../frontend/index.html). Pass 2 confirmed **`0` unexpected console/network errors**.
2. **Literal markdown backticks in UI prose:** Cleaned raw backticks in [`Overview.tsx`](../frontend/src/pages/Overview.tsx), [`PredictionRisk.tsx`](../frontend/src/pages/PredictionRisk.tsx), [`PerformanceAnalysis.tsx`](../frontend/src/pages/PerformanceAnalysis.tsx), and [`DatasetExplorer.tsx`](../frontend/src/pages/DatasetExplorer.tsx).
3. **`MetricCard` text clipping on long strategy/dataset names:** Updated [`MetricCard.tsx`](../frontend/src/components/MetricCard.tsx) to size long non-numeric strings (`text-base break-words`) with a `title` tooltip so `conventional_nearest`, `synthetic/environment.csv`, and `synthetic/fire_training.csv` fit cleanly without clipping.
4. **Partial chart animation at capture time:** Set `isAnimationActive={false}` on live Recharts `<Line>` series in [`PerformanceAnalysis.tsx`](../frontend/src/pages/PerformanceAnalysis.tsx) so the `no_intervention` curve renders instantaneously all the way to `95 ha` at `T+03:00`.

Rebuild verification after polish fixes:
- `npm --prefix frontend run lint` (`tsc --noEmit`): **PASS** (`0` errors)
- `npm --prefix frontend run build` (`vite build`): **PASS** (`built in 2.47s`)
- Pass 2 CDP telemetry: [`reports/screenshots/verification_telemetry.json`](./screenshots/verification_telemetry.json)

---

## 5. Captured Screenshots

All 12 genuine Chrome PNG screenshots are saved in [`reports/screenshots/`](./screenshots/):

| File | Description |
|---|---|
| [`01_connection_settings_live.png`](./screenshots/01_connection_settings_live.png) | Live Mode Connection Settings modal showing `connected`, `ready_offline`, `ready`, `synthetic_artifact_present`, `Real-world validated: false`, `7/7 endpoints integrated`. |
| [`02_overview_live_idle.png`](./screenshots/02_overview_live_idle.png) | Live Overview connected and idle (no mock data shown). |
| [`03_live_simulation_completed.png`](./screenshots/03_live_simulation_completed.png) | Live Simulation completed (`predictive_interception_v2_3`, `0 ha`, `3` contained, `WS == /result grid match: true`, event log). |
| [`04_live_simulation_conventional.png`](./screenshots/04_live_simulation_conventional.png) | Live Simulation completed (`conventional_nearest`, `1 ha`, `14` contained/suppressed, unit trails visible). |
| [`05_firefighting_units_live.png`](./screenshots/05_firefighting_units_live.png) | Firefighting Units roster (`U1`, `U2`, `U3`), capacities, distances travelled, and movement history breadcrumbs. |
| [`06_prediction_risk_live.png`](./screenshots/06_prediction_risk_live.png) | Prediction & Risk page with physics-only warning and explicit `p_ml = null` / ML unavailable labeling. |
| [`07_performance_analysis_live.png`](./screenshots/07_performance_analysis_live.png) | Performance Analysis 3-strategy comparison chart (`0 ha`, `1 ha`, `95 ha` at `T+03:00`) and full strategy table. |
| [`08_dataset_explorer_env.png`](./screenshots/08_dataset_explorer_env.png) | Dataset Explorer live `POST /analyze` on `synthetic/environment.csv` (`4,096` rows, `15` cols, `11` mapped). |
| [`08b_dataset_explorer_training.png`](./screenshots/08b_dataset_explorer_training.png) | Dataset Explorer live `POST /analyze` on `synthetic/fire_training.csv` (`30,965` rows, `28` cols, `15` mapped, `4` ambiguity warnings). |
| [`09_simulation_error_banner.png`](./screenshots/09_simulation_error_banner.png) | Failed simulation on non-burnable cell `[0, 21]` showing red error banner and WS error log. |
| [`10_backend_disconnected.png`](./screenshots/10_backend_disconnected.png) | Unreachable backend (`127.0.0.1:9999`) showing `LIVE MODE · MOCK DATA DISABLED` and `NETWORK_ERROR`. |
| [`11_demo_mode_overview.png`](./screenshots/11_demo_mode_overview.png) | Demo Mode Overview operating independently with local offline fixtures. |

---

## 6. Known Limitations (Honestly Reported)

1. **Post-run trajectory replay (not mid-step live streaming):** Backend E2E testing previously measured `arrived_while_running=1`, `arrived_after_completed=38` out of `39` events. In the fast local UI poll (`250 ms`), all 43–53 WS events finished arriving before the first poll saw `completed`, so the UI counter showed `Replayed after done: 0/43` (honestly reflecting client poll timing). The Live Simulation notice explicitly informs users that events arrive via post-run trajectory replay.
2. **Error banner code label on WS failure:** On `09_simulation_error_banner.png`, the WebSocket event log shows the exact backend code `[SIMULATION_INPUT_ERROR]`, while the top red banner maps all `SIMULATION_*` errors to the frontend bucket `[SIMULATION_FAILED]`. Both display the exact backend message (`Ignition point (0, 21) is on a non-burnable cell (fuel_type=0)`).
3. **Physics-only live simulation (`p_ml = null`):** Although a synthetic baseline model artifact exists on disk (`models/fire_spread_baseline_selected.joblib`), live simulation and WebSocket streaming do not invoke ML inference yet.
4. **Synthetic approximation:** Terrain, fuel, weather, and fire spread physics are synthetic approximations and are **not** validated against real-world wildfires.
5. **Dataset Explorer live rows:** `POST /analyze` returns dynamic schema metadata, quality findings, ambiguity warnings, and recommendations — not raw paginated preview rows. Client-side CSV/JSON upload preview handles local file inspection.
6. **Frontend npm peer warning:** `npm install` used `--legacy-peer-deps` due to `vite@8.4.4` expecting `esbuild@^0.27.0 || ^0.28.0` while `frontend/package.json` pins `esbuild@^0.25.0`. `react-is@^19.0.0` was added for `recharts`.
