# Frontend — FIRELINE AI Command Centre

React `19` + TypeScript + Vite `8` dashboard connected to the FastAPI backend (`backend/api/app.py`) via REST and WebSocket.

## Features & Pages

| Page | File | Live Mode Data Source |
| --- | --- | --- |
| **Overview** | `src/pages/Overview.tsx` | `GET /health`, `GET /capabilities`, active simulation state, WS events |
| **Live Simulation** | `src/pages/LiveSimulation.tsx` | `POST /simulate`, `GET /simulation/{id}/status`, `WS /ws/simulation/{id}`, `GET /simulation/{id}/result` |
| **Prediction & Risk** | `src/pages/PredictionRisk.tsx` | `front_prediction` WS events (`probability_mode = physics_only`, `p_ml = null` marked **Unavailable**) |
| **Firefighting Units** | `src/pages/FirefightingUnits.tsx` | `unit_move` / `unit_status` WS events and final `unit_statistics` |
| **Performance Analysis** | `src/pages/PerformanceAnalysis.tsx` | Real 3-strategy comparisons (`no_intervention`, `conventional_nearest`, target predictive strategy) |
| **Dataset Explorer** | `src/pages/DatasetExplorer.tsx` | `POST /analyze` dynamic schema inference + client-side `.csv`/`.json` preview upload |

## Setup Instructions

- **Prerequisites:** Node.js and npm.
- **Install dependencies:**
  ```powershell
  npm --prefix frontend install --legacy-peer-deps
  ```
  *(`--legacy-peer-deps` handles the peer mismatch between `vite@8.4.4` and `esbuild@^0.25.0`. `react-is@^19.0.0` is included for `recharts`.)*
- **Environment variables:** Copy `.env.example` to `.env.local` (never commit `.env.local`):
  ```env
  VITE_DATA_MODE=live
  VITE_API_BASE_URL=http://localhost:8000
  VITE_WS_BASE_URL=
  VITE_DEFAULT_ENVIRONMENT_REF=synthetic/environment.csv
  VITE_DEFAULT_DATASET_REF=synthetic/environment.csv
  ```
  - `VITE_WS_BASE_URL` is optional; if blank, it is derived automatically from `VITE_API_BASE_URL` (`http→ws`, `https→wss`).
- **Start development server (`http://localhost:3000`):**
  ```powershell
  npm --prefix frontend run dev
  ```
- **Typecheck & production build:**
  ```powershell
  npm --prefix frontend run lint
  npm --prefix frontend run build
  ```

## Demo Mode vs Live Mode Isolation

- **Live Mode** (`src/services/api.ts`, `src/services/liveSimulationClient.ts`, `src/services/liveDatasetService.ts`) has **zero mock imports** and **never silently falls back to demo data**. When the backend is unreachable, every page displays `LIVE MODE · MOCK DATA DISABLED` with explicit error details.
- **Demo Mode** (`src/services/simulationService.ts`, `src/services/datasetService.ts`, `src/data/mock*.ts`) uses pre-authored local `64 × 64` fixtures so UI evaluation works independently when the backend is offline.
- Switch modes or override HTTP/WS URLs at runtime via the **Connection Settings** button in the top-right header (`src/components/BackendSettingsModal.tsx`).

## Integration & Contract Notes

- **API contract:** See [../docs/api-contract.md](../docs/api-contract.md) for the exact 7 implemented REST/WebSocket routes and envelope schemas.
- **CORS:** FastAPI allows `http://localhost:3000`, `http://127.0.0.1:3000`, `http://localhost:5173`, and `http://127.0.0.1:5173` by default (override via `FIRELINE_CORS_ORIGINS`).
- **Lockfile note:** `package-lock.json` is the authoritative npm lockfile. Any local `bun.lock` is excluded from Git via `frontend/.gitignore`.
- **Verification:** `tsc --noEmit` (`0` errors), `vite build` (`2.47s`), and Chrome `159` CDP verification passed `12 / 12` checks with `0` unexpected console/network errors ([../reports/browser_verification_report.md](../reports/browser_verification_report.md)).
