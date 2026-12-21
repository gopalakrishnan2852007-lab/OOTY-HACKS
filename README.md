# FIRELINE AI

> **OOTY HACKS 2026** — Advisory wildfire intelligence, cellular-automata simulation, multi-agent containment coordination, and live command-centre platform.

[![Backend Tests](https://img.shields.io/badge/backend%20tests-89%2F89%20passing-10b981)](#testing)
[![Browser Verification](https://img.shields.io/badge/chrome%20e2e-12%2F12%20passing-38bdf8)](#testing)
[![Validation Status](https://img.shields.io/badge/real%20wildfire%20validation-not%20performed-eab308)](#known-limitations)

> **Important Advisory & Synthetic-Data Disclaimer:** FIRELINE AI is a **decision-support prototype** built on **synthetic data and explicit cellular-automata approximations**. It has **NOT** been validated against real-world wildfires and does **NOT** execute autonomous physical firefighting actions.

---

## Project Overview & Problem Statement

Wildfire response teams and incident analysts frequently receive **heterogeneous, unfamiliar datasets** (differing column names, missing values, ambiguous targets, or unverified units) and must rapidly move from raw tabular inputs to spatial fire-spread understanding, containment planning, and resource deployment.

**FIRELINE AI** addresses this by uniting:
1. **An autonomous 10-stage dataset intelligence pipeline** that ingests, profiles, infers schemas (preserving ambiguities instead of guessing), identifies supported tasks, selects methods, and produces advisory risk and team-allocation reports.
2. **A deterministic `64 × 64` cellular-automata wildfire simulator** (`100 m` cells, `10 min` timesteps) driven by wind, slope, vegetation density, fuel class, and fuel moisture.
3. **A multi-agent firefighting coordination engine** supporting conventional nearest-fire dispatch and six iterative predictive-interception strategies (`V1`–`V2.4`).
4. **A FastAPI + WebSocket backend** serving isolated background simulation jobs, trajectory replay streams, and dynamic dataset analysis.
5. **A React 19 + TypeScript + Vite 8 command-centre dashboard** with strict separation between **Live Mode** (real backend, zero silent mock fallback) and **Demo Mode** (offline pre-authored fixtures).
6. **A controlled ML baseline pipeline and fail-safe inference sidecar** trained via 12-fold Leave-One-Scenario-Out cross-validation on synthetic data, keeping `p_physics`, `p_ml`, and `p_combined` strictly independent.

See [docs/problem-statement.md](docs/problem-statement.md) for full problem framing and target users.

---

## Architecture

```mermaid
flowchart LR
    UI["React 19 Command Centre (frontend/)"] -->|"REST (JSON)"| API["FastAPI Backend (backend/api/app.py)"]
    UI <-->|"WS /ws/simulation/{id}"| API
    API --> Intel["Autonomous Intelligence (backend/intelligence/)"]
    API --> Jobs["SimulationManager (Background ThreadPool)"]
    Jobs --> Sim["FireSimulator (64x64 CA, 100m, 10m)"]
    Jobs --> MA["MultiAgentCoordinator (CONV + V1-V2.4)"]
    Sim -->|"p_physics + neighbor features"| ML["Safe ML Sidecar (backend/ml/inference.py)"]
    Data["data/synthetic/ (CSV, NPZ, JSON)"] --> Intel
    Data --> Jobs
    Models["models/fire_spread_baseline_selected.joblib"] -.->|"lazy load (WDAC fail-soft)"| ML
```

Full architectural details, module boundaries, and data flows are documented in [docs/solution-architecture.md](docs/solution-architecture.md).

---

## Key Features

### Implemented & Verified
- **Autonomous Data Intelligence (`backend/intelligence/`):** Supports CSV, JSON, JSONL, GeoJSON, and guarded Excel; infers canonical schemas with confidence scores and ambiguity warnings; identifies supported tasks; selects non-leaking analytical strategies; generates JSON and Markdown reports.
- **Wildfire CA Simulator (`backend/simulation/fire_simulator.py`):** `64 × 64` grid, `100 m` resolution, `10 min` timestep, states `0=unburned`, `1=burning`, `2=burned`, `3=contained`, spatially correlated terrain/fuel generation, deterministic random seeds, and non-burnable cell (`fuel_type == 0`) masking.
- **Multi-Agent Firefighting Engine (`backend/simulation/multi_agent.py`):** Units with movement speed, suppression capacity, operating range, cooldown, base return, and no-teleport bounds. Strategies: `no_intervention`, `conventional_nearest`, `predictive_interception`, `v2`, `v2_1`, `v2_2`, `v2_3`, `v2_4`.
- **FastAPI REST & WebSocket API (`backend/api/`):** `GET /health`, `GET /capabilities`, `POST /analyze`, `POST /simulate`, `GET /simulation/{id}/status`, `GET /simulation/{id}/result`, and `WS /ws/simulation/{id}` with path-traversal protection and CORS configuration.
- **6-Page Interactive Dashboard (`frontend/`):** Overview, Live Simulation, Prediction & Risk, Firefighting Units, Performance Analysis (real 3-strategy comparisons), and Dataset Explorer (dynamic schemas via `POST /analyze` + local CSV/JSON preview).
- **ML Baselines & Fail-Safe Sidecar (`backend/simulation/train_baselines.py`, `backend/ml/inference.py`):** 12-fold LOGO CV across 8 pipelines + always-negative baseline; lazy loading; zero eager `sklearn`/`joblib` imports; strict 16-feature validation; deterministic masking outside the classifier.

### Planned / Not Yet Implemented
- **`POST /predict`** standalone ML sidecar endpoint (currently planned; returns `404`).
- **Live mid-step WebSocket streaming** (currently post-run trajectory replay from a bounded `512`-event buffer).
- **Pure-NumPy portable JSON tree export** (`models/fire_spread_baseline_export.json` & `backend/ml/numpy_inference.py` — deferred until run on an approved host where `sklearn` DLLs are permitted).
- **Probability blending (`p_combined`)** (intentionally disabled; raises `NotImplementedError`).
- **Backend multipart dataset upload** (Dataset Explorer supports client-side browser preview only).

---

## Technology Stack

| Layer | Technology |
| --- | --- |
| **Backend API** | Python `3.12`, FastAPI, Uvicorn, Pydantic v2, WebSockets |
| **Simulation & Data** | NumPy, Pandas, `python-dateutil` |
| **ML Pipeline** | scikit-learn, joblib (lazy-loaded; baseline trained on synthetic data) |
| **Frontend** | React `19`, TypeScript, Vite `8`, Tailwind CSS v4, Recharts, Lucide Icons |
| **Testing** | Python `unittest` (`89` backend tests), `tsc --noEmit`, `vite build`, Chrome CDP verification |
| **Storage** | Offline local CSV / NPZ / JSON / Joblib artifacts (no external database required) |

---

## Installation & Setup

### Prerequisites
- Python `3.12` (virtual environment expected at `.venv/`)
- Node.js + npm

### 1. Clone the repository
```powershell
git clone https://github.com/gopalakrishnan2852007-lab/OOTY-HACKS.git
cd OOTY-HACKS
```

### 2. Backend setup
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r backend/requirements.txt
```
See [backend/README.md](backend/README.md) for offline CLI pipeline commands and module details.

### 3. Frontend setup
```powershell
npm --prefix frontend install --legacy-peer-deps
Copy-Item frontend/.env.example frontend/.env.local
```
> Note: `--legacy-peer-deps` is currently required because `vite@8.4.4` declares an optional peer on `esbuild@^0.27.0 || ^0.28.0` while `frontend/package.json` pins `esbuild@^0.25.0`. See [frontend/README.md](frontend/README.md) for environment options.

---

## Running Backend & Frontend

Start both services in separate terminals from the repository root:

**Backend (FastAPI on `http://127.0.0.1:8000`):**
```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.api.app:app --host 127.0.0.1 --port 8000
```

**Frontend (Vite dev server on `http://localhost:3000`):**
```powershell
npm --prefix frontend run dev
```

Open `http://localhost:3000` in your browser. Click the top-right status indicator to toggle between **Demo Mode** (local offline fixtures) and **Live Mode** (FastAPI backend at `http://localhost:8000`).

---

## Testing

**Backend regression suite (`89 / 89` passing in `13.823s`):**
```powershell
.\.venv\Scripts\python.exe -m unittest discover -s backend/tests -v
```
Includes: `test_agent_end_to_end` (5), `test_api_phase1` (7), `test_api_phase2` (7), `test_api_phase3` (7), `test_intelligence` (15), `test_ml_inference` (7), and `test_multi_agent` (41).

**Frontend typecheck & production build:**
```powershell
npm --prefix frontend run lint
npm --prefix frontend run build
```

**Verified interactive browser test:** `12 / 12` checks passed in Chrome `159.0.8154.108` (`0` unexpected console errors, `0` unexpected network failures). See [reports/browser_verification_report.md](reports/browser_verification_report.md) and [reports/screenshots/](reports/screenshots/).

---

## Dataset & Model Information

| Artifact | Details |
| --- | --- |
| `data/synthetic/environment.csv` | `4,096 × 15` (`64 × 64` grid, `100 m` cells, `199` non-burnable `fuel_type == 0` cells) |
| `data/synthetic/fire_training.csv` | `30,965 × 28` (`13,507` active-frontier rows → `13,389` burnable + `118` masked non-burnable) |
| `data/synthetic/scenarios/` | `12` reproducible synthetic scenarios (`.npz`, `_metadata.json`, `_summary.csv`, `scenarios_index.csv`) |
| `models/fire_spread_baseline_selected.joblib` | Selected `gb_regularized` pipeline (`is_synthetic=true`, `validated_on_real_wildfires=false`) |
| `models/fire_spread_baseline_metadata.json` | Exact 16-feature contract, excluded forbidden columns, 12 LOGO folds, and OOF metrics |

**Selected baseline (`gb_regularized`, 12-fold LOGO CV, burnable frontier `n = 13,389`):** `Brier = 0.1463`, `PR-AUC = 0.7376`, `ROC-AUC = 0.8327`, `ECE = 0.0191`, `Precision = 0.7389`, `Recall = 0.5328`, `F1 = 0.6192` (vs always-negative baseline `Brier = 0.3186`, `PR-AUC = 0.3186`). Full details in [reports/ml_baseline_training_report.md](reports/ml_baseline_training_report.md) and [docs/research.md](docs/research.md).

---

## Known Limitations

1. **No real-world wildfire validation:** All datasets, spread rules, and ML metrics are synthetic approximations — they must **not** be presented as validated real-world wildfire accuracy.
2. **Windows Application Control (WDAC) ML DLL block:** In the current Windows `.venv`, `joblib.load()` fails with `ImportError: DLL load failed while importing _csr_polynomial_expansion`. `backend/ml/inference.py` fails soft cleanly (`available=False`, `p_ml=None`), so physics simulation, multi-agent coordination, and the API remain fully operational in `physics_only` mode.
3. **WebSocket post-run trajectory replay:** `WS /ws/simulation/{id}` replays events from a bounded `512`-event per-job buffer rather than pushing mid-step during execution (backend E2E test measured `1` event while running and `38` after completion out of `39` total).
4. **Live simulation is physics-only (`p_ml = null`):** ML inference is not wired into `POST /simulate` or WebSocket streaming yet; blending (`p_combined`) is disabled by default.
5. **Advisory decision-support only:** Does not integrate live satellite/weather feeds, road networks, or autonomous physical control.

---

## Repository Structure

```text
OOTY-HACKS/
├── backend/
│   ├── api/            # FastAPI REST routes, schemas, SimulationManager, WS event builder
│   ├── data/           # Synthetic generator, StandardizedEnvironment adapter, profiler, schema mapping
│   ├── intelligence/   # 10-stage autonomous ingestion, inference, task ID, decision, reporting engine
│   ├── ml/             # Fail-safe lazy ML inference sidecar (zero eager sklearn imports)
│   ├── simulation/     # 64x64 FireSimulator, MultiAgentCoordinator (CONV + V1-V2.4), metrics, trainers
│   ├── tests/          # 89 automated unit, API, WebSocket, intelligence, ML, and E2E tests
│   ├── run_pipeline.py # Offline synthetic data & verification CLI
│   └── requirements.txt
├── frontend/           # React 19 + TypeScript + Vite 8 6-page command centre (.env.example, src/)
├── data/synthetic/     # environment.csv, fire_training.csv, and 12 reproducible scenarios
├── models/             # Selected synthetic baseline artifact and JSON metadata
├── reports/            # API, ML, diagnostics, integration, browser verification, and 12 screenshots
├── docs/               # Problem statement, architecture, API contract, and research summary
├── assets/             # Shared non-code media & visual evidence index
├── CONTRIBUTING.md     # Collaboration and Git workflow guidelines
└── README.md           # Project overview (this file)
```

---

## Contributing & Development

Built for **OOTY HACKS 2026** (solo-developed release on branch `backend`, commit `971dadf`). See [CONTRIBUTING.md](CONTRIBUTING.md) for commit conventions and repository rules.
