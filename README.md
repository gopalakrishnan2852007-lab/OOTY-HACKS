# FIRELINE AI — Autonomous Wildfire Prediction, Simulation & Containment Intelligence

> **OOTY HACKS 2026** — Advisory wildfire intelligence, cellular-automata simulation, partial-observability BLACKOUT forecasting, multi-agent containment coordination, and live command-centre platform.

> **Important Advisory & Synthetic-Data Disclaimer:** FIRELINE AI is a **decision-support prototype** built on **synthetic data and explicit cellular-automata approximations** (plus the OOTY HACKS BLACKOUT offline archive). It has **NOT** been validated against real-world wildfires and does **NOT** execute autonomous physical firefighting actions.

---

## Problem Statement & Proposed Solution

Wildfire analysts and response teams face two coupled operational challenges: (1) heterogeneous, incomplete, and delayed sensor feeds (`thermal_packets`, `weather_packets`, static terrain) with missing values and conflicting sources; and (2) allocating limited firefighting units across expanding fire fronts under travel, capacity, and cooldown constraints.

**FIRELINE AI** addresses this by uniting:
1. **Autonomous 10-Stage Dataset Intelligence (`backend/intelligence/`):** Ingests CSV/JSON/JSONL/GeoJSON/Excel, profiles columns, infers canonical schemas with ambiguity preservation, and generates advisory reports.
2. **Deterministic `64 × 64` Wildfire CA Simulator (`backend/simulation/fire_simulator.py`):** `100 m` resolution, `10 min` timesteps, driven by fuel class, vegetation density, moisture, wind, and slope.
3. **BLACKOUT Partial-Observability Engine (`backend/blackout/`):** Strict causal packet filtering (`available_step <= checkpoint_step`), sensor reliability weighting, hidden-state reconstruction, 30m/60m probabilistic spread forecasting (`persistence`, `physics_spread`, `historical_transition`, `hybrid_probabilistic`), and 6-unit containment optimization across `CAL01`, `BLIND01`, and `BLIND02`.
4. **Multi-Agent Coordination (`backend/simulation/multi_agent.py`):** Supports `no_intervention`, `conventional_nearest`, and iterative predictive strategies (`V1`–`V2.4`).
5. **FastAPI + WebSocket Backend & React 19 Command Centre (`backend/api/`, `frontend/`):** 7-page dashboard (Overview, Live Simulation, Prediction & Risk, Firefighting Units, Performance Analysis, Dataset Explorer with live `POST /datasets/upload`, and BLACKOUT Command Center) with strict Live Mode vs. Demo Mode isolation.

---

## System Architecture

```mermaid
flowchart LR
    UI["React 19 + Vite 8 Dashboard (frontend/)"] -->|"REST (JSON + Multipart)"| API["FastAPI Backend (backend/api/app.py)"]
    UI <-->|"WS /ws/simulation/{id}"| API
    API --> Intel["Autonomous Intelligence (backend/intelligence/)"]
    API --> Jobs["SimulationManager (Background ThreadPool)"]
    API --> BlkSvc["BlackoutService (Offline Artifacts + Archive Coverage)"]
    Jobs --> Sim["FireSimulator (64x64 CA, 100m, 10m)"]
    Jobs --> MA["MultiAgentCoordinator (CONV + V1-V2.4)"]
    Sim -->|"p_physics + 16 features"| ML["Safe ML Sidecar (backend/ml/inference.py)"]
    Blk["BLACKOUT Pipeline (backend/blackout/cli.py)"] --> BlkSvc
```

---

## Technologies Used

- **Backend:** Python `3.12`, FastAPI, Uvicorn, Pydantic v2, WebSockets, `python-multipart`, NumPy, Pandas, scikit-learn, joblib
- **Frontend:** React `19`, TypeScript, Vite `8`, Tailwind CSS v4, Recharts, Lucide Icons
- **Testing:** Python `unittest`, `tsc --noEmit`, `vite build`

---

## Installation & Execution

### 1. Backend Setup & Startup
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r backend/requirements.txt
.\.venv\Scripts\python.exe -m uvicorn backend.api.app:app --host 127.0.0.1 --port 8000
```

### 2. Offline BLACKOUT Pipeline CLI
```powershell
.\.venv\Scripts\python.exe -m backend.blackout.cli --output-dir reports/blackout_offline_run
```

### 3. Frontend Setup & Startup
```powershell
npm --prefix frontend install --legacy-peer-deps
Copy-Item frontend/.env.example frontend/.env.local
# Recommended on Windows to avoid IPv6 localhost timeouts:
# Set VITE_API_BASE_URL=http://127.0.0.1:8000 and VITE_DATA_MODE=live in frontend/.env.local
npm --prefix frontend run dev
```
Open `http://localhost:3000`. Use **Connection Settings** (top-right) to toggle **Live Mode** / **Demo Mode** or click **Reset to .env defaults**.

---

## Verification & Known Limitations

- **Frontend Build (`npm --prefix frontend run lint` & `build`):** Passed (`0` TypeScript errors, `dist/` built cleanly).
- **Backend Tests (`.\.venv\Scripts\python.exe -m unittest discover -s backend/tests -v`):** **`157 / 158` passed** (including **`41 / 41`** multi-agent tests, **`7 / 7`** `test_ml_inference` tests, all BLACKOUT Phase 1–6 tests, all API/WebSocket/upload tests, and **`8 / 8`** `predictive_firebreak` adapter tests).
  - **1 known ML integration failure on this Windows host:**
    - `test_active_frontier_scores_real_p_ml_without_fusing_p_combined`: Fails because Windows Application Control (WDAC) blocks `sklearn`'s `_vector_sentinel` DLL (`reason='sklearn_dll_blocked_by_os_policy'`).
- **ML Inference on Windows:** Live ML inference is **unavailable** on this Windows host due to the WDAC scikit-learn DLL loading restriction; `backend/ml/inference.py` fails soft to `physics_only` (`p_ml = null`, `p_combined = null`).
- **Synthetic & Offline Limitations:** Simulation and ML baselines are trained and evaluated strictly on synthetic data; BLACKOUT blind scenarios (`BLIND01`, `BLIND02`) have no ground truth (`blind_truth_isolated = true`).
- **Experimental Containment Strategies:** `joint_assignment` and `predictive_firebreak` are registered strictly under `EXPERIMENTAL_STRATEGIES` (not production defaults).

---

## Dataset & Model Information

- **Synthetic Datasets (`data/synthetic/`):** `environment.csv` (`4,096 × 15`, `64 × 64` grid, `100 m` cells, `199` non-burnable `fuel_type == 0` cells), `fire_training.csv` (`30,965 × 28`), and `12` reproducible synthetic scenarios.
- **Model Artifact (`models/fire_spread_baseline_selected.joblib`):** Selected `gb_regularized` pipeline (`is_synthetic=true`, `validated_on_real_wildfires=false`) with `models/fire_spread_baseline_metadata.json` (`16`-feature contract).
- **Synthetic-Only Baseline Metrics (12-fold LOGO CV, burnable frontier `n = 13,389`):** `Brier = 0.1463`, `PR-AUC = 0.7376`, `ROC-AUC = 0.8327`, `ECE = 0.0191`, `Precision = 0.7389`, `Recall = 0.5328`, `F1 = 0.6192` *(synthetic-data evaluation results only — NOT real-world wildfire validation)*. Current Windows WDAC restrictions block scikit-learn's native DLL on this host, so live ML inference remains unavailable in the Windows runtime.

---

## Experimental Evaluation

Experimental strategies are isolated under `EXPERIMENTAL_STRATEGIES` in [backend/blackout/containment_optimizer.py](backend/blackout/containment_optimizer.py) and are **not** production defaults:

- **`joint_assignment` (Hungarian bipartite matching):** Verified optimal on controlled swap contention (`test_12`), but produced identical containment metrics to `uncertainty_aware` on `CAL01` (`0.0073` containment rate under `hybrid_probabilistic`, `16,224.0 m` travel) at ~1.7–1.9× runtime (`0.1295s` vs `0.0677s`). See [JOINT_ASSIGNMENT_DIAGNOSTIC.md](reports/mission_audit/JOINT_ASSIGNMENT_DIAGNOSTIC.md) and [phase4_cal01_containment_eval.json](reports/blackout_audit/phase4_cal01_containment_eval.json).
- **`predictive_firebreak` (local 4-connected barrier adapter):** Improved local barrier connectivity on `CAL01 T=18` (`largest_four_connected_barrier = 4` vs `2`, `diagonal_gaps = 3` vs `5`), but did **not** reduce 60m affected area (`303` cells vs `301–303` baselines). See [PREDICTIVE_FIREBREAK_EXPERIMENT.md](reports/mission_audit/PREDICTIVE_FIREBREAK_EXPERIMENT.md).

---

## Repository Structure

```text
OOTY-HACKS/
├── backend/            # FastAPI API, FireSimulator, MultiAgentCoordinator, BLACKOUT engine, ML sidecar, tests
├── frontend/           # React 19 + TypeScript + Vite 8 7-page dashboard (.env.example, src/)
├── data/synthetic/     # Synthetic environment, fire_training.csv, and 12 scenario trajectories
├── models/             # Synthetic-trained gb_regularized artifact and 16-feature metadata
├── docs/               # Problem statement, architecture, API contract, and research summary
├── reports/            # BLACKOUT offline outputs, ML baseline report, browser E2E, and mission audits
└── README.md           # Project overview (this file)
```

---

## Documentation References

- [Problem Statement](docs/problem-statement.md) · [Solution Architecture](docs/solution-architecture.md) · [API Contract](docs/api-contract.md) · [Research Summary](docs/research.md)
- [Backend Guide](backend/README.md) · [Frontend Guide](frontend/README.md)
- [ML Baseline Report](reports/ml_baseline_training_report.md) · [Browser Verification Report](reports/browser_verification_report.md)
