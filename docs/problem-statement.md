# Problem Statement

## Problem Identification

During wildfire emergencies and hackathon-style rapid-response evaluations, analysts often receive **unfamiliar, inconsistently formatted datasets** (varying column names, units, missing values, unknown fuel categories, or ambiguous target columns) under severe time pressure. Turning raw tabular files into actionable spatial risk maps, spread forecasts, and firefighting resource assignments typically requires manual preprocessing, fragile glue scripts, and guesswork when key environmental fields or labels are missing.

At the same time, deploying multiple firefighting crews strictly to the **nearest burning cell** (conventional reactive attack) can lose containment in fast-moving or multi-ignition fires, while aggressive predictive firebreak diversion without direct-attack coverage can leave active cores burning unchecked.

## Problem Validation

- **Operational challenge observed in FIRELINE AI benchmarks:** Across our synthetic `64 × 64` evaluation suite, uncontained fires grow rapidly under wind/slope forcing (e.g., on `seed=42`, `ignition=[26, 24]`, `18` steps: `no_intervention` reaches **`95.0 ha`**, `conventional_nearest` limits affected area to **`1.0 ha`** with `14` suppressed cells, and `predictive_interception_v2_3` achieves **`0.0 ha`** with `3` suppressed cells).
- **Schema heterogeneity challenge:** Real and organiser-provided datasets frequently differ from synthetic schemas (e.g., `synthetic/environment.csv` has `15` columns with no target label, while `synthetic/fire_training.csv` has `28` columns with competing candidate labels and multi-timestep repeated coordinates). Systems that hardcode schemas or blindly train classifiers produce misleading or leaking outputs.
- **Honesty & uncertainty caveat:** This hackathon project validates **software workflows, simulation reproducibility, and schema-safety mechanisms on synthetic data only** — empirical field studies and real-world wildfire validation have **not** been performed.

## Target Users

- **Primary Users:** Incident analysts, wildfire command-centre operators (advisory decision-support), and emergency-planning researchers exploring "what-if" containment strategies on grid data.
- **Secondary Users:** Automated AI agents or hackathon evaluation harnesses querying FIRELINE AI via machine-readable REST and WebSocket endpoints (`GET /capabilities`, `POST /analyze`, `POST /simulate`, `WS /ws/simulation/{id}`).
- **User Needs:** Clear provenance tags (synthetic vs official, physics vs heuristic vs ML), explicit ambiguity warnings, reproducible seeds, fast side-by-side strategy comparison, and visible errors instead of silent fallbacks.

## Customer Definition

- **Customer Segment(s):** Hackathon evaluation teams, forest-department planning units, disaster-management research labs, and simulation-training centres seeking an offline-capable advisory sandbox.
- **Decision Makers:** Emergency-management coordinators, geospatial/ML leads, and technical evaluators assessing safety, auditability, and extensibility.
- **Adoption Drivers:** Offline reproducibility, schema adaptability without rewriting simulation code, strict leakage/uncertainty transparency, and clean API integration.

## Existing Solutions

- Physics-oriented wildfire simulators (e.g., cellular-automata and raster spread tools used in research/forestry workflows).
- Manual GIS + spreadsheet workflows for profiling unfamiliar CSV/GeoJSON datasets and planning crew deployments.
- Standalone ML notebooks that predict fire occurrence without integrated containment simulation, multi-agent coordination, or UI visibility.

## Limitations of Existing Solutions

- **Fragile schema assumptions:** Pipelines break or silently mis-map columns when incoming datasets use unfamiliar names or units.
- **Leakage and overclaiming:** Row-level random splits across spatiotemporal fire grids inflate reported ML metrics; non-burnable cells and synthetic labels are often conflated with real-world accuracy.
- **Disconnected prediction and response:** Risk scores are rarely linked to constrained multi-agent movement, suppression capacity, cooldown, and strategy comparisons.
- **Hidden uncertainty:** Dashboards may blur mock data, heuristic indices, physics approximations, and trained ML outputs.

## Proposed Solution

**FIRELINE AI** is an offline-capable, modular **advisory wildfire intelligence and containment platform** built for OOTY HACKS 2026:

1. **Autonomous Data Intelligence (`backend/intelligence/`):** Accepts CSV, JSON, JSONL, GeoJSON, and guarded Excel; infers schemas with confidence scores; preserves ambiguities; identifies supported tasks; never fabricates missing labels.
2. **Modular `64 × 64` CA Fire Simulator (`backend/simulation/fire_simulator.py`):** Explicit, configurable approximation (`100 m` cells, `10 min` steps) accounting for wind, slope, fuel type, vegetation density, and fuel moisture, with a clean `StandardizedEnvironment` adapter for future official datasets.
3. **Multi-Agent Firefighting Engine (`backend/simulation/multi_agent.py`):** Coordinates units with speed, capacity, range, cooldown, and base-return rules across `conventional_nearest` and iterative predictive-interception strategies (`V1`–`V2.4`).
4. **Controlled ML Baseline & Safe Sidecar (`backend/simulation/train_baselines.py`, `backend/ml/inference.py`):** 12-fold Leave-One-Scenario-Out CV, deterministic `fuel_type == 0` masking, zero-leakage validation, and fail-soft lazy loading that keeps `p_physics`, `p_ml`, and `p_combined` separate.
5. **FastAPI + WebSocket API & React 19 Command Centre:** Full 6-page UI with strict Live/Demo separation and verified `12/12` Chrome E2E checks.

## Expected Impact

- **Short-Term (Hackathon / Prototype):** Demonstrates an auditable, reproducible, agent-ready platform where unfamiliar datasets, strategy comparisons, and honest uncertainty reporting work end-to-end offline.
- **Long-Term (With Official / Real Data):** Once trained and validated on real wildfire inventories, weather feeds, and road/water logistics, the modular `StandardizedEnvironment` adapter and sidecar ML interface allow replacing synthetic inputs without rewriting the simulator, coordinator, API, or dashboard.
- **Success Metrics:** Reproducibility across fixed seeds, zero train/test scenario leakage, strict non-burnable masking, `89/89` passing backend tests, `12/12` passing browser checks, and transparent reporting of limitations.
