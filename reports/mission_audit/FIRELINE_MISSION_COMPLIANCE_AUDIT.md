# FIRELINE AI — OOTY HACKS 2026 Mission 01: Technical Compliance Audit

**Auditor Role:** Senior Wildfire Simulation & Autonomous Systems Auditor (Read-Only)  
**Scope:** Complete end-to-end inspection of `backend/simulation/`, `backend/data/`, `backend/intelligence/`, `backend/ml/`, `backend/blackout/`, `backend/api/`, `frontend/src/`, `README.md`, and `docs/`.  
**Verified Automated Baseline:** `147/147` backend `unittest` cases passing (`150.203 s`) + `6/6` frontend `mlStatus` tests + `tsc --noEmit` + `vite build`.

---

## Detailed Evaluation Across the 8 Mission Areas

### 1. Wildfire Propagation Modelling
- **Status:** **Implemented (Explicit Synthetic Approximation)**
- **Evidence:**
  - `backend/simulation/fire_simulator.py`: `FireSimulator._precompute_target_factors` (`lines 111-137`) computes cell-local multipliers for `fuel_multipliers`, `vegetation_density`, `fuel_moisture` (`exp(-moisture_decay * moisture)`), `temperature_c`, and `humidity_pct`.
  - `FireSimulator.compute_ignition_probabilities` (`lines 139-182`) evaluates 8-connected Moore neighbors (`NEIGHBORS_8`, `lines 46-55`), directional wind alignment (`wind_u_east * u_step + wind_v_north * v_step`, `lines 158-163`), and directional slope grade (`(elev_j - elev_i) / dist_m`, `lines 166-172`), combining independent attempts as `1 - prod(1 - p_ij)` (`lines 179-181`).
  - `FireSimulator.step` (`lines 279-308`) and `run` (`lines 310-359`) advance states (`0=unburned`, `1=burning`, `2=burned`, `3=contained`) deterministically with `np.random.default_rng(seed)`.
- **How to Test / Demonstrate:** `.\.venv\Scripts\python.exe -m unittest backend.tests.test_api_phase2 -v` or `POST /simulate` on `synthetic/environment.csv`.
- **Limitations:** Explicit synthetic cellular-automata approximation (`fire_simulator.py:28-29`), NOT calibrated against physical Rothermel/Byram fire-line intensity or real-world wildfire perimeters; `StandardizedEnvironment` holds static per-run weather grids rather than time-varying weather inside `FireSimulator` (time-varying wind shifts are handled separately in `backend/blackout/weather_field.py`).

### 2. Predictive Intelligence
- **Status:** **Implemented (Two Separate Tracks: Synthetic ML Sidecar + BLACKOUT Causal Forecaster)**
- **Evidence:**
  - **Live Simulation ML Sidecar (`backend/ml/inference.py`):** `IgnitionProbabilitySidecar` (`lines 285-350+`) lazy-loads `models/fire_spread_baseline_selected.joblib` (`gb_regularized`), extracts exact 16 features (`build_feature_frame_from_simulator`, `lines 235-275`), applies deterministic masking (`compute_eligibility_masks`, `lines 220-232`: unburned, burnable, `burning_neighbors_count > 0`), and emits `p_ml` alongside `p_physics` in `ws_events.py:88-153` (`p_combined=None`).
  - **BLACKOUT Probabilistic Forecaster (`backend/blackout/forecast_engine.py`):** `ProbabilisticForecastEngine.forecast_checkpoint` (`lines 413-519`) produces 30m and 60m cell-level spread probabilities across 4 baselines (`persistence`, `physics_spread`, `historical_spread`, `hybrid_probabilistic`) with pure-NumPy L2 logistic calibration (`_fit_hybrid_model`, `lines 322-356`).
  - **Autonomous Risk Scoring (`backend/intelligence/model_selector.py`):** `compute_transparent_risk_index` provides heuristic risk scoring when ML training is disabled (`orchestrator.py:19`).
- **How to Test / Demonstrate:** `backend.tests.test_ml_live_integration` (`36` cells scored at step 10 with finite `p_ml` on `synthetic/environment.csv`) and `backend.tests.test_blackout_phase3` (`9/9` tests).
- **Limitations:** `gb_regularized` was trained strictly on synthetic `FireSimulator` trajectories; `p_combined` probability blending is disabled (`None`); `POST /predict` standalone endpoint is unimplemented (`404`); `FireSimulator` / `MultiAgentCoordinator` in `POST /simulate` do not use `backend/blackout/` dynamic wind-shift forecasting.

### 3. Incomplete Observations
- **Status:** **Implemented (Isolated in `backend/blackout/` for BLACKOUT Datasets; Not Wired to Main `/simulate` Upload Flow)**
- **Evidence:**
  - `backend/blackout/temporal_processor.py`: `TemporalObservationProcessor.get_snapshot` enforces `available_step <= T` while preserving `event_step`.
  - `backend/blackout/normalization.py` & `reliability.py`: handles `-999` sentinels, rejects invalid wind angles without `% 360`, detects source conflicts (`>= 0.30`), and calibrates source weights on `CAL01` only (`calibrate_sources_cal01_only`).
  - `backend/blackout/state_reconstructor.py`: `_reconstruct_direct_thermal` (`lines 308-380`) separates unobserved cells (`observation_count == 0`, `p_burn=0.04`, `p_aff=0.08`, `unc=0.85`, `unobserved_prior`) from confidently cold cells.
  - `backend/blackout/forecast_engine.py`: `_compute_forecast_uncertainty` (`lines 211-245`) computes 5-component `uncertainty_30m`/`uncertainty_60m`.
- **How to Test / Demonstrate:** `backend.tests.test_blackout_phase1` (`6/6`) and `test_blackout_phase2` (`6/6`), plus `BLACKOUT Command Center` in the UI (`GET /blackout/scenario/{id}/checkpoint/{step}`).
- **Limitations:** The general `POST /datasets/upload` (`backend/api/upload_service.py`) requires a complete 4,096-cell grid and does not use `HiddenStateReconstructor` for sparse/incomplete uploads.

### 4. Autonomous Firefighting Coordination
- **Status:** **Implemented (Two Separate Engines: `MultiAgentCoordinator` + `containment_optimizer.py`)**
- **Evidence:**
  - `backend/simulation/multi_agent.py`: `FirefightingUnit` (`lines 85-100`), `UnitStatus` (`lines 35-42`), `VALID_STATUS_TRANSITIONS` (`lines 45-51`), and `MultiAgentCoordinator.run` (`lines 3158-3210+`) coordinate units across `conventional_nearest` and `predictive_interception` (`v1` through `v2_4`), enforcing grid bounds, no-teleport movement, capacity, cooldown, and base return.
  - `backend/blackout/containment_optimizer.py`: `load_blackout_units` preserves the 6 BLACKOUT units (`U1`–`U6`) with `ceil(cooldown_min / 10)` steps (`U3:5`, `U4:3`, `U6:4`), and `step_units_one_timestep` (`lines 458-515+`) enforces movement, capacity, and cooldown.
- **How to Test / Demonstrate:** `backend.tests.test_multi_agent` (`41` tests) and `backend.tests.test_blackout_phase4` (`10` tests).
- **Limitations:** `containment_optimizer.py` uses greedy sequential unit assignment (`U1`..`U6`, `lines 349-431`) rather than joint multi-unit optimization; discrete 10-minute `ceil` cooldown adds +5 min buffer to `U3`, `U4`, `U6`; `BLIND01`/`BLIND02` containment JSONs only export single-step checkpoint allocations rather than multi-step trajectories.

### 5. Resource Optimisation
- **Status:** **Implemented (With Honest Empirical Trade-Offs)**
- **Evidence:**
  - `backend/intelligence/decision_engine.py` (`generate_decisions`, `lines 47-65+`): risk-weighted team allocation respecting `available_teams >= 0`.
  - `backend/blackout/containment_optimizer.py`: `_compute_expected_prevented_grid` (`lines 180-208`), `_build_robust_ensemble_grids` (`lines 211-289`, 6-member causal ensemble), and `allocate_units_for_checkpoint` (`lines 292-455`) comparing `no_intervention`, `conventional_nearest`, `probability_greedy`, `uncertainty_aware`, and `robust_ensemble`.
- **How to Test / Demonstrate:** `reports/blackout_audit/phase4_cal01_containment_eval.json` and `BlackoutContainmentPanel.tsx`.
- **Limitations:** On `CAL01` Phase 4 evaluation, `uncertainty_aware` and `robust_ensemble` reduced travel distance (`16,224–16,583 m` vs `21,831–22,028 m` for `conventional_nearest`) and beat `conventional_nearest` on 60m prevented spread (`2.0–2.4` vs `0.4`), **but did not outperform `probability_greedy` (`2.4–2.6`) on 60m prevented spread** and had higher false intervention rates (`0.522–0.543` vs `0.209–0.311`).

### 6. Dataset Processing
- **Status:** **Implemented**
- **Evidence:**
  - `backend/intelligence/ingestion.py`: `ingest_file` supports `.csv`, `.json`, `.jsonl`, `.ndjson`, `.xlsx`/`.xls` (`line 27`) without silent coercion.
  - `backend/data/adapter.py`: `_validate_grid_coordinates` (`lines 43-75`) validates integer bounds, uniqueness, and 4,096 coverage; `compute_slope_deg` (`lines 78-86`) derives slope from elevation.
  - `backend/data/synthetic_generator.py`: multi-scale 2D Gaussian smoothing (`_smooth_field_2d`, `lines 38-56`) for spatially correlated 64×64 grids.
  - `backend/api/upload_service.py`: `POST /datasets/upload` enforces 10 MB limit, safe server-side `upload_id`, and path-traversal rejection.
- **How to Test / Demonstrate:** `backend.tests.test_dataset_upload_workflow` (`8/8` tests).
- **Limitations:** `StandardizedEnvironment` strictly requires a complete 64×64 (4,096-row) grid; arbitrary non-grid tabular CSVs can be profiled by `POST /analyze` but cannot enter `FireSimulator` without 4,096 spatial cells.

### 7. Evaluation
- **Status:** **Implemented (Strong Reproducibility & Leakage Controls; Blind Truth Unverifiable Locally)**
- **Evidence:**
  - `backend/simulation/metrics.py`: `evaluate_binary_predictions` computes Brier, PR-AUC, ROC-AUC, Precision, Recall, F1, Confusion Matrix.
  - `backend/blackout/transition_model.py` (`fit_historical_transition_model`, `lines 186-201`): 5-fold scenario-grouped CV.
  - `backend/blackout/forecast_engine.py` (`run_rolling_origin_cal01_evaluation`, `lines 627-849`): strictly causal rolling-origin `CAL01` evaluation separating cold-start `T=18`.
  - `backend/blackout/cli.py`: deterministic offline execution with SHA-256 `run_manifest.json`.
- **How to Test / Demonstrate:** `.\.venv\Scripts\python.exe -m unittest discover -s backend/tests -v` (`147/147` passing).
- **Limitations:** `BLIND01` and `BLIND02` ground truth is withheld in the archive, so blind accuracy/containment outcomes cannot be scored locally; true Windows OS `PeakWorkingSet64` could not be observed inside the sandboxed shell (`null` in `offline_pipeline_report.json:25`, `tracemalloc` heap peak `55.15 MB`).

### 8. Offline Operation
- **Status:** **Implemented & Verified**
- **Evidence:**
  - `backend/blackout/*.py` AST import scan confirms zero network imports (`numpy`, `pandas`, stdlib, and internal `backend` only).
  - `cli.py` executes `CAL01`, `BLIND01`, and `BLIND02` end-to-end offline (`205.55 s`–`248.47 s`), and `frontend/` Demo Mode operates offline via pre-authored fixtures.
- **How to Test / Demonstrate:** `.\.venv\Scripts\python.exe -m backend.blackout.cli --archive scratch/blackout_dataset/PS1_THE_BLACKOUT_Wind_Shift_Datasets.zip --output-dir reports/blackout_offline_run`.
- **Limitations:** Live dashboard mode requires local `uvicorn` (`127.0.0.1:8000`) + `vite` (`127.0.0.1:3000`); no external cloud/database dependencies exist.

---

## A. Mission Compliance Matrix

| Mission Area | Status | Primary Implementation | Verification |
|---|---|---|---|
| 1. Wildfire propagation modelling | **Implemented** (synthetic CA) | `backend/simulation/fire_simulator.py` | `test_api_phase2.py`, `test_multi_agent.py` |
| 2. Predictive intelligence | **Implemented** (synthetic ML + BLACKOUT) | `backend/ml/inference.py`, `backend/blackout/forecast_engine.py` | `test_ml_live_integration.py`, `test_blackout_phase3.py` |
| 3. Incomplete observations | **Implemented** (BLACKOUT only) | `backend/blackout/{temporal_processor,reliability,state_reconstructor}.py` | `test_blackout_phase1.py`, `test_blackout_phase2.py` |
| 4. Autonomous firefighting coordination | **Implemented** | `backend/simulation/multi_agent.py`, `backend/blackout/containment_optimizer.py` | `test_multi_agent.py`, `test_blackout_phase4.py` |
| 5. Resource optimisation | **Implemented** (with empirical trade-offs) | `backend/blackout/containment_optimizer.py`, `backend/intelligence/decision_engine.py` | `phase4_cal01_containment_eval.json`, `test_blackout_phase4.py` |
| 6. Dataset processing | **Implemented** | `backend/intelligence/ingestion.py`, `backend/data/adapter.py`, `backend/api/upload_service.py` | `test_dataset_upload_workflow.py` |
| 7. Evaluation | **Implemented** (`CAL01` + blind isolation) | `backend/blackout/{forecast_engine,blind_evaluator,cli}.py` | `test_blackout_phase5.py`, `test_blackout_phase6.py` |
| 8. Offline operation | **Implemented & Verified** | `backend/blackout/cli.py` | Full 147-test `unittest` suite + CLI run |

---

## B. Five Strongest Genuinely Implemented Innovations
1. **Strict Arrival-Time Causality & Blind Isolation (`temporal_processor.py`, `schemas.py`):** Enforces `available_step <= T` separately from `event_step` and blocks any blind ground-truth loading at the schema layer (`load_calibration_truth_only`).
2. **Explicit Separation of Unobserved vs Unaffected Cells (`state_reconstructor.py:324-380`, `blackout_service.py:93-129`):** Unobserved cells retain `observation_count == 0`, high uncertainty (`0.85`), and neutral priors (`0.04`/`0.08`), while the dashboard now reports exact causal `Cells Without Direct Thermal Observations` (`1,970` at `CAL01 T=18`) separately from the `4,096` reconstructed cells.
3. **Pure-NumPy Offline ML & Calibration (`transition_model.py`, `forecast_engine.py`):** Newton-Raphson L2 logistic regression runs without `scikit-learn` DLLs, bypassing Windows Application Control restrictions while preserving deterministic reproducibility.
4. **Fail-Safe ML Sidecar (`backend/ml/inference.py`):** Lazy-loads `gb_regularized`, validates the exact 16-feature contract, keeps `p_physics` and `p_ml` strictly independent (`p_combined=None`), and degrades cleanly to `physics_only` on OS blocks.
5. **Iterative Multi-Agent Coordination (`multi_agent.py`, `V1`–`V2.4`):** Documents and tests every failure mode from naive predictive interception through normalized front threat, utility-safe gate overrides, and breach-penetration invalidation (`41` unit tests).

---

## C. Five Biggest Technical Weaknesses
1. **Two Disconnected Simulation/Containment Stacks:** `POST /simulate` uses `FireSimulator` + `MultiAgentCoordinator`, while BLACKOUT uses `ProbabilisticForecastEngine` + `containment_optimizer.py`; the two engines are not unified.
2. **Uncertainty-Aware Containment Underperforms `probability_greedy` at 60m (`phase4_cal01_containment_eval.json`):** Penalizing `u30`/`u60` pulls units away from uncertain outer fire-front flanks toward safer interior cells (`2.2` vs `2.4–2.6` prevented cells at 60m).
3. **Greedy Sequential Unit Assignment (`containment_optimizer.py:349-431`):** Allocates `U1`..`U6` one-by-one in fixed order rather than solving a joint assignment (e.g., Hungarian / min-cost max-flow), which can yield suboptimal unit-target pairings.
4. **Frontend Visibility Gaps (`BlackoutContainmentPanel.tsx`, `BlackoutSensorPanel.tsx`):** `uncertainty_penalty` and `CAL01_evaluation_metrics.json` are returned by the backend API but omitted from the UI, and `provenance_counts` shows forecast-model provenance inside the Sensor Intelligence panel.
5. **Stale Root Documentation (`README.md`, `docs/api-contract.md`):** Root `README.md` still reports `89/89` tests, states backend multipart upload is unimplemented, and omits BLACKOUT Phases 1–6 and `BLACKOUT Command Center`.

---

## D. Three Highest-Impact Improvements (Ranked)
1. **Surface `CAL01` Rolling-Origin Metrics, `uncertainty_penalty`, and Unit Start-to-Target Vectors in `BlackoutCommandCenter`:** Closes the largest demo/judge comprehension gap with zero algorithm risk.
2. **Replace Sequential Greedy Unit Assignment with Joint Optimal Assignment (e.g., `scipy`/`numpy` bipartite assignment over `U1`–`U6` × top-K targets) & Tune Uncertainty Weighting:** Directly addresses why `uncertainty_aware` trailed `probability_greedy` on 60m prevented spread.
3. **Synchronize `README.md` and `docs/api-contract.md` with Actual Implemented Capabilities:** Eliminates contradictions between documentation (`89/89`, "no upload") and the verified `147/147` codebase.

---

## E. Misleading or Stale Claims in UI, README, or Documentation
1. **`README.md:5, 76`:** Badge and table claim `89/89` backend tests (actual verified count is `147/147`).
2. **`README.md:64` & `docs/api-contract.md:26`:** Claim backend multipart dataset upload is **not** implemented (it **is** implemented via `POST /datasets/upload` in `backend/api/upload_service.py` & `app.py`).
3. **`README.md:56`:** Describes a "6-Page Interactive Dashboard" and omits the 7th page (`BLACKOUT Command Center`) and all BLACKOUT Phases 1–6.
4. **`frontend/src/components/blackout/BlackoutContainmentPanel.tsx:75`:** Displays `{spec.cooldown_steps}s` (e.g., `5s`), which looks like seconds rather than `5` 10-minute simulation steps (`50 min`).
5. **`frontend/src/components/blackout/BlackoutSensorPanel.tsx:62-72`:** Displays forecast-model provenance (`hybrid_rolling_origin_calibrated`) under the Sensor Intelligence panel instead of direct sensor provenance (`observed_recent`, `observed_conflict_fused`, `unobserved_prior`).

---

## F. Proposed Demonstration Proving the Strongest Technical Contribution
1. **Run the Offline BLACKOUT Pipeline CLI** from the repo root (`.\.venv\Scripts\python.exe -m backend.blackout.cli --archive scratch/blackout_dataset/PS1_THE_BLACKOUT_Wind_Shift_Datasets.zip --output-dir reports/blackout_offline_run`) to show deterministic SHA-256 manifest generation (`run_manifest.json`) with zero network access and zero blind truth leakage.
2. **Open `BLACKOUT Command Center` in Live Mode (`http://127.0.0.1:3000`):**
   - Switch between `BLIND01` and `CAL01` across checkpoints `T=18 → T=42 → T=66` to show wind-shift adaptation, `Cells Without Direct Thermal Observations` dropping from `1,932/4096` to `843/4096` (`BLIND01`), and 6-unit containment allocations with `0` cooldown/duplicate violations.
3. **Run `backend.tests.test_ml_live_integration` (or a 10-step `POST /simulate` run in Live Simulation):**
   - Show `gb_regularized` scoring `36` active frontier cells (`p_physics` vs `p_ml`, `p_combined=null`) cleanly on Windows alongside the physics simulator.
