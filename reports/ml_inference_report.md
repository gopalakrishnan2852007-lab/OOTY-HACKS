# FIRELINE AI — ML Phase 2: Safe Model Inference Report

**Date:** 2026-12-21  
**Selected model:** `gb_regularized` (`GradientBoostingClassifier`, synthetic-data-trained)  
**Original artifact (unchanged):** [`models/fire_spread_baseline_selected.joblib`](../models/fire_spread_baseline_selected.joblib) (`216,794` B, SHA-256 `C1BC0579799C06B59E8EF84C431FB50E07D989C4150A2A72BB5A8A83F1AEF354`)  
**Phase 1 Status:** **COMPLETE & VERIFIED** (`backend/ml/inference.py` + `7/7` unit tests passing)  
**Phase 2–3 Status:** **BLOCKED BY WINDOWS APPLICATION CONTROL — EXACT EXPORT NOT EXECUTED, NO APPROXIMATE REPLACEMENT CREATED**

> [!WARNING]
> **Security & Honesty Compliance:** No Windows Application Control policies were bypassed, no custom stub unpickler was used to evade blocked DLL imports, no approximate model was substituted for `gb_regularized`, and no real-world wildfire validation is claimed.

---

## 1. Deliverables Status

| Deliverable | Status | Notes |
|---|---|---|
| [`backend/ml/__init__.py`](../backend/ml/__init__.py) | **CREATED** | Lazy package exports (zero eager `sklearn`/`joblib` imports). |
| [`backend/ml/inference.py`](../backend/ml/inference.py) | **CREATED** | Fail-safe sidecar keeping `p_physics`, `p_ml`, and `p_combined` independent. |
| `backend/ml/numpy_inference.py` | **NOT CREATED (by rule)** | Exact export from `.joblib` could not be executed or parity-verified against `sklearn.predict_proba` on this Windows host. |
| `models/fire_spread_baseline_export.json` | **NOT CREATED (by rule)** | Exact export blocked by WDAC DLL policy; original `.joblib` left untouched. |
| [`backend/tests/test_ml_inference.py`](../backend/tests/test_ml_inference.py) | **CREATED & PASSING** | `7/7` tests pass (`3.270s`). |
| [`reports/ml_inference_report.md`](./ml_inference_report.md) | **CREATED** | This report. |

---

## 2. Phase 1 — Safe Inference Sidecar (`backend/ml/inference.py`)

Implemented guarantees:

1. **Zero eager ML imports:** Confirmed via Python check:
   - `SKLEARN_LOADED_ON_IMPORT: False`
   - `JOBLIB_LOADED_ON_IMPORT: False`
2. **Lazy loading & fail-soft error handling:** `IgnitionProbabilitySidecar.ensure_loaded()` validates metadata JSON first (no `sklearn` required), checks exact `model_id == "gb_regularized"` (refuses silent substitution of any other model), then attempts lazy `joblib.load()`. `ImportError` (including WDAC DLL blocks) and `OSError` are caught and reported cleanly as:
   - `available = False`
   - `status = "unavailable"`
   - `reason = "sklearn_dll_blocked_by_os_policy"` (when `"Application Control"` or `"DLL load failed"` appears)
   - `p_ml = None`, `p_combined = None`, `probability_mode = "physics_only"`
3. **Strict feature schema & leakage validation (`validate_feature_frame`):**
   - Requires exact 16 columns in exact training order (`15` numeric + `fuel_type`).
   - Rejects swapped order, missing columns, extra columns, `NaN`/`Inf`/non-numeric values.
   - Explicitly rejects forbidden/leakage columns: `next_state`, `next_step_ignited`, `scenario_id`, `timestep`, `time_minutes`, `row`, `col`, `x_m`, `y_m`, `current_state`, `wind_direction_deg`, `burning_neighbors_count`.
4. **Deterministic masking outside the classifier (`compute_eligibility_masks` + post-prediction guard):**
   - `fuel_type == 0` (non-burnable) → `0.0`
   - `burning_neighbors_count == 0` (non-frontier) → `0.0`
   - `state != 0` (already burning, burned, or contained) → `0.0`
5. **Exact feature extraction (`build_feature_frame_from_simulator`):**
   - Reuses `FireSimulator.compute_neighbor_features(state)` and `env.wind_toward_vectors()` (zero changes to `FireSimulator` or `MultiAgentCoordinator`).
   - Verified `env.wind_toward_vectors()` matches `data/synthetic/fire_training.csv` `wind_u_ms` / `wind_v_ms` with **`0.0`** error (aside from CSV 4-decimal rounding `~0.0005`).
6. **Synthetic provenance preserved:** Every status and prediction result carries `is_synthetic=True`, `validated_on_real_wildfires=False`, and explicit advisory disclaimer.
7. **Blending disabled by default:** Calling `predict(..., blend_enabled=True)` raises `NotImplementedError` until offline calibration and ablation justify blending weights.

---

## 3. Phase 2 — Portable JSON Model Export Investigation

### Is exact lossless JSON export mathematically possible for `gb_regularized`?
**YES — mathematically exact** for `Pipeline([("prep", ColumnTransformer(...)), ("clf", GradientBoostingClassifier(...))])` because `gb_regularized` has:
- **Zero scaling transformations** (`num` step is `"passthrough"` for the 15 numeric features).
- **One deterministic categorical encoder** (`OneHotEncoder(categories=[[1, 2, 3, 4]], handle_unknown="ignore", sparse_output=False)` mapping `fuel_type` to indices `15..18`, total width `19`, `remainder="drop"`).
- **One binary initial estimator** (`DummyClassifier(strategy="prior")` storing class prior `p_0`, yielding scalar initial log-odds $F_0 = \ln(p_0 / (1 - p_0))$).
- **100 deterministic regression trees** (`estimators_[m, 0].tree_`), each completely defined by arrays:
  - `children_left` (`int[]`, `-1` for leaves)
  - `children_right` (`int[]`, `-1` for leaves)
  - `feature` (`int[]`, column index in `0..18`)
  - `threshold` (`float64[]`, split rule `x[feature] <= threshold` → left child)
  - `value` (`float64[]`, leaf contribution)
- **Exact prediction formula:**
  $$F(x) = F_0 + \eta \sum_{m=0}^{99} h_m(x), \qquad P(y=1 \mid x) = \frac{1}{1 + e^{-F(x)}}$$
  where $\eta = 0.05$ (`learning_rate`).

### Why exact export could NOT be executed on this Windows host
Unpickling `models/fire_spread_baseline_selected.joblib` via standard `joblib.load()` is blocked by Windows Application Control (WDAC):

```text
ImportError: DLL load failed while importing _csr_polynomial_expansion: An Application Control policy has blocked this file.
```

Because **neither** safe `joblib.load()` **nor** `sklearn.predict_proba()` can execute in this `.venv`, we could **not**:
1. Extract the exact trained tree arrays via supported APIs, or
2. Verify bit-level / floating-point parity (`max_abs_diff < 1e-12`) against `sklearn`'s `predict_proba` on held-out inputs.

Per instructions, **we stopped Phase 2–3 honestly** rather than bypassing WDAC or fabricating an approximate model.

---

## 4. Phase 3 — Pure NumPy Inference (Deferred Until Trusted Export)

- `backend/ml/numpy_inference.py` was **intentionally NOT created** because no verified `models/fire_spread_baseline_export.json` exists yet.
- **Exact export procedure on an approved reference host (Linux / CI / IT-whitelisted container where `sklearn` runs freely):**
  1. Load `models/fire_spread_baseline_selected.joblib` with `joblib.load()`.
  2. Read `prep.named_transformers_["cat"].categories_`, `clf.learning_rate`, `clf.init_.class_prior_` (compute `base_log_odds`), and iterate `clf.estimators_[:, 0]` to serialize `children_left`, `children_right`, `feature`, `threshold`, `value` for all `100` trees + exact `FEATURE_COLUMNS` into `models/fire_spread_baseline_export.json`.
  3. Assert parity against `pipeline.predict_proba(X_test)[:, 1]` with `np.max(np.abs(p_numpy - p_sklearn)) < 1e-12` on both burnable frontier rows and edge cases (`fuel_type` unknown, `NaN` rejected, extreme wind/slope/moisture).
  4. Only after parity passes, add `backend/ml/numpy_inference.py` and register it as a verified backend inside `IgnitionProbabilitySidecar`.

---

## 5. Phase 4 — Integration Boundaries

- `p_physics`, `p_ml`, and `p_combined` remain **strictly separate** fields on `HybridPredictionResult`.
- `FireSimulator` (`backend/simulation/fire_simulator.py`) and `MultiAgentCoordinator` (`backend/simulation/multi_agent.py`) were **not modified**.
- Existing FastAPI endpoints and React frontend were **not modified**; live simulation continues running safely in `physics_only` mode (`p_ml = null`).

---

## 6. Phase 5 — Verification & Test Results

### Bug caught & fixed during testing
- Initial `build_feature_frame_from_simulator` referenced nonexistent `env.wind_u_ms` / `env.wind_v_ms`. Running `test_ml_inference.py` caught the `AttributeError` immediately.
- Fixed to call `env.wind_toward_vectors()` (matching `FireSimulator._precompute_target_factors()` and verified `0.0` error against `data/synthetic/fire_training.csv`).

### Test commands & actual results
1. **Final full backend regression suite (post wind-vector fix):**
   - `.\.venv\Scripts\python.exe -m unittest discover -s backend/tests -v`
   - Result: **`Ran 89 tests in 13.823s — OK`** (exit code `0`)
     - Existing `82` backend tests (`test_agent_end_to_end`: 5, `test_api_phase1`: 7, `test_api_phase2`: 7, `test_api_phase3`: 7, `test_intelligence`: 15, `test_multi_agent`: 41): **82 / 82 PASS** (zero regressions).
     - ML inference sidecar suite (`test_ml_inference`: 7): **7 / 7 PASS**.
     - Streaming measurement: `total_events=39 deltas=15 arrived_while_running=1 arrived_after_completed=38 span_ms=94.00`.
2. **ML inference sidecar suite (isolated run):**
   - `.\.venv\Scripts\python.exe -m unittest backend/tests/test_ml_inference.py -v`
   - Result: **`Ran 7 tests in 3.270s — OK`**
     - `test_1_module_import_does_not_eagerly_import_sklearn` — `ok`
     - `test_2_real_artifact_load_fails_gracefully_without_crashing` — `ok` (verified real WDAC block fails soft, `p_ml=None`, `p_physics` exact!)
     - `test_3_feature_ordering_missing_extra_and_forbidden_columns` — `ok` (swapped order, missing, extra, `next_state`, `next_step_ignited`, `scenario_id`, `current_state`, `NaN`, `Inf` all rejected)
     - `test_4_masking_non_burnable_non_frontier_and_non_unburned` — `ok` (uses explicit `_UnitTestDoubleEstimator` to verify plumbing & masking only, NOT sklearn parity)
     - `test_5_load_failures_import_error_os_error_and_model_mismatch` — `ok` (WDAC `ImportError`, `OSError`, refuses silent substitution of `logreg_unweighted`, rejects `blend_enabled=True`)
     - `test_6_malformed_state_grid_rejected` — `ok`
     - `test_7_physics_and_multi_agent_unaffected_when_ml_unavailable` — `ok`
3. **Lazy-import verification:**
   - `SKLEARN_LOADED_ON_IMPORT: False`
   - `JOBLIB_LOADED_ON_IMPORT: False`
