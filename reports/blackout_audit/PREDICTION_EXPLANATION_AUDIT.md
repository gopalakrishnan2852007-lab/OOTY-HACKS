# FIRELINE AI / BLACKOUT — Prediction Pipeline Explanation & Audit

**Audit Type:** Read-only code trace across backend reconstruction, forecasting, transition modeling, containment optimization, FastAPI serving, and React UI.  
**Sources Inspected:** `backend/blackout/state_reconstructor.py`, `backend/blackout/forecast_engine.py`, `backend/blackout/transition_model.py`, `backend/blackout/containment_optimizer.py`, `backend/api/blackout_service.py`, `frontend/src/pages/BlackoutCommandCenter.tsx`, and `frontend/src/components/blackout/*.tsx`.

---

## A. How Is the Current Hidden Wildfire State Reconstructed?

`ProbabilisticForecastEngine.forecast_checkpoint` (`backend/blackout/forecast_engine.py:429-434`) invokes `HiddenStateReconstructor.reconstruct_sequence(..., method="reliability_weighted_fusion", reliability=reliability)` (`backend/blackout/state_reconstructor.py:494-534`), which calls `_reconstruct_direct_thermal` (`state_reconstructor.py:308-380`, `agg_mode="reliability_weighted"`):

1. **Causal Thermal Aggregation (`_aggregate_cell_thermal`, `state_reconstructor.py:155-210`):**
   - Filters `snap.thermal_packets` (already gated to `available_step <= T`) to `is_valid_thermal == True` (`line 166`).
   - For each observed cell `(r, c)`:
     - `burn_est[r, c]`: recency- and source-reliability-weighted median of `thermal_norm` (`lines 189-205`), where recency weight is `exp(-ln(2)/3.0 * obs_age_steps)` and source weight comes from `SourceReliabilityModel.weight_for(source_id)` (never `quality_hint`).
     - `peak_est[r, c]`: 85th percentile of `thermal_norm` if `len(vals) >= 3` else `vals.max()` (`line 199`), tracking cumulative exposure.
     - `obs_mad[r, c]`: median absolute deviation from `fused_now` (`line 206`); `has_conflict[r, c]` is `True` when `vals.max() - vals.min() >= 0.30` (`line 208`).
2. **Conservative Prior & Belief Mapping (`_reconstruct_direct_thermal`, `state_reconstructor.py:324-363`):**
   - **Unobserved cells (`obs_cnt == 0`):** initialized to `p_burn = 0.04`, `p_aff = 0.08`, `unc = 0.85`, `prov = "unobserved_prior"` (`lines 325-328`) so unobserved cells are not treated as confidently unaffected.
   - **Observed cells (`obs_cnt > 0`):** mapped via sigmoids `_thermal_to_burning_prob(signal) = 1 / (1 + exp(-6.5 * (signal - 0.56)))` (`lines 213-219`) and `_thermal_to_affected_prob(peak) = 1 / (1 + exp(-6.0 * (peak - 0.54)))` (`lines 222-224`). Active burning belief decays toward `0.05` with `freshness = exp(-0.08 * latest_age)` (`lines 335-339`).
   - **Observation uncertainty:** `clip(0.20 + 0.03 * min(age, 12) + 0.9 * obs_mad, 0.08, 0.95)` (`lines 341-345`).
   - **Hard invariants (`lines 353-362`):** Initial ignition cell `C2015` has `p_aff >= 1.0`; if `prev_recon_state` is passed (`forecast_engine.py:436-440`), `p_affected` is enforced monotonic (`maximum`); `p_burning <= p_affected`; rock (`non_burnable_mask`) cells are forced to `0.0`.
   - **Note:** `state_reconstructor.py` also implements propagation-based `physics_informed_simple` and `physics_informed_historical` (`_reconstruct_physics_informed`, `lines 382-492`), **but `forecast_engine.py:432` always uses `reliability_weighted_fusion`** (direct thermal fusion without CA over-spread) as the starting state for all four forecast baselines.

---

## B. Exact Inputs Used by Each of the Four Forecast Baselines

All four baselines in `ProbabilisticForecastEngine.forecast_checkpoint` (`backend/blackout/forecast_engine.py:413-519`) start from the same causal `CausalSnapshot` (`available_step <= T`, `line 426`), `ReconstructedState` (`lines 429-434`), and `WeatherFieldState` (`lines 442-444`):

1. **`persistence` (`forecast_engine.py:453-459`):**
   - Inputs: `recon.p_burning`, `recon.p_affected`, `weather_now` (via `_compute_neighbor_features`, `lines 174-208`), and `terrain.non_burnable_mask`.
   - Formula: `p_reach_30 = clip(0.35 * max_nbr_burn + 0.15 * mean_nbr_burn, 0, 1)`, `p_reach_60 = clip(0.55 * max_nbr_burn + 0.25 * mean_nbr_burn, 0, 1)`, multiplied by `(1 - recon.p_affected)`. (Note: `wind_aligned_burn` is computed in `_compute_neighbor_features` but not used in `persistence`.)
2. **`physics_spread` (`forecast_engine.py:461-463`, `_rollout_spread` `lines 378-411`):**
   - Inputs: `recon.p_burning`, `recon.p_affected`, `terrain` (`elevation_m`, `fuel_density`, `fuel_moisture`, `burnable_mask`, `non_burnable_mask`), and 6 future causal weather fields `build_causal_weather_field(snap.weather_packets, cutoff_step=T, target_step=T+h)` for `h = 1..6`.
   - Uses `_propagate_one_step(..., historical_model=None, burn_retention=0.72)` (`state_reconstructor.py:252-291`) calling `_simple_physics_pairwise_prob` (`state_reconstructor.py:227-249`: base `0.24`, diagonal `0.72`, fuel density, fuel moisture, wind projection, terrain slope).
3. **`historical_spread` (`forecast_engine.py:465-469`, `_rollout_spread` `lines 378-411`):**
   - Inputs: identical to `physics_spread`, except `_propagate_one_step` uses `HistoricalTransitionModel.predict_pairwise` (`backend/blackout/transition_model.py:131-151`).
   - `HistoricalTransitionModel` is a pure-NumPy L2 logistic regression fit by `fit_historical_transition_model` (`transition_model.py:154-227`) on deduplicated, non-missing rows of `core_reference/historical_transitions.csv` (scenarios `0..119`, disjoint from `CAL01`/`BLIND01`/`BLIND02`) using 5 features (`TRANSITION_FEATURES`, `transition_model.py:25-31`): `fuel_density`, `moisture`, `slope_deg`, `wind_toward_target_ms`, `distance_m`.
4. **`hybrid_probabilistic` (`forecast_engine.py:471-500`):**
   - Inputs: `p_phys_30`, `p_phys_60` from `_rollout_spread(snap, recon, use_historical=False)` plus the 15-column causal feature matrix extracted by `_extract_hybrid_feature_matrix` (`forecast_engine.py:290-319`):
     - `p_burning_now`, `p_affected_now`, `p_phys_30`, `p_phys_60`, `max_nbr_burn`, `mean_nbr_burn`, `max_nbr_aff`, `wind_aligned_burn`, `wind_speed_ms`, `humidity_pct / 100.0`, `fuel_density`, `fuel_moisture`, `slope_deg / 45.0`, `obs_uncertainty`, `is_unobserved` (`observation_count == 0`).

---

## C. How `hybrid_probabilistic` Calculates Probabilities (Calibration & Cold-Start)

1. **Calibration Process (`HybridCalibrationModel` & `_fit_hybrid_model`, `forecast_engine.py:266-288, 322-356`):**
   - Standardizes the 15 features using training-fold `mean` and `std` (`lines 339-341`).
   - Fits two independent pure-NumPy L2-regularized (`l2=8.0`) binary logistic regression models via Newton-Raphson (`_fit_logistic_newton`, `transition_model.py:40-62`, `max_iter=30`): one for `new_affected_3` (30m) and one for `new_affected_6` (60m).
   - Training rows are masked to `burnable_flat & (p_affected < 0.95)` (`forecast_engine.py:766`).
   - At inference (`forecast_engine.py:491-495`), raw sigmoid outputs `pred30`, `pred60` are multiplied by `(1.0 - recon.p_affected)` and passed through `_apply_target_masks` (`lines 248-263`) to enforce `non_burnable_mask -> 0.0`, `p_affected >= 1 - 1e-9 -> 0.0`, `[0, 1]` bounds, and `p_60 >= p_30`.
2. **Rolling-Origin vs Official Run:**
   - During `CAL01` rolling-origin evaluation (`run_rolling_origin_cal01_evaluation`, `forecast_engine.py:677-771`), checkpoint `T` only trains on checkpoints `< T`.
   - For `BLIND01` and `BLIND02` (`cli.py:203-209`, `_fit_cal01_hybrid_model` in `blind_evaluator.py:68-115`), the hybrid model is fit on all 5 `CAL01` checkpoints `(18, 30, 42, 54, 66)`.
3. **Cold-Start Behavior (`hybrid_model is None`, `forecast_engine.py:473-486`):**
   - At `CAL01` checkpoint `T=18`, no prior checkpoints `< 18` exist, so `hybrid_model` is `None`.
   - It falls back deterministically to a linear blend: `0.65 * physics_spread + 0.35 * persistence` (`lines 481-482`) and tags provenance `"hybrid_cold_start_prior"` (`line 484`).

---

## D. Meaning of All Forecast Probability and Uncertainty Fields

From `ForecastResult` (`backend/blackout/forecast_engine.py:86-144`) and `_compute_forecast_uncertainty` (`lines 211-245`):

- **`p_burning_now`:** Reconstructed probability in `[0, 1]` that the cell is actively burning at checkpoint `T` (`0.0` on rock).
- **`p_affected_now`:** Reconstructed cumulative probability in `[0, 1]` that the cell has burned or is burning by `T` (`>= p_burning_now`, monotonic across `T`, `0.0` on rock).
- **`p_new_affected_30m`:** Probability in `[0, 1]` that a cell **unaffected** at `T` becomes affected within `(T, T+3]` (30 minutes). Forced to `0.0` on rock and where `p_affected_now >= 1 - 1e-9`.
- **`p_new_affected_60m`:** Probability in `[0, 1]` that a cell **unaffected** at `T` becomes affected within `(T, T+6]` (60 minutes). Enforced `>= p_new_affected_30m` and `0.0` on rock / definitively affected cells.
- **`uncertainty_30m` & `uncertainty_60m` (`_compute_forecast_uncertainty`, `lines 211-245`):** 5-component epistemic uncertainty in `[0.02, 0.99]`:
  - `base_unc = 0.42 * obs_unc + 0.18 * staleness_unc + 0.22 * weather_unc + 0.18 * terrain_unc` (`lines 229-234`), floored at `0.55` when `observation_count == 0` (`line 236`).
  - `u30 = clip(base_unc + 0.08, 0.02, 0.98)` (`line 238`).
  - `u60 = clip(u30 + 0.08 + 0.06 * weather_unc, 0.02, 0.99)` (`line 239`, always `>= u30`).
  - Rock cells are set to `u30 = 0.02`, `u60 = 0.03` (`lines 243-244`).

---

## E. How 30-Minute and 60-Minute Predictions Are Evaluated

Evaluated in `run_rolling_origin_cal01_evaluation` (`forecast_engine.py:627-849`) using `_score_forecast_arrays` (`lines 536-599`) strictly on `CAL01` (`BLIND01`/`BLIND02` have no truth labels):

- Ground truth comes from `calibration_truth.csv` (`new_affected_3` for 30m, `new_affected_6` for 60m, `_truth_grids_at_checkpoint`, `lines 602-624`).
- Metrics computed per checkpoint and pooled over rolling-origin checkpoints `(30, 42, 54, 66)` (`T=18` reported separately as cold-start):
  - `brier_score`, `pr_auc_average_precision`, `roc_auc`, `precision`, `recall`, `f1` (via `evaluate_binary_predictions`), plus `ece_10bin` (`_compute_ece_10bin`, `lines 522-533`).
  - Stratified metrics: `at_risk_brier` (burnable & `affected_now == 0`), `unobserved_brier`/`unobserved_pr_auc` (`observation_count == 0`), `observed_brier`/`observed_pr_auc`, `non_burnable_violations`, and `false_spread_unaffected_mean_p`.
  - Baseline selection (`lines 820-833`): chooses lowest rolling-origin `brier_score` (tie-breaker highest `pr_auc_average_precision`).

---

## F. How the Containment Optimiser Converts Forecast Outputs into Unit Assignments

Implemented in `backend/blackout/containment_optimizer.py:180-455`:

1. **Expected Prevented Spread Grid (`_compute_expected_prevented_grid`, `lines 180-208`):**
   - `risk_signal = 0.45 * recon.p_burning + 1.00 * p_new_affected_30m + 0.65 * p_new_affected_60m` (`lines 201-205`), multiplied by 8-neighbor burnable density `nbr_factor` (`1.0..1.5`) and `terrain_factor` (`0.7..1.6`).
2. **Candidate Pool (`allocate_units_for_checkpoint`, `lines 333-341`):**
   - Selects top `180` eligible (`burnable & ~suppressed`) cells by `base_score_grid + 0.25 * recon.p_burning`.
3. **Greedy Per-Unit Assignment (`lines 349-431`):**
   - Iterates `U1`..`U6` sequentially, skipping units with `cooldown_remaining > 0`, `remaining_capacity <= 0`, or unavailable status (`line 350`), and excluding already-assigned targets (`line 372`).
   - Travel discount: `t_steps = max(0, (dist - operating_range) / speed_cells_per_step)` (`line 375`), `reach_disc = exp(-0.22 * t_steps)` (`line 376`).
   - Strategy utilities (`lines 381-398`):
     - `conventional_nearest`: `active_sig / (1 + 0.35 * dist)`
     - `probability_greedy`: `ep * reach_disc`
     - `uncertainty_aware`: `ep * reach_disc * (1 - 0.35 * u30) - 0.12 * u60 - 0.04 * t_steps`
     - `robust_ensemble`: `(ens_mean - 0.40 * ens_std) * reach_disc - 0.04 * t_steps` over a 6-member causal ensemble (`_build_robust_ensemble_grids`, `lines 211-289`: `hybrid`, `persistence`, `physics_spread`, ±25° wind cones, and sensor-uncertainty perturbation).
   - For `uncertainty_aware` and `robust_ensemble`, targets with `best_util <= 0.0` are rejected (`line 408`).

---

## G. What the Frontend Displays vs What Is Invisible to a Judge

- **Displayed in UI (`BlackoutCommandCenter.tsx`, `components/blackout/*.tsx`):**
  - Scenario (`CAL01`, `BLIND01`, `BLIND02`), Checkpoint (`18..66`), Layer (`p_burning_now`, `p_affected_now`, `p_new_affected_30m`, `p_new_affected_60m`, `uncertainty_30m`, `uncertainty_60m`), and Strategy selector (`BlackoutControlBar.tsx`).
  - 64×64 canvas heatmap with unit target circles and cell hover inspector (`BlackoutGridPanel.tsx:78-180`).
  - Packet counts, weather method, cells without direct thermal observations, mean 30m/60m uncertainty, and CSV `provenance` counts (`BlackoutSensorPanel.tsx:20-72`).
  - 6-unit table (`start`, `cap/cd`, `target`, `utility`, `exp_prev`, `travel_steps`, `reason`) plus `Exp. Prev`, `Stability`, and `Violations` (`BlackoutContainmentPanel.tsx:33-90`).
  - Offline pipeline status, runtime, traced heap MB, archive SHA-256, Git commit, and Re-run button (`BlackoutExecutionStatusBar.tsx:20-69`).
- **Invisible to a judge in the UI:**
  1. Why `hybrid_probabilistic` uses `reliability_weighted_fusion` instead of CA propagation for `p_burning_now`/`p_affected_now` (`forecast_engine.py:432`), and how `p_burning` / `p_affected` sigmoids map thermal readings (`state_reconstructor.py:213-224`).
  2. The 15 logistic features, weights, `CAL01` rolling-origin training checkpoints, and cold-start fallback formula (`forecast_engine.py:290-356, 473-486`).
  3. The 5-component uncertainty formula (`forecast_engine.py:229-244`) and the exact utility/penalty equations (`containment_optimizer.py:381-398`).
  4. `CAL01_evaluation_metrics.json` (fetched in `GET /blackout/summary` at `blackout_service.py:114` but **never rendered** in `BlackoutCommandCenter.tsx`).
  5. That `BLIND01`/`BLIND02` containment table shows **single-checkpoint static dispatch** (`allocate_units_for_checkpoint` in `blind_evaluator.py:282-292`), whereas Phase 4 `CAL01` evaluation ran a 6-step rollout (`step_units_one_timestep`).
  6. `uncertainty_penalty` is returned in `BlackoutUnitAllocation` (`blackout_service.py:280`) and TypeScript types (`types/index.ts:825`), but **omitted** from the table in `BlackoutContainmentPanel.tsx:54-88`.

---

## H. Mismatches Between Actual Algorithm and Current UI Wording

1. **`BlackoutSensorPanel.tsx:16` ("Causal T ≤ {step}") & `provenance_counts` (`BlackoutSensorPanel.tsx:62-72`):**
   - `provenance_counts` displays `"hybrid_rolling_origin_calibrated: 3890"` and `"non_burnable: 206"` (from `forecast_engine.py:496-498`), which reflects **forecast model provenance**, not per-cell sensor provenance (`observed_recent`, `observed_conflict_fused`, `unobserved_prior` from `state_reconstructor.py:346-350`), even though it sits inside the **Sensor Intelligence** panel.
2. **`BlackoutGridPanel.tsx:125` ("Green circles mark assigned unit targets"):**
   - Shows only target destinations, not the units' starting/current positions (`start_row`, `start_col`), so a judge cannot visually see unit travel distance on the grid.
3. **`BlackoutExecutionStatusBar.tsx:41` ("Traced Heap Peak: {mb} MB"):**
   - Displays Python `tracemalloc` heap peak (`55.15 MB`), not OS process `PeakWorkingSet64` (which is `null` in `offline_pipeline_report.json:25` due to Windows sandbox `GetProcessMemoryInfo` restriction).
4. **`BlackoutContainmentPanel.tsx:75` (`{spec.cooldown_steps}s`):**
   - Displays `cooldown_steps` with suffix `s` (e.g., `5s`), which looks like **5 seconds** rather than **5 simulation steps (50 minutes)**.
