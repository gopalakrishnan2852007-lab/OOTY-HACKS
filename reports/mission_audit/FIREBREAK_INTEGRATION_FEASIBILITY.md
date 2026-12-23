# FIRELINE AI — Read-Only Firebreak Integration Feasibility Audit

**Date:** 2026-12-21  
**Scope:** Read-only feasibility audit of integrating `plan_contiguous_firebreak` (`backend/simulation/multi_agent.py`) with the BLACKOUT pipeline (`forecast_engine.py`, `containment_optimizer.py`, `blind_evaluator.py`, and `fire_simulator.py`).  
**Constraint:** No code modified; existing functionality is strictly distinguished from proposed integration.

---

## Executive Summary

1. **Direct integration without an adapter is not possible:** `plan_contiguous_firebreak` (`backend/simulation/multi_agent.py:454`) expects a deterministic `FireSimulator` instance (`sim.env.wind_speed_ms`, `sim.env.wind_direction_deg`, `sim.env.elevation_m`, `sim.env.fuel_type`, `sim.rows`, `sim.cols`, and `sim.compute_ignition_probabilities(state)`), a discrete `int8` `state` grid (`FireState.UNBURNED = 0`, `BURNING = 1`, `BURNED = 2`, `SUPPRESSED = 3`), and a `targets_info` dict with `"active_burning_cells"`. BLACKOUT instead produces continuous probabilistic grids (`ForecastResult`, `ReconstructedState`), `CleanedTerrainGrid`, and `WeatherFieldState`.
2. **Conversion is feasible via a thin read-only adapter, with one important caveat:** Collapsing BLACKOUT's continuous `p_burning` / `p_affected` probabilities into a binary `active_burning_cells` list loses uncertainty and sub-threshold risk information unless thresholded carefully or unless `plan_contiguous_firebreak`'s direction-finding step is fed BLACKOUT's `p_new_affected_30m` / `p_new_affected_60m` directly.
3. **Zero changes to `FireSimulator` are required:** Both `plan_contiguous_firebreak` and `_bridge_to_4_connected` only read grid dimensions and environment arrays, and `FireSimulator` already treats `FireState.SUPPRESSED = 3` as a permanent barrier cell.
4. **Fair measurement requires a counterfactual `FireSimulator` rollout:** `blind_evaluator.py` (`BLIND01`/`BLIND02`) has no ground truth, and `calibration_truth.csv` in `run_phase4_cal01_evaluation` is static (cannot simulate downstream firebreak blocking). A fair test must run `FireSimulator` initialized from `CAL01` terrain, causal/observed weather, and `T=18` burning state.

---

## Detailed Answers (Questions 1–8)

### 1. What exact inputs does `plan_contiguous_firebreak` require?

From `backend/simulation/multi_agent.py:454–591` (**existing functionality**):

- `sim: FireSimulator` — accessed for:
  - `sim.rows`, `sim.cols`
  - `sim.env.wind_speed_ms` (2D finite array)
  - `sim.env.wind_direction_deg` (2D finite array)
  - `sim.env.elevation_m` (2D finite array)
  - `sim.env.fuel_type` (2D integer array where `0` = non-burnable)
  - `sim.env.wind_toward_vectors()` (fallback if `p_grid` yields `total_p <= 1e-6`)
  - `sim.compute_ignition_probabilities(state)`
- `state: np.ndarray` — 2D integer grid using `FireState` (`0 = UNBURNED`, `1 = BURNING`, `2 = BURNED`, `3 = SUPPRESSED`).
- `targets_info: Dict[str, Any]` — must contain `"active_burning_cells": List[Tuple[int, int]]`.
- Keyword parameters: `lead_cells: float = 2.5`, `half_span: int = 3`.

### 2. What data structures does it return?

From `backend/simulation/multi_agent.py:469–591` (**existing functionality**):

It returns a `Dict[str, Any]` containing:
- `"reliable": bool` (`len(barrier_cells) > 0` and finite inputs/direction)
- `"reason": str` (e.g., `"ok"`, `"no_active_burning_cells"`, `"non_finite_environment_fields"`, `"no_propagation_direction_from_probabilities_or_wind"`, `"no_unburned_burnable_barrier_cells_in_bounds"`)
- `"direction_source": str` (`"probability_weighted_front"` or `"observed_wind_toward_vector"`)
- `"propagation_unit_dr_dc": List[float]` (`[round(dir_r, 4), round(dir_c, 4)]`)
- `"anchor_cell": List[int]` (`[int(round(anchor_r)), int(round(anchor_c))]`)
- `"requested_cells_count": int`
- `"barrier_cells": List[Tuple[int, int]]` (4-connected unburned, burnable `(r, c)` cells)
- `"clipped_by_boundary": bool`
- `"clipped_cells_count": int`
- `"non_burnable_skipped_count": int`
- `"is_4_connected": bool`
- `"has_diagonal_gaps": bool` (`not is_4_conn`)

### 3. Can BLACKOUT forecast outputs be converted into these inputs without losing important information?

**Partially — lossy if done naively, avoidable if adapted cleanly:**

- **Existing BLACKOUT outputs (`ForecastResult` & `ReconstructedState`):** Continuous `[0, 1]` arrays `p_burning`, `p_affected`, `p_new_affected_30m`, `p_new_affected_60m`, `uncertainty_30m`, `uncertainty_60m`, plus `observation_count` and `latest_observation_age`.
- **Information lost by naive conversion:**
  1. Hard-thresholding `p_burning >= tau` into binary `active_burning_cells` and `FireState` discards **epistemic uncertainty** (`uncertainty_30m`, `uncertainty_60m`) and **partial-observability confidence** (on `CAL01`, `p_burning >= 0.3` fragments into `103–173` small components).
  2. Calling `sim.compute_ignition_probabilities(state)` replaces BLACKOUT's **calibrated `hybrid_probabilistic` 30m/60m forecast** with single-step deterministic physics probabilities from a thresholded binary grid.
- **How to preserve information (proposed):** Instead of discarding BLACKOUT probabilities inside `sim.compute_ignition_probabilities`, supply BLACKOUT's `p_new_affected_30m` (masked by `burnable_mask & ~suppressed_mask & uncertainty_gate`) as the propagation weight grid, and use `p_burning` / `p_affected` (weighted or thresholded) only to locate the active front centroid and `max_proj`.

### 4. How are terrain, burnable cells, unit positions, movement, capacity and cooldown represented?

| Concept | Existing `multi_agent.py` / `fire_simulator.py` | Existing BLACKOUT (`containment_optimizer.py` / `terrain_adapter.py`) | Compatibility |
|---|---|---|---|
| **Terrain & Burnability** | `StandardizedEnvironment`: `elevation_m`, `fuel_type` (`0` = non-burnable), `vegetation_density`, `fuel_moisture` | `CleanedTerrainGrid`: `elevation_m`, `slope_deg`, `land_cover`, `burnable_mask` (`land_cover != 'rock'`), `fuel_density`, `fuel_moisture` | **Compatible via mapping** (note: in BLACKOUT, `fuel_density == 0` is NOT used for non-burnability; `land_cover == 'rock'` is). |
| **Unit State** | `FirefightingUnit` (`multi_agent.py:85`): `row, col, speed_cells_per_step, suppression_capacity, remaining_capacity, operating_range_cells, cooldown_steps, cooldown_remaining, status (UnitStatus)` | `BlackoutUnit` (`containment_optimizer.py:80`): same core fields + `home_row, home_col, speed_m_per_min, cooldown_min` (with `ceil(cooldown_min/10)` integer steps: `U1:3, U2:4, U3:5, U4:3, U5:5, U6:4`). | **Directly compatible** (both share `UnitStatus`). |
| **Movement & Suppression** | `MultiAgentCoordinator` moves units toward `assigned_target`, suppresses within `operating_range_cells`, sets `state[r, c] = FireState.SUPPRESSED (3)` | `step_units_one_timestep` (`containment_optimizer.py:606`) moves units at `speed_cells_per_step`, sets `suppressed_mask[r, c] = True` within `1.5` cells, decrements `remaining_capacity`, triggers `cooldown_steps`. | **Compatible** (`suppressed_mask` maps 1:1 to `FireState.SUPPRESSED = 3`). |

### 5. Does the planner create physically feasible firebreaks or only geometric paths?

**Geometric 4-connected paths filtered for local burnability and unburned status — NOT verified for unit reachability or timing:**
- **What `plan_contiguous_firebreak` DOES enforce (existing):**
  - Clips to grid bounds `[0, rows) × [0, cols)`.
  - Skips non-burnable cells (`fuel_type == 0`) via `_bridge_to_4_connected` (`multi_agent.py:393–434`).
  - Filters out already-burning, burned, or suppressed cells (`state[r, c] == FireState.UNBURNED`).
  - Verifies 4-connectivity (`_check_4_connected`, no diagonal gaps).
- **What it does NOT guarantee (gap):**
  - **Time-to-build / reachability:** It does not check whether units can travel to and suppress all `barrier_cells` *before* the fire crosses the anchor line.
  - **Non-burnable gap bridging:** If skipping a non-burnable cell splits `barrier_cells` into two disconnected segments on either side of rock, `is_4_connected` becomes `False` (`has_diagonal_gaps = True`), even though rock itself is a natural barrier.
  - **Capacity sufficiency:** It does not check whether available units have enough `remaining_capacity` to complete the segment.

### 6. Can it be used without changing existing `FireSimulator` behaviour?

**Yes.**
- `plan_contiguous_firebreak` and `_bridge_to_4_connected` are pure read-only functions over `sim.env`, `sim.rows`, `sim.cols`, and `sim.compute_ignition_probabilities(state)`.
- `FireSimulator` (`fire_simulator.py:7`) already defines state `3 = contained (firebreak / suppressed barrier)` and skips `FireState.SUPPRESSED` cells during ignition attempts (`unburned_mask = state == int(FireState.UNBURNED)` at line 144).
- `blind_evaluator.py` (`BLIND01`/`BLIND02`) imports `CONTAINMENT_STRATEGIES` from `containment_optimizer.py` and does not need to be altered if any new strategy is added to `EXPERIMENTAL_STRATEGIES` (the exact pattern already used for `joint_assignment`).

### 7. What adapter would be needed?

A lightweight **read-only adapter** (proposed, e.g., `backend/blackout/firebreak_adapter.py`) with two responsibilities:
1. **Environment & State Adapter (if calling `plan_contiguous_firebreak` directly):**
   - Build a `StandardizedEnvironment` (or lightweight proxy exposing `.rows`, `.cols`, `.env.wind_speed_ms`, `.env.wind_direction_deg`, `.env.elevation_m`, `.env.fuel_type`, `.env.wind_toward_vectors()`) from `CleanedTerrainGrid` + `WeatherFieldState` (`land_cover` → `fuel_type` integer code with `0` strictly for `non_burnable_mask`).
   - Convert `ReconstructedState` + `suppressed_mask` into a discrete `FireState` array (with `SUPPRESSED = 3` where `suppressed_mask` is `True`, `BURNING = 1` where `p_burning >= tau_burn`, `BURNED = 2` where `p_affected - p_burning >= tau_burned`, `UNBURNED = 0` otherwise).
   - Better yet: expose a `p_weight_grid` override (`forecast.p_new_affected_30m`) so the planner uses BLACKOUT's calibrated forecast probabilities instead of single-step physics from a binary thresholded grid.
2. **Unit-to-Barrier Allocation Adapter:**
   - Partition `barrier_cells` across available `BlackoutUnit` instances (`U1..U6`) respecting `is_available_for_assignment()`, `remaining_capacity`, `cooldown_remaining`, and `speed_cells_per_step`, falling back to `uncertainty_aware` cell targets if `barrier_cells` is empty or unreachable before fire arrival.

### 8. What counterfactual experiment can fairly measure whether coordinated firebreaks prevent more spread?

Because `calibration_truth.csv` is a static pre-recorded trajectory (cell-wise intersection only) and `BLIND01`/`BLIND02` have no ground truth, a fair counterfactual test must:
1. **Initialize `FireSimulator` on `CAL01`:** Construct `StandardizedEnvironment` from `core_reference/terrain.csv` (`CleanedTerrainGrid`) and `CAL01` weather (`core_reference/weather.csv` / `weather_packets.csv`), seeded at checkpoint `T=18` using `CAL01`'s `affected_now` / `burning_now` state.
2. **Run a 6-step (`60 min`) causal closed-loop comparison** under identical `FireSimulator` physics, `BlackoutUnit` constraints (`U1..U6`), and `ForecastResult(T=18)` inputs across:
   - `no_intervention`
   - `conventional_nearest`
   - `probability_greedy`
   - `uncertainty_aware`
   - `robust_ensemble`
   - `joint_assignment`
   - Proposed `firebreak_coordinated` strategy
3. **Measure true counterfactual outcomes:**
   - Total burned + burning cells at `t = T + 3` (`30m`) and `t = T + 6` (`60m`) vs `no_intervention`.
   - Net cells saved per suppressed cell (multiplier `> 1.0` indicates downstream barrier blocking).
   - 4-connected barrier completion rate, breach rate, travel distance (`m`), and runtime (`s`).
