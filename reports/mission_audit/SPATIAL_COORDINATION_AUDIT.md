# FIRELINE AI — Read-Only Spatial Coordination Audit

**Date:** 2026-12-21  
**Scope:** Read-only audit of spatial coordination across `backend/blackout/containment_optimizer.py`, `backend/blackout/forecast_engine.py`, `backend/simulation/fire_simulator.py`, `backend/simulation/multi_agent.py`, and `CAL01` evaluation data (`calibration_truth.csv`, `reports/blackout_audit/phase4_cal01_containment_eval.json`).  
**Constraint:** No code or evaluation files modified; no unmeasured improvements claimed.

---

## Executive Summary

1. **BLACKOUT containment (`containment_optimizer.py`) is strictly cell-wise and geometry-blind:** It scores individual cells via `_compute_expected_prevented_grid` (`0.45 * p_burning + 1.00 * p_new_30m + 0.65 * p_new_60m` scaled by static 8-neighbor burnable count and fuel/slope) and assigns units independently (or via 1-to-1 bipartite matching in `joint_assignment`) with **no connected-component grouping, no fire-front perimeter extraction, and no 4-connected barrier planning**.
2. **Legacy `multi_agent.py` already has fire-front and barrier primitives, but BLACKOUT does not use them:** `backend/simulation/multi_agent.py` implements 8-connected incident detection (`detect_fire_incidents`), `_bridge_to_4_connected`, `_check_4_connected`, and `plan_contiguous_firebreak`, whereas `backend/blackout/containment_optimizer.py` operates purely on independent per-cell probabilities.
3. **Static `CAL01` truth evaluation cannot measure downstream barrier blocking:** `run_phase4_cal01_evaluation` scores suppression by intersecting `suppressed` cells with the static `calibration_truth.csv` grids (`suppressed & (new6_t == 1)`). Suppressing a cell only credits that 1 cell; it cannot measure whether a contiguous firebreak blocks fire from reaching downwind cells unless evaluated inside a dynamic counterfactual simulator (e.g., `FireSimulator`).

---

## Audit Findings (Questions 1–7)

### 1. How are burning and predicted affected cells spatially distributed?

Measured directly on `CAL01` (`calibration_truth.csv` and `hybrid_probabilistic` forecasts):

| Checkpoint | Ground-Truth `affected_now` (8-conn comps) | Ground-Truth `new_30m` (comps) | Ground-Truth `new_60m` (comps) | Reconstructed `p_burning >= 0.3` (comps) | Forecast `p_new_60m >= 0.2` (comps) |
|---:|---|---|---|---|---|
| `T=18` | `170` (`1` comp) | `73` (`10` comps) | `172` (`4` comps) | `129` (`103` comps) | `2437` (`15` comps) |
| `T=30` | `569` (`1` comp) | `127` (`18` comps) | `275` (`7` comps) | `200` (`133` comps) | `2270` (`27` comps) |
| `T=42` | `1211` (`1` comp) | `229` (`22` comps) | `415` (`15` comps) | `229` (`121` comps) | `2371` (`24` comps) |
| `T=54` | `2060` (`1` comp) | `226` (`35` comps) | `422` (`20` comps) | `265` (`155` comps) | `2085` (`26` comps) |
| `T=66` | `2920` (`1` comp) | `242` (`29` comps) | `409` (`16` comps) | `261` (`173` comps) | `2134` (`26` comps) |

- **Ground truth:** The true `CAL01` fire is a **single large 8-connected body** (`170 → 2920` cells), while newly affected 30m/60m cells form fragmented perimeter arcs (`4–35` components around the expanding front).
- **Partial observability:** Because thermal observations are sparse and delayed, `reconstructed_state.p_burning >= 0.3` is fragmented into **`103–173` small disconnected components**, while `p_new_affected_60m >= 0.2` forms a broad diffuse halo (`2085–2437` cells across `15–27` components).

### 2. Does the current optimiser account for connected fire regions or fire-front geometry?

**No** in `backend/blackout/containment_optimizer.py`:
- `_compute_expected_prevented_grid` (lines 184–212) only checks the immediate 8-neighbor count of static `terrain.burnable_mask` cells; it does not compute connected components of `p_burning` or `p_affected`, fire-front normals, wind-aligned head-fire corridors, or perimeter continuity.
- `allocate_units_for_checkpoint` (lines 360–603) selects the top 180 scalar cells by `exp_prev + 0.25 * recon.p_burning` and matches each unit to a single cell `(r, c)` independently (except for uniqueness `assigned_targets`).
- By contrast, `backend/simulation/multi_agent.py` (non-BLACKOUT) **does** implement 8-connected incident grouping (`detect_fire_incidents`) and 4-connected barrier geometry (`_bridge_to_4_connected`, `_check_4_connected`, `plan_contiguous_firebreak`), but these are not used in BLACKOUT.

### 3. Are nearby unit assignments redundant?

Measured across all 5 `CAL01` checkpoints (`h = 1..6`, `hybrid_probabilistic`):

| Strategy | Min Inter-Unit Target Distance (cells) | Step-Pairs Within `<= 2.0` Cells | Total Suppressed Cells (5 ckpts) |
|---|---:|---:|---:|
| `conventional_nearest` | `1.00` | `8` | `88` |
| `probability_greedy` | `1.00` | `1` | `138` |
| `uncertainty_aware` | `4.47` | `0` | `138` |
| `robust_ensemble` | `7.00` | `0` | `146` |

- Under `conventional_nearest` (and once under `probability_greedy`), two units target adjacent cells (`dist = 1.00`). Because `CAL01` evaluates cell-by-cell hits without spatial redundancy penalties or coupled barrier rewards, adjacent targeting in `conventional_nearest` can either over-concentrate on one local cluster while leaving other sectors unguarded, or fail to form a closed line.
- Under `uncertainty_aware` and `robust_ensemble`, perimeter starting positions (`U1..U6` at corners/mid-edges) keep inter-unit targets separated (`>= 4.47` cells), meaning units act as **6 isolated point suppressors** rather than coordinating a connected firebreak.

### 4. Can multiple units unintentionally target adjacent cells without meaningful combined benefit?

**Yes.**
- Nothing in `allocate_units_for_checkpoint` models **diminishing returns** (spatial overlap penalty) when two units suppress adjacent or nearby cells, nor does anything reward **synergy** when adjacent suppressed cells bridge a 4-connected barrier across a head-fire corridor.
- Under `fire_simulator.py` (line 11), fire spreads across **8-connected Moore neighbors**. Therefore:
  - Suppressing two isolated cells in the middle of an open front without closing diagonal gaps leaves 8-connected paths open for fire to flank around both cells.
  - Conversely, having two units target adjacent cells on a low-priority flank wastes travel and capacity if neither cell is part of a closed 4-connected cut.

### 5. Can coordinated firebreak placement be represented using the existing data?

**Yes, with existing data only**—no unavailable physical capabilities are needed:
- **Grid & terrain (`CleanedTerrainGrid`):** `64×64` grid (`100 m` resolution), `burnable_mask`, `non_burnable_mask` (natural barriers such as rock/water that can anchor firebreak endpoints), `slope_deg`, `fuel_density`, `fuel_moisture`.
- **Weather & spread (`WeatherFieldState`, `ForecastResult`):** `wind_u_east_ms`, `wind_v_north_ms`, `p_burning_now`, `p_affected_now`, `p_new_affected_30m`, `p_new_affected_60m`, `uncertainty_30m`, `uncertainty_60m`.
- **Existing unit actions (`BlackoutUnit`, `step_units_one_timestep`):** Units already move at `speed_cells_per_step`, suppress cells within `operating_range_cells` (`1.5`), and mark `suppressed_mask[tr, tc] = True` (`FireState.SUPPRESSED = 3` in `fire_simulator.py`, which acts as a permanent firebreak).
- **Existing barrier primitives (`multi_agent.py`):** `_bridge_to_4_connected` and `_check_4_connected` already convert target polylines into gap-free 4-connected barriers anchored on `burnable_mask`.

### 6. Does the evaluation dataset contain enough information to measure coordinated containment?

**Partially — only for cell-wise hits, NOT for dynamic barrier blocking:**
- **What `calibration_truth.csv` CAN measure:** Exact static ground-truth `affected_now`, `new_affected_3`, and `new_affected_6` at checkpoints `18, 30, 42, 54, 66`, allowing cell-wise `true_hit_30`, `true_hit_60`, and `false_intervention_rate` (`suppressed & (new6_t == 0) & (aff_now_t == 0)`).
- **What `calibration_truth.csv` CANNOT measure:** Because `calibration_truth.csv` is a **static pre-recorded trajectory without intervention**, `run_phase4_cal01_evaluation` (lines 761–772 of `containment_optimizer.py`) cannot simulate fire being blocked behind a 4-connected barrier. Suppressing a cell that blocks 40 downwind cells only receives credit for `1` cell in `calibration_truth.csv`.
- **How to measure true coordinated containment without inventing data:** Run a counterfactual `FireSimulator` rollout initialized from `CAL01` `terrain` (`core_reference/terrain.csv`), `weather` (`core_reference/weather.csv` / `weather_packets.csv`), and the `CAL01` `T=18` burning state, comparing `no_intervention` vs `uncertainty_aware` vs a coordinated spatial strategy under identical physics. (Note: `BLIND01` and `BLIND02` have no ground truth and must never be used for tuning or evaluation.)

### 7. What spatial coordination strategy could be implemented without inventing unavailable physical capabilities?

A **Sector-Partitioned 4-Connected Barrier & Overlap-Aware Dispatch (`spatial_barrier_coord`)** strategy that uses only existing `CleanedTerrainGrid`, `ForecastResult`, `WeatherFieldState`, and `BlackoutUnit` capabilities:
1. Extract high-risk predicted expansion fronts (`p_new_affected_30m` / `p_new_affected_60m`) and anchor 4-connected barrier segments perpendicular to the causal wind vector (`wind_u_east_ms`, `wind_v_north_ms`), reusing `_bridge_to_4_connected` semantics.
2. Partition the front into spatially coherent sectors/segments (or use submodular diminishing returns on overlapping suppression footprints) so units build contiguous 4-connected cuts anchored to `non_burnable_mask` or existing `suppressed_mask` cells rather than isolated point hits.

---

## Proposed Experimental Strategy

### 1. Mathematical Objective
Given available units $U_{\text{avail}}$, already suppressed cells $S_t$, and candidate burnable cells $C_t$, select target assignment $A = \{(u, c_u)\}_{u \in U_{\text{avail}}}$ maximizing:

$$J(A) = \sum_{u \in U_{\text{avail}}} \Big[ U_{\text{cell}}(u, c_u) + \lambda_{\text{anchor}} \cdot \mathbf{1}_{\text{4-adj}}(c_u, S_t \cup N_{\text{nb}}) \Big] + \lambda_{\text{chain}} \sum_{\substack{u \neq v \\ \|c_u - c_v\|_1 = 1}} b_{\text{corridor}}(c_u, c_v) - \lambda_{\text{overlap}} \sum_{u < v} \exp\!\left(-\frac{\|c_u - c_v\|_2^2}{2\sigma^2}\right)$$

where:
- $U_{\text{cell}}(u, c) = E_{\text{prev}}(c)\,\text{reach}(u, c)\,(1 - 0.35\,u_{30}(c)) - 0.12\,u_{60}(c) - 0.04\,t_{\text{steps}}(u, c)$ is the existing `uncertainty_aware` cell utility.
- $\mathbf{1}_{\text{4-adj}}(c, S_t \cup N_{\text{nb}})$ rewards extending an existing suppressed line $S_t$ or anchoring to `non_burnable_mask` ($N_{\text{nb}}$) without diagonal gaps.
- $b_{\text{corridor}}(c_u, c_v)$ rewards orthogonal adjacency only when both cells lie across a high-risk downwind corridor (preventing diagonal Moore leaks).
- $-\lambda_{\text{overlap}} \exp(-\|c_u - c_v\|_2^2 / 2\sigma^2)$ penalizes redundant clustering on the same local hotspot when multiple fronts or flank sectors exist.

### 2. Constraints
- **Unit & physical constraints:** Identical to `allocate_units_for_checkpoint` and `step_units_one_timestep` (`is_available_for_assignment()`, `remaining_capacity > 0`, `cooldown_remaining == 0`, integer cooldowns `U1:3, U2:4, U3:5, U4:3, U5:5, U6:4`, `speed_cells_per_step`, `operating_range_cells`, grid bounds `64×64`, `burnable_mask`, unique targets).
- **Causality:** Uses only `ReconstructedState(T)`, `ForecastResult(T)`, `WeatherFieldState(T)` (`available_step <= T`), and `CleanedTerrainGrid`.

### 3. Baseline Comparison
Evaluate against all existing strategies under identical checkpoints (`18, 30, 42, 54, 66`) and forecast inputs (`hybrid_probabilistic` and `physics_spread`):
- `no_intervention`
- `conventional_nearest`
- `probability_greedy`
- `uncertainty_aware`
- `robust_ensemble`
- `joint_assignment`

### 4. Evaluation Metrics
1. **Static `CAL01` truth metrics (existing Phase 4 harness):** `mean_actual_prevented_30m`, `mean_actual_prevented_60m`, `mean_containment_rate`, `mean_false_intervention_rate`, `mean_travel_distance_m`, `mean_resource_utilisation`, `total_cooldown_violations`, `total_allocation_conflicts`, `total_runtime_seconds`.
2. **Spatial geometry metrics (new):**
   - **4-connected barrier ratio:** Fraction of suppressed cells belonging to a 4-connected component of size $\ge 3$ or anchored to `non_burnable_mask`.
   - **Diagonal-gap count:** Number of 8-adjacent suppressed pairs lacking an orthogonal bridge.
   - **Inter-unit spacing:** Minimum and mean pairwise target distance.
3. **Counterfactual dynamic `FireSimulator` metrics (recommended companion benchmark):** Final burned area reduction vs `no_intervention` and perimeter breach count over a 6-step (`60 min`) `FireSimulator` rollout.

### 5. Possible Failure Modes
1. **Static-truth evaluation blind spot:** Under `calibration_truth.csv` alone, building a 4-connected firebreak ahead of the front can score *worse* on `false_intervention_rate` if the fire would have reached those cells at `t > T + 6` or if the firebreak blocks spread in reality but static truth still counts downwind cells as burned.
2. **Over-dispersal vs. breach risk:** A large overlap penalty $\lambda_{\text{overlap}}$ could pull units away from a fast-moving head fire onto low-value flanks, whereas too large $\lambda_{\text{chain}}$ could trap units in slow barrier building while uncontained spots ignite nearby.
3. **Partial-observability misalignment:** Because `reconstructed_state` has `103–173` fragmented high-probability components on `CAL01`, chaining barriers around noisy thermal packets could misplace firebreaks if uncertainty gating (`u30`, `u60`) is weakened.
