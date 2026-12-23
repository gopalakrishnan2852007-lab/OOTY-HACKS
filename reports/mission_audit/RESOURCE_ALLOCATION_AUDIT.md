# FIRELINE AI — Multi-Unit Containment Allocation Audit & Joint-Assignment Design

**Audit Scope:** Read-only optimization audit of `backend/blackout/containment_optimizer.py` (cross-referenced with `forecast_engine.py`, `multi_agent.py`, `blind_evaluator.py`, `resources.csv`, and `reports/blackout_audit/phase4_cal01_containment_eval.json`).  
**Constraint Compliance:** No code, tests, or parameters were modified. Measured findings are strictly separated from proposed ideas.

---

## Part 1 — Audit of the Existing Allocator (`containment_optimizer.py`)

### 1. Candidate Target Cell Selection (`lines 310, 333-341`)
- Eligible mask: `eligible_mask = terrain.burnable_mask & (~suppressed_mask)` (`line 310`), excluding `rock` cells and already-suppressed cells.
- Scoring grid: `base_score_grid = ens_mean if strategy == "robust_ensemble" else exp_prev` (`line 334`), where `exp_prev` is computed by `_compute_expected_prevented_grid` (`lines 180-208`):
  - `risk_signal = 0.45 * recon.p_burning + 1.00 * forecast.p_new_affected_30m + 0.65 * forecast.p_new_affected_60m` (`lines 201-205`).
  - Multiplied by `nbr_factor` (`1.0 + 0.5 * burnable_neighbors / 8`, `lines 186-191`) and `terrain_factor` (`0.7 + 0.6 * local_fuel_slope`, `lines 193-199`).
- Pool truncation: `cand_score = np.where(eligible_mask, base_score_grid + 0.25 * recon.p_burning, -1.0)` (`line 335`), sorted descending and truncated to the **top 180** positive cells (`lines 336-341`).
- **Implication:** Any burnable cell outside the global top 180 by `base_score_grid + 0.25 * p_burning` is never considered, even if it sits immediately adjacent to a distant unit.

### 2. Target Utility Calculation (`lines 381-399`)
Inside `allocate_units_for_checkpoint` (`lines 292-455`), each strategy evaluates candidate `(r, c)` for unit `u` as:
- **`conventional_nearest` (`lines 381-387`):** `active_sig = recon.p_burning[r, c]` (fallback `0.5 * recon.p_affected[r, c]` if `< 0.08`); `util = active_sig / (1.0 + 0.35 * dist)`, `unc_pen = 0.0`.
- **`probability_greedy` (`lines 388-390`):** `util = ep * reach_disc`, `unc_pen = 0.0`.
- **`uncertainty_aware` (`lines 391-393`):** `unc_pen = 0.35 * u30 * ep * reach_disc + 0.12 * u60`; `util = ep * reach_disc * (1.0 - 0.35 * u30) - 0.12 * u60 - 0.04 * t_steps`.
- **`robust_ensemble` (`lines 394-398`):** `unc_pen = 0.40 * s_val * reach_disc`; `util = (m_val - 0.40 * s_val) * reach_disc - 0.04 * t_steps`, where `m_val` and `s_val` are the mean and standard deviation across the 6-member causal ensemble (`_build_robust_ensemble_grids`, `lines 211-289`).
- For `uncertainty_aware` and `robust_ensemble`, if `best_util <= 0.0`, the unit is left unassigned (`"no_positive_utility_target"`, `lines 408-414`).

### 3. Travel Distance and Reachability (`lines 145, 374-376, 496-506`)
- Unit speed conversion (`load_blackout_units`, `line 145`): `speed_cells_per_step = (speed_m_per_min * 10.0) / 100.0` (`U1`: 9.0, `U2`: 8.0, `U3`: 7.0, `U4`: 10.0, `U5`: 6.0, `U6`: 8.5 cells/step).
- Distance (`line 374`): Euclidean grid distance `dist = math.hypot(r - u.row, c - u.col)`.
- Travel steps to enter operating range (`line 375`): `t_steps = max(0.0, (dist - u.operating_range_cells) / max(u.speed_cells_per_step, 1e-6))`, with `operating_range_cells = 1.5` (`line 91`).
- Reachability discount (`line 376`): `reach_disc = math.exp(-0.22 * t_steps)`.
- Movement execution (`step_units_one_timestep`, `lines 496-506`): advances along the straight-line vector clipped to `speed_cells_per_step` and rounded to `[0, 63]`; no terrain-speed penalty or obstacle routing is applied.

### 4. Capacity, Cooldown, and Availability Enforcement (`lines 98-103, 149, 350-363, 473-520`)
- **Availability (`is_available_for_assignment`, `lines 98-103`):** Requires `status in {AVAILABLE, MOVING, FIGHTING}`, `cooldown_remaining == 0`, and `remaining_capacity > 0`. Unavailable units are skipped (`lines 350-363`).
- **Cooldown conversion (`line 149`):** `cooldown_steps = int(math.ceil(cd_min / 10.0))` (`U1:3`, `U2:4`, `U3:5`, `U4:3`, `U5:5`, `U6:4`).
- **Capacity exhaustion & transition (`lines 509-519`):** Suppressing an un-suppressed cell within `operating_range_cells` decrements `remaining_capacity` by 1; when `remaining_capacity == 0`, `cooldown_remaining = cooldown_steps`, `status = UnitStatus.COOLDOWN`, and `assigned_target = None`. When `cooldown_remaining` reaches `0` (`lines 477-480`), capacity resets to `suppression_capacity`.

### 5. How Greedy Assignment Selects Targets for `U1`–`U6` (`lines 349-431`)
- `allocate_units_for_checkpoint` loops over `units` in their input list order (`U1, U2, U3, U4, U5, U6` from `core_reference/resources.csv`), picks `argmax_{(r, c) ∉ assigned_targets} util(u, r, c)`, and adds `best_target` to `assigned_targets` (`lines 349-418`).
- `MultiAgentCoordinator._assign_conventional` (`backend/simulation/multi_agent.py:1536`) similarly sorts units by `unit_id` and assigns greedily in fixed order.

### 6. Can Assigning One Unit First Disadvantage Another Unit?
**Yes (verified structurally in `lines 349-418`).** Because `U1` (`C0000`) is always evaluated first and `U6` (`C2048`, mid-west edge `(32, 0)`) last:
- If `U1` claims a high-value cell near the middle of the map that is almost equally attractive to `U1` and `U6`, `U1` locks it into `assigned_targets`, forcing `U6` onto a second-best cell (or vice versa, `U1` takes a cell `U5` at `(0, 32)` could reach faster), even when swapping `(U1, U6)` targets would increase total `sum(utility)` and reduce total `travel_steps`.

### 7. Can Multiple Units Be Assigned to Globally Inefficient Targets?
**Yes.** Two structural mechanisms cause global inefficiency:
1. **Sequential greedy order dependence:** Maximizing `u_i` sequentially does not maximize `sum_i util(u_i, target_i)` across all 6 units.
2. **Spatial clustering without minimum separation:** `assigned_targets` (`line 343`) only forbids selecting the exact same `(r, c)` cell; two units can still be assigned to adjacent cells `(r, c)` and `(r, c+1)` whose expected-prevented-spread neighborhoods overlap, double-counting `nbr_factor` in `_compute_expected_prevented_grid`.

### 8. How `probability_greedy`, `uncertainty_aware`, and `robust_ensemble` Differ
- `probability_greedy`: Maximizes `ep * reach_disc` (ignores `u30`, `u60`, `t_steps` linear penalty, and ensemble variance).
- `uncertainty_aware`: Multiplies `ep * reach_disc` by `(1 - 0.35 * u30)` and subtracts `0.12 * u60 + 0.04 * t_steps`, rejecting `util <= 0`.
- `robust_ensemble`: Replaces `ep` with 6-member ensemble mean `ens_mean`, subtracts `0.40 * ens_std * reach_disc + 0.04 * t_steps`, and rejects `util <= 0`.

### 9. Measured Results (`reports/blackout_audit/phase4_cal01_containment_eval.json`)
Mean across all 5 `CAL01` checkpoints (`18, 30, 42, 54, 66`, 6-step rollout per checkpoint, `0` cooldown violations, `0` allocation conflicts):

| Forecast Input | Strategy | Cum. Affected | New 30m | New 60m | Suppressed | Travel (m) | Actual Prev. 30m / 60m | False Int. Rate |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| — | `no_intervention` | 1724.6 | 179.4 | 338.6 | 0.0 | 0 | 0.0 / 0.0 | 0.000 |
| `hybrid_probabilistic` | `conventional_nearest` | **1710.4** | 179.4 | 338.2 | 17.6 | 21,831 | 0.0 / 0.4 | **0.209** |
| `hybrid_probabilistic` | `probability_greedy` | **1710.4** | 179.2 | **336.2** | 27.6 | 16,522 | 0.2 / **2.4** | 0.493 |
| `hybrid_probabilistic` | `uncertainty_aware` | 1711.4 | 179.2 | 336.4 | 27.6 | **16,224** | 0.2 / 2.2 | 0.522 |
| `hybrid_probabilistic` | `robust_ensemble` | 1711.2 | **179.0** | 336.6 | 29.2 | 16,428 | **0.4** / 2.0 | 0.543 |
| `physics_spread` | `conventional_nearest` | 1712.8 | 179.4 | 338.2 | 16.6 | 22,028 | 0.0 / 0.4 | **0.311** |
| `physics_spread` | `probability_greedy` | **1711.0** | 179.2 | **336.0** | 27.6 | 17,618 | 0.2 / **2.6** | 0.506 |
| `physics_spread` | `uncertainty_aware` | 1711.4 | 179.2 | 336.4 | 28.6 | 16,713 | 0.2 / 2.2 | 0.543 |
| `physics_spread` | `robust_ensemble` | 1711.2 | **179.0** | 336.2 | 29.2 | **16,583** | **0.4** / 2.4 | 0.540 |

**Key empirical takeaway:** Forecast-driven strategies cut travel distance by ~20–25% and prevent `5×–6.5×` more 60m spread (`2.0–2.6` vs `0.4`) than `conventional_nearest`, **but `uncertainty_aware` and `robust_ensemble` do not beat `probability_greedy` on 60m prevented spread** because penalizing `u30`/`u60` pushes units away from uncertain outer fire-front flanks.

### 10. Cases Where Joint Assignment Could Outperform Greedy Assignment
1. **Symmetric / equidistant high-value frontier cells:** When two units compete for two nearby high-utility cells, sequential greedy lets the lower-ID unit (`U1`–`U3`) take the cell closest to `U5`/`U6`, increasing total travel steps.
2. **Heterogeneous speeds & capacities (`U4` at `10.0` cells/step vs `U5` at `6.0` cells/step):** Greedy lets slower `U5` (evaluated before `U6`) or `U1` claim distant targets, whereas joint assignment pairs fast `U4` (`100 m/min`) with distant downwind flanks and slower `U5`/`U3` with nearer targets.
3. **Partial availability / post-cooldown re-entry:** When only 2–3 units are available after cooldown, joint assignment with a soft idle option avoids forcing a suboptimal pairing.

---

## Part 2 — Proposed Joint-Assignment Algorithm (Design Only)

### Formulation: Constrained Rectangular Bipartite Matching (Hungarian / Jonker-Volgenant)
Given `K ≤ 6` available units (`is_available_for_assignment() == True`) and `M ≤ 180` eligible candidate cells `(r_j, c_j)`:

1. **Utility Matrix `U ∈ ℝ^{K × (M + K)}`:**
   - For each real candidate `j ∈ {1..M}`, compute `U[i, j]` using the exact strategy utility formula (`probability_greedy`, `uncertainty_aware`, or `robust_ensemble`), incorporating travel cost (`t_steps`), expected prevented spread (`ep`), and uncertainty penalty (`unc_pen`).
   - Append `K` **dummy idle columns** (`j = M + i` with `U[i, M + i] = 0.0`, and `-∞` for `j = M + k, k ≠ i`) so any unit whose best feasible target has `util <= 0` can cleanly stay idle without forcing a negative-utility dispatch.
2. **Hard Compatibility & Constraints:**
   - Unavailable units (`cooldown_remaining > 0` or `remaining_capacity <= 0`) are excluded before building `U` (capacity/cooldown constraints preserved 100%).
   - Non-burnable (`rock`) and `already_suppressed` cells are excluded from `{1..M}`.
   - One-to-one matching guarantees **zero duplicate target assignments**.
   - Optional spatial-diversity refinement: if two selected targets are within `1` cell (`Chebyshev <= 1`), re-solve or apply a small overlap discount (`-0.15 * ep`) in a 2-pass matching so units cover distinct fire-front sectors.
3. **Solver & Complexity (8 GB RAM CPU-safe):**
   - A `6 × 186` rectangular assignment problem solved via pure-NumPy Hungarian / `scipy.optimize.linear_sum_assignment` (or pure-Python/NumPy O(K²M) shortest-augmenting-path solver to stay 100% `scipy`-free under Windows Application Control) takes `< 1 ms` per checkpoint.

---

## Part 3 — Fair Benchmark Methodology

To evaluate joint assignment fairly against the existing greedy allocator without altering `FireSimulator`, `ForecastResult`, or `CAL01` truth:
1. **Identical Inputs:** Run `run_phase4_cal01_evaluation` (`containment_optimizer.py:524-679`) across all 5 `CAL01` checkpoints `(18, 30, 42, 54, 66)`, both `hybrid_probabilistic` and `physics_spread` forecasts, identical `load_blackout_units()` (`U1`–`U6`), and identical 6-step `step_units_one_timestep` rollouts.
2. **Identical Metrics:** Compare `mean_cumulative_affected_cells`, `mean_newly_affected_30m`, `mean_newly_affected_60m`, `mean_containment_rate`, `mean_travel_distance_m`, `mean_resource_utilisation`, `mean_actual_prevented_30m/60m`, `mean_false_intervention_rate`, `total_cooldown_violations` (must remain `0`), `total_allocation_conflicts` (must remain `0`), and per-checkpoint wall-clock runtime.
3. **Acceptance Criterion:** Adopt joint assignment only if it achieves `>=` `actual_prevented_60m` and `<=` `mean_travel_distance_m` across both `hybrid_probabilistic` and `physics_spread` without increasing `false_intervention_rate` or violating any resource/causality invariant.
