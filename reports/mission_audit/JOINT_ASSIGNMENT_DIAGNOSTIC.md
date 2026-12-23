# BLACKOUT `joint_assignment` Read-Only Diagnostic Report

**Date:** 2026-12-21  
**Scope:** Read-only comparison of `joint_assignment` vs `uncertainty_aware` across all 5 `CAL01` checkpoints (`18, 30, 42, 54, 66`) and all 6 causal dispatch steps (`h = 1..6`) for both `hybrid_probabilistic` and `physics_spread` forecasts.  
**Files inspected:** `backend/blackout/containment_optimizer.py`, `backend/tests/test_blackout_phase4.py`, `reports/blackout_audit/phase4_cal01_containment_eval.json`.

---

## Executive Summary

1. **Algorithmic correctness is verified:** `joint_assignment` builds the exact same per-unit, per-candidate utility matrix as `uncertainty_aware` (`ep * reach_disc * (1 - 0.35 * u30) - 0.12 * u60 - 0.04 * t_steps`), appends dedicated `0.0`-utility dummy idle columns so negative-utility targets are never forced, and solves exact maximum-weight bipartite matching via `_solve_max_weight_bipartite`. In the controlled unit test `test_12_joint_assignment_beats_greedy_on_swap_scenario`, `joint_assignment` strictly outperforms `uncertainty_aware` when unit ordering causes greedy contention (`U1 -> (20,14), U2 -> (20,16)` vs greedy `U1 -> (20,16), U2 -> (20,14)`).
2. **Measured `CAL01` performance is identical to `uncertainty_aware` (except runtime):** Across all 60 dispatch steps (`2 forecast methods × 5 checkpoints × 6 steps`), `joint_assignment` produces **0 assignment differences** relative to `uncertainty_aware`, resulting in identical prevented-spread, true-hit, containment-rate, travel-distance, resource-utilisation, and false-intervention metrics, at ~1.7–1.9× the runtime (`0.1295s` vs `0.0677s` for `hybrid_probabilistic`; `0.1212s` vs `0.0700s` for `physics_spread`).
3. **Root cause of `CAL01` parity:**
   - **Spatial separation of the 6 units:** `U1..U6` start at widely separated grid perimeter positions: `(0,0)`, `(0,63)`, `(63,0)`, `(63,63)`, `(0,32)`, and `(32,0)`.
   - **57/60 steps have zero top-1 contention:** In 57 of the 60 dispatch steps, all 6 available units have **6 distinct top-1 targets** (`unique_pos_top1 = 6/6`), so greedy selection and global maximum-weight matching are mathematically guaranteed to pick the exact same 6 targets.
   - **In the 3/60 steps with top-1 contention, greedy order already matches the global optimum:** In `hybrid_probabilistic (T=54, h=5)`, `physics_spread (T=54, h=5)`, and `physics_spread (T=66, h=3)`, `U1` and `U6` share the same `#1` target, but `U1` (evaluated first in greedy order) has a strictly larger `#1 - #2` utility margin (`0.30777` vs `0.05355`, `0.12663` vs `0.02763`, and `0.21013` vs `0.02556`). Therefore, keeping `U1` on `#1` and assigning `U6` to `#2` is already the globally optimal bipartite matching.

---

## 1. Exact Unit-to-Target Assignments (`CAL01`, `h = 1..6`)

Every checkpoint `T ∈ {18, 30, 42, 54, 66}` and step `h ∈ {1..6}` produced `total_step_diffs = 0` between `uncertainty_aware` and `joint_assignment` for both `hybrid_probabilistic` and `physics_spread`.

Selected step `h=1` top-1 assignments (identical for both strategies):

### `hybrid_probabilistic` (`h=1`)
| Checkpoint | `U1` | `U2` | `U3` | `U4` | `U5` | `U6` |
|---:|---|---|---|---|---|---|
| `T=18` | `(13, 14)` (`0.55719`) | `(4, 62)` (`0.85043`) | `(58, 11)` (`0.51256`) | `(48, 43)` (`0.61828`) | `(5, 34)` (`0.89377`) | `(34, 12)` (`0.76010`) |
| `T=30` | `(5, 10)` (`0.62883`) | `(11, 50)` (`0.58456`) | `(58, 11)` (`0.35597`) | `(51, 52)` (`0.47664`) | `(16, 37)` (`0.54456`) | `(35, 14)` (`0.72033`) |
| `T=42` | `(2, 11)` (`0.81168`) | `(1, 62)` (`0.82920`) | `(58, 6)` (`0.48745`) | `(53, 53)` (`0.54473`) | `(10, 31)` (`0.57368`) | `(29, 11)` (`1.01533`) |
| `T=54` | `(6, 13)` (`0.71273`) | `(23, 53)` (`0.34822`) | `(63, 2)` (`0.74095`) | `(60, 63)` (`0.68545`) | `(6, 26)` (`0.49045`) | `(31, 6)` (`0.78122`) |
| `T=66` | `(6, 13)` (`0.84712`) | `(3, 58)` (`1.14892`) | `(58, 11)` (`0.81035`) | `(60, 61)` (`0.62104`) | `(12, 28)` (`0.83952`) | `(30, 1)` (`0.91651`) |

### `physics_spread` (`h=1`)
| Checkpoint | `U1` | `U2` | `U3` | `U4` | `U5` | `U6` |
|---:|---|---|---|---|---|---|
| `T=18` | `(13, 14)` (`0.82816`) | `(4, 62)` (`1.01413`) | `(58, 11)` (`0.74652`) | `(60, 61)` (`0.83113`) | `(5, 34)` (`1.12292`) | `(34, 12)` (`0.86921`) |
| `T=30` | `(5, 10)` (`0.85876`) | `(1, 62)` (`0.82412`) | `(58, 11)` (`0.57090`) | `(59, 43)` (`0.49588`) | `(2, 29)` (`0.89691`) | `(35, 14)` (`0.93159`) |
| `T=42` | `(2, 11)` (`1.05387`) | `(1, 62)` (`1.08718`) | `(58, 6)` (`0.71796`) | `(44, 42)` (`0.62768`) | `(2, 29)` (`0.86778`) | `(29, 11)` (`1.23426`) |
| `T=54` | `(6, 13)` (`0.89986`) | `(3, 52)` (`0.57654`) | `(63, 2)` (`0.89972`) | `(60, 61)` (`0.85574`) | `(5, 34)` (`0.71145`) | `(31, 6)` (`0.94131`) |
| `T=66` | `(6, 13)` (`1.06367`) | `(3, 58)` (`1.45203`) | `(58, 11)` (`1.04852`) | `(60, 61)` (`0.97336`) | `(12, 28)` (`1.08649`) | `(30, 1)` (`1.23632`) |

---

## 2. Per-Unit Utility Values & Contention Analysis

Across all 60 steps, `avail = 6` at every step (no unit exhausted capacity or entered cooldown within the 6-step horizon, because `suppression_capacity >= 6` for all units `U1..U6`).

- **57 of 60 steps:** `unique_pos_top1 = 6/6`. Every unit's `#1` candidate is distinct, so no contention occurs.
- **3 of 60 steps with `#1` contention (`unique_pos_top1 = 5/6`):**

| Forecast | Checkpoint & Step | Contending Units | Shared `#1` Target | `U1` `#1` / `#2` (Margin) | `U6` `#1` / `#2` (Margin) | Optimal Matching Total vs Swapped Total |
|---|---|---|---|---|---|---|
| `hybrid_probabilistic` | `T=54, h=5` | `U1@(20,14)`, `U6@(29,11)` | `(18, 15)` | `0.99979` / `0.69202` (**`0.30777`**) | `0.72071` / `0.66717` (`0.05355`) | **`1.66696`** vs `1.41273` |
| `physics_spread` | `T=54, h=5` | `U1@(18,15)`, `U6@(21,14)` | `(16, 15)` | `0.97131` / `0.84468` (**`0.12663`**) | `0.87635` / `0.84872` (`0.02763`) | **`1.82003`** vs `1.72103` |
| `physics_spread` | `T=66, h=3` | `U1@(6,13)`, `U6@(28,8)` | `(13, 14)` | `1.41731` / `1.20719` (**`0.21013`**) | `1.05195` / `1.02639` (`0.02556`) | **`2.44370`** vs `2.25914` |

In all three contention cases, `U1` (evaluated first in `U1..U6` greedy order) has a 4.6×–8.2× larger `#1 - #2` utility margin than `U6`, so the greedy choice (`U1 -> #1`, `U6 -> #2`) is already the exact global optimum.

---

## 3. Candidate Overlap Between Units

- The candidate pool has `180` eligible cells at every `h=1` step (`448–678` positive utility entries out of `1080` unit-candidate pairs).
- Pairwise overlap among units' top-5 positive-utility candidates ranges from `0` to `8` pairs per step (most frequently `1–4` pairs, typically between adjacent-quadrant units such as `U1` and `U6`, or `U1` and `U5`).
- Despite top-5 overlap, the travel-discount term (`exp(-0.22 * t_steps)`) and step penalty (`-0.04 * t_steps`) strongly anchor each unit to hotspots in its own spatial sector, keeping top-1 targets disjoint in 95% of steps.

---

## 4. Does the Hungarian Solver Actually Change Assignments?

- **On `CAL01`:** **No** (0 of 60 steps changed).
- **On synthetic contention (`test_12_joint_assignment_beats_greedy_on_swap_scenario`):** **Yes.** When `U1@(20,15)` and `U2@(20,17)` both prefer `(20,16)` (`U1` margin `0.0802`, `U2` margin `0.4175`), greedy assigns `U1 -> (20,16)` and forces `U2 -> (20,14)` (total utility `1.1075`), whereas `joint_assignment` swaps to `U1 -> (20,14)` and `U2 -> (20,16)` (total utility `1.4448`).

---

## 5. Dummy Idle Assignments

- In `allocate_units_for_checkpoint` (`backend/blackout/containment_optimizer.py`, lines 460–470), each available unit `r_i` is given a dedicated dummy column `cand_count + r_i` with utility `0.0`, and any match with `util_mat[r_i, col_j] <= 0.0` produces `target_row=None, target_col=None, reason="no_positive_utility_target"`.
- **On `CAL01`:** `idle_ua = 0` and `idle_ja = 0` across all 60 steps because every available unit has multiple positive-utility candidates (`448–678 / 1080` positive entries).
- **On zero-risk / high-uncertainty grids (`test_13_joint_assignment_constraints_idle_and_determinism`):** All 6 units cleanly select the dummy idle assignment (`target_row is None`).

---

## 6. Tie-Breaking & Candidate Ordering

- Across all 60 `CAL01` steps, `ties = 0` between each unit's `#1` and `#2` candidates (`|u_1 - u_2| >= 1e-9`).
- Candidate ordering (`cand_score` descending top-180) is identical between `uncertainty_aware` and `joint_assignment`, and does not explain parity—parity is explained by disjoint top-1 preferences (57/60 steps) and greedy-optimal margins (3/60 steps).

---

## 7. Objective Matrix Fidelity

Comparing lines 443–459 (`joint_assignment`) against lines 538–541 (`uncertainty_aware`) in `backend/blackout/containment_optimizer.py`:
- Both compute:
  - `dist = math.hypot(r - u.row, c - u.col)`
  - `t_steps = max(0.0, (dist - u.operating_range_cells) / max(u.speed_cells_per_step, 1e-6))`
  - `reach_disc = math.exp(-0.22 * t_steps)`
  - `unc_pen = 0.35 * u30 * ep * reach_disc + 0.12 * u60`
  - `util = ep * reach_disc * (1.0 - 0.35 * u30) - 0.12 * u60 - 0.04 * t_steps`
- `util_mat[r_i, c_j]`, `exp_mat[r_i, c_j]`, `pen_mat[r_i, c_j]`, and `tstep_mat[r_i, c_j]` match `uncertainty_aware` identically.

---

## 8. Travel Distance & Prevented-Spread Scoring Consistency

Inspecting `reports/blackout_audit/phase4_cal01_containment_eval.json` across all 10 `(forecast_method, checkpoint)` pairs (`per_checkpoint`):
- **Every non-runtime field** (`cumulative_affected_cells`, `newly_affected_30m_cells`, `newly_affected_60m_cells`, `containment_rate`, `suppressed_cells`, `travel_distance_m`, `resource_utilisation`, `cooldown_violations`, `allocation_conflicts`, `expected_prevented_spread`, `actual_prevented_30m`, `actual_prevented_60m`, `actual_true_hits_60m`, `decision_stability`, `false_intervention_rate`) is **bit-for-bit identical** between `uncertainty_aware` and `joint_assignment` at all 5 checkpoints for both forecast methods.
- Only `runtime_seconds` differs: `joint_assignment` takes `0.0222s–0.0344s` per checkpoint vs `0.0122s–0.0162s` for `uncertainty_aware` (total `0.1295s` vs `0.0677s` for `hybrid_probabilistic`; `0.1212s` vs `0.0700s` for `physics_spread`).

---

## Conclusion: Algorithmic Correctness vs. Measured Performance

- **Algorithmic correctness:** `joint_assignment` is correctly implemented, deterministic, constraint-compliant, and provably optimal for single-step bipartite utility maximization (verified by `test_12` and `test_13`).
- **Measured performance on `CAL01`:** `joint_assignment` achieves **0% delta** in containment, travel, and prevented-spread metrics vs `uncertainty_aware` at ~1.8× allocation CPU cost, because `CAL01`'s perimeter-initialized units (`U1..U6`) rarely contend for the same top-1 target, and when they do (3/60 steps), `U1` already holds the larger marginal gain. Global bipartite matching only produces measurable gains over greedy `uncertainty_aware` when multiple units cluster near shared hotspots where an earlier-indexed unit has a smaller `#1 - #2` margin than a later-indexed unit.
