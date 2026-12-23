# FIRELINE AI — Local Fire-Front `predictive_firebreak` Experiment Report

**Date:** 2026-12-21  
**Scope:** Implementation and counterfactual `CAL01` (`T=18`, 6 × 10-minute `FireSimulator` steps, `seed=42`) evaluation of the local fire-front `predictive_firebreak` strategy, including an uncertainty-filtering ablation.  
**Constraint:** Existing `FireSimulator` and Phase 1–6 behaviours preserved; no blind truth used; no thresholds tuned to evaluation truth; no unmeasured improvements claimed.

---

## 1. Root Cause Fixed & Local Fire-Front Architecture

- **Previous global failure:** Passing all scattered `p_burning >= 0.30` cells (`129` cells spanning `(1,1)..(63,63)`) to `plan_contiguous_firebreak` caused `centroid + (max_proj + lead_cells) * dir` to project past `col >= 64` on all 6 steps (`clipped=5/5`).
- **Implemented local fire-front pipeline ([firebreak_adapter.py](../../backend/blackout/firebreak_adapter.py), [containment_optimizer.py](../../backend/blackout/containment_optimizer.py)):**
  1. **Component detection (`detect_local_fire_front_components`):** Extracts 8-connected components on `burnable_mask & (~suppressed_mask) & (p_new_affected_30m >= 0.20)` (and `uncertainty_30m <= 0.75` when uncertainty filtering is enabled), filtering `size >= 3`.
  2. **Uncertainty-adjusted ranking:** Ranks components by $\sum_{(r,c)\in C} \max(0, E_{\text{prev}}(r,c)(1 - 0.35 u_{30}(r,c)) - 0.12 u_{60}(r,c))$.
  3. **Isolated planning masks (`propose_local_firebreaks`):** Generates up to `3` independent local proposals using `plan_contiguous_firebreak` on separate `local_state` masks (`CONTAINED = 3` on `suppressed_mask`, `BURNING = 1` on component cells only), never mutating the real `FireSimulator` state.
  4. **Feasibility, non-overlap & unit exclusivity:** Rejects overlapping/adjacent duplicate barriers, out-of-bounds, non-burnable, disconnected, high-uncertainty, low-risk, unreachable, cooldown-invalid, or over-capacity proposals; prevents any unit from being assigned to multiple barriers; dispatches remaining available units via `uncertainty_aware` fallback on disjoint targets.

---

## 2. Counterfactual `CAL01` Experiment (`T=18`, 6 Steps = 60 Minutes, `seed=42`)

All runs started from the identical `CAL01 T=18` state (`170` burning cells), `CleanedTerrainGrid`, `WeatherFieldState(T=18)`, `FireSimulator` physics, and 6 `BlackoutUnit` resources (`U1..U6`). Only cells physically suppressed by `step_units_one_timestep` were applied to `FireSimulator` via `ContainmentAction(step=h, cells=newly_sup_pts, suppress_burning=True)`.

| Strategy | 30m Total (New) | 60m Total (New) | Proposed / Accepted Barrier Cells | Constructed Barrier / Fallback Cells | Total Suppressed | 4-Conn Comps (Max Size) | Diag Gaps | Travel (m) | Utilisation | CD Viol / Conflicts | Runtime |
|---|---:|---:|---|---:|---:|---|---:|---:|---:|---:|---:|
| `no_intervention` | 241 (+71) | 303 (+133) | 0 / 0 | 0 / 0 | 0 | 0 (0) | 0 | 0.0 | 0.0000 | 0 / 0 | 0.0105s |
| `probability_greedy` | 241 (+71) | 301 (+131) | 0 / 0 | 0 / 27 | 27 | 22 (2) | 5 | 15655.7 | 0.4576 | 0 / 0 | 0.0217s |
| `uncertainty_aware` | 241 (+71) | 303 (+133) | 0 / 0 | 0 / 29 | 29 | 26 (2) | 5 | 15903.3 | 0.4915 | 0 / 0 | 0.0211s |
| `predictive_firebreak` (with unc. filter) | 241 (+71) | 303 (+133) | 17 / 16 | 11 / 16 | 27 | 18 (4) | 3 | 16127.9 | 0.4576 | 0 / 0 | 0.0869s |

### Rejection Reasons (`predictive_firebreak`, with uncertainty filter)
- `h=1..5`: `3` barriers accepted per step (`16, 16, 15, 13, 10` active/remaining barrier cells across `48–49` detected components), `0` rejections.
- `h=6`: `2` barriers accepted (`5` cells); `1` rejected (`h=6:firebreak_rejected:comp_0:firebreak_not_4_connected` after previously suppressed cells split the remaining proposed line).

---

## 3. Ablation: Uncertainty Filtering (`uncertainty_30m <= 0.75`)

| Variant (`predictive_firebreak`) | 60m Total (New) | Proposed / Accepted | Constructed Barrier / Fallback | 4-Conn Comps (Max) | Diag Gaps | Rejections | Runtime |
|---|---:|---|---|---|---|---|---:|
| **With uncertainty filter** (`u30 <= 0.75`) | 303 (+133) | 17 / 16 | 11 / 16 (total 27) | 18 (4) | 3 | 1 (`h=6:comp_0:firebreak_not_4_connected`) | 0.0869s |
| **Without uncertainty filter** | 303 (+133) | 17 / 12 | 8 / 20 (total 28) | 20 (4) | 3 | 7 (`h=1..6:comp_2:firebreak_not_4_connected`, `h=6:comp_0:firebreak_not_4_connected`) | 0.0903s |

- **Observation:** Enabling uncertainty filtering produces **more constructed barrier cells (`11` vs `8`)**, **fewer rejections (`1` vs `7`)**, and **fewer disconnected components (`18` vs `20`)**, because high-uncertainty peripheral components are filtered out before barrier planning.

---

## 4. Honest Assessment & Promotion Decision

1. **Connectivity improved, but 60m fire spread did not:** Local fire-front `predictive_firebreak` doubled the largest 4-connected barrier (`4` vs `2`), reduced total disconnected components (`18` vs `22–26`), and reduced diagonal gaps (`3` vs `5`). However, `11` barrier cells split across `3` short segments (`<= 4` cells each) are not long enough to enclose a `170`-cell active fire under 8-connected Moore spread, so fire flanks around the short segments (`303` affected at 60m, matching `uncertainty_aware` and `no_intervention`).
2. **Promotion decision:** **Do NOT promote `predictive_firebreak` to production default.** Keep it in `EXPERIMENTAL_STRATEGIES` until multi-unit coordinated extension of a single primary head-fire barrier (rather than 3 short `half_span=2` segments) is tested and shown to reduce burned area.
3. **Verification:** `test_predictive_firebreak.py` passes **8/8** tests (multiple components, boundary clipping, overlapping barriers, cooldown/unavailable units, insufficient capacity, and determinism).
