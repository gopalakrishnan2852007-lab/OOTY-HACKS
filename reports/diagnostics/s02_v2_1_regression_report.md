# Diagnostic Report — `predictive_interception_v2_1` Regression on `s02_strong_west_patch`

> **Scope:** Strictly read-only investigation. No source modules, strategy parameters, intelligence modules, or synthetic source datasets were modified, and no ML training was executed.

---

## 1. Executive Summary

| Strategy | Final Affected Area | Final Burning | Final Burned | Final Contained | Suppressed (`direct / barrier`) | Travel (cells) | Containment Step | Reassignments |
| --- | ---: | ---: | ---: | ---: | --- | ---: | :---: | ---: |
| `no_intervention` | 139.0 ha | 35 | 104 | 0 | 0 | 0.00 | — | — |
| `conventional_nearest` | **8.0 ha** | 0 | 8 | 8 | 8 (`3 / 5`) | **31.07** | `t=7` (70 min) | 6 |
| `predictive_interception_v2` | **7.0 ha** | 0 | 7 | 9 | 9 (`4 / 5`) | 34.02 | **`t=6` (60 min)** | 4 |
| `predictive_interception_v2_1` | **85.0 ha** | **22** | **63** | **24** | **24 (`12 / 12`)** | **70.17** | **None** | **3** |

**Exact root cause (verified from event logs):** `V2.1` did **not** fail from thrashing (`3` reassignments — the *lowest* of all three strategies) or lack of effort (`24` suppressions — *triple* `CONV`). It suffered a **single-cell downwind breach at `(30, 28)` at `t=6`** caused by the combination of:
1. `ENG-2` staying committed to the outer northern flank cell `(29, 29)` of persistent `Plan 1` (`t=1..4`), leaving it 1 timestep too slow to suppress burning `(30, 26)` at `t=5`.
2. `(30, 28)` — the **center downwind cell of `Plan 1`** — remaining undefended and igniting at `t=6` under `10.77 m/s` West wind while `ENG-3` sealed southern flank cells `(34, 27)`, `(33, 27)`, `(32, 27)`, `(32, 28)`.
3. **`Plan 1` remaining `ACTIVE` for 10 more steps after breach (`t=7..16`)**, because a single breached cell is only `1/9 = 11.1%` (far below `plan_breach_fraction = 0.50`) — causing `ENG-2` to spend its last 2 capacity units sealing already-bypassed barrier cells `(29, 28)` and `(31, 28)` at `t=7..8` just as fire escaped east into `(30, 29)` and `(31, 29)`.

---

## 2. Exact Scenario Setup (Identical Across All Strategies)

- **Seed:** `102` (terrain seed `102`, weather seed `5102`)
- **Initial fire patch (5 burning cells):** `[(30, 24), (30, 25), (31, 24), (31, 25), (29, 25)]`
- **Wind:** mean speed `10.77 m/s`, blowing FROM `279.8°` (WNW → pushing **ESE / East**, `dr=+0.3294, dc=+0.9442` on `Plan 1`)
- **Units:** `ENG-1@(24,32, spd=2.0)`, `ENG-2@(32,36, spd=2.0)`, `ENG-3@(38,30, spd=2.5)`; all `capacity=4`, `cooldown=2`, `operating_range=1.5`
- **Horizon:** `18` timesteps (`180` minutes at `10` min/step)

---

## 3. Side-by-Side Timestep Comparison (`t=1..18`)

| Step | `NO_INT` (`b/B/ha`) | `CONV` (`b/B/C/ha \| acts`) | `V2` (`b/B/C/ha \| acts`) | `V2.1` (`b/B/C/ha \| acts`) | `V2.1` Key Newly Ignited Cells |
| ---: | --- | --- | --- | --- | --- |
| 1 | `7/0/7.0` | `7/0/0/7.0 \| 0` | `7/0/0/7.0 \| 0` | `7/0/0/7.0 \| 0` | `[28,25], [29,24]` |
| 2 | `8/0/8.0` | `8/0/0/8.0 \| 0` | `8/0/1/8.0 \| 1` | `8/0/1/8.0 \| 1` | `[29,26]` |
| 3 | `3/5/8.0` | `3/5/0/8.0 \| 0` | `3/5/2/8.0 \| 1` | `3/5/2/8.0 \| 1` | — |
| 4 | `3/7/10.0` | `3/7/0/10.0 \| 0` | `3/7/3/10.0 \| 1` | `3/7/3/10.0 \| 1` | `[28,26], [30,26]` |
| **5** | `3/8/11.0` | `1/8/2/9.0 \| 2` | `2/7/6/9.0 \| 3` | **`3/7/5/10.0 \| 2`** | `[29,27]` *(first divergence)* |
| **6** | `6/8/14.0` | `1/8/5/9.0 \| 3` | **`0/7/9/7.0 \| 3`** | **`2/7/8/9.0 \| 3`** | **`[30,28]` *(Plan 1 breached!)*** |
| **7** | `10/10/20.0` | **`0/8/8/8.0 \| 3`** | `0/7/9/7.0 \| 0` | `3/7/10/10.0 \| 2` | **`[30,29], [31,29]` *(escaped east)*** |
| 8 | `16/11/27.0` | `0/8/8/8.0 \| 0` | `0/7/9/7.0 \| 0` | `6/7/11/13.0 \| 1` | `[30,30], [31,30], [32,29]` |
| 9 | `20/14/34.0` | `0/8/8/8.0 \| 0` | `0/7/9/7.0 \| 0` | `6/8/12/14.0 \| 1` | `[32,30], [33,30]` |
| 10 | `22/20/42.0` | `0/8/8/8.0 \| 0` | `0/7/9/7.0 \| 0` | `11/9/12/20.0 \| 0` | `[29,31]..[34,31]` *(6 cells)* |
| 11 | `26/27/53.0` | `0/8/8/8.0 \| 0` | `0/7/9/7.0 \| 0` | `16/12/12/28.0 \| 0` | `[28,32]..[33,31]+` |
| 12 | `30/34/64.0` | `0/8/8/8.0 \| 0` | `0/7/9/7.0 \| 0` | `21/14/13/35.0 \| 1` | `[27,33]..[33,32]+` |
| 13 | `39/42/81.0` | `0/8/8/8.0 \| 0` | `0/7/9/7.0 \| 0` | `29/19/14/48.0 \| 1` | `[26,34]..[29,34]+` |
| 14 | `41/53/94.0` | `0/8/8/8.0 \| 0` | `0/7/9/7.0 \| 0` | `32/26/15/58.0 \| 1` | `[27,32]..[32,35]+` |
| 15 | `40/64/104.0` | `0/8/8/8.0 \| 0` | `0/7/9/7.0 \| 0` | `30/34/17/64.0 \| 2` | `[27,36]..[36,34]+` |
| 16 | `36/81/117.0` | `0/8/8/8.0 \| 0` | `0/7/9/7.0 \| 0` | `25/46/20/71.0 \| 3` | `[26,33]..[36,35]+` |
| 17 | `34/94/128.0` | `0/8/8/8.0 \| 0` | `0/7/9/7.0 \| 0` | `22/56/22/78.0 \| 2` | `[25,33]..[36,36]+` |
| 18 | `35/104/139.0` | `0/8/8/8.0 \| 0` | `0/7/9/7.0 \| 0` | `22/63/24/85.0 \| 2` | `[28,37]..[38,31]+` |

---

## 4. Fate of Every Cell in `V2.1` Persistent `Plan 1`

`Plan 1` was created at `t=1`, anchored at `[31, 28]` (`dir=[+0.3294, +0.9442]`), with `9` 4-connected barrier cells:

| Cell | Position on Arc | First Burning Step | First Contained Step | Final State |
| --- | --- | :---: | :---: | --- |
| `(34, 27)` | South flank | — | `t=2` (`ENG-3`) | `CONTAINED (3)` |
| `(33, 27)` | South flank | — | `t=3` (`ENG-3`) | `CONTAINED (3)` |
| `(32, 27)` | South-center | — | `t=5` (`ENG-3`) | `CONTAINED (3)` |
| `(32, 28)` | South-center | — | `t=6` (`ENG-3`) | `CONTAINED (3)` |
| `(31, 28)` | Center-south | — | `t=8` (`ENG-2` — *late*) | `CONTAINED (3)` |
| **`(30, 28)`** | **Center downwind nose** | **`t=6`** | **Never** | **`BURNED (2)` — BREACH** |
| `(29, 28)` | Center-north | — | `t=7` (`ENG-2` — *late*) | `CONTAINED (3)` |
| `(29, 29)` | North flank | — | `t=4` (`ENG-2`) | `CONTAINED (3)` |
| `(28, 29)` | Outer north flank | — | Never | `UNBURNED (0)` |

---

## 5. Critical Event Sequence Responsible for the Regression

1. **`t=1..4` — Outer-flank ordering:** `V2.1` assigned `ENG-2` to outer north cell `(29, 29)` (held persistently by `Plan 1`), and `ENG-3` to outer south cell `(34, 27)` (working inward `→ (33, 27) → (32, 27)`). By contrast, `V2` allowed `ENG-2` to shift to the center axis `(31, 28)` at `t=2`.
2. **`t=5` — 1-step direct-attack delay (First divergence):**
   - `V2` killed both `(29, 26)` (`ENG-1`) and `(30, 26)` (`ENG-2`), leaving `2` burning cells.
   - `CONV` killed `(28, 26)` (`ENG-1`) and `(30, 26)` (`ENG-3`), leaving `1` burning cell.
   - `V2.1`'s `ENG-2` was still moving `(30, 28) → (30, 26)` after finishing `(29, 29)` at `t=4`, so `(30, 26)` **remained burning through step 5**.
3. **`t=6` — Single-cell breach at `(30, 28)`:** While `V2` finished containing the fire (`0` burning, `7.0 ha`) and `CONV` directly sealed `(30, 28)` (`ENG-2`), **`V2.1`'s undefended center cell `(30, 28)` ignited**.
4. **`t=7..8` — Defending a breached barrier:** Because `1/9 = 11.1% < 50%`, `Plan 1` stayed `ACTIVE` and was **not** invalidated. Fire escaped east from `(30, 28)` into `(30, 29)` and `(31, 29)` (`t=7`), while `ENG-2` used its remaining capacity sealing already-bypassed `(29, 28)` (`t=7`) and `(31, 28)` (`t=8`).
5. **`t=10..11` — Synchronized fleet exhaustion:** All three engines entered `COOLDOWN`/`RETURNING` near-simultaneously (`ENG-3`: `t=6..9`; `ENG-2`: `t=8..13`; `ENG-1`: `t=9..13`), leaving `0` suppressions during `t=10` and `t=11` as the escaped plume expanded from `14 ha → 20 ha → 28 ha`.
6. **`t=17` — Delayed invalidation:** `Plan 1` was finally invalidated (`incident_centroid_shifted (8.7 cells)`) at `t=17`, **11 timesteps after** the `(30, 28)` breach when affected area was already `78.0 ha`.

---

## 6. Answers to All 6 Investigation Questions

1. **Does V2.1 delay direct attack while maintaining predictive commitments?** **YES (verified).** `ENG-2` held outer flank `(29, 29)` until `t=4`, delaying its direct kill of `(30, 26)` by 1 step (`t=6` vs `t=5` in `V2` and `CONV`).
2. **Does a persistent barrier plan become strategically outdated?** **YES (verified).** A single-cell breach (`1/9 = 11.1%`) did not trigger the `50%` `plan_breach_fraction` rule, leaving `Plan 1` `ACTIVE` for `10` steps (`t=7..16`) after fire passed through `(30, 28)`.
3. **Are units travelling towards targets that are no longer useful?** **YES (verified).** At `t=7..8`, `ENG-2` spent capacity sealing `(29, 28)` and `(31, 28)` **after** fire had already ignited `(30, 29)` and `(31, 29)` east of the line.
4. **Does the fire spread around an incomplete barrier?** **YES — through the middle, not around the end.** `7/9` cells were contained, leaving a single undefended center cell `(30, 28)` that ignited at `t=6`.
5. **Does the conventional strategy succeed because it attacks the active fire earlier?** **YES (verified).** `CONV` sent all 3 units straight at the active patch, eliminated `(30, 26)` at `t=5`, and sealed `(30, 28)` at `t=6`, extinguishing the fire by `t=7` (`8.0 ha`).
6. **At which timestep does V2.1 begin diverging significantly?**
   - **First operational divergence:** **`t=5`** (`V2.1` left `(30, 26)` burning; `10 ha` vs `9 ha`).
   - **Irreversible structural divergence:** **`t=6`** (`(30, 28)` ignited while `V2` reached `0` burning).
   - **Exponential runaway:** **`t=10..11`** (`14 → 20 → 28 ha` during synchronized fleet cooldown/return).

---

## 7. Evidence-Backed Improvement Options (Not Implemented)

1. **Prioritize the barrier's downwind center/nose first (Highest benefit, Low complexity):**
   - When assigning `persistent_incident_barrier` cells, prioritize cells **closest to the incident's propagation axis / highest `p_grid` threat** (e.g., `(30, 28)` and `(31, 28)`) rather than outer flanks (`(34, 27)` and `(29, 29)`).
2. **Add breach-penetration invalidation, not just `%` cell breach (High benefit, Low complexity):**
   - Invalidate a persistent `IncidentBarrierPlan` as soon as **any** barrier cell ignites **and** a newly ignited cell appears on the **downwind side** of the barrier (even if only `1/9 = 11%` breached).
3. **Stagger cooldown/refill or reserve partial capacity before breach (Medium benefit, Medium complexity):**
   - Avoid exhausting all active engines simultaneously on low-urgency cells when active burning count is growing (`t=7..9`).

---

## 8. Remaining Uncertainties & Hypotheses

- **Verified cause:** The `(30, 28)` single-cell breach, the `t=5` 1-step delay on `(30, 26)`, the `Plan 1` retention from `t=7..16`, and the `t=10..11` synchronized zero-action gap are directly verified from event logs.
- **Hypothesis (untested):** Under a different random draw for `seed=102`, `(30, 28)` might have failed to ignite at `t=6`, allowing `V2.1` to finish the line and match `7–8 ha`. Fixing the ordering and breach-invalidation rules should be validated across all **22+ scenarios**, never tuned solely for `s02`.
