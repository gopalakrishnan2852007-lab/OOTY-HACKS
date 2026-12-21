# FIRELINE AI — V2.2 Regression Investigation

**Mode:** READ-ONLY diagnostic (no production source files, `FireSimulator`, intelligence modules, synthetic source datasets, or strategy implementations were modified; no ML training was executed).  
**Target strategies:** `conventional_nearest` (`CONV`) vs `predictive_interception_v2_2` (`V2.2`), with `NO_INT`, `V1`, `V2`, and `V2.1` included for benchmark context.  
**Fixed environment constraints:** 64 × 64 grid, 100 m cell resolution, 10-minute timestep, 18 steps, 3 units (`ENG-1` speed `2.0`, `ENG-2` speed `2.0`, `ENG-3` speed `2.5`; all `suppression_capacity=4`, `cooldown_steps=2`, operating range `1.5`), identical initial states and random seeds across strategies.

---

## 1. Executive Summary

In the 22-scenario benchmark, `V2.2` improved substantially over `V1` (`152.45 ± 207.18 ha` vs `188.59 ± 204.32 ha`, `19W/3L`), beat or tied `CONV` on **13 of 22 scenarios** (`11W / 9L / 2T`), and fixed the `s02_strong_west_patch` regression (`7.0 ha` vs `85.0 ha` for `V2.1` and `8.0 ha` for `CONV`). However, `V2.2` still trailed `CONV` in aggregate mean affected area (`152.45 ha` vs `137.23 ha`, deficit `~+335 ha` across 22 scenarios).

The four scenarios investigated here account for **`+408.0 ha`** of deficit against `CONV` — more than the entire 22-scenario mean gap:

| Scenario | Seed | `NO_INT` (ha) | `CONV` (ha) | `V1` (ha) | `V2` (ha) | `V2.1` (ha) | `V2.2` (ha) | `V2.2 − CONV` (ha) | First Divergence |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `s05_east_wind_fast` | 105 | 425.0 | 231.0 | 394.0 | 370.0 | 350.0 | **371.0** | **+140.0** | `t=3` (`24.0` vs `27.0`) |
| `s13_ssw_brisk_dual` | 113 | 354.0 | 28.0 | 249.0 | 112.0 | 114.0 | **124.0** | **+96.0** | `t=2` (`7.0` vs `8.0`) |
| `s16_se_triple_ign` | 116 | 159.0 | 26.0 | 149.0 | 100.0 | 88.0 | **106.0** | **+80.0** | `t=3` (`10.0` vs `11.0`) |
| `s19_ese_strong_wind` | 119 | 160.0 | 1.0 | 66.0 | 87.0 | 70.0 | **93.0** | **+92.0** | `t=2` (`3.0` vs `4.0`) |

**Primary verified root cause (shared across all four scenarios):** `V2.2` diverts 1–2 of only 3 units into building **fixed-lead (`barrier_lead_cells=2.5`), wide (`barrier_half_span=3`) preventive barrier arcs** starting at `t=1–3`, *before* the small incipient fire core is suppressed. That early diversion causes divergence at **`t=2` or `t=3`** in every scenario. Once a fast plume overruns the `2.5`-cell lead (`s05`), leaks around an unsealed flank (`s13`, `s16`), or slips behind a detached downwind line (`s19`), the fire breaks out of control before 3 units can finish a 7–10 cell arc *and* fight burning cells.

**Note on scope:** All findings below are grounded in the unmodified diagnostic run saved at `steps/487/output.txt` and the 22-scenario benchmark output at `steps/478/output.txt`, using `PredictiveV2_2Config` defaults (`barrier_lead_cells=2.5`, `barrier_half_span=3`, `nose_priority_weight=0.70`, `threat_priority_weight=0.30`, `penetration_dot_threshold=0.25`, `penetration_lateral_radius=4.0`, `plan_drift_invalidate_cells=8.0`).

---

## 2. Exact Benchmark Scenario Definitions & Aggregate Context

### 2.1 Aggregate 22-Scenario Baseline (for context)

| Strategy | Affected Area (ha) | Burning | Burned | Contained | Travel (cells) | Reassignments | Zero-Action Steps | Contained Scenarios |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `NO_INT` | `238.50 ± 203.90` | — | — | — | — | — | — | `0 / 22` |
| `CONV` | `137.23 ± 208.68` | `38.64 ± 59.49` | `98.59 ± 150.69` | `16.59 ± 7.61` | `52.95 ± 20.84` | `3.59 ± 2.19` | `9.95 ± 3.94` | `11 / 22` (mean `t=7.36 ± 3.96`) |
| `V1` | `188.59 ± 204.32` | `50.45 ± 57.61` | `138.14 ± 147.72` | `15.77 ± 5.26` | `70.50 ± 23.05` | `11.59 ± 7.01` | `8.45 ± 3.54` | `5 / 22` (mean `t=7.40 ± 5.43`) |
| `V2` | `163.95 ± 208.08` | `46.14 ± 60.58` | `117.82 ± 148.48` | `14.50 ± 6.84` | `58.83 ± 27.65` | `9.18 ± 7.44` | `8.91 ± 4.43` | `9 / 22` (mean `t=6.67 ± 4.94`) |
| `V2.1` | `154.82 ± 199.85` | `43.95 ± 57.82` | `110.86 ± 142.98` | `16.32 ± 7.62` | `52.87 ± 24.70` | `3.32 ± 2.44` | `8.41 ± 5.10` | `8 / 22` (mean `t=4.50 ± 1.32`) |
| `V2.2` | `152.45 ± 207.18` | `43.91 ± 61.65` | `108.55 ± 146.57` | `15.23 ± 7.56` | `52.48 ± 24.41` | `3.55 ± 2.06` | `9.68 ± 4.58` | `10 / 22` (mean `t=6.00 ± 4.20`) |

Head-to-head `V2.2` affected area: vs `CONV` `11W / 9L / 2T`, vs `V1` `19W / 3L / 0T`, vs `V2` `10W / 5L / 7T`, vs `V2.1` `9W / 7L / 6T`.

### 2.2 Investigated Scenario Configurations

| Scenario | Seed | Ignitions (resolved burnable) | Mean Wind | Initial Unit Positions (`ENG-1 / ENG-2 / ENG-3`) |
|---|---:|---|---|---|
| `s05_east_wind_fast` | 105 | `[(32,46), (33,46), (31,46)]` | `12.03 m/s` FROM `99.8°` | `(26,38) / (32,36) / (38,40)` |
| `s13_ssw_brisk_dual` | 113 | `[(44,24), (42,36)]` | `8.08 m/s` FROM `208.6°` | `(38,26) / (36,34) / (40,42)` |
| `s16_se_triple_ign` | 116 | `[(46,46), (40,28), (27,42)]`\* | `7.68 m/s` FROM `122.0°` | `(38,40) / (34,30) / (32,46)` |
| `s19_ese_strong_wind` | 119 | `[(36,48), (37,48)]` | `11.21 m/s` FROM `112.0°` | `(32,40) / (40,40) / (30,46)` |

\*Spec ignition `(28,42)` resolves to burnable cell `(27,42)` via `find_burnable()`.

---

## 3. Scenario-by-Scenario Comparisons

### 3.1 `s05_east_wind_fast` (`CONV=231.0 ha` vs `V2.2=371.0 ha`, gap **`+140.0 ha`**)

| Metric | `CONV` | `V2.2` |
|---|---:|---:|
| Final burning / burned / contained | `69 / 162 / 27` | `111 / 260 / 23` |
| Action counts | `direct_suppression: 27` | `direct_suppression: 14`, `predictive_firebreak: 9` |
| Travel distance (cells) | `52.5454` | `66.4383` (`+13.89`) |
| Target reassignments / zero-action steps | `2 / 7` | `5 / 4` |
| Containment timestep | `None` | `None` |
| All-units-unavailable steps | `[7, 8, 9, 15, 16]` | `[9, 15]` |
| Unit-step statuses (of 54) | `MOV:8, FIG:21, COO:12, RET:7, AVA:6` | `MOV:13, FIG:18, COO:10, RET:8, AVA:5` |
| Plan lifecycle events | — | `66` (`CREATED: 39`, `INVALIDATED: 27`, `COMPLETED: 0`) |

**First divergence:** `t=3` (`CONV=24.0 ha` vs `V2.2=27.0 ha`).

**Critical event timeline:**
- **`t=1..2`:** `V2.2` commits `ENG-3` to `Plan 1` (`anchor=[32,43]`, `dir=[-0.1676,-0.9858]`) while `ENG-1` and `ENG-2` target burning cells. Before `ENG-3` arrives, the `12.03 m/s` East wind burns three `Plan 1` cells — **`(29,44)`, `(30,44)`, and `(31,44)` — at `t=2`**.
- **`t=3`:** `CONV`'s `ENG-3` directly suppresses burning **`(33,46)`** (`22` burning / `2` burned / `1` contained). In `V2.2`, `ENG-3` seals unburned **`(32,43)`**, leaving **`24` burning / `3` burned**. Simultaneously, `Plan 1` is **already penetrated and invalidated** (`breached=[31,44], downwind=[29,44]`), triggering `Plan 2` creation.
- **`t=4..6`:** `CONV` fires three simultaneous direct attacks per step (`t=4`: `ENG-1/2/3`; `t=5`: `ENG-1/2/3`; `t=6`: `ENG-1/2/3`), driving burning cells down to **`16`** (`36.0 ha`). `V2.2` leaves `ENG-3` on `predictive_firebreak` (`(31,41)` at `t=4`, `(32,41)` at `t=5`) and switches `ENG-2` onto `predictive_firebreak` (`(30,41)` at `t=6`), resulting in **`31` burning** (`56.0 ha`) by `t=6`.
- **`t=7..18`:** `Plan 2` (`t=6`), `Plan 3` (`t=9`), `Plans 4,5,7` (`t=11`), `Plans 6,8,10` (`t=13`), `Plans 14,15` (`t=14`), `Plans 9,16,17,18` (`t=15`), `Plans 11,12,13,20,21` (`t=16`), `Plans 19,28` (`t=17`), and `Plans 22,24,27,29,30` (`t=18`) are invalidated (26 by `barrier_penetration_detected`, 1 by `incident_centroid_shifted (9.0 cells)`). At `t=18`, `14` incidents and `12` active plans compete for 3 units.

**Initial `Plan 1` cell fate:** `1/8` contained (`(32,43)` at `t=3`), **`7/8` burned** (`(29,44),(30,44),(31,44)` at `t=2`; `(33,43)` at `t=3`; `(31,43),(34,43),(35,43)` at `t=4`).

**Verified cause:** Under `12.03 m/s` East wind, the fixed `2.5`-cell lead barrier is physically overrun before a single unit can seal two cells. `V2.2` cuts direct suppressions from **`27` to `14` (`-48.1%`)**, adds **`+13.89` cells** of travel, and enters chronic plan churn (`39` created / `27` invalidated / `0` completed). Note that `V2.2` had *fewer* all-units-unavailable steps than `CONV` (`[9,15]` vs `[7,8,9,15,16]`), ruling out fleet unavailability as the cause here.

---

### 3.2 `s13_ssw_brisk_dual` (`CONV=28.0 ha` vs `V2.2=124.0 ha`, gap **`+96.0 ha`**)

| Metric | `CONV` | `V2.2` |
|---|---:|---:|
| Final burning / burned / contained | `14 / 14 / 20` | `41 / 83 / 24` |
| Action counts | `direct_suppression: 15`, `preventive_firebreak: 5` | `direct_suppression: 12`, `predictive_firebreak: 12` |
| Travel distance (cells) | `73.9728` | `74.5585` (`+0.59`) |
| Target reassignments / zero-action steps | `5 / 7` | `4 / 4` |
| Containment timestep | `None` | `None` |
| All-units-unavailable steps | `[16]` | `[7]` |
| Unit-step statuses (of 54) | `MOV:13, FIG:15, COO:10, RET:13, AVA:3` | `MOV:15, FIG:20, COO:8, RET:7, AVA:4` |
| Plan lifecycle events | — | `22` (`CREATED: 13`, `INVALIDATED: 7`, `COMPLETED: 2`) |

**First divergence:** `t=2` (`CONV=7.0 ha` vs `V2.2=8.0 ha`).

**Critical event timeline:**
- **`t=1..2`:** Both strategies attack incident `(44,24)` with `ENG-1` and `(42,36)` with `ENG-2`. However, `CONV`'s `ENG-3` heads directly to `[41,37]` → `[41,36]` (burning cells), whereas `V2.2`'s `ENG-3` commits to `Plan 1` (`anchor=[40,38]`, `dir=[-0.7003,0.7138]`) and seals `(40,38)` at `t=2`. At `t=2`, `CONV` directly suppresses `[43,25]` and `[41,35]` (`7` burning), while `V2.2` suppresses `[41,35]` and seals `[40,38]` (`8` burning).
- **`t=3..4`:** **`CONV` breaks both fires.** At `t=3`, `CONV` directly kills `[44,24]`, `[40,35]`, and `[41,36]`, dropping burning cells to **`3`** (`4.0 ha`); by `t=6`, `CONV` is down to **`1` burning cell (`2.0 ha`)**. In contrast, `V2.2` shifts **`ENG-2` to `predictive_firebreak`** (`(40,37)` at `t=3`, `(39,37)` at `t=4`) alongside `ENG-3` (`(41,38)` at `t=3`, `(41,39)` at `t=4`), leaving only `ENG-1` on direct attack at `(44,24)`. While `ENG-2` and `ENG-3` seal the center of `Plan 1`, fire blows straight through `Plan 1`'s **unbuilt NW flank `(39,36)` at `t=3` and `(38,36)` at `t=4`**, reaching `13` burning cells (`16.0 ha`).
- **`t=5..8`:** `Plan 1` is invalidated at `t=5` (`breached=[39,36], downwind=[38,36]`). `ENG-1` and `ENG-2` enter cooldown at `t=6`, and `ENG-3` joins them at `t=7` (`direct_attack_backfill` onto `[36,36]` exhausting its last capacity), creating an **all-units-unavailable step at `t=7`**. At `t=8`, `V2.2` has `16` burning cells (`34.0 ha`) vs `CONV`'s `2` burning (`4.0 ha`), and the escaped plume grows to `124.0 ha` by `t=18` (`6` of `7` invalidations by `barrier_penetration_detected`, `1` by `incident_centroid_shifted (8.6 cells)` at `t=15`).

**Initial plan cell fates:**
- `Plan 1` (`inc=0` at `(42,36)`, `anchor=[40,38]`): `5/9` contained (`(40,38)` `t=2`, `(40,37)` & `(41,38)` `t=3`, `(39,37)` & `(41,39)` `t=4`), **`4/9` burned** (`(39,36)` `t=3`, `(38,36)` `t=4`, `(42,39)` `t=7`, `(42,40)` `t=11`).
- `Plan 2` (`inc=1` at `(44,24)`, `anchor=[43,26]`): `0/10` contained, `0/10` burned (never worked).

**Verified cause:** Two of three units spent `t=3..4` sealing the center of `Plan 1` (`5/9` contained) instead of crushing the active flames on `(42,36)`. That left the NW flank `(39,36)→(38,36)` open for an immediate `t=3` breach, compounded by the `t=7` all-units-unavailable step during cooldown. Travel distance was essentially identical (`74.56` vs `73.97`).

---

### 3.3 `s16_se_triple_ign` (`CONV=26.0 ha` vs `V2.2=106.0 ha`, gap **`+80.0 ha`**)

| Metric | `CONV` | `V2.2` |
|---|---:|---:|
| Final burning / burned / contained | `2 / 24 / 21` | `21 / 85 / 23` |
| Action counts | `direct_suppression: 21` | `direct_suppression: 8`, `predictive_firebreak: 15` |
| Travel distance (cells) | `77.8231` | `72.8165` (`-5.01`) |
| Target reassignments / zero-action steps | `3 / 8` | `3 / 6` |
| Containment timestep | `None` | `None` |
| All-units-unavailable steps | `[8, 9, 10]` | `[8, 9, 10]` |
| Unit-step statuses (of 54) | `MOV:16, FIG:17, COO:7, RET:11, AVA:3` | `MOV:14, FIG:18, COO:9, RET:10, AVA:3` |
| Plan lifecycle events | — | `35` (`CREATED: 21`, `INVALIDATED: 11`, `COMPLETED: 3`) |

**First divergence:** `t=3` (`CONV=10.0 ha` vs `V2.2=11.0 ha`).

**Critical event timeline:**
- **`t=1..2`:** Three simultaneous ignitions (`(46,46)`, `(40,28)`, `(27,42)`) create three plans immediately. One unit approaches each ignition (`ENG-1`→`inc=2`, `ENG-2`→`inc=1`, `ENG-3`→`inc=0`).
- **`t=3..6`:** **`CONV` hits all three burning origins directly:** `t=3` `[40,28],[27,42]`; `t=4` `[39,28],[26,41]`; `t=5` `[45,45],[38,27],[27,40]`; `t=6` `[44,44],[39,26],[26,40]`. Burning cells drop from `10` (`t=4`) to **`6` (`t=6`)** and **`3` (`t=8`)**. In `V2.2`, `ENG-3` spends its **entire 4-cell capacity** building `Plan 1` southbound from the nose (`(27,40)` `t=3`, `(27,39)` `t=4`, `(28,39)` `t=5`, `(29,39)` `t=6`) while the northern flank burns unchecked through **`(26,40)` (`t=4`) → `(25,40)` (`t=5`) → `(24,40)` (`t=6`)**. Meanwhile, after a single direct kill at `[40,28]` (`t=3`), `ENG-2` switches to `Plan 4` preventive cells (`(36,25)` `t=6`, `(35,25)` `t=7`, `(35,26)` `t=8`) while `inc=1` keeps burning.
- **`t=8..10`:** Both strategies hit the **exact same all-units-unavailable window (`[8,9,10]`)**. Because `CONV` had only `3` burning cells entering `t=8` vs `V2.2`'s `14`, `CONV` survives the outage (`14.0 ha` at `t=10`) while `V2.2` explodes (`41.0 ha` at `t=10`, then `106.0 ha` at `t=18`). All `11` invalidations in `V2.2` are `barrier_penetration_detected`.

**Initial plan cell fates:**
- `Plan 1` (`inc=0` at `(27,42)`, `anchor=[27,40]`, `dir=[-0.077,-0.997]`): `4/7` contained (`(27,40)→(29,39)`), **`3/7` burned** on the north flank (`(26,40)` `t=4`, `(25,40)` `t=5`, `(24,40)` `t=6`).
- `Plan 2` (`inc=1` at `(40,28)`, `anchor=[38,27]`): **`0/9` contained**, `5/9` burned (`(38,26)` `t=2`, `(38,27)` `t=3`, `(38,25)` `t=5`, `(39,25)` `t=6`, `(39,24)` `t=8`).
- `Plan 3` (`inc=2` at `(46,46)`, `anchor=[44,44]`): `2/10` contained (`(44,44)` `t=6`, `(44,45)` `t=7` — both **burned first** at `t=4,5` and were directly suppressed), `6/10` burned.

**Verified cause:** Classic **3-incident resource starvation combined with massive direct-suppression neglect (`8` vs `21`, `-61.9%`)**. Because `ENG-3` sealed `Plan 1` cells southward away from the active north breakout and `ENG-2` built detached preventive cells on `inc=1`, neither unit slowed the fires before the shared `t=8..10` cooldown window. Note that `V2.2` actually travelled *less* (`72.82` vs `77.82`), confirming this is a target-type/ordering failure rather than excess travel.

---

### 3.4 `s19_ese_strong_wind` (`CONV=1.0 ha` vs `V2.2=93.0 ha`, gap **`+92.0 ha`**)

| Metric | `CONV` | `V2.2` |
|---|---:|---:|
| Final burning / burned / contained | `0 / 1 / 11` | `30 / 63 / 24` |
| Action counts | `preventive_firebreak: 8`, `direct_suppression: 3` | `predictive_firebreak: 12`, `direct_suppression: 12` |
| Travel distance (cells) | `37.6722` | `63.0996` (`+25.43`) |
| Target reassignments / zero-action steps | `3 / 12` | `3 / 4` |
| Containment timestep | **`7`** (fully extinguished) | `None` |
| All-units-unavailable steps | **`[]`** | **`[12, 13]`** |
| Unit-step statuses (of 54) | `MOV:8, FIG:9, COO:4, RET:6, AVA:27` | `MOV:10, FIG:18, COO:10, RET:12, AVA:4` |
| Plan lifecycle events | — | `22` (`CREATED: 14`, `INVALIDATED: 7`, `COMPLETED: 1`) |

**First divergence:** `t=2` (`CONV=3.0 ha` vs `V2.2=4.0 ha`).

**Critical event timeline:**
- **`t=1..3`:** Crucially, **`CONV` also uses `preventive_firebreak` (`8` actions)** here — showing that *firebreaks themselves* are not the issue in `s19`. `CONV`'s `ENG-3` seals **`[35,48]`** (immediately adjacent north of ignition `[36,48]`) at `t=2`, then **directly extinguishes `[36,48]`** at `t=3` (`1` burning cell). By contrast, `V2.2`'s `ENG-3` commits to detached `Plan 1` (`anchor=[35,46]`, `dir=[-0.5624,-0.8269]`, `2.5` cells WNW), sealing `(35,46)` at `t=2` and `(34,46)` at `t=3`. That leaves **`[35,48]`, `[36,48]`, and `[34,47]` open**. At `t=3`, `(34,47)` ignites (`5` burning / `2` burned vs `CONV`'s `1` / `1`).
- **`t=4..7`:** `CONV` wraps tightly around the ignition perimeter with zero gap (`ENG-2`: `[37,46]` `t=4`, `[37,45]` `t=5`, `[36,45]` `t=6`, `[35,45]` `t=7`; `ENG-3`: `[35,47]` `t=4`, `[37,47]` `t=5`; `ENG-1`: `[36,47]` `t=5`, `[35,46]` `t=6`, `[36,46]` `t=7`) → **extinguished at `t=7` (`1.0 ha`, `27` idle `AVAILABLE` unit-steps remaining)**. In `V2.2`, units complete **`8/9` of `Plan 1`** strictly W/NW of the ignition while the fire slips **north/east behind the detached barrier** (`(34,47)` `t=3`, `(35,49)` `t=6`, `(34,49)` `t=7`, `(33,48)` `t=9`). By `t=6`, `V2.2` splits into 2 incidents (`6` burning).
- **`t=9..18`:** `Plan 2` invalidates at `t=9`, `Plan 1` invalidates at `t=11` (when `(32,47)` burns at `t=10`), and **`t=12..13` hit all-units-unavailable** (`40 → 48 → 55 ha`). All `7` invalidations are `barrier_penetration_detected`.

**Initial `Plan 1` cell fate:** `8/9` contained, `2/9` burned (`(34,47)` burned at `t=3` and was directly suppressed at `t=4`; `(32,47)` burned at `t=10`). Note `(34,47)` is counted in both totals because it ignited before suppression.

**Verified cause:** **Detached barrier geometry (`2.5`-cell lead) vs adjacent perimeter encirclement.** `V2.2` actually succeeded in sealing `8/9` of `Plan 1`, yet lost `93.0 ha` vs `1.0 ha` because `Plan 1` sat detached W/NW of the two-cell ignition (`(36,48),(37,48)`), leaving the immediate northern flank `(34,47)` and eastern rear `(35,49)/(34,49)` unblocked while skipping the `t=3` kill on `(36,48)`.

---

## 4. Answers to the Six Diagnostic Questions

| # | Question | Answer | Evidence |
|---|---|---|---|
| **1** | Does `V2.2` commit too early to predictive barriers? | **YES (all 4)** | First divergence occurs at **`t=2`** (`s13`, `s19`) or **`t=3`** (`s05`, `s16`), immediately when the first `predictive_firebreak` action replaces an immediate burning-cell/perimeter action. |
| **2** | Are units neglecting active burning cells? | **YES (all 4)** | `s05`: `14` vs `27` direct kills (`-48.1%`); `s16`: `8` vs `21` (`-61.9%`); `s13`: `ENG-2` left direct attack for barriers at `t=3..4` (`12` vs `15`); `s19`: missed `t=3` direct kill on `[36,48]` (`V2.2` ended with `12` direct kills only after escape). |
| **3** | Are multiple incidents competing for limited resources? | **YES in `s13`, `s16`, and late `s05`** | `s16` starts with `3` incidents / `3` plans (rising to `10` active plans at `t=15`); `s13` starts with `2` (`Plan 2` gets `0/10` work done); `s05` grows to `14` incidents / `12` plans at `t=18`. Not a factor during `t=1..5` in `s19` (`1` incident until `t=6`). |
| **4** | Does barrier nose priority work poorly in fast-moving fire? | **YES in `s05` and `s16` (`Plan 1`)** | In `s05` (`12.03 m/s`), the nose/flank cells `(29,44),(30,44),(31,44)` at `2.5`-cell lead burned at `t=2` *before arrival*. In `s16`, nose-first construction marched `ENG-3` southward `(27,40)→(29,39)` while the actual breakout raced northward `(26,40)→(24,40)`. |
| **5** | Are there periods when all units are unavailable? | **YES, but only explanatory in `s13`/`s19`** | `s05`: `V2.2=[9,15]` vs `CONV=[7,8,9,15,16]` (`CONV` had *more* outage steps yet won by `140 ha`). `s16`: both `[8,9,10]` (identical). `s13`: `V2.2=[7]` vs `CONV=[16]` (amplifies escape). `s19`: `V2.2=[12,13]` vs `CONV=[]` (post-escape amplification). |
| **6** | One common mechanism or different mechanisms? | **One common mechanism + scenario-specific amplifiers** | **Common:** early diversion of 1–2 of 3 units from the incipient core into a detached `2.5`-cell-lead barrier (`t=2..6`). **Amplifiers:** `12 m/s` barrier overrun (`s05`), unsealed flank leak + `t=7` outage (`s13`), 3-incident starvation (`s16`), and detached rear/flank leak on a tiny 2-cell ignition (`s19`). |

---

## 5. Common Patterns vs Scenario-Specific Failures

- **Common across all four:**
  1. **Early divergence (`t=2..3`)** when `V2.2` allocates `predictive_firebreak` before the incipient fire is reduced.
  2. **Low `target_reassignments` (`3–5`) yet high `plan_events` (`22–66`)**: V2.2's hysteresis holds individual units steady, but repeated `barrier_penetration_detected` invalidations churn plans (`s05`: `26` penetration invalidations; `s16`: `11`; `s19`: `7`; `s13`: `6`).
  3. **Partial barriers lose to single-cell leaks**: Even sealing `8/9` (`s19`), `5/9` (`s13`), or `4/7` (`s16`) of a detached arc cannot stop 8-connected fire spread through the unsealed cell(s).
  4. **Unit-count mismatch**: With 3 units of capacity `4`, a 7–10 cell barrier consumes `1.75–2.5` full unit-loads just to construct, leaving insufficient capacity to simultaneously suppress active flames.
- **Scenario-specific:**
  - `s05_east_wind_fast`: **Wind-speed overrun** (`12.03 m/s` beats fixed `barrier_lead_cells=2.5` by `t=2`).
  - `s13_ssw_brisk_dual`: **Dual-unit barrier shift** (`ENG-2` left direct attack at `t=3..4`, opening `(39,36)→(38,36)`), amplified by `t=7` fleet outage.
  - `s16_se_triple_ign`: **3-incident resource starvation** + nose-first ordering away from the actual north breakout `(26,40)→(24,40)`.
  - `s19_ese_strong_wind`: **Detached line vs adjacent ring** — `CONV` proved an *adjacent* preventive ring extinguishes the fire in `7` steps (`1.0 ha`), whereas `V2.2`'s detached `2.5`-cell line leaked north/east behind `ENG-3`.

---

## 6. Ranked Improvement Options (Not Implemented)

All options below are proposals for future evaluation; **none are implemented here**.

1. **Rank 1 — Direct-Attack / Adjacent-Perimeter Gating for Small or High-Wind Fires (Highest expected benefit, Low–Medium complexity)**  
   Gate detached predictive barriers until either the active burning count exceeds a fleet-relative threshold (or when fire size is ≤ ~4 cells and units can encircle directly), *and* suspend detached barrier creation when local wind speed exceeds a threshold relative to unit speed (e.g., `s05`). Keep `CONV`-style adjacent containment eligible on incipient 1–3 cell fires (`s19`).
2. **Rank 2 — Dynamic Threat-Side Ordering & Wind-Scaled Lead Distance (High expected benefit, Medium complexity)**  
   Instead of a static `barrier_lead_cells=2.5` and pure `0.70 * center_score` around `anchor_cell`, scale lead distance using estimated spread rate from actual simulator probabilities / wind speed, and weight barrier cell order toward **unsealed sides with the highest adjacent ignition probability** (preventing `s16`-style marches away from the real breakout flank `(26,40)`).
3. **Rank 3 — Incident Triage & Active-Plan Cap Under Resource Starvation (Medium–High expected benefit, Low–Medium complexity)**  
   When `incident_count >= len(units)`, triage incidents (e.g., focus units on 1–2 containable/high-value fronts instead of splitting `0/10` partial plans like `s13 Plan 2` or churning `12` active plans in `s05`). Stop creating detached barrier plans for every fragmented spot once fleet capacity is saturated.
4. **Rank 4 — Staggered Cooldown / Refill Reservation (Low–Medium expected benefit, Low complexity)**  
   Avoid sending the last active unit to exhaustion simultaneously with other units when burning cells remain active (`s13` `t=7`, `s19` `t=12..13`). Because `s05` and `s16` showed this is secondary, test only after Ranks 1–3.

---

## 7. Verified Facts vs Hypotheses

### Verified Facts (directly observed in logs)
- Exact affected areas, action counts, travel distances, reassignments, zero-action steps, status breakdowns, and unavailability timesteps in `steps/478/output.txt` and `steps/487/output.txt`.
- First divergence occurs at `t=3` (`s05`, `s16`) and `t=2` (`s13`, `s19`).
- `s05 Plan 1` cells `(29,44),(30,44),(31,44)` burned at `t=2` before any unit arrived; `s05` logged `39 CREATED / 27 INVALIDATED / 0 COMPLETED` plan events.
- `s13 Plan 1` reached `5/9` contained, yet `(39,36)` burned at `t=3` and `(38,36)` at `t=4`; `Plan 2` had `0/10` cells contained or burned.
- `s16` reduced direct suppressions from `21` (`CONV`) to `8` (`V2.2`) while sharing identical unavailability steps `[8,9,10]`; `Plan 1` sealed south `(27,40)→(29,39)` while `(26,40)→(24,40)` burned north.
- `s19` `CONV` used `8` adjacent `preventive_firebreak` + `3` `direct_suppression` actions to extinguish at `t=7` (`1.0 ha`), while `V2.2` sealed `8/9` of detached `Plan 1` and leaked north/east to `93.0 ha`.
- Total deficit across these 4 scenarios (`+408.0 ha`) exceeds the entire 22-scenario aggregate gap between `V2.2` and `CONV`.

### Untested Hypotheses (require controlled ablation before claiming)
- **H1:** Gating detached barriers off during `t=1..4` on small fires will close most of the `+408 ha` gap *without* hurting the 11 scenarios where `V2.2` currently beats `CONV` (e.g., `s01`, `s03`, `s04`, `s09`, `s21`).
- **H2:** Increasing `barrier_lead_cells` in `s05` alone would allow `ENG-3` to finish a usable line under `12.03 m/s` East wind — or it could merely cause longer travel with the same flank breach.
- **H3:** Raising `threat_priority_weight` relative to `nose_priority_weight` will prevent `s16`-style flank neglect without reintroducing `s02_strong_west_patch`-style regressions.
- **H4:** Staggering cooldowns would materially reduce final area in `s13` and `s19` once early containment fails.

---

## 8. Regression Check (Read-Only Automated Test Suite)

No production files were modified. All **43** existing automated tests (`backend.tests.test_multi_agent` — 28 tests; `backend.tests.test_intelligence` — 15 tests) were executed after the investigation and passed:

```text
.\.venv\Scripts\python.exe -m unittest backend.tests.test_multi_agent backend.tests.test_intelligence -v
Ran 43 tests in 9.797s
OK
```
