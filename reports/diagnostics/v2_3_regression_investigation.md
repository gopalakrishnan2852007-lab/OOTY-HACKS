# FIRELINE AI — V2.3 Diagnostic Investigation

**Mode:** READ-ONLY diagnostic (no production source files, existing strategies, `FireSimulator`, intelligence modules, or synthetic source datasets were modified; no ML training was executed).  
**Compared strategies:** `conventional_nearest` (`CONV`), `predictive_interception_v2_2` (`V2.2`), and `predictive_interception_v2_3` (`V2.3`).  
**Fixed environment constraints:** 64 × 64 grid, 100 m cell resolution, 10-minute timestep, 18 steps, 3 units (`ENG-1` spd `2.0`, `ENG-2` spd `2.0`, `ENG-3` spd `2.5`; all `suppression_capacity=4`, `cooldown_steps=2`, operating range `1.5`), identical seeds and initial states.  
**Default `PredictiveV2_3Config` parameters:** `small_fire_direct_threshold=4`, `high_front_direct_threshold=10`, `high_spread_prob_threshold=0.45`, `high_wind_direct_ms=10.5`, `extreme_wind_full_direct_ms=12.0`, `max_predictive_units_high_threat=1`, `allow_gate_override_moving_barrier=True`, `multi_incident_direct_reserve=True`, `reassignment_margin=0.35`.

---

## 1. Executive Summary

Although `V2.3` achieved the lowest mean affected area of all predictive strategies (`148.91 ha` vs `152.45 ha` for `V2.2`) and a winning head-to-head record against every strategy including `CONV` (`13W/7L/2T`), these three scenarios explain its remaining deficit vs `CONV` (`137.23 ha`) and its largest regressions vs `V2.2`:

| Scenario | Seed | `NO_INT` (ha) | `CONV` (ha) | `V2.2` (ha) | `V2.3` (ha) | `V2.3 − V2.2` | `V2.3 − CONV` | Reas (`CONV`/`V2.2`/`V2.3`) | First Div (`V2.3` vs `CONV` / `V2.2`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `s05_east_wind_fast` | 105 | `425.0` | **`231.0`** | `371.0` | `386.0` | **`+15.0`** | **`+155.0`** | `2 / 5 / 13` | `t=3` (`24` vs `27`) / `t=4` (`39` vs `40`) |
| `s01_strong_west_single` | 101 | `136.0` | `79.0` | **`5.0`** | `69.0` | **`+64.0`** | `-10.0` | `3 / 4 / 8` | `t=4` (`9` vs `10`) / `t=3` (`8` vs `7`) |
| `s17_west_mild_far_units` | 117 | `172.0` | **`5.0`** | `33.0` | `89.0` | **`+56.0`** | **`+84.0`** | `6 / 5 / 8` | `t=5` (`7` vs `8`) / `t=6` (`10` vs `13`) |

**Three distinct verified mechanisms drive these results:**
1. **`s05_east_wind_fast` (13 reassignments, `+155.0 ha` vs `CONV`):** **Extreme-wind threshold blind spot (`11.62–11.73 m/s` on active burning cells vs `extreme_wind_full_direct_ms=12.0` despite whole-grid mean `12.03 m/s`!) + `10` `utility_margin_exceeded` target switches (`76.9%` of all `13` reassignments).** Wait — `ENG-1/2/3` chased the advancing front every step at `t=2,3,4` instead of holding their line like `CONV`, and once `ENG-3` became free at `t=4`, `desired_direct` dropped to `2` (`pred_ok=True`) sending `ENG-3` onto a detached barrier (`[31,41]`, `[35,39]`), only to yank it back at `t=7` via `direct_attack_gate_override` onto `[29,45]` (which burned before arrival!).
2. **`s01_strong_west_single` (`+64.0 ha` vs `V2.2`, `5.0 → 69.0 ha`):** **Unnecessary `direct_attack_gate_override` at `t=2` destroys `V2.2`'s winning `6`-cell containment ring!** On `t=2`, `V2.2` left `ENG-2` sealing the downwind predictive box (`[29,29]→[30,29]→[31,30]`) and `ENG-3` sealing `[29,28]→[28,28]→[27,28]`, extinguishing the entire fire at **`t=6` (`5.0 ha`)**. `V2.3`'s gate saw `b=3<=4`, `f=12>=10`, `pmax=0.77`, `w=10.72` and **forcibly overrode BOTH `ENG-2` (`0.238→0.230`, a *lower* utility!) and `ENG-3` (`0.231→0.409`) back onto direct attack**, breaking the eastern containment ring. Only `1` preventive cell was ever built (vs `6` in `V2.2`), and the fire escaped through the `t=8..9` cooldown outage to `69.0 ha` (`27` plan events vs `6` in `V2.2`).
3. **`s17_west_mild_far_units` (`+56.0 ha` vs `V2.2`, `+84.0 ha` vs `CONV`):** **Low-wind, single-ignition scenario misclassified as high-threat by the static `large_front(10>=10)` rule!** Despite mild wind (`6.12–6.19 m/s`) and low initial spread (`pmax=0.20–0.38`), a 2–3 cell cluster *always* has `>=10` unburned 8-neighbors. That triggered `direct_attack_gate_override` at `t=2` (`ENG-3`: `0.116→0.190`) and `t=3` (`ENG-2`: `0.173→0.211`), pulling units **off** `V2.2`'s containment ring and delaying/disrupting action until `t=5..6`. Worse, all 3 units exhausted capacity together and hit a **5-step fleet outage (`t=10..14`)** with `7` burning cells still alive — exploding from `13.0 ha` (`t=10`) to `89.0 ha` (`t=18`). Note that `CONV` succeeded earlier (`5.0 ha`, `ct=7`, `0` outages) because it kept direct targets locked without oscillating between predictive and direct roles.

---

## 2. Detailed Scenario Comparisons

### 2.1 `s05_east_wind_fast` (`seed=105`, `igns=[(32,46),(33,46),(31,46)]`)
- **Wind field:** Whole-grid mean **`12.03 m/s`** (min `11.15`, max `13.76`, FROM `99.8°`). **Active burning-cell mean** (what `evaluate_direct_attack_gate` checks): **`11.62–11.73 m/s`** — **strictly below `extreme_wind_full_direct_ms=12.0` on all 18 steps!**
- **Metrics:**
  - `CONV`: `231.0 ha` (`b=69, B=162, C=27`), `direct_suppression: 27`, `dist=52.5454`, `reas=2`, `zero=7`, `unavail=[7,8,9,15,16]`.
  - `V2.2`: `371.0 ha` (`b=111, B=260, C=23`), `direct: 14, pred: 9`, `dist=66.4383`, `reas=5`, `zero=4`, `unavail=[9,15]`, `plan_events=66` (`39 CREATED / 27 INVALIDATED`).
  - `V2.3`: `386.0 ha` (`b=115, B=271, C=23`), `direct: 22, pred: 1`, `dist=63.4317`, `reas=13`, `zero=4`, `unavail=[9,10]`, `plan_events=50` (`30 CREATED / 19 INVALIDATED / 1 COMPLETED`; `18` penetration, `1` centroid shift).
- **Exact first divergence:** `V2.3` vs `CONV`: **`t=3` (`27.0 ha` vs `24.0 ha`)**; `V2.3` vs `V2.2`: **`t=4` (`40.0 ha` vs `39.0 ha`)**.
- **Exact breakdown of all 13 `V2.3` reassignments:**
  - **`10` `utility_margin_exceeded` (`76.9%`):** ALL on `valid=True` targets!
    - `t=2`: `ENG-1` `[31,46]→[30,45]` (`0.232→0.332`), `ENG-2` `[32,46]→[32,45]` (`0.229→0.318`), `ENG-3` `[33,46]→[34,45]` (`0.285→0.435`).
    - `t=3`: `ENG-2` `[32,45]→[32,44]` (`0.307→0.446`), `ENG-3` `[34,45]→[35,44]` (`0.461→0.778`).
    - `t=4`: `ENG-1` `[30,45]→[28,43]` (`0.437→0.751`).
    - `t=14`: `ENG-2` `[26,42]→[31,37]` (`0.226→0.998`), `ENG-3` `[35,49]→[37,41]` (`0.258→0.663`).
    - `t=16`: `ENG-3` `[26,41]→[35,41]` (`0.217→0.765`).
    - `t=18`: `ENG-3` `[35,51]→[34,42]` (`0.235→0.512`).
  - **`1` `direct_attack_gate_override` (`7.7%`):**
    - `t=7`: `ENG-3` `[35,39]→[29,45]` (`valid=True`, `0.357→0.298` — **lower utility!** — triggered when `inc` jumped `1→3`).
  - **`2` `target_already_burned` (`15.4%`):**
    - `t=8`: `ENG-3` `[29,45]→[32,41]` (the very cell `gate_override` pulled `ENG-3` toward at `t=7` burned before `ENG-3` got there!).
    - `t=16`: `ENG-1` `[26,48]→[26,41]`.
- **Key comparison with `CONV`:** At `t=3`, `CONV`'s `ENG-3` stayed locked on `[33,46]` and killed it directly (`22` burning vs `V2.3`'s `24`). At `t=4..6`, `CONV` attacked **all 3 burning fronts simultaneously** (`9` direct kills over `t=4..6`), cutting burning cells from `25` → **`16`** (`36.0 ha`). In `V2.3`, `ENG-3` was released onto `predictive_containment` at `t=4` (`[31,41]`) and `t=6` (`[35,39]`) because `w_act=11.71–11.73 < 12.0` kept `des_d=2`, `pred_ok=True`, while `ENG-1` and `ENG-2` hit cooldown together at `t=7`, leaving **`36` burning (`70.0 ha`)** — nearly double `CONV`'s `36.0 ha` at `t=6`!

---

### 2.2 `s01_strong_west_single` (`seed=101`, `igns=[(30,24)]`)
- **Wind field:** Whole-grid mean `10.18 m/s` (min `8.20`, max `11.09`, FROM `251.1°`); **active burning-cell mean `10.71–10.80 m/s`** — **above `high_wind_direct_ms=10.5` on every single step!**
- **Metrics:**
  - `CONV`: `79.0 ha` (`b=25, B=54, C=27`), `direct: 27`, `dist=59.0820`, `reas=3`, `zero=3`, `unavail=[8]`.
  - **`V2.2`:** **`5.0 ha`** (`b=0, B=5, C=12`, **`ct=6`**), `direct: 6, pred: 6`, `dist=42.2580`, `reas=4`, `zero=14`, `unavail=[6,7,8,9]`, `plan_events=6` (`3 CREATED / 1 INVALIDATED / 2 COMPLETED`).
  - `V2.3`: `69.0 ha` (`b=30, B=39, C=23`), `direct: 22, pred: 1`, `dist=67.2667`, `reas=8`, `zero=4`, `unavail=[8,9]`, `plan_events=27` (`16 CREATED / 10 INVALIDATED / 1 COMPLETED`).
- **Exact first divergence:** `V2.3` vs `V2.2`: **`t=3` (`8.0 ha` vs `7.0 ha`)**; `V2.3` vs `CONV`: **`t=4` (`10.0 ha` vs `9.0 ha`)**.
- **Exact mechanism (comparing `t=1..6` of `V2.2` vs `V2.3`):**
  - At `t=1`, `V2.2` and `V2.3` made **identical** initial assignments: `ENG-1`→direct `[30,24]`, `ENG-2`→pred `[29,26]`, `ENG-3`→pred `[32,27]`.
  - At **`t=2`**, `b=3 <= 4`, `f=12 >= 10`, `pmax=0.77`, `w=10.72 >= 10.5` fired in `V2.3`. That triggered **two `direct_attack_gate_override` switches**:
    - `ENG-2`: `[29,26]` → `[30,24]` (**utility dropped `0.238 → 0.230`!**)
    - `ENG-3`: `[32,27]` → `[30,25]` (`0.231 → 0.409`)
    - Meanwhile `ENG-1` switched `[30,24] → [29,25]` (`utility_margin_exceeded`).
  - By contrast, **`V2.2` left `ENG-2` on predictive containment**, sealing **`[29,29]` (`t=3`), `[30,29]` (`t=4`), `[31,30]` (`t=5`)**, while `ENG-3` sealed **`[29,28]` (`t=4`), `[28,28]` (`t=5`), `[27,28]` (`t=6`)** and `ENG-1` directly killed `[29,25]→[29,26]→[29,27]→[30,27]`. **Result: complete 4-cell wall at col 28–29 + core extinguished → `ct=6`, `5.0 ha`!**
  - In `V2.3`, **only `1` preventive cell was sealed (`[27,25]` at `t=4`, on the *wrong/upwind-adjacent* side!)**, `ENG-2` switched **two more times** (`t=3: [30,24]→[31,26]`, `t=4: [31,26]→[31,27]`), and by `t=6` `V2.3` still had **`6` burning cells (`11.0 ha`)** vs `V2.2`'s **`0` burning (`5.0 ha`)**. When `t=8..9` hit fleet outage (`unavail=[8,9]`), the open east flank blew past col 30 to **`69.0 ha`** (`27` plan events vs `6`!).
- **Key lesson:** `s01` is the single clearest proof that **forcing predictive units back onto direct attack with a lower-utility override (`0.238→0.230`) actively destroys working containment walls** on single-ignition, fast-moving plumes.

---

### 2.3 `s17_west_mild_far_units` (`seed=117`, `igns=[(32,18)]`)
- **Wind field:** Whole-grid mean `6.46 m/s` (min `5.26`, max `7.82`, FROM `272.2°`); active burning-cell mean **`6.01–6.19 m/s`** (**mild wind**, well below `high_wind_direct_ms=10.5`!).
- **Metrics:**
  - **`CONV`:** **`5.0 ha`** (`b=0, B=5, C=5`, **`ct=7`**), `direct: 5`, `dist=38.2514`, `reas=6`, `zero=15`, `unavail=[]`.
  - `V2.2`: `33.0 ha` (`b=9, B=24, C=12`), `pred: 7, direct: 5`, `dist=83.6963`, `reas=5`, `zero=12`, `unavail=[10,11,12,13,14]`, `plan_events=13`.
  - `V2.3`: `89.0 ha` (`b=42, B=47, C=13`), `direct: 10, pred: 3`, `dist=81.3400`, `reas=8`, `zero=11`, `unavail=[10,11,12,13,14]`, `plan_events=30`.
- **Exact first divergence:** `V2.3` vs `CONV`: **`t=5` (`8.0 ha` vs `7.0 ha`)**; `V2.3` vs `V2.2`: **`t=6` (`13.0 ha` vs `10.0 ha`)**. Wait — check line 181–182 of `steps/592/output.txt`:
  - At `t=5`: `CONV=7.0 ha`, `V2.2=8.0 ha`, `V2.3=8.0 ha`.
  - At `t=6`: `CONV=7.0 ha`, **`V2.2=13.0 ha`**, **`V2.3=10.0 ha`** (V2.3 was actually *ahead* of V2.2 at `t=6..10`!).
  - **CRITICAL TURNAROUND (`t=10..15`):** At `t=10`, `V2.3` (`13.0 ha`, **`7` burning!**) looked *better* than `V2.2` (`14.0 ha`, **`2` burning!**). **Why did `V2.3` explode to `89.0 ha` while `V2.2` only grew to `33.0 ha`?**
    - **Both** strategies hit the **exact same 5-step fleet outage (`t=10..14`)** because all 3 units exhausted capacity far from base (return trip takes 5 steps!).
    - Entering `t=10`, `V2.2` had built **`7` predictive firebreak cells** (including `[31,24],[32,21],[33,22],[29,22]`) and left only **`2` burning cells** (`14.0 ha`).
    - Entering `t=10`, `V2.3` had only built **`3` predictive firebreak cells** (`[34,21],[29,21],[29,22]`) because the gate had overridden `ENG-3` (`t=2`, `large_front(10>=10)`) and `ENG-2` (`t=3`, `large_front(12>=10)`) onto direct attack despite **`w=6.17 m/s` and `pmax=0.29–0.35`!** That left **`7` uncontained burning cells** entering the 5-step outage (`t=10..14`). Unopposed, those `7` burning cells jumped **`7 → 12 → 13 → 17 → 19 → 24 → 32 → 40 → 42`** (`13.0 ha → 89.0 ha`)!
- **Note on why `CONV` won `s17` (`5.0 ha`, `ct=7`):** `CONV` never got delayed on `[31,20]/[32,21]` barriers — all 3 units converged tightly on `[31,19]/[32,19]/[33,19]` and finished the fire in **5 total direct actions** (`t=5`: `[33,19]`, `t=6`: `[31,21],[31,20]`, `t=7`: `[32,20],[31,17]`) without exhausting capacity or triggering a return trip.

---

## 3. Answers to the Six Diagnostic Questions

| # | Question | Verified Answer | Primary Evidence |
|---|---|---|---|
| **1** | Why does `s05` experience 13 reassignments? | **`10` of `13` (`76.9%`) are `utility_margin_exceeded` on valid direct targets**, plus `2` `target_already_burned` and `1` `direct_attack_gate_override`. | `t=2`: all 3 units switched; `t=3`: `ENG-2/3`; `t=4`: `ENG-1`; `t=7`: `gate_override` sent `ENG-3` to `[29,45]` which burned at `t=8`; `t=14,16,18`: `4` more utility overrides. |
| **2** | Why do high-front utility overrides cause target churn? | **`_utility_v2_3` adds a step-varying `0.15 * (inc_threat / max_inc_threat)` boost AND evaluates distance from the moving unit's *new* position against newly ignited closer front cells with high `p_grid`**, easily exceeding the `0.35` margin even when the committed target is still valid and burning (`0.226→0.998`, `0.217→0.765`, `0.461→0.778`). | In `s05`, `10` switches occurred on `valid=True` cells; in `s01`, `4` switches (`t=2,3,4,15`). `CONV` had only `2` (`s05`) and `3` (`s01`) switches, with far lower affected area in `s05`. |
| **3** | Does `V2.3`'s wind threshold miss dangerous fast-wind conditions? | **Yes — verified in `s05`.** The environment mean wind is **`12.03 m/s`** (max `13.76`), yet the active burning-cell mean was **`11.62–11.73 m/s`** on all 18 steps — just `0.27–0.38 m/s` below `extreme_wind_full_direct_ms=12.0`. | Because it never hit `12.0`, `s05` left `pred_ok=True` and `des_d=2` on `t=2..6`, sending `ENG-3` to `[31,41]` and `[35,39]` instead of suppressing the active front. |
| **4** | Why does direct-attack gating hurt `s01` and `s17`? | **Two mechanisms:** (a) **Static `large_front(10>=10)` and `incipient_fire_core(<=4)` trigger on almost every 2–3 cell cluster** (even at `6.17 m/s`, `pmax=0.29` in `s17`), overriding valid moving predictive units with **lower or marginal utility** (`s01 ENG-2: 0.238→0.230`; `s17 ENG-2: 0.173→0.211`). (b) Removing barrier construction leaves **zero wall** (`s01`: `1` vs `6` pred cells; `s17`: `3` vs `7`), turning any cooldown outage into catastrophic regrowth (`s01`: `5→69 ha`; `s17`: `13→89 ha` during `t=10..14`). | `s01` lost its `t=3..6` eastern containment wall (`ct=6` → escaped). `s17` entered the shared `t=10..14` outage with `7` burning cells instead of `V2.2`'s `2`. |
| **5** | Should predictive containment remain active in low-incident, low-threat scenarios? | **Yes, selectively — when already committed or when units are far from base and face cooldown/refill risk.** In `s17` (`inc=1`, `w=6.17 m/s`), `V2.2`'s 7 firebreak cells cut the `t=10..14` outage growth from `+76 ha` (`V2.3`) to `+19 ha` (`V2.2`). Conversely, if all units are *close* enough to finish without cooldown (`CONV` in `s17`, `ct=7`, `0` outages), direct attack wins cleanly (`5.0 ha`). | `s17`: `V2.3` built only `3` firebreaks vs `V2.2`'s `7`, entering `t=10..14` outage with `7` vs `2` burning cells. `s01` (`inc=1`, `w=10.7 m/s`): `V2.2` built `6` firebreaks and extinguished at `t=6` (`5.0 ha`). |
| **6** | Do different incidents require different gate decisions? | **Yes.** `evaluate_direct_attack_gate` currently computes **one global `desired_direct_units` and `predictive_allowed`** for the entire map. That conflates a fast, large, multi-spot fire (`s05`, `pmax=0.99, w=11.7 m/s`) with a compact single-ignition plume (`s01`, `1` spot) or a mild low-spread ignition (`s17`, `w=6.17 m/s, pmax=0.29`). | In `s05` (`t=7`), `inc=3` globally revoked `ENG-3`'s predictive role even though `ENG-3` was building near an active flank and `[29,45]` was already doomed. In `s13`/`s16`, multi-incident global gating helped (`s16`: `106→28 ha`), proving per-incident gating should distinguish **multi-incident starvation** from **single-incident containment**. |

---

## 4. Exact Root Causes & Cross-Scenario Synthesis

1. **Hard-coded `front_count >= 10` is structurally miscalibrated:** Any 2–3 cell cluster of burning cells in an 8-connected grid has `10–13` unburned neighbors (e.g., `s17` `t=2` has `b=2, f=10`; `s01` `t=2` has `b=3, f=12`; `s05` `t=1` has `b=3, f=12`). Therefore `high_front_direct_threshold=10` effectively turns the "high-threat" gate **ON on step 1–2 for nearly every fire in the benchmark**, regardless of actual spread risk!
2. **Gate override ignores utility loss:** `allow_gate_override_moving_barrier=True` overrides a committed barrier unit *even when direct utility is lower than barrier utility* (`s01 t=2: 0.238→0.230`; `s05 t=7: 0.357→0.298`). That directly causes wasted travel (`s05`: target burned 1 step later) and broken containment rings (`s01`: `5→69 ha`).
3. **Wind-speed metric mismatch (active-cell mean vs downwind front / max wind):** In `s05`, whole-grid wind mean was `12.03 m/s` (max `13.76`), and `pmax` was `0.93–0.99`, yet active-cell mean wind sat at `11.62–11.73 m/s` — just below `12.0`, so `extreme_wind_full_direct_ms` **never fired once in 18 steps**. A hard scalar threshold on `mean(wind_speed_ms[active_burning])` creates a brittle cliff.
4. **Direct-attack `utility_margin_exceeded` causes chronic churn on fast fires:** `V2.3` logged `10` `utility_margin_exceeded` switches in `s05` (`76.9%` of its `13` reassignments) and `4` in `s01`, chasing newly ignited front cells every step instead of locking onto a burning cluster until suppressed (like `CONV`'s `2` switches in `s05`).

---

## 5. Evidence-Backed Improvement Options (Not Implemented)

All options below are **recommendations only** — no fixes were implemented.

1. **Option 1 — Normalize Front Threat by Fire Size / Spread Rate (Low complexity, High expected benefit)**  
   Replace raw `front_count >= 10` with a **spread-weighted / fleet-normalized threat metric** (e.g., `expected_new_ignitions = sum(p_grid[front_cells])` relative to `eligible_count`), so a mild `2`-cell fire (`s17`: `w=6.17 m/s`, `pmax=0.29`) does *not* trip the same high-threat gate as a `12 m/s` blow-up (`s05`: `pmax=0.99`).
2. **Option 2 — Utility- & Distance-Guarded Gate Override (Low complexity, High expected benefit)**  
   Never allow `direct_attack_gate_override` to break a committed predictive assignment when `direct_util < override_ratio * barrier_util` (preventing `s01`'s `0.238→0.230` and `s05`'s `0.357→0.298` overrides) or when the barrier unit is closer to finishing an active containment ring than to reaching a doomed cell that will burn within 1 step.
3. **Option 3 — Replace Hard Scalar Wind Cutoff with Continuous Spread-Speed / Front-Wind Ratio (Medium complexity, High expected benefit)**  
   Instead of `mean(wind_speed_ms[burning]) >= 12.0` (which missed `s05`'s `11.73 m/s` + `pmax=0.99`), evaluate **expected spread rate vs unit travel/suppression capacity** using `wind_speed_ms` (e.g., `p90` or front-weighted wind) combined with `mean/max` `p_grid` across the downwind front.
4. **Option 4 — Raise Direct-Attack Hysteresis Margin / Freeze `inc_threat` Ratios Against Spurious Switches (Low complexity, Medium–High expected benefit)**  
   Use a stronger commitment rule for direct-attack targets (or compute direct-attack switching against *local* `p_grid` without step-varying `inc_threat / max_inc_threat` denominator swings), eliminating `s05`-style `10×` `utility_margin_exceeded` target chasing.
5. **Option 5 — Per-Incident Gate Decisions (Medium complexity, Medium–High expected benefit)**  
   Replace the single global `predictive_allowed` boolean with a per-incident gate (`direct_only` for fast/multi-spot/starved fronts, `hybrid_contain` for single-ignition plumes where an anchor barrier can close before cooldown). Keep existing `V2.3`'s incident-first matching, which fixed the `s13` cross-map swap bug and dropped `s16` from `106 → 28 ha`.

---

## 6. Verified Facts vs Untested Hypotheses

### Verified Facts
- `s05`: `13` reassignments = `10` `utility_margin_exceeded` (all `valid=True`) + `1` `direct_attack_gate_override` (`t=7`, `0.357→0.298`) + `2` `target_already_burned` (including `[29,45]` from that `t=7` override). Active-cell wind mean was `11.62–11.73 m/s` across all 18 steps vs `extreme_wind_full_direct_ms=12.0` (grid mean `12.03`, max `13.76`).
- `s01`: `V2.2` built `6` predictive firebreaks and extinguished at `t=6` (`5.0 ha`). `V2.3` forcibly overrode `ENG-2` (`0.238→0.230`) and `ENG-3` (`0.231→0.409`) at `t=2`, built only `1` preventive cell (`[27,25]`), and lost `69.0 ha` (`27` plan events vs `6`).
- `s17`: `V2.3` triggered `large_front(10>=10)` at `t=2` and `(12>=10)` at `t=3` despite `6.17 m/s` wind and `pmax=0.29–0.35`. Both `V2.2` and `V2.3` hit identical `t=10..14` cooldown/return outages; `V2.3` entered with `7` burning cells (`3` firebreaks) vs `V2.2`'s `2` burning cells (`7` firebreaks) and grew to `89.0 ha` vs `33.0 ha`.

### Untested Hypotheses
- **H1:** Switching `large_front` to `sum(p_grid[front_cells])` will recover `s01` (`~5 ha`) and `s17` (`<=33 ha`) without regressing `s16` (`28 ha`) or `s03` (`87 ha`).
- **H2:** Adding a utility guard to `direct_attack_gate_override` plus raising direct hysteresis will reduce `s05` reassignments from `13` to `<=5` and narrow the gap to `CONV` (`231 ha`).
- **H3:** Per-incident gating will outperform global gating in mixed scenarios with one fast large cluster and one compact incipient cluster.

---

## 7. Automated Test Verification

No production files were modified. All **50** existing automated tests (`backend.tests.test_multi_agent` — 35 tests; `backend.tests.test_intelligence` — 15 tests) passed:

```text
.\.venv\Scripts\python.exe -m unittest backend.tests.test_multi_agent backend.tests.test_intelligence -v
Ran 50 tests in 112.047s
OK
```
