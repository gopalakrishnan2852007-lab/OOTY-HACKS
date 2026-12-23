# FIRELINE AI — Dispatch Coordination Failure Investigation `(55, 55)`

**Date:** 2026-12-22  
**Scope:** Read-only root-cause investigation of `predictive_interception_v2_3` at distant ignition `(55, 55)` (`synthetic/environment.csv`, `64×64`, `18` steps, `seed=42`, `U1@(24,20)`, `U2@(28,28)`, `U3@(32,22)`).  
**Constraint:** No simulator, algorithm, or production code modified.

---

## Executive Summary

1. **Root cause of `0` cells suppressed:** Every assigned target throughout all `18` steps had a unit arrival ETA (`17.3–20.8` steps at `t=1`, `4.2–8.4` steps at `t=18`) **strictly greater than the remaining simulation steps (`18 - t`)**. Because `_assign_predictive_v2_3` (`backend/simulation/multi_agent.py:2275–2654`) does not check remaining horizon (`num_steps - t`) or compare fire burnout/arrival time against unit arrival time, all 3 units spent all 18 steps in `MOVING` without ever coming within `operating_range_cells = 1.5` of any target.
2. **Root cause of `16` target reassignments:** Units repeatedly chased **short-lived burning cells** (`burn_duration_steps = 3`) and **expanding multi-incident fragments** (`2–4` incidents) at `30–40` cells away. Each time a distant burning cell burned out or a new incident split off, Step A/B/C reassigned units in mid-transit—including a cross-path swap between `U1` and `U3` at `t=12`—wasting **`1,316.8 m` (`14.4%`)** of detour travel (`9,159.8 m` actual vs `7,843 m` straight-line).

---

## 1. Controlled Comparison (`SimulationManager` Pipeline)

| Metric | `v2_3` at `(26, 24)` | `v2_3` at `(55, 55)` | `no_intervention` at `(55, 55)` |
|---|---:|---:|---:|
| Final Status | `completed` | `completed` | `completed` |
| WebSocket Events | 43 | 57 | 38 |
| Final Burning / Burned / Contained | `0 / 0 / 3` | `16 / 35 / 0` | `16 / 35 / 0` |
| Final Affected Area (`ha`) | **`0.0`** | **`51.0`** | **`51.0`** |
| Containment Time Step | `t = 2` (`20 min`) | `None` | `None` |
| Total Travel Distance (`m`) | `941.42` | `9,159.80` | `0.00` |
| Cells Suppressed (`U1 / U2 / U3`) | `1 / 2 / 0` | `0 / 0 / 0` | `—` |
| Target Reassignments | `0` | `16` | `0` |

---

## 2. Unit-by-Unit Movement & Target Assignment Timeline `(55, 55)`

*(ETA = `max(0, (dist_after - 1.5) / 2.0)` steps; `rem = 18 - t` remaining steps.)*

| `t` (`rem`) | `U1` Pos → Target (`ETA`, `Role`) | `U2` Pos → Target (`ETA`, `Role`) | `U3` Pos → Target (`ETA`, `Role`) |
|---:|---|---|---|
| `1 (17)` | `[24,22]` → `(53,54)` (`20.8`, `pred`) | `[29,29]` → `(55,55)` (`17.6`, `direct`) | `[32,24]` → `(52,54)` (`17.3`, `pred`) |
| `2 (16)` | `[24,24]` → `(53,54)` (`20.1`, `pred`) | `[30,30]` → `(55,55)` (`16.9`, `direct`) | `[32,26]` → `(52,54)` (`16.5`, `pred`) |
| `3 (15)` | `[24,26]` → `(53,54)` (`19.4`, `pred`) | `[31,31]` → `(55,55)` (`16.2`, `direct`) | `[32,28]` → **`(54,55)`** (`16.7`, `direct` *) |
| `4 (14)` | `[25,27]` → `(53,54)` (`18.7`, `pred`) | `[31,33]` → **`(55,56)`** (`15.9`, `direct` *) | `[32,30]` → `(54,55)` (`15.9`, `direct`) |
| `5 (13)` | `[27,27]` → **`(54,54)`** (`18.3`, `direct` *) | `[32,34]` → `(55,56)` (`15.2`, `direct`) | `[32,32]` → `(54,55)` (`15.2`, `direct`) |
| `6 (12)` | `[28,28]` → `(54,54)` (`17.6`, `direct`) | `[33,35]` → `(55,56)` (`14.5`, `direct`) | `[33,33]` → **`(55,54)`** (`14.5`, `direct` *) |
| `7 (11)` | `[29,29]` → `(54,54)` (`16.9`, `direct`) | `[34,36]` → **`(55,57)`** (`14.1`, `direct` *) | `[34,34]` → `(55,54)` (`13.8`, `direct`) |
| `8 (10)` | `[29,31]` → **`(53,54)`** (`15.9`, `direct` *) | `[35,37]` → `(55,57)` (`13.4`, `direct`) | `[35,35]` → `(55,54)` (`13.0`, `direct`) |
| `9 (9)` | `[30,32]` → `(53,54)` (`15.2`, `direct`) | `[36,38]` → `(55,57)` (`12.7`, `direct`) | `[37,35]` → **`(57,55)`** (`13.4`, `direct` *) |
| `10 (8)` | `[31,33]` → `(53,54)` (`14.5`, `direct`) | `[36,40]` → **`(54,58)`** (`12.0`, `direct` *) | `[38,36]` → `(57,55)` (`12.7`, `direct`) |
| `11 (7)` | `[32,34]` → **`(52,54)`** (`13.4`, `direct` *) | `[37,41]` → `(54,58)` (`11.3`, `direct`) | `[39,37]` → `(57,55)` (`12.0`, `direct`) |
| `12 (6)` | `[34,34]` → **`(56,54)`** (`14.1`, `direct` *) | `[38,42]` → `(54,58)` (`10.6`, `direct`) | `[39,39]` → **`(51,53)`** (`8.5`, `direct` *) |
| `13 (5)` | `[36,34]` → `(56,54)` (`13.4`, `direct`) | `[38,44]` → **`(52,59)`** (`9.5`, `direct` *) | `[39,41]` → `(51,53)` (`7.7`, `direct`) |
| `14 (4)` | `[37,35]` → `(56,54)` (`12.7`, `direct`) | `[38,46]` → `(52,59)` (`8.8`, `direct`) | `[40,42]` → `(51,53)` (`7.0`, `direct`) |
| `15 (3)` | `[37,37]` → **`(52,56)`** (`11.4`, `direct` *) | `[39,47]` → `(52,59)` (`8.1`, `direct`) | `[42,42]` → **`(52,52)`** (`6.3`, `pred` *) |
| `16 (2)` | `[37,39]` → `(52,56)` (`10.6`, `direct`) | `[41,47]` → **`(51,55)`** (`5.7`, `direct` *) | `[43,43]` → `(52,52)` (`5.6`, `pred`) |
| `17 (1)` | `[37,41]` → `(52,56)` (`9.9`, `direct`) | `[43,47]` → `(51,55)` (`4.9`, `direct`) | `[44,44]` → `(52,52)` (`4.9`, `pred`) |
| `18 (0)` | `[37,43]` → **`(50,56)`** (`8.4`, `direct` *) | `[44,48]` → `(51,55)` (`4.2`, `direct`) | `[45,45]` → `(52,52)` (`4.2`, `pred`) |

*(`*` indicates a target reassignment at that timestep.)*

---

## 3. All 16 Reassignment Explanations

1. `t=3, U3`: `(52,54) → (54,55)` — `direct_attack_gate_override(incipient_fire_core(2<=4), large_front(10>=10))` (Step C pulled moving barrier unit to direct attack).
2. `t=4, U2`: `(55,55) → (55,56)` — `direct_attack_gate_slot(...)` (`(55,55)` burned out to `BURNED` at `t=3`).
3. `t=5, U1`: `(53,54) → (54,54)` — `direct_attack_gate_override(incipient_fire_core(3<=4), large_front(13>=10))` (Step C pulled `U1` off barrier).
4. `t=6, U3`: `(54,55) → (55,54)` — `direct_attack_gate_slot(incipient_fire_core(4<=4), large_front(15>=10))` (`(54,55)` burned out).
5. `t=7, U2`: `(55,56) → (55,57)` — `direct_attack_incident_priority(inc=1, multi_incident_contention(2_incidents))` (fire split into 2 incidents).
6. `t=8, U1`: `(54,54) → (53,54)` — `direct_attack_incident_priority(inc=0, multi_incident_contention(3_incidents))` (`(54,54)` burned out / 3 incidents).
7. `t=9, U3`: `(55,54) → (57,55)` — `direct_attack_incident_priority(inc=2, multi_incident_contention(3_incidents))` (reassigned to newly split southern incident).
8. `t=10, U2`: `(55,57) → (54,58)` — `direct_attack_incident_priority(inc=1, multi_incident_contention(3_incidents))` (prior target burned out).
9. `t=11, U1`: `(53,54) → (52,54)` — `direct_attack_incident_priority(inc=0, multi_incident_contention(3_incidents))` (prior target burned out).
10. `t=12, U1`: `(52,54) → (56,54)` — `direct_attack_incident_priority(inc=2, multi_incident_contention(3_incidents))` (cross-path swap onto southern incident).
11. `t=12, U3`: `(57,55) → (51,53)` — `direct_attack_incident_priority(inc=0, multi_incident_contention(3_incidents))` (cross-path swap onto northern incident).
12. `t=13, U2`: `(54,58) → (52,59)` — `direct_attack_incident_priority(inc=1, multi_incident_contention(4_incidents))` (4 incidents / target burnout).
13. `t=15, U1`: `(56,54) → (52,56)` — `direct_attack_gate_slot(large_front(22>=10))` (prior target burned out).
14. `t=15, U3`: `(51,53) → (52,52)` — `predictive_allowed_direct_covered(2/2):downwind_nose_first_barrier` (switched back to barrier after direct slots filled).
15. `t=16, U2`: `(52,59) → (51,55)` — `direct_attack_gate_slot(large_front(27>=10))` (prior target burned out).
16. `t=18, U1`: `(52,56) → (50,56)` — `direct_attack_gate_slot(large_front(26>=10), high_spread_prob(0.49>=0.45))` (reassigned on final step `rem=0`).

---

## 4. Reachability & Fire-Arrival vs. Unit-Arrival Analysis

- **Reachability failure:** At `t=1`, `U1` (`ETA=20.8`), `U2` (`ETA=17.6`), and `U3` (`ETA=17.3`) all needed **more steps than remained (`17`)**. At **no point in `t = 1..18`** did any unit have `ETA <= remaining_steps`.
- **Fire-arrival / burnout mismatch:** `burn_duration_steps = 3` means any `BURNING` cell expires in at most `3` steps. Assigning `direct_attack` to a burning cell `15–37` steps away (`ETA > 3`) guarantees the cell will be `BURNED` long before the unit arrives, forcing continuous reassignments.
- **Missed interception opportunity:** Because `predictive_interception_v2_3` anchors barriers only `lead_cells = 2.5` ahead of the current burning front (`(52,54)`/`(53,54)`), those barrier cells are also `36–43` cells away (`ETA > 17`). A multi-step lookahead barrier placed along the *projected `t = 12..16` corridor* (closer to `(44,48)`–`(47,50)`) could be reached and constructed *before* the fire arrives.
- **Wasted travel:** Straight-line displacement `[24,20]->[37,43]` (`26.40`), `[28,28]->[44,48]` (`25.61`), `[32,22]->[45,45]` (`26.42`) totals `78.43` cells (`7,843.0 m`), vs actual **`91.598` cells (`9,159.8 m`)** — **`1,316.8 m` (`14.4%`)** wasted on mid-transit target churn.

---

## 5. Proposed Improvements (Ranked by Importance)

1. **[P0] Horizon & Burnout Reachability Filter (`ETA` vs `remaining_steps` and `burn_duration`):**  
   Never assign `direct_attack` to a burning cell whose `ETA > burn_duration_steps` (it will burn out before arrival) or any target whose `ETA > remaining_steps` when an interceptable ahead-of-front target exists.
2. **[P1] Dynamic Interception Lead Scaling (`lead_cells` proportional to unit `ETA`):**  
   When units are `> 10` cells away from the fire front, project the firebreak anchor along the propagation corridor to the **earliest rendezvous point** where `unit_ETA <= fire_arrival_time(target)`, allowing units to construct a contiguous barrier *ahead* of an approaching distant fire instead of chasing its tail.
3. **[P2] Incident-Assignment Hysteresis / Anti-Swap Locking:**  
   Prevent cross-map unit swaps (such as `U1`/`U3` at `t=12`) by penalizing reassignments that reverse or increase lateral angle relative to the unit's current heading, and by gating `direct_attack_gate_override` on `ETA <= max_override_eta`.
4. **[P3] Reachable Secondary Front / Flank Fallback:**  
   When all burning cells are unreachable within `remaining_steps`, assign units to the nearest high-risk unburned cells along the predicted downwind corridor that *are* reachable within `remaining_steps`.
