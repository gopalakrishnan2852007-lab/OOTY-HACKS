# FIRELINE AI — Controlled Distant Ignition Experiment `(55, 55)`

**Date:** 2026-12-22  
**Pipeline:** Backend `SimulationManager` (`backend/api/simulation_manager.py`)  
**Environment:** `synthetic/environment.csv` (`64×64`, `100 m` cell size, `10 min` timestep)  
**Parameters:** `ignition_points=[(55, 55)]`, `num_steps=18` (`T+03:00`), `seed=42`, default units (`U1@(24,20)`, `U2@(28,28)`, `U3@(32,22)`, `speed=2.0 cells/step`, `capacity=5`, `cooldown=2`, `range=1.5`).

---

## 1. Initial Ignition Verification

- Cell `(55, 55)` in `data/synthetic/environment.csv` is **burnable**:
  - `fuel_type = 1` (`GRASSLAND`), `vegetation_density = 0.3336`, `fuel_moisture = 0.3215`, `elevation_m = 1192.819 m`, `slope_deg = 25.58°`.
- At `t = 0` (`initial_state`), `(55, 55)` is `BURNING` (`1` burning cell, `0` burned, `0` contained, `1.0 ha` affected area) in both runs.

---

## 2. Timestep-by-Timestep Trajectory (`t = 0..18`)

Both `no_intervention` and `predictive_interception_v2_3` produced **identical fire-state trajectories** across all 18 timesteps because `contained = 0` at every step:

| Step | `(55,55)` State | Burning | Burned | Contained | Affected Area (ha) | `v2_3` Unit Positions (`U1`, `U2`, `U3`) |
|---:|---|---:|---:|---:|---:|---|
| `t=0` | `BURNING` | 1 | 0 | 0 | 1.0 | `(24,20)`, `(28,28)`, `(32,22)` |
| `t=1` | `BURNING` | 1 | 0 | 0 | 1.0 | `(24,22)`, `(29,29)`, `(32,24)` |
| `t=2` | `BURNING` | 2 | 0 | 0 | 2.0 | Moving toward `(53,54)` / `(55,55)` / `(52,54)` |
| `t=3` | `BURNED` | 2 | 1 | 0 | 3.0 | Moving |
| `t=4` | `BURNED` | 3 | 1 | 0 | 4.0 | `(25,27)`, `(31,33)`, `(32,30)` |
| `t=5` | `BURNED` | 4 | 2 | 0 | 6.0 | `(27,27)`, `(32,34)`, `(32,32)` |
| `t=6` | `BURNED` | 4 | 3 | 0 | 7.0 | `(28,28)`, `(33,35)`, `(33,33)` |
| `t=7` | `BURNED` | 4 | 4 | 0 | 8.0 | `(29,29)`, `(34,36)`, `(34,34)` |
| `t=8` | `BURNED` | 5 | 6 | 0 | 11.0 | `(29,31)`, `(35,37)`, `(35,35)` |
| `t=9` | `BURNED` | 6 | 7 | 0 | 13.0 | `(30,32)`, `(36,38)`, `(37,35)` |
| `t=10` | `BURNED` | 7 | 8 | 0 | 15.0 | `(31,33)`, `(36,40)`, `(38,36)` |
| `t=11` | `BURNED` | 9 | 11 | 0 | 20.0 | `(32,34)`, `(37,41)`, `(39,37)` |
| `t=12` | `BURNED` | 9 | 13 | 0 | 22.0 | `(34,34)`, `(38,42)`, `(39,39)` |
| `t=13` | `BURNED` | 11 | 15 | 0 | 26.0 | `(36,34)`, `(38,44)`, `(39,41)` |
| `t=14` | `BURNED` | 10 | 20 | 0 | 30.0 | `(37,35)`, `(38,46)`, `(40,42)` |
| `t=15` | `BURNED` | 13 | 22 | 0 | 35.0 | `(37,37)`, `(39,47)`, `(42,42)` |
| `t=16` | `BURNED` | 13 | 26 | 0 | 39.0 | `(37,39)`, `(41,47)`, `(43,43)` |
| `t=17` | `BURNED` | 14 | 30 | 0 | 44.0 | `(37,41)`, `(43,47)`, `(44,44)` |
| `t=18` | `BURNED` | 16 | 35 | 0 | 51.0 | `(37,43)`, `(44,48)`, `(45,45)` |

---

## 3. Summary Metrics Comparison

| Metric | `no_intervention` `(55,55)` | `predictive_interception_v2_3` `(55,55)` | Previous `v2_3` `(26,24)` |
|---|---:|---:|---:|
| Final Status | `completed` | `completed` | `completed` |
| WebSocket Events Emitted | 38 | 57 | 43 |
| Final Burning / Burned / Contained | `16 / 35 / 0` | `16 / 35 / 0` | `0 / 0 / 3` |
| Final Affected Area (`ha`) | `51.0` | `51.0` | `0.0` |
| Time to Containment | `None` | `None` | `t = 2` (`20 min`) |
| Total Travel Distance (`m`) | `0.0` | `9159.8` (`91.598` cells) | `941.42` (`9.4142` cells) |
| Cells Suppressed (`U1 / U2 / U3`) | `—` | `0 / 0 / 0` | `1 / 2 / 0` |
| Target Reassignments | `0` | `16` | `0` |

---

## 4. Answers to Analysis Questions

1. **Did fire spread before the units arrived?**  
   **Yes.** Fire spread from `1` cell at `t = 0` to `51` affected cells (`16` burning, `35` burned) by `t = 18` while all three units were still in transit.
2. **Did the units reach the ignition?**  
   **No.** Initial Euclidean distances from `(55, 55)` were `46.75` cells (`U1`), `38.18` cells (`U2`), and `40.22` cells (`U3`). At `2.0 cells/step` over `18` steps (max `36` cells of travel), none of the units could reach the fire within the 18-step horizon. At `t = 18`, `U1@(37,43)`, `U2@(44,48)`, and `U3@(45,45)` were still `~10–18` cells away (`MOVING`, `remaining_capacity = 5` each).
3. **Was containment successful?**  
   **No** (`containment_time_step = None`, `contained_cells = 0`).
4. **Did the intervention reduce affected area?**  
   **No.** Both `no_intervention` and `predictive_interception_v2_3` resulted in **`51.0 ha`** (`0%` reduction).
5. **Which units contributed to suppression?**  
   **None** (`U1 = 0`, `U2 = 0`, `U3 = 0` cells suppressed; `zero_action_steps = 18`).
6. **Comparison against `(26, 24)`:**  
   - At `(26, 24)`, `U1@(24,20)` was only `4.47` cells away and suppressed the single burning ignition cell at `t = 2` before any spread occurred (`0.0 ha` vs `95.0 ha` `no_intervention`).
   - At `(55, 55)`, all units start `38–47` cells away (`> 36` cells max 18-step travel), so the strategy's `0 ha` result at `(26, 24)` does **not** hold for distant ignitions within an 18-step horizon. Additionally, target churn (`16` target reassignments) occurred in transit as the expanding fire split into multiple components (`t = 7..15`).
