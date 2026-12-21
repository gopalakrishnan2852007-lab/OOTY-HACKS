# FIRELINE AI — THE BLACKOUT Dataset Forensic Audit

**Archive inspected (read-only, in-memory, zero extraction):** `scratch/blackout_dataset/PS1_THE_BLACKOUT_Wind_Shift_Datasets.zip`  
**Archive size:** `1,250,046` bytes  
**Archive SHA-256:** `ECC1ED79B0552878BA48B84152E3237C7B8B811C6AA6060655DC225BC7123E08`  
**Supporting machine-readable evidence:**
- [`forensic_diagnostics.json`](./forensic_diagnostics.json)
- [`forensic_deep_dive.json`](./forensic_deep_dive.json)

> **Scope & Safety Compliance:** Read-only forensic audit only. No production files were modified, no archive files were extracted into production directories, no models were trained, no predictions were generated, and `BLIND01`/`BLIND02` ground truth is neither present in the archive nor used.

---

## 1. Dataset Schema & Inventory Report (All 10 CSV Files)

| File | Bytes | Rows | Cols | Missing Cells | Exact Dup Rows | SHA-256 | Columns & Dtypes |
|---|---:|---:|---:|---:|---:|---|---|
| `calibration_truth.csv` | 512,096 | 20,480 | 8 | 0 | 0 | `714E413E4E30CCAD68E75DFAD3582C51ED493F14183B1FC38169B50D390A41FA` | `scenario_id` (obj), `cutoff_step` (int64), `cell_id` (obj), `burning_now` (int64), `affected_now` (int64), `new_affected_3` (int64), `new_affected_6` (int64), `burnable` (int64) |
| `checkpoints.csv` | 363 | 15 | 5 | 0 | 0 | `822E009F9234B89CEC03F8D5C046615C6830458CF98E1792B0CFB9CE3937DB77` | `scenario_id` (obj), `cutoff_step` (int64), `cutoff_minute` (int64), `forecast_horizon_steps_1` (int64), `forecast_horizon_steps_2` (int64) |
| `core_reference/historical_transitions.csv` | 422,732 | 12,120 | 7 | 303 (`moisture`) | 120 | `6D9E1701BD7A789B891DC5E61C5715A72F71D27877876AE40F7BFFCE459E3744` | `scenario_id` (int64), `fuel_density` (f64), `moisture` (f64), `slope_deg` (f64), `wind_toward_target_ms` (f64), `distance_m` (f64), `ignited_next_step` (int64) |
| `core_reference/resources.csv` | 169 | 6 | 5 | 0 | 0 | `97C6B4686413EA65EED007C21B7BF5C688BA43D4C2E9709F4E134B7FAB1E3D7B` | `unit_id` (obj), `start_cell` (obj), `speed_m_per_min` (int64), `capacity_cells` (int64), `cooldown_min` (int64) |
| `core_reference/terrain.csv` | 183,777 | 4,186 | 8 | 134 (`fuel_moisture`) | 90 | `8429997840AC8EF97A2FE3C2A8E53D4553E62D5B45076F6BB939E1F9296E73CA` | `cell_id` (obj), `x_m` (int64), `y_m` (int64), `elevation` (f64), `elevation_unit` (obj), `fuel_density` (f64), `fuel_moisture` (f64), `land_cover` (obj) |
| `core_reference/weather.csv` | 70,857 | 1,571 | 9 | 75 (`wind_speed`) | 35 | `0754C27A5D2428B8646AE12B848071268E60338EB886F53A8AE46DABF18233AB` | `station_id` (obj), `hour` (int64), `x_m` (int64), `y_m` (int64), `wind_speed` (f64), `speed_unit` (obj), `wind_from_deg` (f64), `temp_c` (f64), `humidity_pct` (f64) |
| `scenario_catalog.csv` | 148 | 3 | 5 | 0 | 0 | `540100748F91166CC35E2CC0B4A731C93C2EC1F11D9A56A948F528502FC9F166` | `scenario_id` (obj), `split` (obj), `initial_step` (int64), `last_truth_step` (int64), `initial_ignition_cell` (obj) |
| `sensor_sources.csv` | 409 | 4 | 4 | 0 | 0 | `89C02ED44E4312FCCF2F9D032E92047094D2F8CAA26D962314A6F44CBB246975` | `source_id` (obj), `sensor_type` (obj), `thermal_units` (obj), `description` (obj) |
| `thermal_packets.csv` | 3,693,413 | 60,533 | 9 | 1,977 (`thermal_value`) | 1,354 | `1AB771D23B1EB62FD5D2DA2C8622960797A455D2CF562829A221EDBD40BF8071` | `scenario_id` (obj), `packet_id` (obj), `source_id` (obj), `cell_id` (obj), `event_step` (int64), `available_step` (int64), `thermal_value` (f64), `thermal_unit` (obj), `quality_hint` (f64) |
| `weather_packets.csv` | 298,769 | 4,087 | 12 | 721 (`ws`:189, `wdir`:166, `temp`:202, `rh`:164) | 171 | `038E5EA616394E53B2EE4A2889AA9B0B0474C5372277E16FE5E4CB5815347464` | `scenario_id` (obj), `packet_id` (obj), `station_id` (obj), `event_step` (int64), `available_step` (int64), `x_m` (int64), `y_m` (int64), `wind_speed` (f64), `speed_unit` (obj), `wind_from_deg` (f64), `temp_c` (f64), `humidity_pct` (f64) |

Note on `historical_transitions.csv`: Contains `12,120` pairwise neighbor transition samples across `120` integer scenario IDs (`0..119`), `distance_m` in `{100.0, 141.42}`, `ignited_next_step` prevalence `19.69%`, `303` missing `moisture` rows, and `120` exact duplicate rows. It is cleanly separate from `CAL01`/`BLIND01`/`BLIND02` (`CAL01` string IDs vs integer `0..119`).

---

## 2. Grid Mapping & Terrain Report

- **Exact 64×64 coverage after exact deduplication:**
  - Raw rows: `4,186` (`90` exact duplicate rows, **zero** conflicting rows after `drop_duplicates()`).
  - Deduplicated unique rows: **`4,096`** covering **100%** of `C0000`–`C4095` with zero gaps.
- **Exact `cell_id` → `(row, col)` mapping (`100.0%` verified):**
  - `cell_num = int(cell_id[1:])`
  - `row = y_m // 100 = cell_num // 64` (increases Southward, `0..63`)
  - `col = x_m // 100 = cell_num % 64` (increases Eastward, `0..63`)
  - `x_m % 100 == 0` and `y_m % 100 == 0` for all `4,096` cells.
  - Matches FIRELINE AI's existing `[row, col]` convention directly!
- **Mixed elevation units (`elevation_unit`):**
  - `m`: `3,916` unique cells (`min=1482.14 m`, `median=1968.30 m`, `max=2343.32 m`).
  - `ft`: `180` unique cells — converting by `× 0.3048` yields `min=1546.92 m`, `median=1977.09 m`, `max=2333.89 m`, matching the metric distribution seamlessly.
- **Land cover & burnable mask (CRITICAL CATCH):**
  - Unique cell counts: `forest=1,870`, `grass=1,015`, `shrub=1,005`, `rock=206` (sum = `4,096`).
  - Cross-tabulation against `calibration_truth.csv` `burnable` is **exact 1:1**:
    - `rock` → `burnable == 0` (`206 / 206`)
    - `forest`, `grass`, `shrub` → `burnable == 1` (`3,890 / 3,890`)
  - **`fuel_density` is NEVER `0.0`** — even `rock` cells carry valid-looking `fuel_density` values (`0.101–0.993`). Do **NOT** infer non-burnability from `fuel_density`; use `land_cover == "rock"`!
- **Terrain sentinels & missing values (after deduplication):**
  - `fuel_density == -999.0`: **`70` unique cells** (`forest`: 27, `shrub`: 23, `grass`: 16, `rock`: 4). Valid values span `[0.100, 1.000]`.
  - `fuel_moisture` `NaN`: **`130` unique cells** (`0` `-999` sentinels). Valid values span `[0.080, 0.400]`.
- **Safe handling rule (no silent fabrication):**
  - Flag missing/sentinel `fuel_density` and `fuel_moisture` with explicit validity masks (`fuel_density_valid`, `fuel_moisture_valid`).
  - Any spatial/class-conditional estimation used during inference (e.g., local neighbor median by `land_cover`) must be explicitly logged, tagged as imputed, and tested via ablation — never overwritten silently into raw arrays.

---

## 3. Data Quality Report (All Packet & Reference Anomalies)

### `thermal_packets.csv` (`60,533` raw → `59,179` unique after dropping `1,354` exact duplicates)
- **`packet_id` duplicates after exact dedup:** **`0`** (all `1,354` duplicate `packet_id`s are byte-identical retransmissions).
- **Missing / sentinel readings (unique rows):** `1,923` `NaN`, **`2,049` `-999.0` sentinels** (total `3,972` missing/sentinel = `6.71%`).
- **Out-of-range artifacts after unit normalization (unique rows):** **`1,040`** (`356` negative, `684` `> 1.0`):
  - Exact injected artifact clusters: `fraction:-0.35` (202), `pct:135.0` (179), `fraction:1.9` (172), `fraction:1.35` (168), `pct:190.0` (165), `pct:-35.0` (154).
  - Clean normalized range: `[0.0, 1.0]`.
- **Bad `cell_id` format / out-of-bounds:** `0` / `0`.

### `weather_packets.csv` (`4,087` raw → `3,916` unique after dropping `171` exact duplicates)
- **`packet_id` duplicates after exact dedup:** **`0`**.
- **64 fixed weather stations** (`x_m`, `y_m` on an 8×8 coarse lattice: `350, 1150, …, 5950 m`), reporting every `3` steps (`25` unique `event_step` values from `0..72`).
- **Mixed wind speed units:** `km/h` (`1,972` unique rows, ÷ `3.6` → m/s) and `m/s` (`1,944` unique rows).
- **Corrupted/outlier weather fields (unique rows):**
  - `wind_speed`: `177` `NaN`, `52` `-999.0`, **`78` extreme spikes (`> 40 m/s`)**: `m/s:95.0` (21), `km/h:198.0` (19, = `55 m/s`), `km/h:342.0` (19, = `95 m/s`), `m/s:55.0` (19).
  - `wind_from_deg`: `157` `NaN`, `57` `-999.0`, **`87` out-of-range angles**: `400.0°` (50), `721.0°` (37). *(Do NOT blindly apply `% 360` — `400.0` and `721.0` are injected corruptions, not wrap-around bearings! Reject outside `[0, 360]`.)*
  - `temp_c`: `192` `NaN`, `56` `-999.0`; clean range `[17.25, 33.92] °C`.
  - `humidity_pct`: `159` `NaN`, `61` `-999.0`, **`55` impossible `145.0%` spikes**.
- **Observed wind-shift regimes (clean input packets only — circular mean `wind_from_deg`):**

| Scenario | Early (`0–24`) | Mid (`27–48`) | Late (`51–72`) |
|---|---|---|---|
| `CAL01` | `82.2°` (`7.35 m/s`) | `187.6°` (`10.29 m/s`) | `27.7°` (`8.07 m/s`) |
| `BLIND01` | `78.5°` (`7.36 m/s`) | `244.2°` (`10.27 m/s`) | `149.0°` (`7.91 m/s`) |
| `BLIND02` | `64.7°` (`7.67 m/s`) | `309.5°` (`10.07 m/s`) | `172.9°` (`7.92 m/s`) |

  *(Static per-scenario weather assumptions fail badly on BLACKOUT — dynamic causal wind-shift tracking is essential!)*

### `core_reference/weather.csv` (`1,571` rows, `35` exact duplicates)
- `64` stations, hourly (`0..23`), `0` `-999` sentinels, `75` `NaN` `wind_speed`, mixed `km/h` (815) / `m/s` (756), `wind_from_deg` `[40.88, 146.65]`. Represents baseline climatology/reference weather, **not** scenario-specific wind-shift observations.

---

## 4. Temporal Leakage & Causal Filtering Report

- **Step ranges (zero invalid/negative/non-integer timestamps in either packet file):**
  - `thermal_packets.csv`: `event_step ∈ [0, 72]`, `available_step ∈ [0, 84]`, **`46,716` delayed packets (`77.17%`)**, delay distribution `{0: 13817, 1: 15014, 2: 10395, 3: 6637, 4: 4905, 6: 4285, 9: 3376, 12: 2104}`, `delay_max = 12` steps (`120 min`), **`0` impossible negative delays**.
  - `weather_packets.csv`: `event_step ∈ [0, 72]`, `available_step ∈ [0, 84]`, **`2,791` delayed packets (`68.29%`)**, delay median `1` step, p95 `8` steps, `max = 12` steps, **`0` impossible negative delays**.
- **Exact mandatory causal filter at cutoff `T`:**
  1. Filter strictly `available_step <= T` (and `scenario_id == S`).
  2. Drop exact duplicate `packet_id` rows.
  3. **Preserve `event_step` as observation timestamp** (for recency weighting & wind-shift trajectory fitting — never overwrite `event_step` with `available_step` or `T`!).
  4. Packets arriving after `T` with `event_step <= T` are **forbidden** at cutoff `T`.
- **Verified zero future leakage under causal filter:** Across all 3 scenarios × all 5 checkpoints (`18, 30, 42, 54, 66`), `future_event_leak_packets == 0`!
- **Thermal spatial coverage grows over time under strict causality:**
  - `T=18`: `51.9–52.8%` of grid covered (`2,126–2,164` cells)
  - `T=30`: `62.4–63.0%` (`2,555–2,579` cells)
  - `T=42`: `67.7–68.5%` (`2,774–2,805` cells)
  - `T=54`: `73.6–74.9%` (`3,016–3,069` cells)
  - `T=66`: `78.9–80.0%` (`3,230–3,277` cells)
  - Overall across `0..72`, `630–686` cells per scenario are **never** observed by any thermal packet!

---

## 5. Sensor Reliability & Conflict Report

- **All 4 thermal sources mix `fraction` and `pct` almost 50/50** (requiring per-row normalization by `thermal_unit`):
  - `DRONE_A`: `7,353` `fraction` / `6,282` `pct`
  - `DRONE_B`: `7,305` `fraction` / `6,105` `pct`
  - `GROUND_A`: `10,042` `fraction` / `8,450` `pct`
  - `SAT_A`: `7,317` `fraction` / `6,325` `pct`
- **All 4 sources share similar delay rates (`77.0–77.3%` delayed, mean delay `2.55–2.60` steps, max `12`).**
- **Direct cross-source conflicts (after exact dedup):**
  - `1,675` `(scenario_id, cell_id, event_step)` groups have multiple valid observations.
  - **`472` groups** have major disagreement (`max - min >= 0.30` normalized).
- **`quality_hint` is NOT a calibrated reliability probability (proven empirically on `CAL01`):**
  - **`91.54%`** of out-of-range corrupted artifacts (`-0.35`, `1.35`, `1.9`, etc.) carry **`quality_hint > 0.5`**!
  - `10,987` rows saturate at `quality_hint == 1.0`; `20` rows at `0.0`.
  - On `CAL01` matched rows (`event_step == cutoff_step`), `mean(quality_hint)` barely separates large errors (`|val - burning_now| > 0.3`) from small errors:

| Source (`CAL01` clean matched) | Matched Rows | Mean (burning) | Mean (affected) | Mean (unaffected) | Corr w/ `burning_now` | Corr w/ `affected_now` | `quality_hint` (err > 0.3) | `quality_hint` (err ≤ 0.3) | FP rate (`≥0.5` on unaff.) | TP rate (`≥0.5` on burn.) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `DRONE_A` | 544 | 0.7641 | 0.3613 | 0.1929 | **0.5604** | 0.3235 | 0.7846 | 0.7935 | 0.0766 | 0.9130 |
| `DRONE_B` | 529 | 0.7834 | 0.3802 | 0.2406 | 0.5215 | 0.2577 | 0.7138 | 0.7635 | **0.1394** | 0.8810 |
| `GROUND_A` | 379 | 0.7864 | 0.3398 | 0.1833 | 0.5365 | 0.2760 | **0.7830** | **0.7542** | **0.0751** | **1.0000** |
| `SAT_A` | 825 | 0.7380 | 0.3955 | 0.1997 | 0.4711 | **0.3495** | 0.7847 | 0.7945 | — | — |

  *(Key takeaway: `thermal_value` strongly tracks **`burning_now`** (corr `0.47–0.56`), NOT cumulative `affected_now` (corr `0.26–0.35`). `DRONE_B` shows nearly **2× higher false-positive rate** (`13.94%`) on unaffected cells than `GROUND_A`/`DRONE_A` (`7.51–7.66%`).)*

---

## 6. Target-Definition Report (`calibration_truth.csv`, `CAL01` only)

Total rows: `20,480` (`5` checkpoints × `4,096` cells; `0` missing, `0` duplicates). **No `BLIND01` or `BLIND02` labels exist in the archive.**

| `cutoff_step` | `burning_now` | `affected_now` (cumulative) | `new_affected_3` (`+30 min`) | `new_affected_6` (`+60 min`) | `burnable` |
|---:|---:|---:|---:|---:|---:|
| 18 | 94 | 170 | 73 | 172 | 3,890 |
| 30 | 209 | 569 | 127 | 275 | 3,890 |
| 42 | 338 | 1,211 | 229 | 415 | 3,890 |
| 54 | 404 | 2,060 | 226 | 422 | 3,890 |
| 66 | 398 | 2,920 | 242 | 409 | 3,890 |

**Verified exact logical invariants (zero violations across all 20,480 rows):**
- `burning_now <= affected_now`: **0 violations** (currently burning is a strict subset of cumulative affected).
- `affected_now` monotonically non-decreasing across `18 → 30 → 42 → 54 → 66`: **0 violations**.
- `new_affected_3 == 1` only where `affected_now == 0` (**0 violations**) and `burnable == 1` (**0 violations**).
- `new_affected_6 == 1` only where `affected_now == 0` (**0 violations**) and `burnable == 1` (**0 violations**).
- `new_affected_3 <= new_affected_6`: **0 violations**.

**Exact semantics:**
- `affected_now(T)` = cumulative burned + burning cells up to step `T`.
- `burning_now(T)` = cells actively burning at step `T`.
- `new_affected_3(T)` = **newly** affected cells in `(T, T+3]` (`+30 min`) that were unaffected at `T` (NOT cumulative!).
- `new_affected_6(T)` = **newly** affected cells in `(T, T+6]` (`+60 min`) that were unaffected at `T` (NOT cumulative!).

---

## 7. Scenario & Resource Compatibility Report

### Scenarios & Checkpoints (`scenario_catalog.csv` & `checkpoints.csv`)
- All 3 scenarios (`CAL01` = `calibration`, `BLIND01` = `blind`, `BLIND02` = `blind`) share:
  - `initial_step = 0`, `last_truth_step = 72` (`720 min` = 12 hours), `initial_ignition_cell = C2015` (`row=31, col=31`, `x_m=3100, y_m=3100`, `forest`, `elev=1969.13 m`, `fuel_density=0.361`, `fuel_moisture=0.256`).
  - `5` identical checkpoints per scenario: `cutoff_step ∈ {18, 30, 42, 54, 66}` (`180, 300, 420, 540, 660 min`), with horizons `h1 = 3` (`+30 min`) and `h2 = 6` (`+60 min`).

### Firefighting Resources (`core_reference/resources.csv` → `FirefightingUnit`)

| `unit_id` | `start_cell` | `[row, col]` | `speed_m_per_min` | `speed_cells_per_step` (10 min / 100 m) | `capacity_cells` | `cooldown_min` | `cooldown_steps` (exact) | `cooldown_steps` (`ceil` int) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `U1` | `C0000` | `[0, 0]` | 90 | `9.0` | 8 | 30 | `3.0` | **3** |
| `U2` | `C0063` | `[0, 63]` | 80 | `8.0` | 10 | 40 | `4.0` | **4** |
| `U3` | `C4032` | `[63, 0]` | 70 | `7.0` | 12 | 45 | **`4.5`** | **5** |
| `U4` | `C4095` | `[63, 63]` | 100 | `10.0` | 6 | 25 | **`2.5`** | **3** |
| `U5` | `C0032` | `[0, 32]` | 60 | `6.0` | 14 | 50 | `5.0` | **5** |
| `U6` | `C2048` | `[32, 0]` | 85 | `8.5` | 9 | 35 | **`3.5`** | **4** |

**Compatibility note:** Existing `FirefightingUnit.cooldown_steps` expects an `int`. Using `math.ceil(cooldown_min / 10.0)` conservatively respects cooldown constraints without letting `U3`/`U4`/`U6` re-deploy early (or track exact minute cooldowns inside the BLACKOUT adapter without altering `multi_agent.py`).

---

## 8. Exact Unresolved Ambiguities (Must Decide Before Coding)

1. **Missing `fuel_density` (70 cells) and `fuel_moisture` (130 cells):** Should the Resilience Engine impute strictly via documented `land_cover`-conditional median / local neighbor median with an explicit mask flag, or treat missing cells as conservative worst-case bounds with uncertainty intervals?
2. **Weather wind-shift extrapolation over `+30 min` / `+60 min`:** `weather_packets.csv` only exposes delayed past measurements (`available_step <= T`). Between `T` and `T+6`, should we use causal persistence of the latest robust-filtered spatial field, linear angular velocity extrapolation (clamped), or a conservative wind-cone ensemble?
3. **Thermal sensor bias & conflict resolution:** `DRONE_B` has higher FP rate (`13.94%`) on `CAL01`. Should source weights be derived strictly on `CAL01` (with shrinkage toward uniform so we don't overfit 1 scenario), or use robust median / Huber fusion across valid causal packets?
4. **Fractional cooldown rounding (`U3`: 4.5, `U4`: 2.5, `U6`: 3.5 steps):** Confirm conservative `ceil` (`5, 3, 4` steps) vs exact minute-level cooldown tracking inside the BLACKOUT runner.
5. **Evaluation metric & submission format:** Confirm whether organizer scoring expects probabilities (`Brier` / `PR-AUC` / `log-loss`) for `burning_now`, `affected_now`, `new_affected_3`, `new_affected_6`, or binary masks + unit dispatch plans.
6. **`historical_transitions.csv` role:** Confirm whether it should calibrate the BLACKOUT CA spread parameters (`p(i->j)`) separately from our existing `FireSimulator` defaults, without touching `backend/simulation/fire_simulator.py`.

---

## 9. Proposed Architecture & Module Boundaries (Isolated from Production)

Keep everything under a new isolated package `backend/blackout/` (zero changes to `main`, `fire_simulator.py`, `multi_agent.py`, `backend/ml/inference.py`, or `backend/api/`):

```text
backend/blackout/
├── loader.py            # Read-only ZIP/CSV loader with SHA-256 verification & exact dedup
├── terrain_clean.py     # Unit normalization (ft->m), rock non-burnable mask, sentinel masking
├── causal_filter.py     # Strict available_step <= T filter, preserves event_step, leak guard
├── weather_fusion.py    # Unit conversion (km/h->m/s), artifact rejection, spatial IDW + wind-shift state
├── thermal_fusion.py    # pct->fraction normalization, artifact rejection, robust multi-source belief
├── calibration.py       # CAL01-only diagnostics & transition likelihood fitting (zero blind access)
├── forecaster.py        # Probabilistic +30m/+60m ensemble (burning_now, affected_now, new_affected_3/6)
└── dispatch_adapter.py  # Maps U1-U6 constraints into MultiAgentCoordinator with conservative cooldown
```

---

## 10. Safe Implementation Sequence (Awaiting Approval)

1. **Confirm ambiguities in §8** (missing terrain policy, wind-shift extrapolation, cooldown handling, output contract).
2. **Build `loader.py` + `terrain_clean.py` + `causal_filter.py`** with strict unit tests proving zero `available_step > T` leakage and exact `Cxxxx` / `rock` mapping.
3. **Build `weather_fusion.py` + `thermal_fusion.py`** with tests proving `-999`, `-0.35`, `1.35`, `1.9`, `55/95 m/s`, `400/721°`, `145% RH` artifacts are all rejected.
4. **Build `forecaster.py` + `calibration.py` strictly on `CAL01`** (reporting honest `Brier`, `PR-AUC`, `ROC-AUC`, `F1`, and calibration across cutoffs `18, 30, 42, 54, 66`).
5. **Run blind causal inference** on `BLIND01` and `BLIND02` checkpoints (generating outputs without ever modifying production code or synthetic datasets).
6. **Connect `dispatch_adapter.py`** to `MultiAgentCoordinator` for `U1–U6` containment recommendations.

**Audit stopped here as requested. Waiting for your review and approval before implementing.**
