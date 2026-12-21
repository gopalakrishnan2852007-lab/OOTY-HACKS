# FIRELINE AI — THE BLACKOUT: Final Organiser Compliance Audit

**Scope:** Read-only compliance verification against `PS1_THE_BLACKOUT_Wind_Shift_Datasets.zip` and the BLACKOUT Phases 1–6 implementation.  
**Note on Mission PDF:** No `.pdf` file is present in this repository (`Get-ChildItem -Recurse -Filter *.pdf` returned empty); therefore, confirmed organiser requirements below are verified directly against the official dataset archive (`PS1_THE_BLACKOUT_Wind_Shift_Datasets.zip`, SHA-256 `ECC1ED79B0552878BA48B84152E3237C7B8B811C6AA6060655DC225BC7123E08`), `calibration_truth.csv`, `checkpoints.csv`, `scenario_catalog.csv`, and `core_reference/resources.csv`. Any evaluator protocol details not present in the archive are explicitly marked **Unknown / Inferred**.

---

## Task 1 — Requirement-to-Code-to-Test Compliance Matrix

| Organiser Requirement | Implementation (`backend/blackout/`) | Verification Tests (`backend/tests/`) | Status |
|---|---|---|---|
| 64×64 grid, 100 m cell size, 10-min timestep | `GRID_ROWS=64`, `GRID_COLS=64`, `CELL_SIZE_M=100.0`, `TIMESTEP_MINUTES=10` in `schemas.py` | `test_blackout_phase1.py`, `test_blackout_phase6.py` | **PASS** |
| Terrain deduplication, elevation unit normalization (`ft`→`m`), `rock` non-burnable mask, imputation provenance | `terrain_adapter.py` (`build_cleaned_terrain_grid`) | `test_blackout_phase1.py` (`test_6`) | **PASS** |
| Packet arrival-time causality (`available_step <= T`) & `event_step` preservation | `temporal_processor.py` (`TemporalObservationProcessor.get_snapshot`) | `test_blackout_phase1.py` (`test_1`, `test_2`), `test_blackout_phase2.py` (`test_3`), `test_blackout_phase3.py` (`test_2_and_3`), `test_blackout_phase5.py` (`test_2`) | **PASS** |
| Sensor normalization (`fraction`/`%`, `km/h`→`m/s`, `-999` sentinel, reject invalid wind angles without `% 360`), conflict detection, no `quality_hint` as calibrated probability | `normalization.py`, `reliability.py` (`calibrate_sources_cal01_only`) | `test_blackout_phase1.py` (`test_3`, `test_4`, `test_5`) | **PASS** |
| Hidden-state reconstruction (`p_burning`, `p_affected`, `uncertainty`, unobserved vs unaffected separation) | `state_reconstructor.py` (`HiddenStateReconstructor`), `weather_field.py` | `test_blackout_phase2.py` (`1–6`) | **PASS** |
| 30m (3-step) & 60m (6-step) forecasts + rolling-origin `CAL01` validation | `forecast_engine.py` (`ProbabilisticForecastEngine`, `run_rolling_origin_cal01_evaluation`) | `test_blackout_phase3.py` (`1–10`) | **PASS** |
| Original 6 units (`U1`–`U6`), capacity, movement, cooldown, no duplicate/non-burnable targets | `containment_optimizer.py` (`load_blackout_units`, `allocate_units_for_checkpoint`, `step_units_one_timestep`) | `test_blackout_phase4.py` (`1–11`) | **PASS** |
| `BLIND01`/`BLIND02` isolation & offline evaluation at checkpoints `18, 30, 42, 54, 66` | `blind_evaluator.py`, `schemas.py` (`load_calibration_truth_only`) | `test_blackout_phase5.py` (`1–7`) | **PASS** |
| Single reproducible offline CLI + manifest + failure rejection | `cli.py` (`run_offline_pipeline`, `main`) | `test_blackout_phase6.py` (`1–6`) | **PASS** |

---

## Task 2 — Forecast Output Semantics vs `calibration_truth.csv`

Verified against `calibration_truth.csv` columns (`scenario_id, cutoff_step, cell_id, burning_now, affected_now, new_affected_3, new_affected_6, burnable`):
- **Active burning probability (`p_burning_now`):** Causal reconstructed probability in `[0, 1]` that cell `(r, c)` is actively burning at `T`, bounded by `p_burning_now <= p_affected_now` and `0.0` on non-burnable (`rock`) cells.
- **Cumulative affected state (`p_affected_now`):** Monotonically non-decreasing across checkpoints (`p_affected(T) >= p_affected(T_prev)`), `0.0` on `rock` cells.
- **Newly affected within 30 minutes (`p_new_affected_30m`):** Corresponds to `new_affected_3` (cells unaffected at `T` that become affected within `(T, T+3]`, i.e. 30 minutes). Enforced `0.0` on non-burnable cells and cells already definitively affected at `T` (`p_affected_now >= 1 - 1e-9`), and scaled by `(1 - p_affected_now)` elsewhere.
- **Newly affected within 60 minutes (`p_new_affected_60m`):** Corresponds to `new_affected_6` (unaffected at `T`, affected within `(T, T+6]`, i.e. 60 minutes). Enforced `p_new_affected_60m >= p_new_affected_30m` and `0.0` on non-burnable / already-affected cells.

---

## Task 3 — Checkpoint & Packet Availability Rules

- Official checkpoints in `checkpoints.csv`: `(18, 30, 42, 54, 66)` for `CAL01`, `BLIND01`, and `BLIND02` (`forecast_horizon_steps_1 = 3`, `forecast_horizon_steps_2 = 6`).
- `TemporalObservationProcessor.get_snapshot(scenario_id, T)` filters both `thermal_packets.csv` and `weather_packets.csv` strictly by `available_step <= T`, preserving `event_step` separately and calling `assert_zero_leakage()` before any state reconstruction or forecast.
- `cli.py` validates `checkpoints.csv` against `(18, 30, 42, 54, 66)` and fails with exit code `1` on mismatch.

---

## Task 4 — Original 6 Resource Specifications & Cooldown Rounding

Exact rows in `core_reference/resources.csv` vs `load_blackout_units()` in `backend/blackout/containment_optimizer.py`:

| Unit | `start_cell` | `speed_m_per_min` (`cells/10m`) | `capacity_cells` | `cooldown_min` | Implemented `cooldown_steps` (`ceil(cooldown_min / 10)`) |
|---|---|---:|---:|---:|---:|
| `U1` | `C0000` | `90` (`9.0`) | `8` | `30` | `3` (exact: `30 min`) |
| `U2` | `C0063` | `80` (`8.0`) | `10` | `40` | `4` (exact: `40 min`) |
| `U3` | `C4032` | `70` (`7.0`) | `12` | `45` | `5` (`50 min`, +5 min conservative) |
| `U4` | `C4095` | `100` (`10.0`) | `6` | `25` | `3` (`30 min`, +5 min conservative) |
| `U5` | `C0032` | `60` (`6.0`) | `14` | `50` | `5` (exact: `50 min`) |
| `U6` | `C2048` | `85` (`8.5`) | `9` | `35` | `4` (`40 min`, +5 min conservative) |

- **Assessment:** `ceil(cooldown_min / 10.0)` never under-enforces cooldown (zero premature re-deployments). However, on a 10-minute discrete step grid, `U3`, `U4`, and `U6` wait `5` minutes longer than their raw `cooldown_min` (`50/30/40 min` instead of `45/25/35 min`). If an organiser simulator tracks sub-step fractional minutes, our integer-step model is slightly more conservative by half a step on those three units.

---

## Task 5 — Generated Output Schemas & Potential External Evaluator Rejection Risks

- **Forecast CSVs (`reports/blackout_offline_run/{CAL01,BLIND01,BLIND02}_forecasts.csv`):**
  - Header: `scenario_id,checkpoint_step,row,col,p_burning_now,p_affected_now,p_new_affected_30m,p_new_affected_60m,uncertainty_30m,uncertainty_60m,burnable,model_id,provenance`
  - Exactly `20,480` rows per file (`5 × 4,096`), `0` duplicates, finite `[0, 1]` probabilities.
  - **Potential rejection risks if an external grader is strict on naming:**
    1. `checkpoints.csv` and `calibration_truth.csv` use `cutoff_step` and `cell_id` (`C0000..C4095`), whereas our forecast CSV uses `checkpoint_step`, `row`, `col` (no `cell_id` column).
    2. `calibration_truth.csv` names the horizons `new_affected_3` and `new_affected_6`, whereas our CSV uses `p_new_affected_30m` and `p_new_affected_60m`.
- **Containment JSONs (`{SCENARIO}_containment.json`):**
  - Multi-strategy dictionary (`no_intervention`, `conventional_nearest`, `probability_greedy`, `uncertainty_aware`, `robust_ensemble`) per checkpoint. An external evaluator expecting a single chosen strategy or a flat CSV of `(checkpoint, unit_id, target_cell_id)` would need a thin schema adapter.

---

## Task 6 — Evaluator Interface Distinction

- **Confirmed organiser requirements (verified in archive):**
  - Input ZIP schema (10 CSVs), `64×64` (`4,096` cells, `C0000..C4095`), `100 m` cell size, `10-min` step, checkpoints `18, 30, 42, 54, 66`, horizons `3` & `6`, `CAL01` calibration vs `BLIND01`/`BLIND02` blind split, `U1`–`U6` unit specs, strict `available_step <= cutoff_step` causality.
- **Assumptions made in our implementation:**
  - CLI flags (`python -m backend.blackout.cli --archive ... --output-dir ...`), 13-column forecast CSV schema, JSON containment schema, `ceil` integer cooldown steps, and pinned archive SHA-256 check (bypassable for new test archives via `--allow-unpinned-archive`).
- **Still unknown (not supplied in repo/archive):**
  - Exact automated grading entrypoint (CLI command vs Python import vs file-submission format), exact required submission filenames/columns, and relative scoring weights between forecasting Brier/PR-AUC vs containment metrics on `BLIND01`/`BLIND02`.

---

## Task 7 — Verified Offline Execution Command

```powershell
.\.venv\Scripts\python.exe -m backend.blackout.cli --archive scratch/blackout_dataset/PS1_THE_BLACKOUT_Wind_Shift_Datasets.zip --output-dir reports/blackout_offline_run
```
- Verified offline (`0` network/cloud imports in `backend/blackout/*.py`), runtime `205.55 s` (`CAL01`: `75.06 s`, `BLIND01`: `51.54 s`, `BLIND02`: `51.78 s`), `tracemalloc` heap peak `55.15 MB`, `0` hash mismatches in `run_manifest.json`.

---

## Task 8 — Final Backend Test Suite Verification

- Command: `.\.venv\Scripts\python.exe -m unittest discover -s backend/tests -v`
- Result: **`Ran 145 tests in 122.700s — OK`** (`0` failures, `0` skipped), covering all existing platform tests plus BLACKOUT Phases 1–6 (`test_blackout_phase1.py` through `test_blackout_phase6.py`, `test_api_blackout.py`, `test_ml_live_integration.py`).
