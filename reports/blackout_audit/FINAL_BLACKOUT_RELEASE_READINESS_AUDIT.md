# FIRELINE AI — THE BLACKOUT Final Release Readiness Audit

**Audit Scope:** Read-only release readiness verification across Phases 1–6  
**Target Branch:** `experiment/onnx-export-ci` (`HEAD` = `2b564a3d192062426c2568c28c61e55e43400d38`)  
**Protected Branch:** `origin/main` (`ba54afc83eca076048044b171f0cdfb474ce2d39`, untouched)

---

## 1. Mission Compliance Matrix

| Requirement | Source | Implementation / Evidence | Status |
|---|---|---|---|
| 64×64 grid, 100 m cell resolution, 10-min timestep | Confirmed (Archive `terrain.csv`, `checkpoints.csv`) | `GRID_ROWS=64`, `GRID_COLS=64`, `CELL_SIZE_M=100.0`, `TIMESTEP_MINUTES=10` in `backend/blackout/schemas.py` | PASS |
| `CAL01` calibration & `BLIND01`/`BLIND02` evaluation | Confirmed (`scenario_catalog.csv`) | `CAL01` rolling-origin calibration; `BLIND01`/`BLIND02` evaluated with `CAL01`-only parameters | PASS |
| Official checkpoints `18, 30, 42, 54, 66` | Confirmed (`checkpoints.csv`) | Enforced in `backend/blackout/cli.py` against `checkpoints.csv` | PASS |
| Packet arrival-time causality (`available_step <= T`) | Confirmed (`thermal_packets.csv`, `weather_packets.csv`) | `TemporalObservationProcessor.get_snapshot(scenario_id, T)` | PASS |
| Original 6 firefighting units & constraints | Confirmed (`core_reference/resources.csv`) | `load_blackout_units()` preserves `U1`–`U6` with `ceil(cooldown_min/10)` (`U3:5`, `U4:3`, `U6:4`) | PASS |
| 30-min (3-step) & 60-min (6-step) forecasts | Confirmed (`checkpoints.csv`) | 13-column CSVs (`20,480` rows per scenario = `5 × 4,096`), `0` violations | PASS |
| Offline execution (zero network/cloud calls) | Confirmed (Phase 5 & 6 requirements) | AST import scan shows stdlib + `numpy`, `pandas`, `backend` only | PASS |

---

## 2. Official Evaluator Compatibility

- **Confirmed requirements:**
  - Input ZIP archive schema (`scenario_catalog.csv`, `checkpoints.csv`, `calibration_truth.csv`, `thermal_packets.csv`, `weather_packets.csv`, `sensor_sources.csv`, `core_reference/{terrain,weather,resources,historical_transitions}.csv`).
  - Official checkpoints `18, 30, 42, 54, 66`, 64×64 grid (`4,096` cells), 30m/60m horizons, and 6-unit operational limits.
- **Inferred / self-defined interface conventions:**
  - **CLI invocation:** `python -m backend.blackout.cli --archive <zip> --output-dir <dir>` (if an external organiser evaluator expects a specific Python function signature or different CSV column names, a thin adapter wrapper would be needed).
  - **Output schemas:** The 13-column forecast CSV (`scenario_id, checkpoint_step, row, col, p_burning_now, p_affected_now, p_new_affected_30m, p_new_affected_60m, uncertainty_30m, uncertainty_60m, burnable, model_id, provenance`) and JSON containment outputs (`BLIND01_containment.json`, `BLIND02_containment.json`) are project-defined contracts aligned with Phase 3–6 specifications.
  - **Archive SHA-256 pinning:** By default `cli.py` verifies the official archive SHA-256 (`ECC1ED79B0552878BA48B84152E3237C7B8B811C6AA6060655DC225BC7123E08`); evaluating a modified/new organiser ZIP requires `--allow-unpinned-archive` or updating the pinned hash.

---

## 3. Git Release Status

- **Current branch:** `experiment/onnx-export-ci` (tracks `origin/experiment/onnx-export-ci` at `2b564a3d192062426c2568c28c61e55e43400d38`)
- **`origin/main`:** `ba54afc83eca076048044b171f0cdfb474ce2d39` (unchanged; zero commits or merges pushed to `main`)
- **Uncommitted BLACKOUT implementation files (13):**
  - `backend/blackout/__init__.py`, `schemas.py`, `normalization.py`, `terrain_adapter.py`, `temporal_processor.py`, `reliability.py`, `weather_field.py`, `transition_model.py`, `state_reconstructor.py`, `forecast_engine.py`, `containment_optimizer.py`, `blind_evaluator.py`, `cli.py`
- **Uncommitted BLACKOUT tests (6):**
  - `backend/tests/test_blackout_phase1.py` through `test_blackout_phase6.py`
- **Required BLACKOUT reports & outputs:**
  - `reports/blackout_audit/` (forensic audit + Phases 2–4 JSONs + this audit)
  - `reports/blackout_blind_evaluation/` (Phase 5 blind artifacts)
  - `reports/blackout_offline_run/` (Phase 6 unified offline run artifacts)
- **Non-BLACKOUT / exclude from BLACKOUT release commit:**
  - `data/uploads/`, `scratch/`, `reports/screenshots/`, and unrelated API/frontend upload modifications currently in the working tree should be kept separate from a clean BLACKOUT release commit.

---

## 4. Output Integrity & Reproducibility

Verified on `reports/blackout_offline_run/`:
- **Manifest SHA-256 verification:** `0` hash mismatches across all 8 hashed output files in `run_manifest.json`.
- **Forecast CSVs (`CAL01_forecasts.csv`, `BLIND01_forecasts.csv`, `BLIND02_forecasts.csv`):**
  - Exact dimensions: `20,480` rows × `13` columns each, checkpoints `[18, 30, 42, 54, 66]`, `4,096` unique cells per checkpoint.
  - Exact bit-for-bit SHA-256 match between Phase 5 (`reports/blackout_blind_evaluation/`) and Phase 6 (`reports/blackout_offline_run/`):
    - `BLIND01_forecasts.csv`: `cb811c90ef0375ac9bb080af8f4b948f114334972ec827a1c0d580802e526f45`
    - `BLIND01_containment.json`: `c291a25ac93e4186eab4fe65f35ac58f4d85e11952f8fa2ddac3c4859a51b73d`
    - `BLIND02_forecasts.csv`: `d6932a84032ff353293f4323eca6225ae101b350f6f5194570ef2ad8aaf9ba97`
    - `BLIND02_containment.json`: `7a8b4f30a80f6224da781c21b8724a785866c9c7a5312503d602402e45951948`
- **Containment JSONs (`CAL01`, `BLIND01`, `BLIND02`):** `units_count: 6`, checkpoints `[18, 30, 42, 54, 66]`, `0` cooldown violations, `0` allocation conflicts.

---

## 5. Offline Requirement & Fresh-Environment Installation

- **AST Import Verification (`backend/blackout/*.py`):** Imports only Python standard library (`__future__, argparse, ctypes, dataclasses, hashlib, io, json, logging, math, pathlib, platform, subprocess, sys, time, tracemalloc, typing, zipfile`), `numpy`, `pandas`, and internal `backend` (`backend.simulation.metrics`, `backend.simulation.multi_agent`). Zero network libraries (`requests`, `urllib`, `httpx`, `socket`) and zero `scikit-learn` DLL dependencies.
- **Fresh-environment installation command (BLACKOUT offline runtime):**
  ```powershell
  python -m venv .venv
  .\.venv\Scripts\python.exe -m pip install --upgrade pip
  .\.venv\Scripts\python.exe -m pip install numpy pandas
  ```
  (Use `pip install -r backend/requirements.txt` if running the full FastAPI + simulator backend.)

---

## 6. Hardware & Runtime Measurements

- **Official offline CLI runtime:** `205.55 s` (`reports/blackout_offline_run`, internal timer) and `207.84 s` wall-clock (`Start-Process` measurement run).
- **Python heap peak (`tracemalloc`):** `55.15 MB` (not total OS RAM).
- **OS `PeakWorkingSet64` measurement limitation:** Both in-process `GetProcessMemoryInfo` (`null`) and external PowerShell `Start-Process` polling (`4.26 MB` on the `.venv\Scripts\python.exe` launcher handle) were restricted by the Windows sandbox / Python venv launcher shim, so true OS RSS Peak Working Set could not be reliably observed inside the sandboxed shell.

---

## 7. Final Test Verification & Known Limitations

- **Full backend regression suite:** `.\.venv\Scripts\python.exe -m unittest discover -s backend/tests -v` → **139/139 passed** (`128.822 s`, 0 failures, 0 skipped), including all BLACKOUT Phase 1–6 tests (`test_blackout_phase1.py` through `test_blackout_phase6.py`).
- **Known limitations:**
  1. `BLIND01`/`BLIND02` accuracy cannot be measured locally because blind ground truth is withheld in the archive.
  2. True OS `PeakWorkingSet64` could not be measured accurately inside the sandboxed Windows shell (`tracemalloc` heap peak was `55.15 MB`).
  3. On `CAL01` Phase 4 evaluation, `uncertainty_aware` and `robust_ensemble` reduced travel distance vs `conventional_nearest` (`16,224–16,583 m` vs `21,831–22,028 m`) and prevented more 60m spread (`2.0–2.4` vs `0.4`), but did not beat `probability_greedy` (`2.4–2.6`) on 60m prevented spread.
