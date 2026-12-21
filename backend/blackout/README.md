# FIRELINE AI — THE BLACKOUT Submission Guide

**Mission:** Resilient Wildfire Intelligence Under Partial Observability  
**Grid:** 64×64 cells · 100 m resolution · 10-minute timestep  
**Scenarios:** `CAL01` (calibration) and `BLIND01`, `BLIND02` (blind evaluation)  
**Checkpoints:** `18, 30, 42, 54, 66` (30-minute = 3-step and 60-minute = 6-step horizons)

---

## 1. Architecture Overview (Phases 1–6)

| Phase | Module(s) | Responsibility |
|---|---|---|
| **1. Ingestion, Causality & Reliability** | `schemas.py`, `normalization.py`, `terrain_adapter.py`, `temporal_processor.py`, `reliability.py` | Read-only ZIP loading + SHA-256 verification, `-999` sentinel & unit normalization (`ft`→`m`, `km/h`→`m/s`), strict `available_step <= T` packet filtering, `CAL01`-only source reliability calibration |
| **2. Hidden-State Reconstruction** | `weather_field.py`, `transition_model.py`, `state_reconstructor.py` | Causal IDW weather + damped wind-shift extrapolation, pure-NumPy historical transition prior, 64×64 `p_burning`, `p_affected`, `uncertainty`, and `unobserved_prior` separation |
| **3. Probabilistic Forecasting** | `forecast_engine.py` | 30m & 60m forecasts across 4 baselines (`persistence`, `physics_spread`, `historical_spread`, `hybrid_probabilistic`), rolling-origin `CAL01` validation, 13-column output contract |
| **4. Uncertainty-Aware Containment** | `containment_optimizer.py` | Preserves original 6 units (`U1`–`U6`) with `ceil(cooldown_min/10)` steps (`U3:5`, `U4:3`, `U6:4`), compares 5 strategies (`no_intervention`, `conventional_nearest`, `probability_greedy`, `uncertainty_aware`, `robust_ensemble`) |
| **5. Blind Scenario Evaluation** | `blind_evaluator.py` | Offline evaluation of `BLIND01` & `BLIND02` using `CAL01`-only parameters (`actual_outcome: null`) |
| **6. Unified Offline CLI** | `cli.py` | Single deterministic entry point generating forecast CSVs, containment JSONs, validation report, and SHA-256 `run_manifest.json` |

---

## 2. Fresh-Environment Installation

### Minimal Offline BLACKOUT CLI Dependencies
The `backend/blackout/` package requires **only Python 3.12+, `numpy`, and `pandas`** (zero network libraries, zero `scikit-learn` DLL dependencies):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install numpy pandas
```

For the full FIRELINE AI FastAPI + React platform, install `backend/requirements.txt` and `frontend/package.json` dependencies.

---

## 3. Reproducible Offline Execution

Run from the repository root with the official dataset archive:

```powershell
.\.venv\Scripts\python.exe -m backend.blackout.cli `
  --archive scratch/blackout_dataset/PS1_THE_BLACKOUT_Wind_Shift_Datasets.zip `
  --output-dir reports/blackout_offline_run
```

### Generated Output Files (`reports/blackout_offline_run/`)
- `CAL01_forecasts.csv`, `BLIND01_forecasts.csv`, `BLIND02_forecasts.csv` — `20,480` rows × `13` columns each (`5 checkpoints × 4,096 cells`)
- `CAL01_containment.json`, `BLIND01_containment.json`, `BLIND02_containment.json` — 6-unit allocations for all 5 strategies at every checkpoint
- `CAL01_evaluation_metrics.json` — rolling-origin `CAL01` forecast scores
- `offline_pipeline_report.json` — runtime, traced heap peak, and invariant validation
- `run_manifest.json` — archive SHA-256, all 10 member SHA-256s, Git commit, Python/NumPy/Pandas versions, seed (`42`), and output file SHA-256s

---

## 4. Automated Verification Commands

```powershell
# Full backend test suite (includes BLACKOUT Phases 1–6, BLACKOUT API, and existing platform tests)
.\.venv\Scripts\python.exe -m unittest discover -s backend/tests -v

# Frontend TypeScript, unit tests, and production build
cd frontend
npx tsx --test src/utils/mlStatus.test.ts
npx tsc --noEmit
npm run build
```

---

## 5. Known Limitations & Provenance Notes
- **Blind ground truth:** `BLIND01` and `BLIND02` ground truth is withheld in the official archive; no blind accuracy claims are made.
- **Discrete 10-minute cooldown rounding:** `U3` (`45m`→`50m`), `U4` (`25m`→`30m`), and `U6` (`35m`→`40m`) use conservative `ceil(cooldown_min / 10)` integer steps.
- **Archive SHA-256 pinning:** `cli.py` verifies the official archive SHA-256 by default; use `--allow-unpinned-archive` only for custom validation archives.
