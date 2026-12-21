# FIRELINE AI — THE BLACKOUT Submission Inventory (`release/blackout`)

**Branch:** `release/blackout` (branched cleanly from `main` at `ba54afc83eca076048044b171f0cdfb474ce2d39`)  
**Protected Branch:** `main` (`ba54afc83eca076048044b171f0cdfb474ce2d39`, untouched)

---

## 1. Included Package Files

### A. BLACKOUT Core Engine & CLI (`backend/blackout/`)
- `backend/blackout/__init__.py`
- `backend/blackout/README.md`
- `backend/blackout/schemas.py`
- `backend/blackout/normalization.py`
- `backend/blackout/terrain_adapter.py`
- `backend/blackout/temporal_processor.py`
- `backend/blackout/reliability.py`
- `backend/blackout/weather_field.py`
- `backend/blackout/transition_model.py`
- `backend/blackout/state_reconstructor.py`
- `backend/blackout/forecast_engine.py`
- `backend/blackout/containment_optimizer.py`
- `backend/blackout/blind_evaluator.py`
- `backend/blackout/cli.py`

### B. Additive Backend API & Upload Integration (`backend/api/`, `backend/requirements.txt`)
- `backend/api/blackout_service.py` (new)
- `backend/api/upload_service.py` (new)
- `backend/api/app.py`, `schemas.py`, `services.py`, `simulation_manager.py`, `ws_events.py` (additive routes & schemas)
- `backend/requirements.txt` (`python-multipart` declared)

### C. Frontend BLACKOUT Command Center & ML Status Fix (`frontend/src/`)
- `frontend/src/pages/BlackoutCommandCenter.tsx` (new)
- `frontend/src/components/blackout/{BlackoutControlBar,BlackoutGridPanel,BlackoutSensorPanel,BlackoutContainmentPanel,BlackoutExecutionStatusBar}.tsx` (new)
- `frontend/src/services/blackoutApi.ts` (new)
- `frontend/src/utils/mlStatus.ts`, `frontend/src/utils/mlStatus.test.ts` (new)
- `frontend/src/App.tsx`, `types/index.ts`, `services/api.ts`, `components/{Header,Sidebar,DatasetUploadPanel}.tsx`, `pages/{DatasetExplorer,LiveSimulation,Overview,PredictionRisk}.tsx`

### D. Automated Tests (`backend/tests/`)
- `backend/tests/test_blackout_phase1.py` through `test_blackout_phase6.py` (6 suites)
- `backend/tests/test_api_blackout.py`
- `backend/tests/test_dataset_upload_workflow.py`
- `backend/tests/test_ml_live_integration.py`
- `backend/tests/test_api_phase1.py`

### E. Verified Audits & Offline Outputs (`reports/`)
- `reports/blackout_audit/BLACKOUT_DATASET_FORENSIC_AUDIT.md`, `FINAL_BLACKOUT_RELEASE_READINESS_AUDIT.md`, `FINAL_ORGANISER_COMPLIANCE.md`, `SUBMISSION_INVENTORY.md`, `forensic_*.json`, `phase2_cal01_validation.json`, `phase3_cal01_forecast_eval.json`, `phase4_cal01_containment_eval.json`
- `reports/blackout_blind_evaluation/` (`BLIND01_forecasts.csv`, `BLIND02_forecasts.csv`, `BLIND01_containment.json`, `BLIND02_containment.json`, `blind_validation_report.json`, `blind_run_manifest.json`)
- `reports/blackout_offline_run/` (`CAL01/BLIND01/BLIND02` forecasts & containment, `CAL01_evaluation_metrics.json`, `offline_pipeline_report.json`, `run_manifest.json`)

---

## 2. Explicitly Excluded Files (Not Staged / Not Committed)
- `scratch/` (including `scratch/blackout_dataset/PS1_THE_BLACKOUT_Wind_Shift_Datasets.zip` and ONNX scratch artifacts)
- `data/uploads/` (temporary runtime dataset upload test files)
- `reports/screenshots/` (local UI verification screenshots & telemetry)
- `.github/workflows/onnx-export.yml` and `scripts/onnx_export/` (isolated ONNX CI branch `experiment/onnx-export-ci`, excluded by branching `release/blackout` from `main`)
