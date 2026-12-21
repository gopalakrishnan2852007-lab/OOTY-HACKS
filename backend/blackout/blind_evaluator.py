"""Offline blind evaluation runner for BLACKOUT Phase 5 (BLIND01 and BLIND02).

Strictly enforces:
    1. Blind data isolation: calibration/training uses ONLY CAL01 (never BLIND01/02).
    2. Checkpoint causality: at checkpoint T, only packets with available_step <= T
       are exposed, and later checkpoints never influence earlier predictions.
    3. Offline execution: zero network calls, zero external downloads.
    4. Exact forecast & containment output contracts and manifest provenance.
"""

from __future__ import annotations

import hashlib
import json
import platform
import time
import tracemalloc
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from backend.blackout.containment_optimizer import (
    CONTAINMENT_STRATEGIES,
    _build_robust_ensemble_grids,
    allocate_units_for_checkpoint,
    load_blackout_units,
    step_units_one_timestep,
)
from backend.blackout.forecast_engine import (
    FORECAST_OUTPUT_COLUMNS,
    HybridCalibrationModel,
    ProbabilisticForecastEngine,
    _extract_hybrid_feature_matrix,
    _fit_hybrid_model,
    _truth_grids_at_checkpoint,
)
from backend.blackout.reliability import calibrate_sources_cal01_only
from backend.blackout.schemas import (
    BLACKOUT_ARCHIVE_PATH,
    BLIND_SCENARIOS,
    CALIBRATION_SCENARIO,
    CHECKPOINT_STEPS,
    GRID_COLS,
    GRID_ROWS,
    load_blackout_table,
    load_calibration_truth_only,
    verify_archive_sha256,
)
from backend.blackout.state_reconstructor import ReconstructedState
from backend.blackout.temporal_processor import TemporalObservationProcessor
from backend.blackout.terrain_adapter import CleanedTerrainGrid, build_cleaned_terrain_grid
from backend.blackout.transition_model import fit_historical_transition_model


DEFAULT_BLIND_OUTPUT_DIR = Path("reports") / "blackout_blind_evaluation"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _fit_cal01_hybrid_model(
    engine: ProbabilisticForecastEngine,
    terrain: CleanedTerrainGrid,
    cal_truth: pd.DataFrame,
    rel_model: Any,
    checkpoints: Sequence[int] = CHECKPOINT_STEPS,
) -> HybridCalibrationModel:
    """Fit the Phase 3 hybrid model strictly on CAL01 checkpoints (never blind data)."""
    burnable_flat = terrain.burnable_mask.ravel()
    hist_X: List[np.ndarray] = []
    hist_y30: List[np.ndarray] = []
    hist_y60: List[np.ndarray] = []
    hist_masks: List[np.ndarray] = []
    hist_ckpts: List[int] = []
    feature_names: Optional[Tuple[str, ...]] = None

    prev_recon: Optional[ReconstructedState] = None
    for T in sorted(int(c) for c in checkpoints):
        f_phys = engine.forecast_checkpoint(
            CALIBRATION_SCENARIO,
            T,
            model_id="physics_spread",
            reliability=rel_model,
            prev_recon_state=prev_recon,
        )
        prev_recon = f_phys.reconstructed_state
        X_T, f_names = _extract_hybrid_feature_matrix(
            f_phys.reconstructed_state,
            f_phys.weather_field,
            terrain,
            f_phys.p_new_affected_30m,
            f_phys.p_new_affected_60m,
        )
        feature_names = f_names
        truth_T = _truth_grids_at_checkpoint(cal_truth, T)
        train_mask = burnable_flat & (f_phys.reconstructed_state.p_affected.ravel() < 0.95)
        hist_X.append(X_T)
        hist_y30.append(truth_T["new_affected_3"])
        hist_y60.append(truth_T["new_affected_6"])
        hist_masks.append(train_mask)
        hist_ckpts.append(T)

    model = _fit_hybrid_model(
        hist_X, hist_y30, hist_y60, hist_masks, feature_names or (), tuple(hist_ckpts)
    )
    if model is None:
        raise RuntimeError("Failed to fit CAL01-only HybridCalibrationModel")
    return model


def _validate_forecast_dataframe(
    df: pd.DataFrame,
    scenario_id: str,
    checkpoints: Sequence[int],
    terrain: CleanedTerrainGrid,
) -> Dict[str, Any]:
    expected_rows = len(checkpoints) * GRID_ROWS * GRID_COLS
    if len(df) != expected_rows:
        raise ValueError(f"{scenario_id} forecast rows {len(df)} != {expected_rows}")
    if tuple(df.columns) != FORECAST_OUTPUT_COLUMNS:
        raise ValueError(f"{scenario_id} columns mismatch: {tuple(df.columns)}")

    nb_flat = terrain.non_burnable_mask.ravel()
    per_ckpt_checks: Dict[str, Any] = {}
    for T in checkpoints:
        sub = df[df["checkpoint_step"] == int(T)]
        if len(sub) != GRID_ROWS * GRID_COLS:
            raise ValueError(f"{scenario_id} T={T} row count {len(sub)} != 4096")
        if sub.duplicated(subset=["row", "col"]).any():
            raise ValueError(f"{scenario_id} T={T} contains duplicate (row, col) cells")

        for col in (
            "p_burning_now",
            "p_affected_now",
            "p_new_affected_30m",
            "p_new_affected_60m",
            "uncertainty_30m",
            "uncertainty_60m",
        ):
            vals = sub[col].to_numpy(dtype=np.float64)
            if not np.all(np.isfinite(vals)):
                raise ValueError(f"{scenario_id} T={T} {col} has non-finite values")
            if float(vals.min()) < -1e-9 or float(vals.max()) > 1.0 + 1e-9:
                raise ValueError(f"{scenario_id} T={T} {col} out of [0,1]")

        p30 = sub["p_new_affected_30m"].to_numpy(dtype=np.float64)
        p60 = sub["p_new_affected_60m"].to_numpy(dtype=np.float64)
        paff = sub["p_affected_now"].to_numpy(dtype=np.float64)
        if np.any(p60 + 1e-9 < p30):
            raise ValueError(f"{scenario_id} T={T} p_new_affected_60m < p_new_affected_30m")
        if np.any(p30[nb_flat] != 0.0) or np.any(p60[nb_flat] != 0.0):
            raise ValueError(f"{scenario_id} T={T} non-burnable cell has non-zero spread")
        def_aff = paff >= 1.0 - 1e-9
        if np.any(p30[def_aff] != 0.0) or np.any(p60[def_aff] != 0.0):
            raise ValueError(f"{scenario_id} T={T} already-affected cell has non-zero new spread")

        per_ckpt_checks[str(T)] = {
            "rows": int(len(sub)),
            "duplicate_cells": 0,
            "non_burnable_violations": 0,
            "already_affected_violations": 0,
            "horizon_monotonic_ok": True,
            "mean_p_burning_now": float(sub["p_burning_now"].mean()),
            "mean_p_affected_now": float(paff.mean()),
            "mean_p_new_affected_30m": float(p30.mean()),
            "mean_p_new_affected_60m": float(p60.mean()),
            "mean_uncertainty_30m": float(sub["uncertainty_30m"].mean()),
            "mean_uncertainty_60m": float(sub["uncertainty_60m"].mean()),
        }
    return per_ckpt_checks


def run_blind_evaluation(
    *,
    output_dir: Optional[Path] = None,
    scenarios: Sequence[str] = BLIND_SCENARIOS,
    checkpoints: Sequence[int] = CHECKPOINT_STEPS,
    forecast_model_id: str = "hybrid_probabilistic",
) -> Dict[str, Any]:
    """Run offline causal evaluation on BLIND01 and BLIND02 and export all 6 artifacts."""
    out_dir = Path(output_dir) if output_dir is not None else DEFAULT_BLIND_OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    tracemalloc.start()
    t_total_start = time.perf_counter()

    archive_sha256 = verify_archive_sha256(BLACKOUT_ARCHIVE_PATH)
    terrain_raw = load_blackout_table("core_reference/terrain.csv")
    thermal_raw = load_blackout_table("thermal_packets.csv")
    weather_raw = load_blackout_table("weather_packets.csv")
    resources_raw = load_blackout_table("core_reference/resources.csv")
    hist_raw = load_blackout_table("core_reference/historical_transitions.csv")
    ckpt_table = load_blackout_table("checkpoints.csv")
    cal_truth = load_calibration_truth_only()

    # Verify calibration_truth contains ONLY CAL01 (blind isolation guard)
    truth_scenarios = set(cal_truth["scenario_id"].astype(str).unique())
    if truth_scenarios != {CALIBRATION_SCENARIO}:
        raise RuntimeError(f"Unexpected scenario(s) in calibration_truth: {truth_scenarios}")

    terrain = build_cleaned_terrain_grid(terrain_raw)
    processor = TemporalObservationProcessor(thermal_raw, weather_raw)
    hist_model = fit_historical_transition_model(hist_raw)
    engine = ProbabilisticForecastEngine(processor, terrain, historical_model=hist_model)

    # Calibrate reliability & hybrid model strictly on CAL01
    cal01_thermal_norm = processor.thermal_df[processor.thermal_df["scenario_id"] == CALIBRATION_SCENARIO]
    rel_model = calibrate_sources_cal01_only(cal01_thermal_norm, cal_truth)
    hybrid_model = _fit_cal01_hybrid_model(engine, terrain, cal_truth, rel_model, checkpoints=checkpoints)

    base_units = load_blackout_units(resources_raw)
    sorted_ckpts = tuple(sorted(int(c) for c in checkpoints))

    validation_summary: Dict[str, Any] = {}
    runtime_metrics: Dict[str, Any] = {}
    output_files: Dict[str, str] = {}

    for scenario_id in scenarios:
        if scenario_id not in BLIND_SCENARIOS:
            raise ValueError(f"Scenario {scenario_id!r} is not a blind scenario")

        # Verify official checkpoints match checkpoints.csv
        official_ckpts = tuple(
            sorted(
                int(x)
                for x in ckpt_table[ckpt_table["scenario_id"] == scenario_id]["cutoff_step"].tolist()
            )
        )
        if official_ckpts != sorted_ckpts:
            raise ValueError(f"{scenario_id} checkpoints {sorted_ckpts} != official {official_ckpts}")

        t_scen_start = time.perf_counter()
        forecast_dfs: List[pd.DataFrame] = []
        containment_by_ckpt: Dict[str, Any] = {}
        ckpt_timings: Dict[str, float] = {}
        prev_recon: Optional[ReconstructedState] = None

        for T in sorted_ckpts:
            t_ckpt_start = time.perf_counter()
            snap = processor.get_snapshot(scenario_id, T)
            snap.assert_zero_leakage()

            f_res = engine.forecast_checkpoint(
                scenario_id,
                T,
                model_id=forecast_model_id,
                reliability=rel_model,
                hybrid_model=hybrid_model,
                prev_recon_state=prev_recon,
            )
            f_res.validate_invariants(terrain)
            prev_recon = f_res.reconstructed_state
            forecast_dfs.append(f_res.to_dataframe())

            f_persist = engine.forecast_checkpoint(
                scenario_id,
                T,
                model_id="persistence",
                reliability=rel_model,
                prev_recon_state=prev_recon,
            )
            ens_tuple = _build_robust_ensemble_grids(
                engine,
                scenario_id,
                T,
                f_res.reconstructed_state,
                f_res,
                f_persist,
                f_res.weather_field,
                terrain,
                rel_model,
            )

            strat_outputs: Dict[str, Any] = {}
            for strat in CONTAINMENT_STRATEGIES:
                units = [u.copy() for u in base_units]
                suppressed = np.zeros((GRID_ROWS, GRID_COLS), dtype=bool)
                plan = allocate_units_for_checkpoint(
                    strategy=strat,
                    units=units,
                    recon=f_res.reconstructed_state,
                    forecast=f_res,
                    terrain=terrain,
                    weather_now=f_res.weather_field,
                    already_suppressed=suppressed,
                    ensemble_mean_std=ens_tuple,
                )
                # Verify resource & non-burnable constraints
                assigned_cells = [
                    (d.target_row, d.target_col)
                    for d in plan.decisions
                    if d.target_row is not None
                ]
                if len(assigned_cells) != len(set(assigned_cells)):
                    raise RuntimeError(f"Duplicate allocation detected in {scenario_id} T={T} {strat}")
                for r_t, c_t in assigned_cells:
                    if terrain.non_burnable_mask[r_t, c_t]:
                        raise RuntimeError(f"Non-burnable target ({r_t},{c_t}) in {scenario_id} T={T}")

                strat_outputs[strat] = {
                    "expected_prevented_spread_total": plan.expected_prevented_spread_total,
                    "actual_outcome": None,
                    "actual_outcome_note": "blind_ground_truth_unavailable_by_design",
                    "decision_stability": plan.decision_stability,
                    "cooldown_violations": plan.cooldown_violations,
                    "allocation_conflicts": plan.allocation_conflicts,
                    "allocations": [
                        {
                            "unit_id": d.unit_id,
                            "target_row": d.target_row,
                            "target_col": d.target_col,
                            "utility": d.utility,
                            "expected_prevented_spread": d.expected_prevented_spread,
                            "uncertainty_penalty": d.uncertainty_penalty,
                            "travel_steps": d.travel_steps,
                            "reason": d.reason,
                        }
                        for d in plan.decisions
                    ],
                }

            ckpt_timings[str(T)] = round(time.perf_counter() - t_ckpt_start, 4)
            containment_by_ckpt[str(T)] = {
                "cutoff_step": T,
                "causal_thermal_packets": int(len(snap.thermal_packets)),
                "causal_weather_packets": int(len(snap.weather_packets)),
                "weather_method": f_res.weather_field.method,
                "strategies": strat_outputs,
            }

        full_df = pd.concat(forecast_dfs, ignore_index=True)
        ckpt_validation = _validate_forecast_dataframe(full_df, scenario_id, sorted_ckpts, terrain)

        csv_path = out_dir / f"{scenario_id}_forecasts.csv"
        full_df.to_csv(csv_path, index=False)
        output_files[f"{scenario_id}_forecasts.csv"] = _sha256_file(csv_path)

        cont_path = out_dir / f"{scenario_id}_containment.json"
        cont_payload = {
            "scenario_id": scenario_id,
            "checkpoints": list(sorted_ckpts),
            "forecast_model_id": forecast_model_id,
            "units_count": len(base_units),
            "actual_outcome_available": False,
            "per_checkpoint": containment_by_ckpt,
        }
        cont_path.write_text(json.dumps(cont_payload, indent=2), encoding="utf-8")
        output_files[f"{scenario_id}_containment.json"] = _sha256_file(cont_path)

        validation_summary[scenario_id] = ckpt_validation
        runtime_metrics[scenario_id] = {
            "scenario_wall_seconds": round(time.perf_counter() - t_scen_start, 4),
            "per_checkpoint_seconds": ckpt_timings,
        }

    current_mem, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    total_wall = round(time.perf_counter() - t_total_start, 4)

    # Hash all archive members for full provenance manifest
    member_hashes: Dict[str, str] = {}
    with zipfile.ZipFile(BLACKOUT_ARCHIVE_PATH, "r") as zf:
        for name in sorted(zf.namelist()):
            member_hashes[name] = _sha256_bytes(zf.read(name))

    val_report = {
        "status": "PASSED",
        "offline_execution": True,
        "blind_isolation_verified": True,
        "calibration_truth_scenarios": sorted(truth_scenarios),
        "scenarios_evaluated": list(scenarios),
        "checkpoints": list(sorted_ckpts),
        "forecast_model_id": forecast_model_id,
        "containment_strategies": list(CONTAINMENT_STRATEGIES),
        "runtime_seconds_total": total_wall,
        "peak_traced_memory_mb": round(peak_mem / (1024.0 * 1024.0), 2),
        "per_scenario_runtime": runtime_metrics,
        "forecast_validation": validation_summary,
    }
    val_path = out_dir / "blind_validation_report.json"
    val_path.write_text(json.dumps(val_report, indent=2), encoding="utf-8")
    output_files["blind_validation_report.json"] = _sha256_file(val_path)

    manifest = {
        "pipeline": "FIRELINE AI - THE BLACKOUT Phase 5 Blind Evaluation",
        "archive_path": str(BLACKOUT_ARCHIVE_PATH),
        "archive_sha256": archive_sha256,
        "archive_member_sha256": member_hashes,
        "environment": {
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "pandas_version": pd.__version__,
            "platform": platform.platform(),
        },
        "chosen_methods": {
            "state_reconstruction": "reliability_weighted_fusion (calibrated on CAL01 only)",
            "forecast_model": forecast_model_id,
            "hybrid_train_checkpoints_cal01": list(hybrid_model.train_checkpoints),
            "containment_strategies": list(CONTAINMENT_STRATEGIES),
        },
        "execution_settings": {
            "scenarios": list(scenarios),
            "checkpoints": list(sorted_ckpts),
            "offline": True,
            "grid_shape": [GRID_ROWS, GRID_COLS],
            "units_count": len(base_units),
        },
        "output_files_sha256": output_files,
    }
    manifest_path = out_dir / "blind_run_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return {
        "output_dir": str(out_dir),
        "validation_report": val_report,
        "manifest": manifest,
    }
