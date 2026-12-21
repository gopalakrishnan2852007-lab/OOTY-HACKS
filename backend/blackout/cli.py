"""Single reproducible offline CLI entry point for THE BLACKOUT mission.

Usage:
    python -m backend.blackout.cli --archive scratch/blackout_dataset/PS1_THE_BLACKOUT_Wind_Shift_Datasets.zip --output-dir reports/blackout_offline_run
"""

from __future__ import annotations

import argparse
import ctypes
import ctypes.wintypes
import hashlib
import json
import logging
import platform
import subprocess
import sys
import time
import tracemalloc
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from backend.blackout.blind_evaluator import (
    _fit_cal01_hybrid_model,
    _sha256_bytes,
    _sha256_file,
    _validate_forecast_dataframe,
)
from backend.blackout.containment_optimizer import (
    CONTAINMENT_STRATEGIES,
    _build_robust_ensemble_grids,
    allocate_units_for_checkpoint,
    load_blackout_units,
    step_units_one_timestep,
)
from backend.blackout.forecast_engine import (
    FORECAST_MODELS,
    ProbabilisticForecastEngine,
    _score_forecast_arrays,
    _truth_grids_at_checkpoint,
)
from backend.blackout.reliability import calibrate_sources_cal01_only
from backend.blackout.schemas import (
    BLACKOUT_ARCHIVE_PATH,
    BLACKOUT_ARCHIVE_SHA256,
    BLIND_SCENARIOS,
    CALIBRATION_SCENARIO,
    CELL_SIZE_M,
    CHECKPOINT_STEPS,
    GRID_COLS,
    GRID_ROWS,
    SCENARIO_IDS,
    TIMESTEP_MINUTES,
    load_blackout_table,
    load_calibration_truth_only,
    verify_archive_sha256,
)
from backend.blackout.state_reconstructor import ReconstructedState
from backend.blackout.temporal_processor import TemporalObservationProcessor
from backend.blackout.terrain_adapter import CleanedTerrainGrid, build_cleaned_terrain_grid
from backend.blackout.transition_model import fit_historical_transition_model


LOGGER = logging.getLogger("blackout.cli")

REQUIRED_ARCHIVE_MEMBERS: Tuple[str, ...] = (
    "calibration_truth.csv",
    "checkpoints.csv",
    "core_reference/historical_transitions.csv",
    "core_reference/resources.csv",
    "core_reference/terrain.csv",
    "core_reference/weather.csv",
    "scenario_catalog.csv",
    "sensor_sources.csv",
    "thermal_packets.csv",
    "weather_packets.csv",
)


def _get_peak_working_set_mb() -> Optional[float]:
    """Return OS process peak working set in MB on Windows, or None if unavailable."""
    try:
        if sys.platform != "win32":
            return None

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.wintypes.DWORD),
                ("PageFaultCount", ctypes.wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        fn = getattr(ctypes.windll.kernel32, "K32GetProcessMemoryInfo", None)
        if fn is None:
            fn = ctypes.windll.psapi.GetProcessMemoryInfo
        ok = fn(handle, ctypes.byref(counters), counters.cb)
        if ok:
            return round(counters.PeakWorkingSetSize / (1024.0 * 1024.0), 2)
    except Exception:
        return None
    return None


def _get_git_commit() -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip()
    except Exception:
        pass
    return "unknown"


def _validate_archive_and_metadata(
    archive_path: Path,
    scenarios: Sequence[str],
    checkpoints: Sequence[int],
    allow_unpinned_archive: bool,
) -> Tuple[str, Dict[str, str], pd.DataFrame, pd.DataFrame]:
    if not archive_path.exists() or not archive_path.is_file():
        raise FileNotFoundError(f"Archive not found: {archive_path}")

    if allow_unpinned_archive:
        archive_sha256 = hashlib.sha256(archive_path.read_bytes()).hexdigest().upper()
    else:
        archive_sha256 = verify_archive_sha256(archive_path, BLACKOUT_ARCHIVE_SHA256)

    member_hashes: Dict[str, str] = {}
    with zipfile.ZipFile(archive_path, "r") as zf:
        names = set(zf.namelist())
        missing = [m for m in REQUIRED_ARCHIVE_MEMBERS if m not in names]
        if missing:
            raise ValueError(f"Archive missing required CSV member(s): {missing}")
        for m in sorted(names):
            member_hashes[m] = _sha256_bytes(zf.read(m))

    catalog_df = load_blackout_table("scenario_catalog.csv", archive_path=archive_path)
    ckpt_df = load_blackout_table("checkpoints.csv", archive_path=archive_path)

    for col in ("scenario_id", "split"):
        if col not in catalog_df.columns:
            raise ValueError(f"scenario_catalog.csv missing column: {col}")
    for col in ("scenario_id", "cutoff_step"):
        if col not in ckpt_df.columns:
            raise ValueError(f"checkpoints.csv missing column: {col}")

    catalog_scens = set(catalog_df["scenario_id"].astype(str))
    expected_ckpts = tuple(sorted(int(c) for c in checkpoints))
    for sc in scenarios:
        if sc not in catalog_scens:
            raise ValueError(f"Scenario {sc!r} missing from scenario_catalog.csv")
        sc_ckpts = tuple(
            sorted(int(x) for x in ckpt_df[ckpt_df["scenario_id"].astype(str) == sc]["cutoff_step"].tolist())
        )
        if sc_ckpts != expected_ckpts:
            raise ValueError(
                f"Invalid checkpoint configuration for {sc}: expected {expected_ckpts}, got {sc_ckpts}"
            )

    return archive_sha256, member_hashes, catalog_df, ckpt_df


def run_offline_pipeline(
    *,
    archive_path: Path = BLACKOUT_ARCHIVE_PATH,
    output_dir: Path = Path("reports") / "blackout_offline_run",
    scenarios: Sequence[str] = SCENARIO_IDS,
    checkpoints: Sequence[int] = CHECKPOINT_STEPS,
    forecast_model_id: str = "hybrid_probabilistic",
    seed: int = 42,
    allow_unpinned_archive: bool = False,
) -> Dict[str, Any]:
    """Execute the complete offline BLACKOUT pipeline chronologically and deterministically."""
    if forecast_model_id not in FORECAST_MODELS:
        raise ValueError(f"Unsupported forecast model: {forecast_model_id!r}")

    np.random.seed(int(seed))
    tracemalloc.start()
    t_start = time.perf_counter()

    archive_path = Path(archive_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sorted_ckpts = tuple(sorted(int(c) for c in checkpoints))
    if sorted_ckpts != CHECKPOINT_STEPS:
        raise ValueError(f"Checkpoints must match official mission contract {CHECKPOINT_STEPS}, got {sorted_ckpts}")

    LOGGER.info("Validating archive %s", archive_path)
    archive_sha256, member_hashes, catalog_df, _ = _validate_archive_and_metadata(
        archive_path, scenarios, sorted_ckpts, allow_unpinned_archive
    )

    terrain_raw = load_blackout_table("core_reference/terrain.csv", archive_path=archive_path)
    thermal_raw = load_blackout_table("thermal_packets.csv", archive_path=archive_path)
    weather_raw = load_blackout_table("weather_packets.csv", archive_path=archive_path)
    resources_raw = load_blackout_table("core_reference/resources.csv", archive_path=archive_path)
    hist_raw = load_blackout_table("core_reference/historical_transitions.csv", archive_path=archive_path)
    cal_truth = load_calibration_truth_only(archive_path=archive_path)

    terrain: CleanedTerrainGrid = build_cleaned_terrain_grid(terrain_raw)
    processor = TemporalObservationProcessor(thermal_raw, weather_raw)
    hist_model = fit_historical_transition_model(hist_raw)
    engine = ProbabilisticForecastEngine(processor, terrain, historical_model=hist_model)
    base_units = load_blackout_units(resources_raw)
    if len(base_units) != 6:
        raise ValueError(f"Expected exactly 6 firefighting units, got {len(base_units)}")

    cal01_thermal_norm = processor.thermal_df[processor.thermal_df["scenario_id"] == CALIBRATION_SCENARIO]

    # Fit CAL01-only reliability & hybrid model for BLIND scenarios (never uses blind data)
    rel_full_cal01 = calibrate_sources_cal01_only(cal01_thermal_norm, cal_truth)
    hybrid_full_cal01 = (
        _fit_cal01_hybrid_model(engine, terrain, cal_truth, rel_full_cal01, checkpoints=sorted_ckpts)
        if forecast_model_id == "hybrid_probabilistic"
        else None
    )

    output_files: Dict[str, str] = {}
    runtime_by_scenario: Dict[str, Any] = {}
    forecast_validation: Dict[str, Any] = {}
    cal01_eval_metrics: Dict[str, Any] = {}
    output_gen_seconds = 0.0

    for scenario_id in scenarios:
        t_scen = time.perf_counter()
        is_cal = scenario_id == CALIBRATION_SCENARIO
        if not is_cal and scenario_id not in BLIND_SCENARIOS:
            raise ValueError(f"Unsupported scenario_id: {scenario_id!r}")

        forecast_dfs: List[pd.DataFrame] = []
        containment_by_ckpt: Dict[str, Any] = {}
        ckpt_timings: Dict[str, float] = {}
        prev_recon: Optional[ReconstructedState] = None

        # For CAL01 rolling-origin causal training (< T)
        cal_hist_X: List[np.ndarray] = []
        cal_hist_y30: List[np.ndarray] = []
        cal_hist_y60: List[np.ndarray] = []
        cal_hist_masks: List[np.ndarray] = []
        cal_hist_ckpts: List[int] = []
        cal_feat_names: Optional[Tuple[str, ...]] = None

        for T in sorted_ckpts:
            t_ckpt = time.perf_counter()
            snap = processor.get_snapshot(scenario_id, T)
            snap.assert_zero_leakage()

            if is_cal:
                past_ckpts = tuple(c for c in sorted_ckpts if c < T)
                rel_T = (
                    calibrate_sources_cal01_only(cal01_thermal_norm, cal_truth, train_cutoffs=past_ckpts)
                    if past_ckpts
                    else None
                )
                from backend.blackout.forecast_engine import _extract_hybrid_feature_matrix, _fit_hybrid_model
                hybrid_T = (
                    _fit_hybrid_model(
                        cal_hist_X,
                        cal_hist_y30,
                        cal_hist_y60,
                        cal_hist_masks,
                        cal_feat_names or (),
                        tuple(cal_hist_ckpts),
                    )
                    if (past_ckpts and forecast_model_id == "hybrid_probabilistic")
                    else None
                )
            else:
                rel_T = rel_full_cal01
                hybrid_T = hybrid_full_cal01

            f_res = engine.forecast_checkpoint(
                scenario_id,
                T,
                model_id=forecast_model_id,
                reliability=rel_T,
                hybrid_model=hybrid_T,
                prev_recon_state=prev_recon,
            )
            f_res.validate_invariants(terrain)
            prev_recon = f_res.reconstructed_state
            forecast_dfs.append(f_res.to_dataframe())

            f_persist = engine.forecast_checkpoint(
                scenario_id,
                T,
                model_id="persistence",
                reliability=rel_T,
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
                rel_T,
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
                strat_outputs[strat] = {
                    "expected_prevented_spread_total": plan.expected_prevented_spread_total,
                    "actual_outcome": None,
                    "actual_outcome_note": (
                        "scored_separately_in_CAL01_evaluation_metrics"
                        if is_cal
                        else "blind_ground_truth_unavailable_by_design"
                    ),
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

            if is_cal:
                truth_T = _truth_grids_at_checkpoint(cal_truth, T)
                burn_flat = terrain.burnable_mask.ravel()
                obs_flat = f_res.reconstructed_state.observation_count.ravel()
                cal01_eval_metrics[str(T)] = {
                    "30m": _score_forecast_arrays(
                        truth_T["new_affected_3"],
                        f_res.p_new_affected_30m.ravel(),
                        burnable_flat=burn_flat,
                        obs_count_flat=obs_flat,
                        affected_now_true_flat=truth_T["affected_now"],
                    ),
                    "60m": _score_forecast_arrays(
                        truth_T["new_affected_6"],
                        f_res.p_new_affected_60m.ravel(),
                        burnable_flat=burn_flat,
                        obs_count_flat=obs_flat,
                        affected_now_true_flat=truth_T["affected_now"],
                    ),
                }
                if forecast_model_id == "hybrid_probabilistic":
                    f_phys = engine.forecast_checkpoint(
                        scenario_id, T, model_id="physics_spread", reliability=rel_T
                    )
                    X_T, f_names = _extract_hybrid_feature_matrix(
                        f_res.reconstructed_state,
                        f_res.weather_field,
                        terrain,
                        f_phys.p_new_affected_30m,
                        f_phys.p_new_affected_60m,
                    )
                    cal_feat_names = f_names
                    cal_hist_X.append(X_T)
                    cal_hist_y30.append(truth_T["new_affected_3"])
                    cal_hist_y60.append(truth_T["new_affected_6"])
                    cal_hist_masks.append(burn_flat & (f_res.reconstructed_state.p_affected.ravel() < 0.95))
                    cal_hist_ckpts.append(T)

            ckpt_timings[str(T)] = round(time.perf_counter() - t_ckpt, 4)
            containment_by_ckpt[str(T)] = {
                "cutoff_step": T,
                "causal_thermal_packets": int(len(snap.thermal_packets)),
                "causal_weather_packets": int(len(snap.weather_packets)),
                "weather_method": f_res.weather_field.method,
                "strategies": strat_outputs,
            }

        t_out = time.perf_counter()
        full_df = pd.concat(forecast_dfs, ignore_index=True)
        forecast_validation[scenario_id] = _validate_forecast_dataframe(
            full_df, scenario_id, sorted_ckpts, terrain
        )
        csv_path = out_dir / f"{scenario_id}_forecasts.csv"
        full_df.to_csv(csv_path, index=False)
        output_files[csv_path.name] = _sha256_file(csv_path)

        cont_path = out_dir / f"{scenario_id}_containment.json"
        cont_path.write_text(
            json.dumps(
                {
                    "scenario_id": scenario_id,
                    "checkpoints": list(sorted_ckpts),
                    "forecast_model_id": forecast_model_id,
                    "units_count": len(base_units),
                    "actual_outcome_available": False if not is_cal else True,
                    "per_checkpoint": containment_by_ckpt,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        output_files[cont_path.name] = _sha256_file(cont_path)
        output_gen_seconds += time.perf_counter() - t_out

        runtime_by_scenario[scenario_id] = {
            "scenario_wall_seconds": round(time.perf_counter() - t_scen, 4),
            "per_checkpoint_seconds": ckpt_timings,
        }

    if cal01_eval_metrics:
        cal_m_path = out_dir / "CAL01_evaluation_metrics.json"
        cal_m_path.write_text(json.dumps(cal01_eval_metrics, indent=2), encoding="utf-8")
        output_files[cal_m_path.name] = _sha256_file(cal_m_path)

    _, peak_traced_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    total_wall = round(time.perf_counter() - t_start, 4)
    peak_ws_mb = _get_peak_working_set_mb()

    report = {
        "status": "PASSED",
        "offline_execution": True,
        "mission_contract": {
            "grid": [GRID_ROWS, GRID_COLS],
            "cell_size_m": CELL_SIZE_M,
            "timestep_minutes": TIMESTEP_MINUTES,
            "checkpoints": list(sorted_ckpts),
            "units_count": len(base_units),
            "strict_packet_causality": True,
            "blind_truth_isolated": True,
        },
        "total_runtime_seconds": total_wall,
        "output_generation_seconds": round(output_gen_seconds, 4),
        "peak_traced_memory_mb": round(peak_traced_bytes / (1024.0 * 1024.0), 2),
        "peak_process_working_set_mb": peak_ws_mb,
        "per_scenario_runtime": runtime_by_scenario,
        "forecast_validation": forecast_validation,
    }
    report_path = out_dir / "offline_pipeline_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    output_files[report_path.name] = _sha256_file(report_path)

    manifest = {
        "pipeline": "FIRELINE AI - THE BLACKOUT Phase 6 Offline Pipeline",
        "git_commit": _get_git_commit(),
        "seed": int(seed),
        "archive_path": str(archive_path),
        "archive_sha256": archive_sha256,
        "archive_member_sha256": member_hashes,
        "environment": {
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "pandas_version": pd.__version__,
            "platform": platform.platform(),
        },
        "chosen_methods": {
            "state_reconstruction": "reliability_weighted_fusion (CAL01-only calibration)",
            "forecast_model": forecast_model_id,
            "containment_strategies": list(CONTAINMENT_STRATEGIES),
        },
        "execution_settings": {
            "scenarios": list(scenarios),
            "checkpoints": list(sorted_ckpts),
            "offline": True,
            "allow_unpinned_archive": bool(allow_unpinned_archive),
        },
        "per_scenario_runtime": runtime_by_scenario,
        "output_files_sha256": output_files,
    }
    manifest_path = out_dir / "run_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return {"report": report, "manifest": manifest, "output_dir": str(out_dir)}


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(
        prog="python -m backend.blackout.cli",
        description="Run the complete offline FIRELINE AI — THE BLACKOUT pipeline.",
    )
    parser.add_argument(
        "--archive",
        type=Path,
        default=BLACKOUT_ARCHIVE_PATH,
        help="Path to the official BLACKOUT ZIP dataset archive.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("reports") / "blackout_offline_run",
        help="Directory where forecast CSVs, containment JSONs, and manifest are written.",
    )
    parser.add_argument(
        "--forecast-model",
        type=str,
        default="hybrid_probabilistic",
        choices=list(FORECAST_MODELS),
        help="Forecast model identifier.",
    )
    parser.add_argument(
        "--scenarios",
        nargs="+",
        default=list(SCENARIO_IDS),
        help="Scenarios to execute (default: CAL01 BLIND01 BLIND02).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic random seed.",
    )
    parser.add_argument(
        "--allow-unpinned-archive",
        action="store_true",
        help="Skip pinned official SHA-256 check (for validated synthetic test archives only).",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        res = run_offline_pipeline(
            archive_path=args.archive,
            output_dir=args.output_dir,
            scenarios=args.scenarios,
            forecast_model_id=args.forecast_model,
            seed=args.seed,
            allow_unpinned_archive=args.allow_unpinned_archive,
        )
        rep = res["report"]
        LOGGER.info(
            "Pipeline PASSED in %.2fs (peak_traced=%.2f MB, peak_ws=%s MB) -> %s",
            rep["total_runtime_seconds"],
            rep["peak_traced_memory_mb"],
            rep["peak_process_working_set_mb"],
            res["output_dir"],
        )
        return 0
    except Exception as exc:
        LOGGER.error("Pipeline FAILED: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
