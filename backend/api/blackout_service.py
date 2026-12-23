"""FastAPI service & single-worker background job manager for BLACKOUT Command Center.

Reads validated offline artifacts from reports/blackout_offline_run/ without
fabricating data, and queues re-runs via a single-worker ThreadPoolExecutor.
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from backend.api.services import SafeAPIError
from backend.blackout.cli import run_offline_pipeline
from backend.blackout.containment_optimizer import load_blackout_units
from backend.blackout.forecast_engine import FORECAST_MODELS
from backend.blackout.schemas import (
    BLACKOUT_ARCHIVE_PATH,
    CHECKPOINT_STEPS,
    GRID_COLS,
    GRID_ROWS,
    SCENARIO_IDS,
    load_blackout_table,
)
from backend.blackout.state_reconstructor import HiddenStateReconstructor
from backend.blackout.temporal_processor import TemporalObservationProcessor
from backend.blackout.terrain_adapter import CleanedTerrainGrid, build_cleaned_terrain_grid


DEFAULT_BLACKOUT_OUTPUT_DIR = Path("reports") / "blackout_offline_run"
DEFAULT_BLACKOUT_AUDIT_DIR = Path("reports") / "blackout_audit"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class BlackoutJob:
    job_id: str
    status: str  # queued | running | completed | failed
    forecast_model_id: str
    scenarios: List[str]
    seed: int
    created_at_utc: str = field(default_factory=_utc_now_iso)
    started_at_utc: Optional[str] = None
    completed_at_utc: Optional[str] = None
    duration_seconds: Optional[float] = None
    error: Optional[str] = None
    result_summary: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "job_id": self.job_id,
            "status": self.status,
            "forecast_model_id": self.forecast_model_id,
            "scenarios": list(self.scenarios),
            "seed": self.seed,
            "created_at_utc": self.created_at_utc,
            "started_at_utc": self.started_at_utc,
            "completed_at_utc": self.completed_at_utc,
            "duration_seconds": self.duration_seconds,
            "error": self.error,
            "result_summary": self.result_summary,
        }


class BlackoutService:
    """Serves BLACKOUT offline artifacts and manages single-worker re-runs."""

    def __init__(
        self,
        *,
        output_dir: Optional[Path] = None,
        audit_dir: Optional[Path] = None,
        archive_path: Optional[Path] = None,
        has_active_simulation_fn: Optional[Callable[[], bool]] = None,
        pipeline_runner: Optional[Callable[..., Dict[str, Any]]] = None,
    ) -> None:
        self.output_dir = Path(output_dir) if output_dir is not None else DEFAULT_BLACKOUT_OUTPUT_DIR
        self.audit_dir = Path(audit_dir) if audit_dir is not None else DEFAULT_BLACKOUT_AUDIT_DIR
        self.archive_path = Path(archive_path) if archive_path is not None else BLACKOUT_ARCHIVE_PATH
        self._has_active_sim = has_active_simulation_fn
        self._pipeline_runner = pipeline_runner or run_offline_pipeline
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="blackout_job")
        self._lock = threading.Lock()
        self._jobs: Dict[str, BlackoutJob] = {}
        self._active_job_id: Optional[str] = None
        self._processor: Optional[TemporalObservationProcessor] = None
        self._terrain: Optional[CleanedTerrainGrid] = None
        self._coverage_cache: Dict[tuple[str, int], tuple[int, int, Dict[str, int]]] = {}

    def _get_direct_thermal_coverage(
        self, scenario_id: str, checkpoint_step: int
    ) -> tuple[Optional[int], Optional[int], Optional[Dict[str, int]]]:
        """Return (directly_observed_cells, unobserved_cells, sensor_provenance_counts) or Nones."""
        key = (scenario_id, int(checkpoint_step))
        with self._lock:
            cached = self._coverage_cache.get(key)
        if cached is not None:
            return cached

        if not self.archive_path.exists():
            return None, None, None

        try:
            with self._lock:
                proc = self._processor
                terrain = self._terrain
            if proc is None or terrain is None:
                th_df = load_blackout_table("thermal_packets.csv", archive_path=self.archive_path)
                wx_df = load_blackout_table("weather_packets.csv", archive_path=self.archive_path)
                tr_df = load_blackout_table("core_reference/terrain.csv", archive_path=self.archive_path)
                proc = TemporalObservationProcessor(th_df, wx_df)
                terrain = build_cleaned_terrain_grid(tr_df)
                with self._lock:
                    self._processor = proc
                    self._terrain = terrain

            snap = proc.get_snapshot(scenario_id, int(checkpoint_step))
            snap.assert_zero_leakage()
            valid_th = snap.thermal_packets[snap.thermal_packets["is_valid_thermal"]]
            directly_observed = int(valid_th["cell_id"].nunique())
            unobserved = (GRID_ROWS * GRID_COLS) - directly_observed

            recon = HiddenStateReconstructor(proc, terrain).reconstruct_sequence(
                scenario_id, [int(checkpoint_step)], method="reliability_weighted_fusion"
            )[0]
            vals, counts = np.unique(recon.reconstruction_provenance.astype(str), return_counts=True)
            sensor_prov = {str(k): int(v) for k, v in zip(vals, counts)}

            with self._lock:
                self._coverage_cache[key] = (directly_observed, unobserved, sensor_prov)
            return directly_observed, unobserved, sensor_prov
        except Exception:
            return None, None, None

    def get_summary(self) -> Dict[str, Any]:
        report_path = self.output_dir / "offline_pipeline_report.json"
        manifest_path = self.output_dir / "run_manifest.json"
        cal_metrics_path = self.output_dir / "CAL01_evaluation_metrics.json"
        baseline_eval_path = self.audit_dir / "phase3_cal01_forecast_eval.json"

        cal_baselines = (
            json.loads(baseline_eval_path.read_text(encoding="utf-8"))
            if baseline_eval_path.exists()
            else None
        )

        if not report_path.exists() or not manifest_path.exists():
            return {
                "available": False,
                "output_dir": str(self.output_dir),
                "message": "BLACKOUT offline pipeline artifacts have not been generated yet.",
                "scenarios": list(SCENARIO_IDS),
                "checkpoints": list(CHECKPOINT_STEPS),
                "report": None,
                "manifest": None,
                "cal01_evaluation_metrics": None,
                "cal01_baseline_comparison": cal_baselines,
                "active_job": self._get_active_job_dict(),
            }

        report = json.loads(report_path.read_text(encoding="utf-8"))
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        cal_metrics = (
            json.loads(cal_metrics_path.read_text(encoding="utf-8"))
            if cal_metrics_path.exists()
            else None
        )
        return {
            "available": True,
            "output_dir": str(self.output_dir),
            "scenarios": manifest.get("execution_settings", {}).get("scenarios", list(SCENARIO_IDS)),
            "checkpoints": manifest.get("execution_settings", {}).get("checkpoints", list(CHECKPOINT_STEPS)),
            "report": report,
            "manifest": manifest,
            "cal01_evaluation_metrics": cal_metrics,
            "cal01_baseline_comparison": cal_baselines,
            "active_job": self._get_active_job_dict(),
        }

    def get_scenario_checkpoint(self, scenario_id: str, checkpoint_step: int) -> Dict[str, Any]:
        if scenario_id not in SCENARIO_IDS:
            raise SafeAPIError(
                status_code=400,
                error_code="INVALID_BLACKOUT_SCENARIO",
                message=f"Invalid scenario_id '{scenario_id}'. Expected one of {SCENARIO_IDS}.",
            )
        if checkpoint_step not in CHECKPOINT_STEPS:
            raise SafeAPIError(
                status_code=400,
                error_code="INVALID_BLACKOUT_CHECKPOINT",
                message=f"Invalid checkpoint_step {checkpoint_step}. Expected one of {CHECKPOINT_STEPS}.",
            )

        csv_path = self.output_dir / f"{scenario_id}_forecasts.csv"
        cont_path = self.output_dir / f"{scenario_id}_containment.json"
        if not csv_path.exists() or not cont_path.exists():
            raise SafeAPIError(
                status_code=404,
                error_code="BLACKOUT_ARTIFACTS_MISSING",
                message=f"Artifacts for {scenario_id} are missing in {self.output_dir}.",
            )

        df = pd.read_csv(csv_path)
        sub = df[df["checkpoint_step"] == int(checkpoint_step)].copy()
        expected = GRID_ROWS * GRID_COLS
        if len(sub) != expected:
            raise SafeAPIError(
                status_code=500,
                error_code="BLACKOUT_ARTIFACT_CORRUPT",
                message=f"Expected {expected} forecast rows for {scenario_id} T={checkpoint_step}, found {len(sub)}.",
            )

        sub = sub.sort_values(["row", "col"], kind="mergesort")
        prov_counts_raw = sub["provenance"].astype(str).value_counts().to_dict()
        provenance_counts = {str(k): int(v) for k, v in prov_counts_raw.items()}

        cells: List[Dict[str, Any]] = [
            {
                "row": int(r),
                "col": int(c),
                "p_burning_now": float(pb),
                "p_affected_now": float(pa),
                "p_new_affected_30m": float(p30),
                "p_new_affected_60m": float(p60),
                "uncertainty_30m": float(u30),
                "uncertainty_60m": float(u60),
                "burnable": bool(burn),
                "model_id": str(mid),
                "provenance": str(prov),
            }
            for r, c, pb, pa, p30, p60, u30, u60, burn, mid, prov in zip(
                sub["row"],
                sub["col"],
                sub["p_burning_now"],
                sub["p_affected_now"],
                sub["p_new_affected_30m"],
                sub["p_new_affected_60m"],
                sub["uncertainty_30m"],
                sub["uncertainty_60m"],
                sub["burnable"],
                sub["model_id"],
                sub["provenance"],
            )
        ]

        cont_payload = json.loads(cont_path.read_text(encoding="utf-8"))
        ckpt_cont = cont_payload.get("per_checkpoint", {}).get(str(checkpoint_step))
        if ckpt_cont is None:
            raise SafeAPIError(
                status_code=404,
                error_code="BLACKOUT_CHECKPOINT_MISSING",
                message=f"Containment data missing for {scenario_id} T={checkpoint_step}.",
            )

        # Load exact unit specs from archive if available; otherwise return minimal spec from containment
        units_info: List[Dict[str, Any]] = []
        if self.archive_path.exists():
            try:
                from backend.blackout.schemas import load_blackout_table

                res_df = load_blackout_table("core_reference/resources.csv", archive_path=self.archive_path)
                for u in load_blackout_units(res_df):
                    units_info.append(
                        {
                            "unit_id": u.unit_id,
                            "start_row": u.home_row,
                            "start_col": u.home_col,
                            "speed_m_per_min": u.speed_m_per_min,
                            "speed_cells_per_step": round(u.speed_cells_per_step, 2),
                            "suppression_capacity": u.suppression_capacity,
                            "cooldown_min": u.cooldown_min,
                            "cooldown_steps": u.cooldown_steps,
                        }
                    )
            except Exception:
                units_info = []

        directly_observed_cells, unobserved_cells, sensor_prov_counts = (
            self._get_direct_thermal_coverage(scenario_id, int(checkpoint_step))
        )

        return {
            "scenario_id": scenario_id,
            "checkpoint_step": int(checkpoint_step),
            "grid": {"rows": GRID_ROWS, "cols": GRID_COLS},
            "blind_truth_isolated": scenario_id != "CAL01",
            "actual_outcome_available": False if scenario_id != "CAL01" else True,
            "provenance_counts": provenance_counts,
            "sensor_intelligence": {
                "causal_thermal_packets": ckpt_cont.get("causal_thermal_packets"),
                "causal_weather_packets": ckpt_cont.get("causal_weather_packets"),
                "weather_method": ckpt_cont.get("weather_method"),
                "directly_observed_cells": directly_observed_cells,
                "unobserved_cells": unobserved_cells,
                "sensor_provenance_counts": sensor_prov_counts,
                "mean_uncertainty_30m": float(sub["uncertainty_30m"].mean()),
                "mean_uncertainty_60m": float(sub["uncertainty_60m"].mean()),
            },
            "containment": {
                "forecast_model_id": cont_payload.get("forecast_model_id"),
                "units_count": cont_payload.get("units_count", 6),
                "strategies": ckpt_cont.get("strategies", {}),
            },
            "units": units_info,
            "cells": cells,
        }

    def start_run(
        self,
        *,
        forecast_model_id: str = "hybrid_probabilistic",
        scenarios: Optional[Sequence[str]] = None,
        seed: int = 42,
    ) -> Dict[str, Any]:
        if forecast_model_id not in FORECAST_MODELS:
            raise SafeAPIError(
                status_code=400,
                error_code="INVALID_FORECAST_MODEL",
                message=f"Unsupported forecast_model_id '{forecast_model_id}'. Expected one of {FORECAST_MODELS}.",
            )
        scen_list = list(scenarios) if scenarios else list(SCENARIO_IDS)
        for s in scen_list:
            if s not in SCENARIO_IDS:
                raise SafeAPIError(
                    status_code=400,
                    error_code="INVALID_BLACKOUT_SCENARIO",
                    message=f"Unsupported scenario '{s}'. Expected subset of {SCENARIO_IDS}.",
                )

        if self._has_active_sim is not None and self._has_active_sim():
            raise SafeAPIError(
                status_code=409,
                error_code="SIMULATION_ACTIVE_CONFLICT",
                message="Cannot start heavy BLACKOUT run while a live simulation is active.",
            )

        with self._lock:
            if self._active_job_id is not None:
                active = self._jobs.get(self._active_job_id)
                if active is not None and active.status in ("queued", "running"):
                    raise SafeAPIError(
                        status_code=409,
                        error_code="BLACKOUT_JOB_RUNNING",
                        message=f"BLACKOUT job '{active.job_id}' is already {active.status}.",
                    )

            job_id = f"blackout_{uuid.uuid4().hex[:12]}"
            job = BlackoutJob(
                job_id=job_id,
                status="queued",
                forecast_model_id=forecast_model_id,
                scenarios=scen_list,
                seed=int(seed),
            )
            self._jobs[job_id] = job
            self._active_job_id = job_id

        self._executor.submit(self._run_job, job_id)
        return job.to_dict()

    def _run_job(self, job_id: str) -> None:
        t0 = time.perf_counter()
        with self._lock:
            job = self._jobs[job_id]
            job.status = "running"
            job.started_at_utc = _utc_now_iso()

        try:
            res = self._pipeline_runner(
                archive_path=self.archive_path,
                output_dir=self.output_dir,
                scenarios=tuple(job.scenarios),
                forecast_model_id=job.forecast_model_id,
                seed=job.seed,
            )
            rep = res.get("report", {})
            with self._lock:
                job.status = "completed"
                job.completed_at_utc = _utc_now_iso()
                job.duration_seconds = round(time.perf_counter() - t0, 3)
                job.result_summary = {
                    "status": rep.get("status", "PASSED"),
                    "total_runtime_seconds": rep.get("total_runtime_seconds"),
                    "peak_traced_memory_mb": rep.get("peak_traced_memory_mb"),
                    "output_dir": res.get("output_dir"),
                }
                if self._active_job_id == job_id:
                    self._active_job_id = None
        except Exception as exc:
            with self._lock:
                job.status = "failed"
                job.completed_at_utc = _utc_now_iso()
                job.duration_seconds = round(time.perf_counter() - t0, 3)
                job.error = str(exc)
                if self._active_job_id == job_id:
                    self._active_job_id = None

    def get_job_status(self, job_id: str) -> Dict[str, Any]:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise SafeAPIError(
                    status_code=404,
                    error_code="BLACKOUT_JOB_NOT_FOUND",
                    message=f"BLACKOUT job '{job_id}' was not found.",
                )
            return job.to_dict()

    def _get_active_job_dict(self) -> Optional[Dict[str, Any]]:
        with self._lock:
            if self._active_job_id is None:
                return None
            j = self._jobs.get(self._active_job_id)
            return j.to_dict() if j is not None else None
