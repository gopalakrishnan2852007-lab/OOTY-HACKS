"""Thread-safe background simulation manager wrapping FireSimulator & MultiAgentCoordinator.

Strictly reuses existing implementations without modifying their algorithms.
Never fabricates metrics, never shares mutable state between concurrent jobs,
and never exposes local filesystem paths or stack traces.
"""

from __future__ import annotations

import threading
import time
import uuid
from collections import OrderedDict, deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

import numpy as np

from backend.api.services import (
    APPROVED_DATA_ROOT,
    DEFAULT_MODELS_DIR,
    SafeAPIError,
    _resolve_within,
    get_ml_sidecar,
)
from backend.api.ws_events import (
    build_initial_state_event,
    build_step_events_from_trajectory,
    make_error_event,
)
from backend.data.adapter import StandardizedEnvironment
from backend.simulation.config import FireState, SpreadModelConfig
from backend.simulation.fire_simulator import FireSimulator
from backend.simulation.multi_agent import FirefightingUnit, MultiAgentCoordinator


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class SimulationJob:
    """Isolated runtime record for a single simulation request."""

    simulation_id: str
    status: str  # queued | running | completed | failed | timed_out
    environment_ref: str
    data_source: str
    strategy: str
    num_steps: int
    seed: int
    timeout_seconds: float
    current_step: int = 0
    created_at_utc: str = field(default_factory=_utc_now_iso)
    started_at_utc: Optional[str] = None
    completed_at_utc: Optional[str] = None
    started_monotonic: Optional[float] = None
    duration_ms: Optional[float] = None
    error: Optional[Dict[str, Any]] = None
    result: Optional[Dict[str, Any]] = None
    initial_event: Optional[Dict[str, Any]] = None
    terminal_event: Optional[Dict[str, Any]] = None
    events: Deque[Dict[str, Any]] = field(default_factory=lambda: deque(maxlen=512))
    events_truncated: bool = False
    next_seq: int = 0
    future: Optional[Future[None]] = field(default=None, repr=False)

    def to_status_dict(self) -> Dict[str, Any]:
        pct = (
            round(100.0 * self.current_step / float(max(1, self.num_steps)), 1)
            if self.num_steps > 0
            else 0.0
        )
        return {
            "simulation_id": self.simulation_id,
            "status": self.status,
            "strategy": self.strategy,
            "environment_ref": self.environment_ref,
            "data_source": self.data_source,
            "current_step": int(self.current_step),
            "total_steps": int(self.num_steps),
            "progress_pct": float(pct),
            "seed": int(self.seed),
            "timeout_seconds": float(self.timeout_seconds),
            "created_at_utc": self.created_at_utc,
            "started_at_utc": self.started_at_utc,
            "completed_at_utc": self.completed_at_utc,
            "duration_ms": self.duration_ms,
            "error": self.error,
        }


class SimulationManager:
    """In-memory, lock-protected background execution pool for simulations."""

    def __init__(
        self,
        *,
        data_root: Path = APPROVED_DATA_ROOT,
        models_dir: Path = DEFAULT_MODELS_DIR,
        max_workers: int = 4,
        max_jobs: int = 128,
        runner_override: Optional[Callable[[SimulationJob, Dict[str, Any]], Dict[str, Any]]] = None,
        ml_sidecar: Optional[Any] = None,
    ) -> None:
        self._data_root = data_root.resolve()
        self._models_dir = models_dir.resolve()
        self._ml_sidecar = ml_sidecar
        self._max_jobs = max(1, int(max_jobs))
        self._lock = threading.Lock()
        self._jobs: "OrderedDict[str, SimulationJob]" = OrderedDict()
        self._executor = ThreadPoolExecutor(max_workers=max(1, int(max_workers)))
        # Optional hook strictly for testing timeout/error handling without altering FireSimulator
        self._runner_override = runner_override

    def submit(
        self,
        *,
        environment_ref: str,
        data_source: str,
        ignition_points: List[Tuple[int, int]],
        initial_contained: List[Tuple[int, int]],
        units_payload: List[Dict[str, Any]],
        strategy: str,
        num_steps: int,
        seed: int,
        timeout_seconds: float,
    ) -> Dict[str, Any]:
        """Validate path upfront, enqueue isolated background simulation, return initial status."""
        env_path = _resolve_within(
            self._data_root, environment_ref, field_name="environment_ref"
        )
        if env_path.suffix.lower() != ".csv":
            raise SafeAPIError(
                status_code=400,
                error_code="UNSUPPORTED_ENVIRONMENT_FORMAT",
                message="environment_ref must point to a CSV environment grid file.",
                details={"environment_ref": environment_ref},
            )

        sim_id = f"sim_{uuid.uuid4().hex[:12]}"
        job = SimulationJob(
            simulation_id=sim_id,
            status="queued",
            environment_ref=environment_ref,
            data_source=data_source,
            strategy=strategy,
            num_steps=int(num_steps),
            seed=int(seed),
            timeout_seconds=float(timeout_seconds),
        )
        spec = {
            "env_path": env_path,
            "ignition_points": [tuple(pt) for pt in ignition_points],
            "initial_contained": [tuple(pt) for pt in initial_contained],
            "units_payload": [dict(u) for u in units_payload],
            "strategy": strategy,
            "num_steps": int(num_steps),
            "seed": int(seed),
            "data_source": data_source,
            "environment_ref": environment_ref,
        }

        with self._lock:
            while len(self._jobs) >= self._max_jobs:
                self._jobs.popitem(last=False)
            self._jobs[sim_id] = job
            job.future = self._executor.submit(self._execute_job, sim_id, spec)
            return job.to_status_dict()

    def _check_timeout_locked(self, job: SimulationJob) -> None:
        if (
            job.status == "running"
            and job.started_monotonic is not None
            and (time.monotonic() - job.started_monotonic) > job.timeout_seconds
        ):
            job.status = "timed_out"
            job.completed_at_utc = _utc_now_iso()
            job.duration_ms = round((time.monotonic() - job.started_monotonic) * 1000.0, 2)
            job.error = {
                "error_code": "SIMULATION_TIMED_OUT",
                "message": f"Simulation exceeded configured timeout of {job.timeout_seconds}s.",
            }
            if job.terminal_event is None:
                err_ev = make_error_event(
                    simulation_id=job.simulation_id,
                    seq=job.next_seq,
                    timestep=job.current_step,
                    time_minutes=job.current_step * 10,
                    error_code="SIMULATION_TIMED_OUT",
                    message=job.error["message"],
                )
                job.next_seq += 1
                job.terminal_event = err_ev
                self._append_event_locked(job, err_ev)

    @staticmethod
    def _append_event_locked(job: SimulationJob, ev: Dict[str, Any]) -> None:
        if len(job.events) == job.events.maxlen:
            job.events_truncated = True
        job.events.append(ev)

    def get_events_snapshot(
        self,
        simulation_id: str,
        *,
        after_seq: int = -1,
    ) -> Tuple[List[Dict[str, Any]], str, bool]:
        """Return (ordered_events_after_seq, current_job_status, buffer_truncated).

        Always preserves initial_state (seq=0) and terminal_event if already produced.
        """
        with self._lock:
            job = self._jobs.get(simulation_id)
            if job is None:
                raise SafeAPIError(
                    status_code=404,
                    error_code="SIMULATION_NOT_FOUND",
                    message=f"Simulation '{simulation_id}' was not found.",
                    details={"simulation_id": simulation_id},
                )
            self._check_timeout_locked(job)
            collected: List[Dict[str, Any]] = []
            seen_seqs: set[int] = set()
            if job.initial_event is not None and int(job.initial_event["seq"]) > after_seq:
                collected.append(job.initial_event)
                seen_seqs.add(int(job.initial_event["seq"]))
            for ev in job.events:
                s = int(ev["seq"])
                if s > after_seq and s not in seen_seqs:
                    collected.append(ev)
                    seen_seqs.add(s)
            if job.terminal_event is not None:
                ts = int(job.terminal_event["seq"])
                if ts > after_seq and ts not in seen_seqs:
                    collected.append(job.terminal_event)
            collected.sort(key=lambda e: int(e["seq"]))
            return collected, job.status, job.events_truncated

    def get_status(self, simulation_id: str) -> Dict[str, Any]:
        with self._lock:
            job = self._jobs.get(simulation_id)
            if job is None:
                raise SafeAPIError(
                    status_code=404,
                    error_code="SIMULATION_NOT_FOUND",
                    message=f"Simulation '{simulation_id}' was not found.",
                    details={"simulation_id": simulation_id},
                )
            self._check_timeout_locked(job)
            return job.to_status_dict()

    def get_result(self, simulation_id: str) -> Dict[str, Any]:
        with self._lock:
            job = self._jobs.get(simulation_id)
            if job is None:
                raise SafeAPIError(
                    status_code=404,
                    error_code="SIMULATION_NOT_FOUND",
                    message=f"Simulation '{simulation_id}' was not found.",
                    details={"simulation_id": simulation_id},
                )
            self._check_timeout_locked(job)
            if job.status in ("queued", "running"):
                raise SafeAPIError(
                    status_code=409,
                    error_code="SIMULATION_NOT_READY",
                    message=f"Simulation '{simulation_id}' is currently '{job.status}'.",
                    details={"simulation_id": simulation_id, "status": job.status},
                )
            if job.status == "timed_out":
                raise SafeAPIError(
                    status_code=409,
                    error_code="SIMULATION_TIMED_OUT",
                    message=job.error["message"] if job.error else "Simulation timed out.",
                    details={"simulation_id": simulation_id, "status": "timed_out"},
                )
            if job.status == "failed" or job.result is None:
                raise SafeAPIError(
                    status_code=409,
                    error_code=(job.error or {}).get("error_code", "SIMULATION_FAILED"),
                    message=(job.error or {}).get("message", "Simulation failed."),
                    details={"simulation_id": simulation_id, "status": "failed"},
                )
            return job.result

    def _execute_job(self, simulation_id: str, spec: Dict[str, Any]) -> None:
        t0 = time.monotonic()
        with self._lock:
            job = self._jobs.get(simulation_id)
            if job is None:
                return
            job.status = "running"
            job.started_at_utc = _utc_now_iso()
            job.started_monotonic = t0

        try:
            if self._runner_override is not None:
                result_payload = self._runner_override(job, spec)
            else:
                result_payload = self._run_simulation_core(simulation_id, spec)

            elapsed_ms = round((time.monotonic() - t0) * 1000.0, 2)
            with self._lock:
                job = self._jobs.get(simulation_id)
                if job is None or job.status == "timed_out":
                    return
                if (time.monotonic() - t0) > job.timeout_seconds:
                    job.status = "timed_out"
                    job.completed_at_utc = _utc_now_iso()
                    job.duration_ms = elapsed_ms
                    job.error = {
                        "error_code": "SIMULATION_TIMED_OUT",
                        "message": f"Simulation exceeded configured timeout of {job.timeout_seconds}s.",
                    }
                    return
                job.status = "completed"
                job.current_step = job.num_steps
                job.completed_at_utc = _utc_now_iso()
                job.duration_ms = elapsed_ms
                result_payload["metadata"]["duration_ms"] = elapsed_ms
                job.result = result_payload
        except ValueError as exc:
            elapsed_ms = round((time.monotonic() - t0) * 1000.0, 2)
            with self._lock:
                job = self._jobs.get(simulation_id)
                if job is None or job.status == "timed_out":
                    return
                job.status = "failed"
                job.completed_at_utc = _utc_now_iso()
                job.duration_ms = elapsed_ms
                job.error = {
                    "error_code": "SIMULATION_INPUT_ERROR",
                    "message": str(exc),
                }
                err_ev = make_error_event(
                    simulation_id=simulation_id,
                    seq=job.next_seq,
                    timestep=job.current_step,
                    time_minutes=job.current_step * 10,
                    error_code="SIMULATION_INPUT_ERROR",
                    message=str(exc),
                )
                job.next_seq += 1
                job.terminal_event = err_ev
                self._append_event_locked(job, err_ev)
        except Exception as exc:
            elapsed_ms = round((time.monotonic() - t0) * 1000.0, 2)
            with self._lock:
                job = self._jobs.get(simulation_id)
                if job is None or job.status == "timed_out":
                    return
                job.status = "failed"
                job.completed_at_utc = _utc_now_iso()
                job.duration_ms = elapsed_ms
                msg = f"Simulation execution failed ({type(exc).__name__})."
                job.error = {
                    "error_code": "SIMULATION_FAILED",
                    "message": msg,
                }
                err_ev = make_error_event(
                    simulation_id=simulation_id,
                    seq=job.next_seq,
                    timestep=job.current_step,
                    time_minutes=job.current_step * 10,
                    error_code="SIMULATION_FAILED",
                    message=msg,
                )
                job.next_seq += 1
                job.terminal_event = err_ev
                self._append_event_locked(job, err_ev)

    def _run_simulation_core(self, simulation_id: str, spec: Dict[str, Any]) -> Dict[str, Any]:
        env = StandardizedEnvironment.load_csv(
            spec["env_path"],
            source_name=str(spec["environment_ref"]),
            is_synthetic=(spec["data_source"] == "synthetic"),
        )
        if env.elevation_m.shape != (64, 64):
            raise ValueError(
                f"Expected 64x64 environment grid, got {env.elevation_m.shape}"
            )

        sim = FireSimulator(env, SpreadModelConfig())
        initial_state = sim.create_initial_state(
            ignition_points=spec["ignition_points"],
            initial_contained=spec["initial_contained"] or None,
        )
        strategy: str = spec["strategy"]
        num_steps: int = spec["num_steps"]
        seed: int = spec["seed"]
        is_synthetic = spec["data_source"] == "synthetic"

        initial_units_payload: List[Dict[str, Any]] = (
            []
            if strategy == "no_intervention"
            else [
                {
                    "unit_id": str(u["unit_id"]),
                    "row": int(u["row"]),
                    "col": int(u["col"]),
                    "status": "AVAILABLE",
                    "remaining_capacity": int(u["suppression_capacity"]),
                }
                for u in spec["units_payload"]
            ]
        )
        init_ev = build_initial_state_event(
            simulation_id=simulation_id,
            sim=sim,
            initial_state=initial_state,
            initial_units=initial_units_payload,
        )
        with self._lock:
            j = self._jobs.get(simulation_id)
            if j is not None:
                j.initial_event = init_ev
                j.next_seq = 1
                self._append_event_locked(j, init_ev)

        ml_sidecar = self._ml_sidecar if self._ml_sidecar is not None else get_ml_sidecar(self._models_dir)
        ml_st = ml_sidecar.ensure_loaded()
        ml_status_summary = {
            "available": bool(ml_st.available),
            "status": str(ml_st.status),
            "model_id": ml_st.model_id if ml_st.available else None,
            "configured_model_id": ml_st.model_id,
            "is_synthetic": bool(ml_st.is_synthetic),
            "validated_on_real_wildfires": False,
            "reason": ml_st.reason,
            "error_type": ml_st.error_type,
            "probability_mode": "hybrid_compare" if ml_st.available else "physics_only",
            "p_combined_enabled": False,
        }

        if strategy == "no_intervention":
            sim_res = sim.run(initial_state, num_steps=num_steps, seed=seed)
            final_grid = sim_res.states[-1]
            final_summary = sim_res.step_summaries[-1]
            c_step = next(
                (int(s["timestep"]) for s in sim_res.step_summaries if int(s["burning_cells"]) == 0),
                None,
            )
            step_events = build_step_events_from_trajectory(
                simulation_id=simulation_id,
                sim=sim,
                states=sim_res.states,
                step_logs=None,
                initial_units=[],
                start_seq=1,
                containment_time_step=c_step,
                final_affected_area_ha=float(final_summary["affected_area_ha"]),
                ml_sidecar=ml_sidecar,
            )
            ml_used_in_run = any(
                ev.get("type") == "front_prediction" and bool(ev.get("payload", {}).get("ml_available"))
                for ev in step_events
            )
            with self._lock:
                j = self._jobs.get(simulation_id)
                if j is not None and j.status != "timed_out":
                    for ev in step_events[:-1]:
                        self._append_event_locked(j, ev)
                    j.terminal_event = step_events[-1]
                    self._append_event_locked(j, step_events[-1])
                    j.next_seq = int(step_events[-1]["seq"]) + 1
            return {
                "simulation_id": simulation_id,
                "status": "completed",
                "metadata": {
                    "strategy_requested": "no_intervention",
                    "environment_ref": spec["environment_ref"],
                    "data_source": spec["data_source"],
                    "is_synthetic": is_synthetic,
                    "validated_on_real_wildfires": False,
                    "ml_model_used": ml_used_in_run,
                    "ml_status": ml_status_summary,
                    "metric_classification": "actual_ca_simulation_output_synthetic_approximation",
                    "grid": {
                        "rows": int(env.grid_rows),
                        "cols": int(env.grid_cols),
                        "cell_size_m": float(env.cell_size_m),
                        "timestep_minutes": int(env.timestep_minutes),
                    },
                    "num_steps": num_steps,
                    "seed": seed,
                    "ignition_points": [list(pt) for pt in spec["ignition_points"]],
                    "initial_contained": [list(pt) for pt in spec["initial_contained"]],
                },
                "final_grid_state": final_grid.astype(int).tolist(),
                "final_state_encoding": "0=unburned,1=burning,2=burned,3=contained",
                "affected_area_ha": float(final_summary["affected_area_ha"]),
                "containment_info": {
                    "contained_cells": int(final_summary["contained_cells"]),
                    "total_cells_suppressed": 0,
                    "containment_time_step": (
                        next(
                            (int(s["timestep"]) for s in sim_res.step_summaries if int(s["burning_cells"]) == 0),
                            None,
                        )
                    ),
                    "containment_time_minutes": None,
                    "action_type_counts": {},
                },
                "unit_statistics": [],
                "simulation_metrics": {
                    "final_unburned_cells": int(np.sum(final_grid == int(FireState.UNBURNED))),
                    "final_burning_cells": int(final_summary["burning_cells"]),
                    "final_burned_cells": int(final_summary["burned_cells"]),
                    "final_contained_cells": int(final_summary["contained_cells"]),
                    "final_affected_area_ha": float(final_summary["affected_area_ha"]),
                    "total_travel_distance_cells": 0.0,
                    "total_travel_distance_m": 0.0,
                    "target_reassignments": 0,
                    "zero_action_steps": num_steps,
                    "fallback_steps": 0,
                },
                "step_count_executed": num_steps,
                "heuristic_notes": [
                    "Actual outputs from FireSimulator.run(); no placeholder metrics.",
                    "Underlying spread probabilities are synthetic CA approximations, NOT validated on real wildfires.",
                ],
                "disclaimer": (
                    "Advisory simulation output only. Synthetic parameters are NOT validated "
                    "against real-world wildfires."
                    + (
                        " ML sidecar ran in comparison mode (synthetic-trained)."
                        if ml_used_in_run
                        else f" No ML model was used in this run ({ml_st.reason or 'unavailable'})."
                    )
                ),
            }

        units = [
            FirefightingUnit(
                unit_id=str(u["unit_id"]),
                row=int(u["row"]),
                col=int(u["col"]),
                speed_cells_per_step=float(u["speed_cells_per_step"]),
                suppression_capacity=int(u["suppression_capacity"]),
                cooldown_steps=int(u["cooldown_steps"]),
                operating_range_cells=float(u["operating_range_cells"]),
            )
            for u in spec["units_payload"]
        ]
        coord = MultiAgentCoordinator(sim)
        ma_res = coord.run(
            initial_state,
            units,
            num_steps=num_steps,
            strategy=strategy,
            seed=seed,
        )
        final_grid = ma_res.states[-1]
        summary = ma_res.summary

        step_events = build_step_events_from_trajectory(
            simulation_id=simulation_id,
            sim=sim,
            states=ma_res.states,
            step_logs=ma_res.step_logs,
            initial_units=initial_units_payload,
            start_seq=1,
            containment_time_step=summary["containment_time_step"],
            final_affected_area_ha=float(summary["final_affected_area_ha"]),
            ml_sidecar=ml_sidecar,
        )
        ml_used_in_run = any(
            ev.get("type") == "front_prediction" and bool(ev.get("payload", {}).get("ml_available"))
            for ev in step_events
        )
        with self._lock:
            j = self._jobs.get(simulation_id)
            if j is not None and j.status != "timed_out":
                for ev in step_events[:-1]:
                    self._append_event_locked(j, ev)
                j.terminal_event = step_events[-1]
                self._append_event_locked(j, step_events[-1])
                j.next_seq = int(step_events[-1]["seq"]) + 1

        unit_stats = [
            {
                "unit_id": u.unit_id,
                "final_row": int(u.row),
                "final_col": int(u.col),
                "base_position": list(u.base_position) if u.base_position is not None else None,
                "status": u.status.value,
                "suppression_capacity": int(u.suppression_capacity),
                "remaining_capacity": int(u.remaining_capacity or 0),
                "cells_suppressed": int(u.cells_suppressed),
                "travel_distance_cells": round(float(u.travel_distance_cells), 4),
                "travel_distance_m": round(float(u.travel_distance_m), 2),
                "cooldown_remaining": int(u.cooldown_remaining),
            }
            for u in sorted(ma_res.final_units, key=lambda x: x.unit_id)
        ]

        return {
            "simulation_id": simulation_id,
            "status": "completed",
            "metadata": {
                "strategy_requested": strategy,
                "environment_ref": spec["environment_ref"],
                "data_source": spec["data_source"],
                "is_synthetic": is_synthetic,
                "validated_on_real_wildfires": False,
                "ml_model_used": ml_used_in_run,
                "ml_status": ml_status_summary,
                "metric_classification": "actual_ca_and_multi_agent_simulation_output",
                "grid": {
                    "rows": int(env.grid_rows),
                    "cols": int(env.grid_cols),
                    "cell_size_m": float(env.cell_size_m),
                    "timestep_minutes": int(env.timestep_minutes),
                },
                "num_steps": num_steps,
                "seed": seed,
                "ignition_points": [list(pt) for pt in spec["ignition_points"]],
                "initial_contained": [list(pt) for pt in spec["initial_contained"]],
            },
            "final_grid_state": final_grid.astype(int).tolist(),
            "final_state_encoding": "0=unburned,1=burning,2=burned,3=contained",
            "affected_area_ha": float(summary["final_affected_area_ha"]),
            "containment_info": {
                "contained_cells": int(summary["final_contained_cells"]),
                "total_cells_suppressed": int(summary["total_cells_suppressed"]),
                "containment_time_step": summary["containment_time_step"],
                "containment_time_minutes": summary["containment_time_minutes"],
                "action_type_counts": dict(summary["action_type_counts"]),
            },
            "unit_statistics": unit_stats,
            "simulation_metrics": {
                "final_unburned_cells": int(np.sum(final_grid == int(FireState.UNBURNED))),
                "final_burning_cells": int(summary["final_burning_cells"]),
                "final_burned_cells": int(summary["final_burned_cells"]),
                "final_contained_cells": int(summary["final_contained_cells"]),
                "final_affected_area_ha": float(summary["final_affected_area_ha"]),
                "total_travel_distance_cells": float(summary["total_travel_distance_cells"]),
                "total_travel_distance_m": float(summary["total_travel_distance_m"]),
                "target_reassignments": int(summary["target_reassignments"]),
                "zero_action_steps": int(summary["zero_action_steps"]),
                "fallback_steps": int(summary["fallback_steps"]),
            },
            "step_count_executed": num_steps,
            "heuristic_notes": [
                "Counts, travel distances, and suppression actions are exact outputs of MultiAgentCoordinator.run().",
                "Fire spread probabilities and predictive barrier heuristics are synthetic approximations, NOT validated on real wildfires.",
            ],
            "disclaimer": (
                "Advisory simulation output only. Synthetic parameters are NOT validated "
                "against real-world wildfires."
                + (
                    " ML sidecar ran in comparison mode (synthetic-trained)."
                    if ml_used_in_run
                    else f" No ML model was used in this run ({ml_st.reason or 'unavailable'})."
                )
            ),
        }

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)
