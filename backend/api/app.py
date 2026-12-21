"""FastAPI application for FIRELINE AI.

Implemented endpoints:
    - GET  /health
    - GET  /capabilities
    - POST /analyze
    - POST /simulate
    - GET  /simulation/{id}/status
    - GET  /simulation/{id}/result
    - WS   /ws/simulation/{id}
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.api.schemas import (
    AnalyzeRequest,
    AnalyzeResponse,
    CapabilitiesResponse,
    ComponentStatus,
    ErrorResponse,
    HealthResponse,
    SimulationAcceptedResponse,
    SimulationRequest,
    SimulationResultResponse,
    SimulationStatusResponse,
)
from backend.api.simulation_manager import SimulationManager
from backend.api.ws_events import make_error_event
from backend.api.services import (
    APPROVED_DATA_ROOT,
    APPROVED_MAPPING_ROOT,
    AVAILABLE_STRATEGIES,
    DEFAULT_MODELS_DIR,
    SUPPORTED_INPUT_FORMATS,
    SafeAPIError,
    check_intelligence_availability,
    check_ml_availability,
    check_simulator_availability,
    run_intelligence_analysis,
)
from backend.simulation.config import CELL_SIZE_M, GRID_COLS, GRID_ROWS, TIMESTEP_MINUTES


def _get_allowed_origins() -> List[str]:
    raw = os.environ.get("FIRELINE_CORS_ORIGINS", "").strip()
    if raw:
        return [origin.strip() for origin in raw.split(",") if origin.strip()]
    return [
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ]


def create_app(
    *,
    data_root: Optional[Path] = None,
    mapping_root: Optional[Path] = None,
    models_dir: Optional[Path] = None,
    simulation_manager: Optional[SimulationManager] = None,
) -> FastAPI:
    """Create and configure the FIRELINE AI FastAPI application."""
    eff_data_root = (data_root or APPROVED_DATA_ROOT).resolve()
    eff_mapping_root = (mapping_root or APPROVED_MAPPING_ROOT).resolve()
    eff_models_dir = (models_dir or DEFAULT_MODELS_DIR).resolve()
    sim_mgr = simulation_manager or SimulationManager(data_root=eff_data_root)

    api = FastAPI(
        title="FIRELINE AI API",
        version="0.3.0",
        description=(
            "Backend API exposing service health, capabilities, autonomous dataset "
            "analysis, background wildfire + multi-agent simulation execution, "
            "and WebSocket trajectory replay streaming."
        ),
    )

    api.add_middleware(
        CORSMiddleware,
        allow_origins=_get_allowed_origins(),
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Accept", "Content-Type"],
    )

    @api.exception_handler(SafeAPIError)
    async def _safe_api_error_handler(_: Request, exc: SafeAPIError) -> JSONResponse:
        body = ErrorResponse(
            error_code=exc.error_code,
            message=exc.message,
            details=exc.details,
        )
        return JSONResponse(status_code=exc.status_code, content=body.model_dump())

    @api.exception_handler(RequestValidationError)
    async def _validation_error_handler(_: Request, exc: RequestValidationError) -> JSONResponse:
        safe_errors = [
            {
                "loc": [str(part) for part in err.get("loc", ())],
                "msg": str(err.get("msg", "Invalid value")),
                "type": str(err.get("type", "value_error")),
            }
            for err in exc.errors()
        ]
        body = ErrorResponse(
            error_code="VALIDATION_ERROR",
            message="Request payload failed validation.",
            details={"errors": safe_errors},
        )
        return JSONResponse(status_code=422, content=body.model_dump())

    @api.exception_handler(Exception)
    async def _unexpected_error_handler(_: Request, __: Exception) -> JSONResponse:
        body = ErrorResponse(
            error_code="INTERNAL_ERROR",
            message="An unexpected server error occurred.",
        )
        return JSONResponse(status_code=500, content=body.model_dump())

    @api.get("/health", response_model=HealthResponse, tags=["system"])
    def get_health() -> HealthResponse:
        sim_status = check_simulator_availability()
        ml_status = check_ml_availability(models_dir=eff_models_dir)
        intel_status = check_intelligence_availability()
        overall = "ok" if (sim_status["available"] and intel_status["available"]) else "degraded"
        return HealthResponse(
            status=overall,
            simulator=ComponentStatus(**sim_status),
            ml_model=ComponentStatus(**ml_status),
            intelligence=ComponentStatus(**intel_status),
            validated_on_real_wildfires=False,
        )

    @api.get("/capabilities", response_model=CapabilitiesResponse, tags=["system"])
    def get_capabilities() -> CapabilitiesResponse:
        ml_status = check_ml_availability(models_dir=eff_models_dir)
        return CapabilitiesResponse(
            grid={
                "rows": GRID_ROWS,
                "cols": GRID_COLS,
                "cell_size_m": CELL_SIZE_M,
                "timestep_minutes": TIMESTEP_MINUTES,
            },
            supported_input_formats=SUPPORTED_INPUT_FORMATS,
            implemented_endpoints=[
                {"method": "GET", "path": "/health", "purpose": "Service, simulator, intelligence, and ML artifact health"},
                {"method": "GET", "path": "/capabilities", "purpose": "Supported formats, implemented vs planned endpoints, and limitations"},
                {"method": "POST", "path": "/analyze", "purpose": "Run autonomous dataset intelligence orchestrator (no ML training)"},
                {"method": "POST", "path": "/simulate", "purpose": "Start isolated background FireSimulator / MultiAgentCoordinator job"},
                {"method": "GET", "path": "/simulation/{id}/status", "purpose": "Poll actual execution status and step progress"},
                {"method": "GET", "path": "/simulation/{id}/result", "purpose": "Retrieve actual final grid state, metrics, containment, and unit stats"},
                {"method": "WS", "path": "/ws/simulation/{id}", "purpose": "Stream real initial_state, sparse grid_delta, front_prediction, unit_move, unit_status, and completion/error events"},
            ],
            planned_endpoints=[
                {"method": "POST", "path": "/predict", "purpose": "Optional ML sidecar inference endpoint (planned — not yet implemented)"},
            ],
            available_simulation_strategies=["no_intervention", *AVAILABLE_STRATEGIES],
            ml_status=ml_status,
            limitations=[
                "Synthetic environment and training data are NOT validated against real-world wildfires.",
                "Advisory decision-support platform only; does not execute physical firefighting actions.",
                "POST /analyze and POST /simulate accept relative references inside the approved data directory only.",
                "Supervised ML training is disabled inside POST /analyze; ML inference is NOT wired into POST /simulate or WebSocket streaming yet.",
                "WebSocket replays events from a bounded per-job buffer (512 events) derived from actual FireSimulator/MultiAgentCoordinator outputs.",
            ],
        )

    @api.post(
        "/analyze",
        response_model=AnalyzeResponse,
        responses={400: {"model": ErrorResponse}, 404: {"model": ErrorResponse}, 422: {"model": ErrorResponse}},
        tags=["intelligence"],
    )
    def post_analyze(payload: AnalyzeRequest) -> AnalyzeResponse:
        result = run_intelligence_analysis(
            dataset_ref=payload.dataset_ref,
            data_source=payload.data_source,
            schema_mapping_ref=payload.schema_mapping_ref,
            available_teams=payload.available_teams,
            data_root=eff_data_root,
            mapping_root=eff_mapping_root,
        )
        return AnalyzeResponse(**result)

    @api.post(
        "/simulate",
        status_code=202,
        response_model=SimulationAcceptedResponse,
        responses={400: {"model": ErrorResponse}, 404: {"model": ErrorResponse}, 422: {"model": ErrorResponse}},
        tags=["simulation"],
    )
    def post_simulate(payload: SimulationRequest) -> SimulationAcceptedResponse:
        status_info = sim_mgr.submit(
            environment_ref=payload.environment_ref,
            data_source=payload.data_source,
            ignition_points=[(pt[0], pt[1]) for pt in payload.ignition_points],
            initial_contained=[(pt[0], pt[1]) for pt in payload.initial_contained],
            units_payload=[u.model_dump() for u in payload.units],
            strategy=payload.strategy,
            num_steps=payload.num_steps,
            seed=payload.seed,
            timeout_seconds=payload.timeout_seconds,
        )
        sid = status_info["simulation_id"]
        return SimulationAcceptedResponse(
            **status_info,
            status_url=f"/simulation/{sid}/status",
            result_url=f"/simulation/{sid}/result",
        )

    @api.get(
        "/simulation/{simulation_id}/status",
        response_model=SimulationStatusResponse,
        responses={404: {"model": ErrorResponse}},
        tags=["simulation"],
    )
    def get_simulation_status(simulation_id: str) -> SimulationStatusResponse:
        return SimulationStatusResponse(**sim_mgr.get_status(simulation_id))

    @api.get(
        "/simulation/{simulation_id}/result",
        response_model=SimulationResultResponse,
        responses={404: {"model": ErrorResponse}, 409: {"model": ErrorResponse}},
        tags=["simulation"],
    )
    def get_simulation_result(simulation_id: str) -> SimulationResultResponse:
        return SimulationResultResponse(**sim_mgr.get_result(simulation_id))

    @api.websocket("/ws/simulation/{simulation_id}")
    async def ws_simulation_stream(websocket: WebSocket, simulation_id: str) -> None:
        """Stream ordered, contract-compliant events for queued, running, or completed jobs."""
        await websocket.accept()
        last_seq = -1
        try:
            while True:
                try:
                    new_events, job_status, _truncated = sim_mgr.get_events_snapshot(
                        simulation_id, after_seq=last_seq
                    )
                except SafeAPIError as exc:
                    err_ev = make_error_event(
                        simulation_id=simulation_id,
                        seq=0,
                        timestep=0,
                        time_minutes=0,
                        error_code=exc.error_code,
                        message=exc.message,
                        recoverable=False,
                    )
                    await websocket.send_json(err_ev)
                    await websocket.close(code=4404, reason=exc.error_code)
                    return

                for ev in new_events:
                    await websocket.send_json(ev)
                    last_seq = int(ev["seq"])

                if job_status in ("completed", "failed", "timed_out"):
                    # Emit terminal error defensively if no terminal event was found
                    if not new_events and last_seq < 0 and job_status != "completed":
                        err_ev = make_error_event(
                            simulation_id=simulation_id,
                            seq=0,
                            timestep=0,
                            time_minutes=0,
                            error_code="SIMULATION_FAILED",
                            message=f"Simulation ended with status '{job_status}'.",
                            recoverable=False,
                        )
                        await websocket.send_json(err_ev)
                    await websocket.close(code=1000, reason=f"simulation_{job_status}")
                    return

                await asyncio.sleep(0.02)
        except WebSocketDisconnect:
            return
        except Exception:
            try:
                await websocket.close(code=1011, reason="stream_error")
            except Exception:
                pass
            return

    return api


app = create_app()
