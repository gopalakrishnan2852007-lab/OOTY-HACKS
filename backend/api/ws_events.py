"""Contract-compliant WebSocket event builder for FIRELINE AI simulations.

Builds events STRICTLY from actual FireSimulator and MultiAgentCoordinator outputs:
    - initial_state
    - grid_delta (sparse changed-cell tuples only)
    - front_prediction (top-K physics-based probabilities from actual grid state)
    - unit_move (actual position changes)
    - unit_status (actual status transitions)
    - simulation_completed
    - simulation_error

Zero modifications to FireSimulator or MultiAgentCoordinator algorithms.
Zero fabricated intermediate states or ML predictions.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from backend.simulation.config import FireState
from backend.simulation.fire_simulator import FireSimulator


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def make_ws_envelope(
    *,
    event_type: str,
    simulation_id: str,
    seq: int,
    timestep: int,
    time_minutes: int,
    payload: Dict[str, Any],
) -> Dict[str, Any]:
    """Build a contract-compliant WebSocket event envelope."""
    return {
        "type": event_type,
        "simulation_id": simulation_id,
        "seq": int(seq),
        "timestep": int(timestep),
        "time_minutes": int(time_minutes),
        "timestamp_utc": _utc_now_iso(),
        "payload": payload,
    }


def make_error_event(
    *,
    simulation_id: str,
    seq: int,
    timestep: int,
    time_minutes: int,
    error_code: str,
    message: str,
    recoverable: bool = False,
) -> Dict[str, Any]:
    return make_ws_envelope(
        event_type="simulation_error",
        simulation_id=simulation_id,
        seq=seq,
        timestep=timestep,
        time_minutes=time_minutes,
        payload={
            "error_code": error_code,
            "message": message,
            "recoverable": bool(recoverable),
        },
    )


def _sparse_delta_tuples(prev_state: np.ndarray, next_state: np.ndarray) -> List[List[int]]:
    """Return [[row, col, prev_state, new_state], ...] strictly for changed cells."""
    changed = np.argwhere(next_state != prev_state)
    return [
        [int(r), int(c), int(prev_state[r, c]), int(next_state[r, c])]
        for r, c in changed
    ]


def _top_k_front_predictions(
    sim: FireSimulator,
    state: np.ndarray,
    *,
    top_k: int = 25,
    ml_sidecar: Optional[Any] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Compute independent p_physics and optional p_ml (never blends or fabricates ML).

    Returns ``(cells_list, probability_meta)``.
    """
    p_ml_grid: Optional[np.ndarray] = None
    ml_meta: Dict[str, Any] = {
        "probability_mode": "physics_only",
        "model_id": None,
        "ml_available": False,
        "ml_status": "not_configured",
        "ml_reason": None,
        "cells_scored_ml": 0,
    }
    if ml_sidecar is not None:
        try:
            hybrid = ml_sidecar.predict(sim, state)
            p_grid = hybrid.p_physics
            p_ml_grid = hybrid.p_ml
            st = hybrid.ml_status
            ml_meta = {
                "probability_mode": hybrid.probability_mode,
                "model_id": st.model_id if hybrid.available else None,
                "ml_available": bool(hybrid.available),
                "ml_status": st.status,
                "ml_reason": st.reason,
                "cells_scored_ml": int(hybrid.cells_scored_ml),
            }
        except Exception as exc:
            p_grid = sim.compute_ignition_probabilities(state)
            p_ml_grid = None
            ml_meta = {
                "probability_mode": "physics_only",
                "model_id": None,
                "ml_available": False,
                "ml_status": "unavailable",
                "ml_reason": f"ml_sidecar_error:{type(exc).__name__}",
                "cells_scored_ml": 0,
            }
    else:
        p_grid = sim.compute_ignition_probabilities(state)

    unburned_burnable = (state == int(FireState.UNBURNED)) & (sim.env.fuel_type != 0)
    mask = unburned_burnable & (p_grid > 0.0)
    if p_ml_grid is not None:
        mask = mask | (unburned_burnable & (p_ml_grid > 0.0))
    pts = np.argwhere(mask)
    if len(pts) == 0:
        return [], ml_meta
    scored = sorted(
        ((float(p_grid[r, c]), int(r), int(c)) for r, c in pts),
        key=lambda item: (-item[0], item[1], item[2]),
    )[:top_k]
    return [
        {
            "row": r,
            "col": c,
            "p_physics": round(prob, 4),
            "p_ml": round(float(p_ml_grid[r, c]), 4) if p_ml_grid is not None else None,
            "p_combined": None,
        }
        for prob, r, c in scored
    ], ml_meta


def build_initial_state_event(
    *,
    simulation_id: str,
    sim: FireSimulator,
    initial_state: np.ndarray,
    initial_units: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    burning_pts = np.argwhere(initial_state == int(FireState.BURNING))
    contained_pts = np.argwhere(initial_state == int(FireState.CONTAINED))
    nb_count = int(np.sum(sim.env.fuel_type == 0))
    return make_ws_envelope(
        event_type="initial_state",
        simulation_id=simulation_id,
        seq=0,
        timestep=0,
        time_minutes=0,
        payload={
            "rows": int(sim.rows),
            "cols": int(sim.cols),
            "cell_size_m": float(sim.cell_size_m),
            "encoding": "0=unburned,1=burning,2=burned,3=contained",
            "burning_cells": [[int(r), int(c)] for r, c in burning_pts],
            "contained_cells": [[int(r), int(c)] for r, c in contained_pts],
            "non_burnable_cells_count": nb_count,
            "units": [dict(u) for u in initial_units],
        },
    )


def build_step_events_from_trajectory(
    *,
    simulation_id: str,
    sim: FireSimulator,
    states: np.ndarray,
    step_logs: Optional[Sequence[Dict[str, Any]]],
    initial_units: Sequence[Dict[str, Any]],
    start_seq: int = 1,
    containment_time_step: Optional[int] = None,
    final_affected_area_ha: float = 0.0,
    top_k_front: int = 25,
    ml_sidecar: Optional[Any] = None,
) -> List[Dict[str, Any]]:
    """Build ordered contract events strictly from actual simulator states & step_logs."""
    events: List[Dict[str, Any]] = []
    seq = start_seq
    num_steps = int(states.shape[0] - 1)
    cell_area_ha = (float(sim.cell_size_m) * float(sim.cell_size_m)) / 10_000.0
    dt_min = int(sim.env.timestep_minutes)

    prev_units: Dict[str, Dict[str, Any]] = {
        str(u["unit_id"]): {
            "row": int(u["row"]),
            "col": int(u["col"]),
            "status": str(u.get("status", "AVAILABLE")),
        }
        for u in initial_units
    }

    for t in range(num_steps):
        prev_s = states[t]
        next_s = states[t + 1]
        timestep = t + 1
        time_minutes = timestep * dt_min

        # 1. Sparse grid delta (actual changed cells only)
        changes = _sparse_delta_tuples(prev_s, next_s)
        burning_cnt = int(np.sum(next_s == int(FireState.BURNING)))
        burned_cnt = int(np.sum(next_s == int(FireState.BURNED)))
        contained_cnt = int(np.sum(next_s == int(FireState.CONTAINED)))
        affected_ha = round((burning_cnt + burned_cnt) * cell_area_ha, 2)
        events.append(
            make_ws_envelope(
                event_type="grid_delta",
                simulation_id=simulation_id,
                seq=seq,
                timestep=timestep,
                time_minutes=time_minutes,
                payload={
                    "changes": changes,
                    "change_tuple_schema": ["row", "col", "prev_state", "new_state"],
                    "summary": {
                        "burning": burning_cnt,
                        "burned": burned_cnt,
                        "contained": contained_cnt,
                        "affected_area_ha": affected_ha,
                    },
                },
            )
        )
        seq += 1

        # 2. Fire-front prediction (independent p_physics and optional p_ml; never blends)
        front_cells, ml_meta = _top_k_front_predictions(
            sim, next_s, top_k=top_k_front, ml_sidecar=ml_sidecar
        )
        events.append(
            make_ws_envelope(
                event_type="front_prediction",
                simulation_id=simulation_id,
                seq=seq,
                timestep=timestep,
                time_minutes=time_minutes,
                payload={
                    "probability_mode": ml_meta["probability_mode"],
                    "model_id": ml_meta["model_id"],
                    "ml_available": ml_meta["ml_available"],
                    "ml_status": ml_meta["ml_status"],
                    "ml_reason": ml_meta["ml_reason"],
                    "cells_scored_ml": ml_meta["cells_scored_ml"],
                    "is_synthetic": True,
                    "top_k": top_k_front,
                    "cells": front_cells,
                },
            )
        )
        seq += 1

        # 3. Actual unit movements & status transitions (only when multi-agent step_logs exist)
        if step_logs is not None and t < len(step_logs):
            unit_snaps = step_logs[t].get("units", [])
            moves: List[Dict[str, Any]] = []
            status_changes: List[Dict[str, Any]] = []

            for snap in unit_snaps:
                uid = str(snap["unit_id"])
                new_r = int(snap["row"])
                new_c = int(snap["col"])
                new_status = str(snap["status"])
                prev = prev_units.get(uid, {"row": new_r, "col": new_c, "status": new_status})
                step_dist = float(snap.get("step_distance_cells", 0.0))
                if (prev["row"], prev["col"]) != (new_r, new_c) or step_dist > 0.0:
                    moves.append(
                        {
                            "unit_id": uid,
                            "from": [prev["row"], prev["col"]],
                            "to": [new_r, new_c],
                            "step_dist_cells": round(step_dist, 4),
                            "assigned_target": snap.get("assigned_target"),
                            "assigned_role": snap.get("assigned_role"),
                            "assigned_reason": snap.get("assigned_reason"),
                        }
                    )
                if prev["status"] != new_status:
                    status_changes.append(
                        {
                            "unit_id": uid,
                            "prev_status": prev["status"],
                            "new_status": new_status,
                            "remaining_capacity": int(snap.get("remaining_capacity") or 0),
                            "cooldown_remaining": int(snap.get("cooldown_remaining") or 0),
                        }
                    )
                prev_units[uid] = {"row": new_r, "col": new_c, "status": new_status}

            if moves:
                events.append(
                    make_ws_envelope(
                        event_type="unit_move",
                        simulation_id=simulation_id,
                        seq=seq,
                        timestep=timestep,
                        time_minutes=time_minutes,
                        payload={"moves": moves},
                    )
                )
                seq += 1

            if status_changes:
                events.append(
                    make_ws_envelope(
                        event_type="unit_status",
                        simulation_id=simulation_id,
                        seq=seq,
                        timestep=timestep,
                        time_minutes=time_minutes,
                        payload={"changes": status_changes},
                    )
                )
                seq += 1

    # 4. Terminal completion event
    events.append(
        make_ws_envelope(
            event_type="simulation_completed",
            simulation_id=simulation_id,
            seq=seq,
            timestep=num_steps,
            time_minutes=num_steps * dt_min,
            payload={
                "summary_ref": f"/simulation/{simulation_id}/result",
                "containment_time_step": containment_time_step,
                "final_affected_area_ha": round(float(final_affected_area_ha), 2),
                "total_events_emitted": seq + 1,
            },
        )
    )
    return events
