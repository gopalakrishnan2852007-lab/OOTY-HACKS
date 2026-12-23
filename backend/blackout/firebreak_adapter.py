"""BLACKOUT-to-Firebreak adapter, physical feasibility validator, and counterfactual runner.

Bridges BLACKOUT probabilistic reconstructions/forecasts (`ReconstructedState`,
`ForecastResult`, `CleanedTerrainGrid`, `WeatherFieldState`) to the existing
`plan_contiguous_firebreak` planner (`backend.simulation.multi_agent`) without
modifying `FireSimulator` or Phase 1-6 production behaviour.
"""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from backend.blackout.forecast_engine import ForecastResult
from backend.blackout.schemas import (
    CALIBRATION_SCENARIO,
    CELL_SIZE_M,
    GRID_COLS,
    GRID_ROWS,
    load_blackout_table,
    load_calibration_truth_only,
)
from backend.blackout.state_reconstructor import ReconstructedState
from backend.blackout.temporal_processor import TemporalObservationProcessor
from backend.blackout.terrain_adapter import CleanedTerrainGrid, build_cleaned_terrain_grid
from backend.blackout.weather_field import WeatherFieldState
from backend.data.adapter import StandardizedEnvironment
from backend.simulation.config import ContainmentAction, FireState, FuelType
from backend.simulation.fire_simulator import FireSimulator
from backend.simulation.multi_agent import _check_4_connected, plan_contiguous_firebreak

LAND_COVER_TO_FUEL_TYPE: Dict[str, int] = {
    "rock": int(FuelType.NON_BURNABLE),
    "grass": int(FuelType.GRASSLAND),
    "shrub": int(FuelType.SHRUBLAND),
    "forest": int(FuelType.FOREST),
}


@dataclass
class FirebreakProposal:
    """Validated (or explicitly rejected) firebreak proposal from BLACKOUT inputs."""

    reliable: bool
    reason: str
    barrier_cells: List[Tuple[int, int]]
    is_4_connected: bool
    has_diagonal_gaps: bool
    direction_source: str
    anchor_cell: Optional[Tuple[int, int]]
    feasible: bool
    feasibility_reason: str
    unit_assignments: List[Tuple[str, Tuple[int, int], float]] = field(default_factory=list)
    estimated_completion_steps: float = 0.0
    required_capacity: int = 0
    available_capacity: int = 0
    mean_forecast_risk: float = 0.0
    mean_uncertainty: float = 0.0


def build_fire_simulator_from_blackout(
    terrain: CleanedTerrainGrid,
    weather_now: WeatherFieldState,
    *,
    source_name: str = "blackout_adapter",
) -> FireSimulator:
    """Construct a read-only FireSimulator from CleanedTerrainGrid + WeatherFieldState."""
    fuel_type = np.zeros((GRID_ROWS, GRID_COLS), dtype=np.int32)
    for r in range(GRID_ROWS):
        for c in range(GRID_COLS):
            if terrain.non_burnable_mask[r, c]:
                fuel_type[r, c] = int(FuelType.NON_BURNABLE)
            else:
                lc = str(terrain.land_cover[r, c]).strip().lower()
                fuel_type[r, c] = LAND_COVER_TO_FUEL_TYPE.get(lc, int(FuelType.SHRUBLAND))

    veg_density = np.where(
        terrain.burnable_mask,
        np.clip(np.nan_to_num(terrain.fuel_density, nan=0.5), 0.0, 1.0),
        0.0,
    )
    fuel_moisture = np.where(
        terrain.burnable_mask,
        np.clip(np.nan_to_num(terrain.fuel_moisture, nan=0.2), 0.0, 1.0),
        0.0,
    )
    slope_deg = np.clip(np.nan_to_num(terrain.slope_deg, nan=0.0), 0.0, 90.0)
    temp_c = np.nan_to_num(weather_now.temp_c, nan=28.0)
    humidity_pct = np.clip(np.nan_to_num(weather_now.humidity_pct, nan=30.0), 0.0, 100.0)
    wind_speed_ms = np.clip(np.nan_to_num(weather_now.wind_speed_ms, nan=0.0), 0.0, 60.0)
    wind_dir_deg = np.mod(np.nan_to_num(weather_now.wind_from_deg, nan=0.0), 360.0)

    env = StandardizedEnvironment(
        elevation_m=np.nan_to_num(terrain.elevation_m, nan=0.0),
        slope_deg=slope_deg,
        vegetation_density=veg_density,
        fuel_type=fuel_type,
        fuel_moisture=fuel_moisture,
        temperature_c=temp_c,
        humidity_pct=humidity_pct,
        wind_speed_ms=wind_speed_ms,
        wind_direction_deg=wind_dir_deg,
        source_name=source_name,
        is_synthetic=False,
        grid_rows=GRID_ROWS,
        grid_cols=GRID_COLS,
        cell_size_m=CELL_SIZE_M,
    )
    return FireSimulator(env)


def reconstructed_to_fire_state(
    recon: ReconstructedState,
    terrain: CleanedTerrainGrid,
    suppressed_mask: Optional[np.ndarray] = None,
    *,
    burning_threshold: float = 0.30,
    affected_threshold: float = 0.50,
) -> np.ndarray:
    """Convert BLACKOUT ReconstructedState + suppressed_mask to discrete FireState grid."""
    state = np.full((GRID_ROWS, GRID_COLS), int(FireState.UNBURNED), dtype=np.int8)
    burnable = terrain.burnable_mask
    burned_mask = (
        burnable
        & (recon.p_affected >= affected_threshold)
        & (recon.p_burning < burning_threshold)
    )
    burning_mask = burnable & (recon.p_burning >= burning_threshold)
    state[burned_mask] = int(FireState.BURNED)
    state[burning_mask] = int(FireState.BURNING)
    if suppressed_mask is not None:
        state[suppressed_mask] = int(FireState.CONTAINED)
    return state


def validate_firebreak_feasibility(
    *,
    raw_plan: Dict[str, Any],
    units: Sequence[Any],
    terrain: CleanedTerrainGrid,
    forecast: ForecastResult,
    suppressed_mask: np.ndarray,
    max_horizon_steps: float = 6.0,
    max_mean_uncertainty: float = 0.75,
    min_mean_risk: float = 0.02,
) -> FirebreakProposal:
    """Validate physical, operational, and connectivity feasibility of a proposed firebreak.

    Rejects and reports infeasible proposals rather than silently modifying them.
    """
    reliable = bool(raw_plan.get("reliable", False))
    reason = str(raw_plan.get("reason", "unknown"))
    barrier_cells: List[Tuple[int, int]] = [
        (int(pt[0]), int(pt[1])) for pt in raw_plan.get("barrier_cells", [])
    ]
    is_4_conn = bool(raw_plan.get("is_4_connected", False))
    has_diag_gaps = bool(raw_plan.get("has_diagonal_gaps", True))
    dir_source = str(raw_plan.get("direction_source", "none"))
    anchor_raw = raw_plan.get("anchor_cell")
    anchor_cell = (int(anchor_raw[0]), int(anchor_raw[1])) if anchor_raw is not None else None

    def _reject(feas_reason: str, avail_cap: int = 0) -> FirebreakProposal:
        return FirebreakProposal(
            reliable=reliable,
            reason=reason,
            barrier_cells=barrier_cells,
            is_4_connected=is_4_conn,
            has_diagonal_gaps=has_diag_gaps,
            direction_source=dir_source,
            anchor_cell=anchor_cell,
            feasible=False,
            feasibility_reason=feas_reason,
            required_capacity=len(barrier_cells),
            available_capacity=avail_cap,
        )

    if not reliable or not barrier_cells:
        return _reject(f"planner_unreliable:{reason}")

    # 1. Grid boundaries & 2. Burnable terrain & 3. Not already suppressed
    for r, c in barrier_cells:
        if not (0 <= r < GRID_ROWS and 0 <= c < GRID_COLS):
            return _reject(f"out_of_bounds_cell:{(r, c)}")
        if not terrain.burnable_mask[r, c]:
            return _reject(f"non_burnable_cell:{(r, c)}")
        if suppressed_mask[r, c]:
            return _reject(f"already_suppressed_cell:{(r, c)}")

    # 4. Firebreak 4-connectivity check (reject disconnected or gapped proposals)
    if not _check_4_connected(barrier_cells):
        return _reject("firebreak_not_4_connected")

    # 5. Forecast risk & uncertainty preservation check
    risk_vals = [
        float(forecast.p_new_affected_30m[r, c] + 0.65 * forecast.p_new_affected_60m[r, c])
        for r, c in barrier_cells
    ]
    unc_vals = [float(forecast.uncertainty_30m[r, c]) for r, c in barrier_cells]
    mean_risk = float(np.mean(risk_vals))
    mean_unc = float(np.mean(unc_vals))
    if mean_risk < min_mean_risk:
        return _reject(f"insufficient_forecast_risk:{mean_risk:.4f}")
    if mean_unc > max_mean_uncertainty:
        return _reject(f"excessive_forecast_uncertainty:{mean_unc:.4f}")

    # 6. Unit starting positions, availability, cooldown, speed & remaining capacity
    available_units = []
    for u in units:
        if not (0 <= int(u.row) < GRID_ROWS and 0 <= int(u.col) < GRID_COLS):
            return _reject(f"unit_out_of_bounds:{u.unit_id}")
        if float(u.speed_cells_per_step) <= 0.0:
            return _reject(f"invalid_unit_speed:{u.unit_id}")
        if int(u.cooldown_remaining) == 0 and int(u.remaining_capacity) > 0 and u.is_available_for_assignment():
            available_units.append(u)

    if not available_units:
        return _reject("no_available_units_with_capacity_and_zero_cooldown", avail_cap=0)

    avail_cap = sum(int(u.remaining_capacity) for u in available_units)
    if avail_cap < len(barrier_cells):
        return _reject(
            f"insufficient_remaining_capacity:{avail_cap}<{len(barrier_cells)}",
            avail_cap=avail_cap,
        )

    # 7. Reachability: assign each barrier cell to nearest unit with remaining budget
    rem_cap = {u.unit_id: int(u.remaining_capacity) for u in available_units}
    assignments: List[Tuple[str, Tuple[int, int], float]] = []
    max_t_steps = 0.0
    for r, c in barrier_cells:
        best_u = None
        best_t = float("inf")
        for u in available_units:
            if rem_cap[u.unit_id] <= 0:
                continue
            dist = math.hypot(r - u.row, c - u.col)
            t_steps = max(0.0, (dist - float(u.operating_range_cells)) / max(float(u.speed_cells_per_step), 1e-6))
            if t_steps < best_t:
                best_t = t_steps
                best_u = u
        if best_u is None or best_t > max_horizon_steps:
            return _reject(
                f"unreachable_barrier_cell:{(r, c)}_min_steps={best_t:.2f}>{max_horizon_steps:.2f}",
                avail_cap=avail_cap,
            )
        rem_cap[best_u.unit_id] -= 1
        assignments.append((best_u.unit_id, (r, c), float(best_t)))
        if best_t > max_t_steps:
            max_t_steps = best_t

    return FirebreakProposal(
        reliable=reliable,
        reason=reason,
        barrier_cells=barrier_cells,
        is_4_connected=True,
        has_diagonal_gaps=False,
        direction_source=dir_source,
        anchor_cell=anchor_cell,
        feasible=True,
        feasibility_reason="feasible",
        unit_assignments=assignments,
        estimated_completion_steps=float(max_t_steps),
        required_capacity=len(barrier_cells),
        available_capacity=avail_cap,
        mean_forecast_risk=mean_risk,
        mean_uncertainty=mean_unc,
    )


@dataclass
class LocalFirebreakBatch:
    """Result of local fire-front component detection and multi-barrier validation."""

    components_detected: int
    accepted_proposals: List[FirebreakProposal]
    rejected_reasons: List[str]
    proposed_barrier_cells: List[Tuple[int, int]]
    accepted_barrier_cells: List[Tuple[int, int]]
    unit_to_barrier_cell: Dict[str, Tuple[int, int]]


def detect_local_fire_front_components(
    *,
    forecast: ForecastResult,
    terrain: CleanedTerrainGrid,
    suppressed_mask: np.ndarray,
    exp_prev: Optional[np.ndarray] = None,
    p_new_30m_thresh: float = 0.20,
    max_uncertainty_30m: float = 0.75,
    use_uncertainty_filter: bool = True,
    min_component_size: int = 3,
) -> List[Dict[str, Any]]:
    """Detect and rank 8-connected local fire-front components from 30m forecast & uncertainty."""
    front_mask = (
        terrain.burnable_mask
        & (~suppressed_mask)
        & (forecast.p_new_affected_30m >= p_new_30m_thresh)
    )
    if use_uncertainty_filter:
        front_mask = front_mask & (forecast.uncertainty_30m <= max_uncertainty_30m)

    if exp_prev is None:
        exp_prev = (
            0.45 * forecast.p_burning_now
            + 1.00 * forecast.p_new_affected_30m
            + 0.65 * forecast.p_new_affected_60m
        )

    visited = np.zeros((GRID_ROWS, GRID_COLS), dtype=bool)
    components: List[Dict[str, Any]] = []
    for r in range(GRID_ROWS):
        for c in range(GRID_COLS):
            if not front_mask[r, c] or visited[r, c]:
                continue
            q: deque[Tuple[int, int]] = deque([(r, c)])
            visited[r, c] = True
            cells: List[Tuple[int, int]] = []
            while q:
                cr, cc = q.popleft()
                cells.append((cr, cc))
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        if dr == 0 and dc == 0:
                            continue
                        nr, nc = cr + dr, cc + dc
                        if 0 <= nr < GRID_ROWS and 0 <= nc < GRID_COLS and front_mask[nr, nc] and not visited[nr, nc]:
                            visited[nr, nc] = True
                            q.append((nr, nc))
            if len(cells) < min_component_size:
                continue
            cells.sort()
            score = 0.0
            for cr, cc in cells:
                ep = float(exp_prev[cr, cc])
                u30 = float(forecast.uncertainty_30m[cr, cc])
                u60 = float(forecast.uncertainty_60m[cr, cc])
                cell_val = ep * (1.0 - 0.35 * u30) - 0.12 * u60 if use_uncertainty_filter else ep
                if cell_val > 0.0:
                    score += cell_val
            components.append(
                {
                    "cells": cells,
                    "size": len(cells),
                    "score": float(score),
                    "centroid": (
                        float(np.mean([p[0] for p in cells])),
                        float(np.mean([p[1] for p in cells])),
                    ),
                }
            )

    components.sort(key=lambda item: (-item["score"], -item["size"], item["cells"][0]))
    return components


def propose_local_firebreaks(
    *,
    units: Sequence[Any],
    recon: ReconstructedState,
    forecast: ForecastResult,
    terrain: CleanedTerrainGrid,
    weather_now: WeatherFieldState,
    suppressed_mask: np.ndarray,
    exp_prev: Optional[np.ndarray] = None,
    lead_cells: float = 2.0,
    half_span: int = 2,
    max_components: int = 3,
    max_horizon_steps: float = 6.0,
    use_uncertainty_filter: bool = True,
) -> LocalFirebreakBatch:
    """Propose up to K=3 independent, non-overlapping, physically feasible local firebreaks."""
    components = detect_local_fire_front_components(
        forecast=forecast,
        terrain=terrain,
        suppressed_mask=suppressed_mask,
        exp_prev=exp_prev,
        use_uncertainty_filter=use_uncertainty_filter,
    )
    if not components:
        return LocalFirebreakBatch(
            components_detected=0,
            accepted_proposals=[],
            rejected_reasons=["no_qualifying_local_fire_front_components"],
            proposed_barrier_cells=[],
            accepted_barrier_cells=[],
            unit_to_barrier_cell={},
        )

    sim = build_fire_simulator_from_blackout(terrain, weather_now)
    # Base planning mask keeps real FireSimulator state untouched; marks suppressed cells as CONTAINED
    base_planning_state = np.full((GRID_ROWS, GRID_COLS), int(FireState.UNBURNED), dtype=np.int8)
    base_planning_state[suppressed_mask] = int(FireState.CONTAINED)

    claimed_cells: Set[Tuple[int, int]] = {
        (int(r), int(c)) for r, c in np.argwhere(suppressed_mask)
    }
    accepted_only_cells: Set[Tuple[int, int]] = set()
    claimed_units: Set[str] = set()

    accepted_proposals: List[FirebreakProposal] = []
    rejected_reasons: List[str] = []
    proposed_barrier_cells: List[Tuple[int, int]] = []
    accepted_barrier_cells: List[Tuple[int, int]] = []
    unit_to_barrier_cell: Dict[str, Tuple[int, int]] = {}

    max_unc = 0.75 if use_uncertainty_filter else 1.0

    for comp_idx, comp in enumerate(components[:max_components]):
        local_state = base_planning_state.copy()
        for r, c in comp["cells"]:
            if int(local_state[r, c]) == int(FireState.UNBURNED):
                local_state[r, c] = int(FireState.BURNING)

        raw_plan = plan_contiguous_firebreak(
            sim,
            local_state,
            {"active_burning_cells": comp["cells"]},
            lead_cells=lead_cells,
            half_span=half_span,
        )
        raw_cells = [(int(pt[0]), int(pt[1])) for pt in raw_plan.get("barrier_cells", [])]
        for pt in raw_cells:
            if pt not in proposed_barrier_cells:
                proposed_barrier_cells.append(pt)

        # Reject overlapping or adjacent duplicate barriers before feasibility check
        overlaps = any(
            (pt in claimed_cells)
            or any(abs(pt[0] - ar) <= 1 and abs(pt[1] - ac) <= 1 for ar, ac in accepted_only_cells)
            for pt in raw_cells
        )
        if raw_cells and overlaps:
            rejected_reasons.append(f"comp_{comp_idx}:overlapping_or_duplicate_barrier")
            continue

        remaining_units = [u for u in units if u.unit_id not in claimed_units]
        proposal = validate_firebreak_feasibility(
            raw_plan=raw_plan,
            units=remaining_units,
            terrain=terrain,
            forecast=forecast,
            suppressed_mask=suppressed_mask,
            max_horizon_steps=max_horizon_steps,
            max_mean_uncertainty=max_unc,
        )
        if not proposal.feasible:
            rejected_reasons.append(f"comp_{comp_idx}:{proposal.feasibility_reason}")
            continue

        accepted_proposals.append(proposal)
        for pt in proposal.barrier_cells:
            claimed_cells.add(pt)
            accepted_only_cells.add(pt)
            accepted_barrier_cells.append(pt)
        for uid, b_cell, _tsteps in proposal.unit_assignments:
            if uid not in unit_to_barrier_cell:
                unit_to_barrier_cell[uid] = b_cell
            claimed_units.add(uid)

    return LocalFirebreakBatch(
        components_detected=len(components),
        accepted_proposals=accepted_proposals,
        rejected_reasons=rejected_reasons,
        proposed_barrier_cells=proposed_barrier_cells,
        accepted_barrier_cells=accepted_barrier_cells,
        unit_to_barrier_cell=unit_to_barrier_cell,
    )


def propose_blackout_firebreak(
    *,
    units: Sequence[Any],
    recon: ReconstructedState,
    forecast: ForecastResult,
    terrain: CleanedTerrainGrid,
    weather_now: WeatherFieldState,
    suppressed_mask: np.ndarray,
    lead_cells: float = 2.0,
    half_span: int = 2,
    max_horizon_steps: float = 6.0,
) -> FirebreakProposal:
    """Propose and validate a 4-connected predictive firebreak using plan_contiguous_firebreak."""
    sim = build_fire_simulator_from_blackout(terrain, weather_now)
    state = reconstructed_to_fire_state(recon, terrain, suppressed_mask)
    burning_pts = np.argwhere(state == int(FireState.BURNING))
    if len(burning_pts) == 0:
        # Fallback to top affected probability cells if no cell crosses burning_threshold
        aff_scores = np.where(terrain.burnable_mask & (~suppressed_mask), recon.p_affected, -1.0)
        top_idx = np.argsort(aff_scores.ravel())[::-1][:12]
        active_cells = [
            (int(i // GRID_COLS), int(i % GRID_COLS))
            for i in top_idx
            if aff_scores.ravel()[i] > 0.15
        ]
    else:
        active_cells = [(int(r), int(c)) for r, c in burning_pts]

    raw_plan = plan_contiguous_firebreak(
        sim,
        state,
        {"active_burning_cells": active_cells},
        lead_cells=lead_cells,
        half_span=half_span,
    )
    return validate_firebreak_feasibility(
        raw_plan=raw_plan,
        units=units,
        terrain=terrain,
        forecast=forecast,
        suppressed_mask=suppressed_mask,
        max_horizon_steps=max_horizon_steps,
    )


def measure_suppressed_connectivity(suppressed_mask: np.ndarray) -> Dict[str, int]:
    """Measure 4-connected components and diagonal gaps on actually suppressed cells."""
    rows, cols = suppressed_mask.shape
    visited = np.zeros((rows, cols), dtype=bool)
    comp_sizes: List[int] = []
    for r in range(rows):
        for c in range(cols):
            if suppressed_mask[r, c] and not visited[r, c]:
                q: deque[Tuple[int, int]] = deque([(r, c)])
                visited[r, c] = True
                sz = 0
                while q:
                    cr, cc = q.popleft()
                    sz += 1
                    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        nr, nc = cr + dr, cc + dc
                        if 0 <= nr < rows and 0 <= nc < cols and suppressed_mask[nr, nc] and not visited[nr, nc]:
                            visited[nr, nc] = True
                            q.append((nr, nc))
                comp_sizes.append(sz)

    # Diagonal gaps: 8-diagonal neighbors both suppressed without either orthogonal bridge cell suppressed
    diag_gaps = 0
    for r in range(rows):
        for c in range(cols):
            if not suppressed_mask[r, c]:
                continue
            for dr, dc in ((1, 1), (1, -1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < rows and 0 <= nc < cols and suppressed_mask[nr, nc]:
                    if not (suppressed_mask[r + dr, c] or suppressed_mask[r, c + dc]):
                        diag_gaps += 1

    return {
        "suppressed_cells": int(suppressed_mask.sum()),
        "four_connected_components": len(comp_sizes),
        "largest_four_connected_barrier": max(comp_sizes) if comp_sizes else 0,
        "diagonal_gaps": diag_gaps,
    }


def run_predictive_firebreak_counterfactual_experiment(
    *,
    checkpoint_step: int = 18,
    seed: int = 42,
    use_uncertainty_filter: bool = True,
    strategies: Sequence[str] = (
        "no_intervention",
        "probability_greedy",
        "uncertainty_aware",
        "predictive_firebreak",
    ),
) -> Dict[str, Any]:
    """Run a counterfactual 6-step FireSimulator rollout from CAL01 T=18 state, terrain & weather."""
    from backend.blackout.containment_optimizer import (
        allocate_units_for_checkpoint,
        load_blackout_units,
        step_units_one_timestep,
    )
    from backend.blackout.forecast_engine import ProbabilisticForecastEngine, _truth_grids_at_checkpoint

    terrain = build_cleaned_terrain_grid(load_blackout_table("core_reference/terrain.csv"))
    thermal_raw = load_blackout_table("thermal_packets.csv")
    weather_raw = load_blackout_table("weather_packets.csv")
    resources_raw = load_blackout_table("core_reference/resources.csv")
    cal_truth = load_calibration_truth_only()

    proc = TemporalObservationProcessor(thermal_raw, weather_raw)
    engine = ProbabilisticForecastEngine(proc, terrain)
    f_main = engine.forecast_checkpoint(CALIBRATION_SCENARIO, checkpoint_step, model_id="hybrid_probabilistic")
    recon = f_main.reconstructed_state
    w_now = f_main.weather_field

    truth_T = _truth_grids_at_checkpoint(cal_truth, checkpoint_step)
    aff_T = truth_T["affected_now"].reshape((GRID_ROWS, GRID_COLS)) == 1
    sim_init = build_fire_simulator_from_blackout(terrain, w_now, source_name=f"cal01_T{checkpoint_step}")
    init_state = np.full((GRID_ROWS, GRID_COLS), int(FireState.UNBURNED), dtype=np.int8)
    init_state[aff_T & terrain.burnable_mask] = int(FireState.BURNING)
    initial_affected = int(np.sum((init_state == int(FireState.BURNING)) | (init_state == int(FireState.BURNED))))

    base_units = load_blackout_units(resources_raw)
    results: Dict[str, Any] = {}

    for strat in strategies:
        t0 = time.perf_counter()
        sim = FireSimulator(sim_init.env, sim_init.config)
        state = init_state.copy()
        burn_age = np.zeros((GRID_ROWS, GRID_COLS), dtype=np.int32)
        rng = np.random.default_rng(seed)

        units = [u.copy() for u in base_units]
        suppressed_mask = np.zeros((GRID_ROWS, GRID_COLS), dtype=bool)
        cd_viol = 0
        alloc_conf = 0
        notes_log: List[str] = []
        proposed_cells_total: Set[Tuple[int, int]] = set()
        accepted_cells_total: Set[Tuple[int, int]] = set()
        constructed_barrier_cells: Set[Tuple[int, int]] = set()
        fallback_suppression_cells: Set[Tuple[int, int]] = set()
        rejection_reasons: List[str] = []
        affected_30m = initial_affected

        for h in range(1, 7):
            plan = allocate_units_for_checkpoint(
                strategy=strat,
                units=units,
                recon=recon,
                forecast=f_main,
                terrain=terrain,
                weather_now=w_now,
                already_suppressed=suppressed_mask,
                firebreak_use_uncertainty_filter=use_uncertainty_filter,
            )
            cd_viol += plan.cooldown_violations
            alloc_conf += plan.allocation_conflicts
            notes_log.extend(plan.notes)
            for note in plan.notes:
                if note.startswith("firebreak_rejected:"):
                    rejection_reasons.append(f"h={h}:{note}")
                elif note.startswith("firebreak_proposed_cells:"):
                    for token in note.split(":", 1)[1].split(";"):
                        if token:
                            rr, cc = token.split(",")
                            proposed_cells_total.add((int(rr), int(cc)))
                elif note.startswith("firebreak_accepted_cells:"):
                    for token in note.split(":", 1)[1].split(";"):
                        if token:
                            rr, cc = token.split(",")
                            accepted_cells_total.add((int(rr), int(cc)))

            reason_by_cell: Dict[Tuple[int, int], str] = {
                (d.target_row, d.target_col): d.reason
                for d in plan.decisions
                if d.target_row is not None and d.target_col is not None
            }

            prev_sup = suppressed_mask.copy()
            _, step_cd = step_units_one_timestep(units, plan.decisions, terrain, suppressed_mask)
            cd_viol += step_cd

            newly_sup_pts = [
                (int(r), int(c)) for r, c in np.argwhere(suppressed_mask & (~prev_sup))
            ]
            for pt in newly_sup_pts:
                if reason_by_cell.get(pt) == "predictive_firebreak_barrier":
                    constructed_barrier_cells.add(pt)
                else:
                    fallback_suppression_cells.add(pt)

            if newly_sup_pts:
                sim.apply_containment(
                    state,
                    burn_age,
                    ContainmentAction(step=h, cells=newly_sup_pts, suppress_burning=True),
                )

            state, burn_age, _, _ = sim.step(state, burn_age, rng)
            if h == 3:
                affected_30m = int(
                    np.sum((state == int(FireState.BURNING)) | (state == int(FireState.BURNED)))
                )

        affected_60m = int(
            np.sum((state == int(FireState.BURNING)) | (state == int(FireState.BURNED)))
        )
        conn = measure_suppressed_connectivity(suppressed_mask)
        total_cap = sum(u.suppression_capacity for u in units)
        used_cap = sum(u.cells_suppressed for u in units)
        travel_m = sum(u.travel_distance_m for u in units)
        elapsed = float(time.perf_counter() - t0)

        results[strat] = {
            "initial_affected_cells": initial_affected,
            "affected_30m_total": affected_30m,
            "new_affected_30m": max(0, affected_30m - initial_affected),
            "affected_60m_total": affected_60m,
            "new_affected_60m": max(0, affected_60m - initial_affected),
            "proposed_barrier_cells": len(proposed_cells_total),
            "accepted_barrier_cells": len(accepted_cells_total),
            "constructed_barrier_cells": len(constructed_barrier_cells),
            "fallback_suppression_cells": len(fallback_suppression_cells),
            "firebreak_cells_constructed": conn["suppressed_cells"],
            "four_connected_components": conn["four_connected_components"],
            "largest_four_connected_barrier": conn["largest_four_connected_barrier"],
            "diagonal_gaps": conn["diagonal_gaps"],
            "travel_distance_m": float(travel_m),
            "cells_suppressed": int(used_cap),
            "resource_utilisation": float(used_cap / max(total_cap, 1)),
            "cooldown_violations": cd_viol,
            "allocation_conflicts": alloc_conf,
            "runtime_seconds": elapsed,
            "rejection_reasons": rejection_reasons,
            "notes": [n for n in notes_log if not n.startswith("firebreak_proposed_cells:") and not n.startswith("firebreak_accepted_cells:")][:10],
        }

    return {
        "scenario": CALIBRATION_SCENARIO,
        "checkpoint_step": checkpoint_step,
        "seed": seed,
        "use_uncertainty_filter": use_uncertainty_filter,
        "results": results,
    }
