"""Uncertainty-aware autonomous containment optimizer for BLACKOUT Phase 4.

Integrates conceptually with `FirefightingUnit` / `UnitStatus` from
`backend.simulation.multi_agent` without modifying `FireSimulator`,
`MultiAgentCoordinator`, or Phase 1-3 modules.

Strict guarantees:
    1. Causal inputs only: uses ReconstructedState(T), ForecastResult(T),
       CleanedTerrainGrid, and causal weather packets (available_step <= T).
    2. Never uses calibration_truth as decision inputs or accesses BLIND01/02 truth.
    3. Preserves the exact 6 units from core_reference/resources.csv with
       conservative integer cooldown conversion:
       U1:3, U2:4, U3:5 (ceil(45/10)), U4:3 (ceil(25/10)), U5:5, U6:4 (ceil(35/10)).
    4. Enforces capacity, cooldown, movement speed, grid bounds, non-burnable
       exclusion, and zero duplicate allocations.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

from backend.blackout.forecast_engine import (
    ForecastResult,
    ProbabilisticForecastEngine,
    _apply_target_masks,
    _truth_grids_at_checkpoint,
)
from backend.blackout.reliability import (
    SourceReliabilityModel,
    calibrate_sources_cal01_only,
)
from backend.blackout.schemas import (
    CALIBRATION_SCENARIO,
    CELL_SIZE_M,
    CHECKPOINT_STEPS,
    GRID_COLS,
    GRID_ROWS,
    cell_id_to_row_col,
    load_blackout_table,
    load_calibration_truth_only,
)
from backend.blackout.state_reconstructor import (
    _NEIGHBORS_8,
    ReconstructedState,
    _propagate_one_step,
    _shift_from_neighbor,
)
from backend.blackout.temporal_processor import TemporalObservationProcessor
from backend.blackout.terrain_adapter import (
    CleanedTerrainGrid,
    build_cleaned_terrain_grid,
)
from backend.blackout.weather_field import (
    WeatherFieldState,
    build_causal_weather_field,
    build_wind_cone_ensemble,
)
from backend.simulation.multi_agent import UnitStatus


CONTAINMENT_STRATEGIES: Tuple[str, ...] = (
    "no_intervention",
    "conventional_nearest",
    "probability_greedy",
    "uncertainty_aware",
    "robust_ensemble",
)

EXPERIMENTAL_STRATEGIES: Tuple[str, ...] = ("joint_assignment", "predictive_firebreak")
ALL_CONTAINMENT_STRATEGIES: Tuple[str, ...] = CONTAINMENT_STRATEGIES + EXPERIMENTAL_STRATEGIES


@dataclass
class BlackoutUnit:
    """Operational firefighting unit matching core_reference/resources.csv."""

    unit_id: str
    row: int
    col: int
    home_row: int
    home_col: int
    speed_m_per_min: float
    speed_cells_per_step: float
    suppression_capacity: int
    remaining_capacity: int
    cooldown_min: float
    cooldown_steps: int
    cooldown_remaining: int = 0
    operating_range_cells: float = 1.5
    status: UnitStatus = UnitStatus.AVAILABLE
    assigned_target: Optional[Tuple[int, int]] = None
    travel_distance_cells: float = 0.0
    travel_distance_m: float = 0.0
    cells_suppressed: int = 0

    def is_available_for_assignment(self) -> bool:
        return (
            self.status in (UnitStatus.AVAILABLE, UnitStatus.MOVING, UnitStatus.FIGHTING)
            and self.cooldown_remaining == 0
            and self.remaining_capacity > 0
        )

    def copy(self) -> "BlackoutUnit":
        return BlackoutUnit(
            unit_id=self.unit_id,
            row=self.row,
            col=self.col,
            home_row=self.home_row,
            home_col=self.home_col,
            speed_m_per_min=self.speed_m_per_min,
            speed_cells_per_step=self.speed_cells_per_step,
            suppression_capacity=self.suppression_capacity,
            remaining_capacity=self.remaining_capacity,
            cooldown_min=self.cooldown_min,
            cooldown_steps=self.cooldown_steps,
            cooldown_remaining=self.cooldown_remaining,
            operating_range_cells=self.operating_range_cells,
            status=self.status,
            assigned_target=self.assigned_target,
            travel_distance_cells=self.travel_distance_cells,
            travel_distance_m=self.travel_distance_m,
            cells_suppressed=self.cells_suppressed,
        )


def load_blackout_units(resources_df: Optional[pd.DataFrame] = None) -> List[BlackoutUnit]:
    """Load the 6 BLACKOUT units with conservative ceil(cooldown_min / 10) conversion."""
    df = resources_df if resources_df is not None else load_blackout_table("core_reference/resources.csv")
    units: List[BlackoutUnit] = []
    for _, row in df.iterrows():
        r, c = cell_id_to_row_col(str(row["start_cell"]))
        spd_m_min = float(row["speed_m_per_min"])
        cd_min = float(row["cooldown_min"])
        cap = int(row["capacity_cells"])
        units.append(
            BlackoutUnit(
                unit_id=str(row["unit_id"]),
                row=r,
                col=c,
                home_row=r,
                home_col=c,
                speed_m_per_min=spd_m_min,
                speed_cells_per_step=(spd_m_min * 10.0) / CELL_SIZE_M,
                suppression_capacity=cap,
                remaining_capacity=cap,
                cooldown_min=cd_min,
                cooldown_steps=int(math.ceil(cd_min / 10.0)),
            )
        )
    return units


@dataclass
class UnitAllocationDecision:
    unit_id: str
    target_row: Optional[int]
    target_col: Optional[int]
    utility: float
    expected_prevented_spread: float
    uncertainty_penalty: float
    travel_steps: float
    reason: str


@dataclass
class ContainmentPlan:
    scenario_id: str
    checkpoint_step: int
    strategy: str
    decisions: List[UnitAllocationDecision]
    expected_prevented_spread_total: float
    decision_stability: float
    cooldown_violations: int
    allocation_conflicts: int
    notes: List[str] = field(default_factory=list)


def _compute_expected_prevented_grid(
    recon: ReconstructedState,
    forecast: ForecastResult,
    terrain: CleanedTerrainGrid,
) -> np.ndarray:
    """Estimate expected newly affected / spread cells prevented if cell (r, c) is contained."""
    nbr_burnable = np.zeros((GRID_ROWS, GRID_COLS), dtype=np.float64)
    for dr, dc, _d, _ue, _un in _NEIGHBORS_8:
        nbr_burnable += _shift_from_neighbor(
            terrain.burnable_mask.astype(np.float64), dr, dc, fill_value=0.0
        )
    nbr_factor = 1.0 + 0.5 * (nbr_burnable / 8.0)

    local_fuel_slope = np.clip(
        0.65 * terrain.fuel_density * (1.0 - 0.6 * terrain.fuel_moisture)
        + 0.35 * (terrain.slope_deg / 45.0),
        0.0,
        1.5,
    )
    terrain_factor = 0.7 + 0.6 * local_fuel_slope

    risk_signal = (
        0.45 * recon.p_burning
        + 1.00 * forecast.p_new_affected_30m
        + 0.65 * forecast.p_new_affected_60m
    )
    exp_prev = risk_signal * nbr_factor * terrain_factor
    exp_prev = np.where(terrain.burnable_mask, exp_prev, 0.0)
    return exp_prev.astype(np.float64)


def _build_robust_ensemble_grids(
    engine: ProbabilisticForecastEngine,
    snap_scenario_id: str,
    checkpoint_step: int,
    recon: ReconstructedState,
    forecast_hybrid: ForecastResult,
    forecast_persist: ForecastResult,
    weather_now: WeatherFieldState,
    terrain: CleanedTerrainGrid,
    reliability: Optional[SourceReliabilityModel],
) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray]]:
    """Lightweight 6-member causal ensemble: hybrid, persistence, physics, 2 wind cones, sensor perturbation."""
    members_exp: List[np.ndarray] = [
        _compute_expected_prevented_grid(recon, forecast_hybrid, terrain),
        _compute_expected_prevented_grid(recon, forecast_persist, terrain),
    ]

    # Member 3: physics_spread
    f_phys = engine.forecast_checkpoint(
        snap_scenario_id,
        checkpoint_step,
        model_id="physics_spread",
        reliability=reliability,
    )
    members_exp.append(_compute_expected_prevented_grid(recon, f_phys, terrain))

    # Members 4 & 5: wind-cone +/-25 deg perturbations on causal weather
    cones = build_wind_cone_ensemble(weather_now, cone_half_angle_deg=25.0)
    for cname, u_cone, v_cone, _w in cones:
        if cname == "center":
            continue
        w_cone = WeatherFieldState(
            cutoff_step=weather_now.cutoff_step,
            target_step=weather_now.target_step,
            wind_u_east_ms=u_cone,
            wind_v_north_ms=v_cone,
            wind_speed_ms=np.hypot(u_cone, v_cone),
            wind_from_deg=weather_now.wind_from_deg,
            temp_c=weather_now.temp_c,
            humidity_pct=weather_now.humidity_pct,
            local_idw_mask=weather_now.local_idw_mask,
            uncertainty=weather_now.uncertainty,
            method=f"cone_{cname}",
            n_valid_stations_used=weather_now.n_valid_stations_used,
            regional_fallback_cells=weather_now.regional_fallback_cells,
        )
        pb, pa = recon.p_burning.copy(), recon.p_affected.copy()
        pa_30 = pa.copy()
        for h in range(1, 7):
            pb, pa = _propagate_one_step(pb, pa, terrain, w_cone, burn_retention=0.72)
            if h == 3:
                pa_30 = pa.copy()
        p30, p60 = _apply_target_masks(
            np.clip(pa_30 - recon.p_affected, 0.0, 1.0),
            np.clip(pa - recon.p_affected, 0.0, 1.0),
            recon.p_affected,
            terrain,
        )
        f_cone = ForecastResult(
            scenario_id=snap_scenario_id,
            checkpoint_step=checkpoint_step,
            model_id=f"physics_cone_{cname}",
            p_burning_now=recon.p_burning,
            p_affected_now=recon.p_affected,
            p_new_affected_30m=p30,
            p_new_affected_60m=p60,
            uncertainty_30m=forecast_hybrid.uncertainty_30m,
            uncertainty_60m=forecast_hybrid.uncertainty_60m,
            burnable=terrain.burnable_mask,
            provenance=forecast_hybrid.provenance,
        )
        members_exp.append(_compute_expected_prevented_grid(recon, f_cone, terrain))

    # Member 6: conservative sensor perturbation (down-weight high-uncertainty cells)
    unc_damp = np.clip(1.0 - 0.35 * forecast_hybrid.uncertainty_30m, 0.35, 1.0)
    members_exp.append(members_exp[2] * unc_damp)

    stack = np.stack(members_exp, axis=0)
    return np.mean(stack, axis=0), np.std(stack, axis=0), members_exp


def _solve_max_weight_bipartite(util_matrix: np.ndarray) -> List[int]:
    """Deterministic pure-Python/NumPy Hungarian max-weight matching for K x N (K <= N).

    Returns a list `match_col` of length K where `match_col[i]` is the assigned column index.
    """
    n_rows, n_cols = util_matrix.shape
    if n_rows == 0:
        return []
    if n_cols < n_rows:
        raise ValueError(f"Expected n_cols >= n_rows for bipartite matching, got {n_rows}x{n_cols}")

    max_u = float(np.max(util_matrix))
    cost = max_u - util_matrix  # Minimize non-negative cost

    u = np.zeros(n_rows + 1, dtype=np.float64)
    v = np.zeros(n_cols + 1, dtype=np.float64)
    p = np.zeros(n_cols + 1, dtype=np.int32)
    way = np.zeros(n_cols + 1, dtype=np.int32)

    for i in range(1, n_rows + 1):
        p[0] = i
        j0 = 0
        minv = np.full(n_cols + 1, float("inf"), dtype=np.float64)
        used = np.zeros(n_cols + 1, dtype=bool)
        row_cost = cost[i - 1]
        while True:
            used[j0] = True
            i0 = int(p[j0])
            delta = float("inf")
            j1 = 0
            cur_row = cost[i0 - 1] if i0 != i else row_cost
            u_i0 = u[i0]
            for j in range(1, n_cols + 1):
                if not used[j]:
                    cur = float(cur_row[j - 1]) - u_i0 - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n_cols + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = int(way[j0])
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    result = [-1] * n_rows
    for j in range(1, n_cols + 1):
        if p[j] > 0:
            result[int(p[j]) - 1] = j - 1
    return result


def allocate_units_for_checkpoint(
    *,
    strategy: str,
    units: Sequence[BlackoutUnit],
    recon: ReconstructedState,
    forecast: ForecastResult,
    terrain: CleanedTerrainGrid,
    weather_now: WeatherFieldState,
    already_suppressed: Optional[np.ndarray] = None,
    ensemble_mean_std: Optional[Tuple[np.ndarray, np.ndarray, List[np.ndarray]]] = None,
    firebreak_use_uncertainty_filter: bool = True,
) -> ContainmentPlan:
    """Allocate available units at checkpoint T without duplicate or invalid targets."""
    if strategy not in ALL_CONTAINMENT_STRATEGIES:
        raise ValueError(f"Unknown containment strategy: {strategy!r}")

    suppressed_mask = (
        already_suppressed if already_suppressed is not None else np.zeros((GRID_ROWS, GRID_COLS), dtype=bool)
    )
    eligible_mask = terrain.burnable_mask & (~suppressed_mask)

    if strategy == "no_intervention":
        return ContainmentPlan(
            scenario_id=forecast.scenario_id,
            checkpoint_step=forecast.checkpoint_step,
            strategy=strategy,
            decisions=[
                UnitAllocationDecision(u.unit_id, None, None, 0.0, 0.0, 0.0, 0.0, "no_intervention")
                for u in units
            ],
            expected_prevented_spread_total=0.0,
            decision_stability=1.0,
            cooldown_violations=0,
            allocation_conflicts=0,
        )

    exp_prev = _compute_expected_prevented_grid(recon, forecast, terrain)
    if strategy == "robust_ensemble" and ensemble_mean_std is not None:
        ens_mean, ens_std, ens_members = ensemble_mean_std
    else:
        ens_mean, ens_std, ens_members = exp_prev, np.zeros_like(exp_prev), [exp_prev]

    # Candidate pool: top 180 eligible cells by risk/benefit for fast O(U*180) CPU execution
    base_score_grid = ens_mean if strategy == "robust_ensemble" else exp_prev
    cand_score = np.where(eligible_mask, base_score_grid + 0.25 * recon.p_burning, -1.0)
    flat_idx = np.argsort(cand_score.ravel())[::-1][:180]
    candidates: List[Tuple[int, int]] = []
    for idx in flat_idx:
        if cand_score.ravel()[idx] <= 0.0:
            break
        candidates.append((int(idx // GRID_COLS), int(idx % GRID_COLS)))

    assigned_targets: Set[Tuple[int, int]] = set()
    decisions: List[UnitAllocationDecision] = []
    total_exp_prev = 0.0
    cooldown_violations = 0
    allocation_conflicts = 0
    notes: List[str] = []

    if strategy == "joint_assignment":
        avail_indices = [idx for idx, u in enumerate(units) if u.is_available_for_assignment()]
        cand_count = len(candidates)
        dec_by_idx: Dict[int, UnitAllocationDecision] = {}

        for idx, u in enumerate(units):
            if not u.is_available_for_assignment():
                dec_by_idx[idx] = UnitAllocationDecision(
                    u.unit_id,
                    None,
                    None,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    f"unavailable_status={u.status.value}_cd={u.cooldown_remaining}_cap={u.remaining_capacity}",
                )

        if avail_indices and cand_count > 0:
            k_avail = len(avail_indices)
            n_cols = cand_count + k_avail
            util_mat = np.full((k_avail, n_cols), -1e9, dtype=np.float64)
            exp_mat = np.zeros((k_avail, cand_count), dtype=np.float64)
            pen_mat = np.zeros((k_avail, cand_count), dtype=np.float64)
            tstep_mat = np.zeros((k_avail, cand_count), dtype=np.float64)

            for r_i, u_idx in enumerate(avail_indices):
                u = units[u_idx]
                for c_j, (r, c) in enumerate(candidates):
                    dist = math.hypot(r - u.row, c - u.col)
                    t_steps = max(
                        0.0, (dist - u.operating_range_cells) / max(u.speed_cells_per_step, 1e-6)
                    )
                    reach_disc = math.exp(-0.22 * t_steps)
                    ep = float(exp_prev[r, c])
                    u30 = float(forecast.uncertainty_30m[r, c])
                    u60 = float(forecast.uncertainty_60m[r, c])
                    unc_pen = 0.35 * u30 * ep * reach_disc + 0.12 * u60
                    util = ep * reach_disc * (1.0 - 0.35 * u30) - 0.12 * u60 - 0.04 * t_steps
                    util_mat[r_i, c_j] = util
                    exp_mat[r_i, c_j] = ep * reach_disc
                    pen_mat[r_i, c_j] = unc_pen
                    tstep_mat[r_i, c_j] = t_steps
                # Dedicated dummy idle column with 0.0 utility
                util_mat[r_i, cand_count + r_i] = 0.0

            matched_cols = _solve_max_weight_bipartite(util_mat)
            for r_i, u_idx in enumerate(avail_indices):
                u = units[u_idx]
                col_j = matched_cols[r_i]
                if col_j < 0 or col_j >= cand_count or util_mat[r_i, col_j] <= 0.0:
                    dec_by_idx[u_idx] = UnitAllocationDecision(
                        u.unit_id, None, None, 0.0, 0.0, 0.0, 0.0, "no_positive_utility_target"
                    )
                else:
                    target = candidates[col_j]
                    if target in assigned_targets:
                        allocation_conflicts += 1
                    assigned_targets.add(target)
                    exp_val = float(exp_mat[r_i, col_j])
                    total_exp_prev += exp_val
                    dec_by_idx[u_idx] = UnitAllocationDecision(
                        unit_id=u.unit_id,
                        target_row=target[0],
                        target_col=target[1],
                        utility=float(util_mat[r_i, col_j]),
                        expected_prevented_spread=exp_val,
                        uncertainty_penalty=float(pen_mat[r_i, col_j]),
                        travel_steps=float(tstep_mat[r_i, col_j]),
                        reason="joint_assignment_matched",
                    )
        else:
            for u_idx in avail_indices:
                u = units[u_idx]
                dec_by_idx[u_idx] = UnitAllocationDecision(
                    u.unit_id, None, None, 0.0, 0.0, 0.0, 0.0, "no_positive_utility_target"
                )

        decisions = [dec_by_idx[i] for i in range(len(units))]
    elif strategy == "predictive_firebreak":
        from backend.blackout.firebreak_adapter import propose_local_firebreaks

        batch = propose_local_firebreaks(
            units=units,
            recon=recon,
            forecast=forecast,
            terrain=terrain,
            weather_now=weather_now,
            suppressed_mask=suppressed_mask,
            exp_prev=exp_prev,
            use_uncertainty_filter=firebreak_use_uncertainty_filter,
        )
        barrier_target_by_unit: Dict[str, Tuple[int, int]] = dict(batch.unit_to_barrier_cell)
        if batch.proposed_barrier_cells:
            notes.append(
                "firebreak_proposed_cells:"
                + ";".join(f"{r},{c}" for r, c in batch.proposed_barrier_cells)
            )
        if batch.accepted_barrier_cells:
            notes.append(
                "firebreak_accepted_cells:"
                + ";".join(f"{r},{c}" for r, c in batch.accepted_barrier_cells)
            )
        if batch.accepted_proposals:
            notes.append(
                f"firebreak_feasible:barriers={len(batch.accepted_proposals)},cells={len(batch.accepted_barrier_cells)},comps={batch.components_detected}"
            )
        for rej in batch.rejected_reasons:
            notes.append(f"firebreak_rejected:{rej}")

        for u in units:
            if not u.is_available_for_assignment():
                decisions.append(
                    UnitAllocationDecision(
                        u.unit_id,
                        None,
                        None,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        f"unavailable_status={u.status.value}_cd={u.cooldown_remaining}_cap={u.remaining_capacity}",
                    )
                )
                continue

            if u.unit_id in barrier_target_by_unit and barrier_target_by_unit[u.unit_id] not in assigned_targets:
                br, bc = barrier_target_by_unit[u.unit_id]
                dist = math.hypot(br - u.row, bc - u.col)
                t_steps = max(0.0, (dist - u.operating_range_cells) / max(u.speed_cells_per_step, 1e-6))
                reach_disc = math.exp(-0.22 * t_steps)
                ep = float(exp_prev[br, bc])
                u30 = float(forecast.uncertainty_30m[br, bc])
                u60 = float(forecast.uncertainty_60m[br, bc])
                unc_pen = 0.35 * u30 * ep * reach_disc + 0.12 * u60
                util = ep * reach_disc * (1.0 - 0.35 * u30) - 0.12 * u60 - 0.04 * t_steps
                assigned_targets.add((br, bc))
                total_exp_prev += ep * reach_disc
                decisions.append(
                    UnitAllocationDecision(
                        unit_id=u.unit_id,
                        target_row=br,
                        target_col=bc,
                        utility=util,
                        expected_prevented_spread=ep * reach_disc,
                        uncertainty_penalty=unc_pen,
                        travel_steps=t_steps,
                        reason="predictive_firebreak_barrier",
                    )
                )
                continue

            # Fallback / surplus unit: uncertainty_aware selection disjoint from assigned_targets
            best_target: Optional[Tuple[int, int]] = None
            best_util = -1e9
            best_exp = 0.0
            best_unc_pen = 0.0
            best_tsteps = 0.0
            for r, c in candidates:
                if (r, c) in assigned_targets or not eligible_mask[r, c]:
                    continue
                dist = math.hypot(r - u.row, c - u.col)
                t_steps = max(0.0, (dist - u.operating_range_cells) / max(u.speed_cells_per_step, 1e-6))
                reach_disc = math.exp(-0.22 * t_steps)
                ep = float(exp_prev[r, c])
                u30 = float(forecast.uncertainty_30m[r, c])
                u60 = float(forecast.uncertainty_60m[r, c])
                unc_pen = 0.35 * u30 * ep * reach_disc + 0.12 * u60
                util = ep * reach_disc * (1.0 - 0.35 * u30) - 0.12 * u60 - 0.04 * t_steps
                if util > best_util:
                    best_util = util
                    best_target = (r, c)
                    best_exp = ep * reach_disc
                    best_unc_pen = unc_pen
                    best_tsteps = t_steps

            if best_target is None or best_util <= 0.0:
                decisions.append(
                    UnitAllocationDecision(
                        u.unit_id, None, None, 0.0, 0.0, 0.0, 0.0, "no_positive_utility_target"
                    )
                )
                continue
            assigned_targets.add(best_target)
            total_exp_prev += best_exp
            decisions.append(
                UnitAllocationDecision(
                    unit_id=u.unit_id,
                    target_row=best_target[0],
                    target_col=best_target[1],
                    utility=best_util,
                    expected_prevented_spread=best_exp,
                    uncertainty_penalty=best_unc_pen,
                    travel_steps=best_tsteps,
                    reason="predictive_firebreak_fallback_ua",
                )
            )
    else:
        for u in units:
            if not u.is_available_for_assignment():
                decisions.append(
                    UnitAllocationDecision(
                        u.unit_id,
                        None,
                        None,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        f"unavailable_status={u.status.value}_cd={u.cooldown_remaining}_cap={u.remaining_capacity}",
                    )
                )
                continue

            best_target: Optional[Tuple[int, int]] = None
            best_util = -1e9
            best_exp = 0.0
            best_unc_pen = 0.0
            best_tsteps = 0.0

            for r, c in candidates:
                if (r, c) in assigned_targets or not eligible_mask[r, c]:
                    continue
                dist = math.hypot(r - u.row, c - u.col)
                t_steps = max(0.0, (dist - u.operating_range_cells) / max(u.speed_cells_per_step, 1e-6))
                reach_disc = math.exp(-0.22 * t_steps)
                ep = float(exp_prev[r, c])
                u30 = float(forecast.uncertainty_30m[r, c])
                u60 = float(forecast.uncertainty_60m[r, c])

                if strategy == "conventional_nearest":
                    # Focus on active burning / high-p_burning nearest cells, no forecast/uncertainty awareness
                    active_sig = float(recon.p_burning[r, c])
                    if active_sig < 0.08:
                        active_sig = float(recon.p_affected[r, c]) * 0.5
                    util = active_sig / (1.0 + 0.35 * dist)
                    unc_pen = 0.0
                elif strategy == "probability_greedy":
                    util = ep * reach_disc
                    unc_pen = 0.0
                elif strategy == "uncertainty_aware":
                    unc_pen = 0.35 * u30 * ep * reach_disc + 0.12 * u60
                    util = ep * reach_disc * (1.0 - 0.35 * u30) - 0.12 * u60 - 0.04 * t_steps
                else:  # robust_ensemble
                    m_val = float(ens_mean[r, c])
                    s_val = float(ens_std[r, c])
                    unc_pen = 0.40 * s_val * reach_disc
                    util = (m_val - 0.40 * s_val) * reach_disc - 0.04 * t_steps

                if util > best_util:
                    best_util = util
                    best_target = (r, c)
                    best_exp = ep * reach_disc
                    best_unc_pen = unc_pen
                    best_tsteps = t_steps

            # Only deploy if utility is genuinely positive (avoid chasing high-uncertainty zero-risk cells)
            if best_target is None or (strategy in ("uncertainty_aware", "robust_ensemble") and best_util <= 0.0):
                decisions.append(
                    UnitAllocationDecision(
                        u.unit_id, None, None, 0.0, 0.0, 0.0, 0.0, "no_positive_utility_target"
                    )
                )
                continue

            if best_target in assigned_targets:
                allocation_conflicts += 1
            assigned_targets.add(best_target)
            total_exp_prev += best_exp
            decisions.append(
                UnitAllocationDecision(
                    unit_id=u.unit_id,
                    target_row=best_target[0],
                    target_col=best_target[1],
                    utility=best_util,
                    expected_prevented_spread=best_exp,
                    uncertainty_penalty=best_unc_pen,
                    travel_steps=best_tsteps,
                    reason=f"{strategy}_selected",
                )
            )

    # Decision stability across ensemble members (Jaccard overlap of top-6 targets)
    stability = 1.0
    if len(ens_members) > 1 and assigned_targets:
        overlaps: List[float] = []
        k_top = max(len(assigned_targets), 1)
        for mem in ens_members:
            m_score = np.where(eligible_mask, mem, -1.0)
            top_idx = np.argsort(m_score.ravel())[::-1][: k_top * 2]
            top_set = {(int(i // GRID_COLS), int(i % GRID_COLS)) for i in top_idx if m_score.ravel()[i] > 0}
            if top_set:
                overlaps.append(len(assigned_targets & top_set) / float(len(assigned_targets)))
        stability = float(np.mean(overlaps)) if overlaps else 1.0

    return ContainmentPlan(
        scenario_id=forecast.scenario_id,
        checkpoint_step=forecast.checkpoint_step,
        strategy=strategy,
        decisions=decisions,
        expected_prevented_spread_total=float(total_exp_prev),
        decision_stability=float(stability),
        cooldown_violations=cooldown_violations,
        allocation_conflicts=allocation_conflicts,
        notes=notes,
    )


def step_units_one_timestep(
    units: Sequence[BlackoutUnit],
    decisions: Sequence[UnitAllocationDecision],
    terrain: CleanedTerrainGrid,
    suppressed_mask: np.ndarray,
) -> Tuple[int, int]:
    """Advance units by 1 timestep (10 minutes), respecting speed, range, capacity, cooldown.

    Returns (newly_suppressed_count, cooldown_violations).
    """
    dec_map = {d.unit_id: d for d in decisions}
    newly_suppressed = 0
    cooldown_violations = 0

    for u in units:
        if u.cooldown_remaining > 0:
            d = dec_map.get(u.unit_id)
            if d is not None and d.target_row is not None:
                cooldown_violations += 1
            u.cooldown_remaining -= 1
            if u.cooldown_remaining == 0:
                u.remaining_capacity = u.suppression_capacity
                u.status = UnitStatus.AVAILABLE
            else:
                u.status = UnitStatus.COOLDOWN
            continue

        d = dec_map.get(u.unit_id)
        if d is None or d.target_row is None or d.target_col is None:
            u.assigned_target = None
            u.status = UnitStatus.AVAILABLE
            continue

        tr, tc = d.target_row, d.target_col
        if terrain.non_burnable_mask[tr, tc]:
            continue

        u.assigned_target = (tr, tc)
        dist = math.hypot(tr - u.row, tc - u.col)
        if dist > u.operating_range_cells:
            step_dist = min(dist, u.speed_cells_per_step)
            frac = step_dist / max(dist, 1e-9)
            new_r = int(np.clip(round(u.row + (tr - u.row) * frac), 0, GRID_ROWS - 1))
            new_c = int(np.clip(round(u.col + (tc - u.col) * frac), 0, GRID_COLS - 1))
            actual_d = math.hypot(new_r - u.row, new_c - u.col)
            u.row, u.col = new_r, new_c
            u.travel_distance_cells += actual_d
            u.travel_distance_m += actual_d * CELL_SIZE_M
            u.status = UnitStatus.MOVING

        # Check range after move
        if math.hypot(tr - u.row, tc - u.col) <= u.operating_range_cells and u.remaining_capacity > 0:
            if not suppressed_mask[tr, tc]:
                suppressed_mask[tr, tc] = True
                u.remaining_capacity -= 1
                u.cells_suppressed += 1
                newly_suppressed += 1
                u.status = UnitStatus.FIGHTING
            if u.remaining_capacity == 0:
                u.cooldown_remaining = u.cooldown_steps
                u.status = UnitStatus.COOLDOWN
                u.assigned_target = None

    return newly_suppressed, cooldown_violations


def run_phase4_cal01_evaluation(
    *,
    checkpoints: Sequence[int] = CHECKPOINT_STEPS,
    forecast_methods: Sequence[str] = ("hybrid_probabilistic", "physics_spread"),
) -> Dict[str, Any]:
    """Compare all 5 containment strategies across CAL01 checkpoints (post-hoc truth scoring only)."""
    terrain_raw = load_blackout_table("core_reference/terrain.csv")
    thermal_raw = load_blackout_table("thermal_packets.csv")
    weather_raw = load_blackout_table("weather_packets.csv")
    resources_raw = load_blackout_table("core_reference/resources.csv")
    cal_truth = load_calibration_truth_only()

    terrain = build_cleaned_terrain_grid(terrain_raw)
    processor = TemporalObservationProcessor(thermal_raw, weather_raw)
    engine = ProbabilisticForecastEngine(processor, terrain)
    cal01_thermal_norm = processor.thermal_df[processor.thermal_df["scenario_id"] == CALIBRATION_SCENARIO]

    base_units = load_blackout_units(resources_raw)
    sorted_ckpts = tuple(sorted(int(c) for c in checkpoints))

    results_by_forecast_and_strategy: Dict[str, Dict[str, Any]] = {}

    for f_method in forecast_methods:
        strat_records: Dict[str, List[Dict[str, Any]]] = {s: [] for s in ALL_CONTAINMENT_STRATEGIES}

        for T in sorted_ckpts:
            past_ckpts = tuple(c for c in sorted_ckpts if c < T)
            rel_model = (
                calibrate_sources_cal01_only(cal01_thermal_norm, cal_truth, train_cutoffs=past_ckpts)
                if past_ckpts
                else None
            )
            f_main = engine.forecast_checkpoint(
                CALIBRATION_SCENARIO, T, model_id=f_method, reliability=rel_model
            )
            f_persist = engine.forecast_checkpoint(
                CALIBRATION_SCENARIO, T, model_id="persistence", reliability=rel_model
            )
            recon = f_main.reconstructed_state
            w_now = f_main.weather_field
            ens_tuple = _build_robust_ensemble_grids(
                engine,
                CALIBRATION_SCENARIO,
                T,
                recon,
                f_main,
                f_persist,
                w_now,
                terrain,
                rel_model,
            )

            # Post-hoc CAL01 truth grids ONLY for scoring prevented spread (never decision input!)
            truth_T = _truth_grids_at_checkpoint(cal_truth, T)
            aff_now_t = truth_T["affected_now"].reshape((GRID_ROWS, GRID_COLS))
            new3_t = truth_T["new_affected_3"].reshape((GRID_ROWS, GRID_COLS))
            new6_t = truth_T["new_affected_6"].reshape((GRID_ROWS, GRID_COLS))

            for strat in ALL_CONTAINMENT_STRATEGIES:
                t_strat_start = time.perf_counter()
                units = [u.copy() for u in base_units]
                suppressed = np.zeros((GRID_ROWS, GRID_COLS), dtype=bool)
                suppressed_30m = np.zeros((GRID_ROWS, GRID_COLS), dtype=bool)
                total_exp_prev = 0.0
                cd_viol = 0
                alloc_conf = 0
                stabilities: List[float] = []

                # Simulate 6 steps (60 min) of causal containment dispatch from checkpoint T
                for h in range(1, 7):
                    plan = allocate_units_for_checkpoint(
                        strategy=strat,
                        units=units,
                        recon=recon,
                        forecast=f_main,
                        terrain=terrain,
                        weather_now=w_now,
                        already_suppressed=suppressed,
                        ensemble_mean_std=ens_tuple,
                    )
                    total_exp_prev += plan.expected_prevented_spread_total
                    cd_viol += plan.cooldown_violations
                    alloc_conf += plan.allocation_conflicts
                    stabilities.append(plan.decision_stability)
                    _, step_cd_v = step_units_one_timestep(units, plan.decisions, terrain, suppressed)
                    cd_viol += step_cd_v
                    if h == 3:
                        suppressed_30m = suppressed.copy()
                strat_elapsed = float(time.perf_counter() - t_strat_start)

                n_sup = int(suppressed.sum())
                # Post-hoc counterfactual evaluation against CAL01 truth
                true_hit_30 = int(np.sum(suppressed_30m & ((new3_t == 1) | (aff_now_t == 1))))
                true_hit_60 = int(np.sum(suppressed & ((new6_t == 1) | (aff_now_t == 1))))
                false_int = int(np.sum(suppressed & (new6_t == 0) & (aff_now_t == 0)))
                false_int_rate = float(false_int / n_sup) if n_sup > 0 else 0.0

                base_new_30 = int(new3_t.sum())
                base_new_60 = int(new6_t.sum())
                base_cum_60 = int(aff_now_t.sum()) + base_new_60
                rem_new_30 = max(0, base_new_30 - int(np.sum(suppressed_30m & (new3_t == 1))))
                rem_new_60 = max(0, base_new_60 - int(np.sum(suppressed & (new6_t == 1))))
                rem_cum_60 = max(0, base_cum_60 - true_hit_60)
                containment_rate = float(true_hit_60 / max(base_cum_60, 1))

                total_cap = sum(u.suppression_capacity for u in units)
                used_cap = sum(u.cells_suppressed for u in units)
                travel_m = sum(u.travel_distance_m for u in units)

                strat_records[strat].append(
                    {
                        "checkpoint_step": T,
                        "cumulative_affected_cells": rem_cum_60,
                        "newly_affected_30m_cells": rem_new_30,
                        "newly_affected_60m_cells": rem_new_60,
                        "containment_rate": containment_rate,
                        "suppressed_cells": n_sup,
                        "travel_distance_m": float(travel_m),
                        "resource_utilisation": float(used_cap / max(total_cap, 1)),
                        "cooldown_violations": cd_viol,
                        "allocation_conflicts": alloc_conf,
                        "expected_prevented_spread": float(total_exp_prev),
                        "actual_prevented_30m": int(np.sum(suppressed_30m & (new3_t == 1))),
                        "actual_prevented_60m": int(np.sum(suppressed & (new6_t == 1))),
                        "actual_true_hits_60m": true_hit_60,
                        "decision_stability": float(np.mean(stabilities)),
                        "false_intervention_rate": false_int_rate,
                        "runtime_seconds": strat_elapsed,
                    }
                )

        summary: Dict[str, Any] = {}
        for strat, recs in strat_records.items():
            summary[strat] = {
                "mean_cumulative_affected_cells": float(np.mean([r["cumulative_affected_cells"] for r in recs])),
                "mean_newly_affected_30m": float(np.mean([r["newly_affected_30m_cells"] for r in recs])),
                "mean_newly_affected_60m": float(np.mean([r["newly_affected_60m_cells"] for r in recs])),
                "mean_containment_rate": float(np.mean([r["containment_rate"] for r in recs])),
                "mean_suppressed_cells": float(np.mean([r["suppressed_cells"] for r in recs])),
                "mean_travel_distance_m": float(np.mean([r["travel_distance_m"] for r in recs])),
                "mean_resource_utilisation": float(np.mean([r["resource_utilisation"] for r in recs])),
                "total_cooldown_violations": int(sum(r["cooldown_violations"] for r in recs)),
                "total_allocation_conflicts": int(sum(r["allocation_conflicts"] for r in recs)),
                "mean_expected_prevented_spread": float(np.mean([r["expected_prevented_spread"] for r in recs])),
                "mean_actual_prevented_30m": float(np.mean([r["actual_prevented_30m"] for r in recs])),
                "mean_actual_prevented_60m": float(np.mean([r["actual_prevented_60m"] for r in recs])),
                "mean_actual_true_hits_60m": float(np.mean([r["actual_true_hits_60m"] for r in recs])),
                "mean_decision_stability": float(np.mean([r["decision_stability"] for r in recs])),
                "mean_false_intervention_rate": float(np.mean([r["false_intervention_rate"] for r in recs])),
                "total_runtime_seconds": float(sum(r["runtime_seconds"] for r in recs)),
                "mean_runtime_seconds": float(np.mean([r["runtime_seconds"] for r in recs])),
                "per_checkpoint": recs,
            }
        results_by_forecast_and_strategy[f_method] = summary

    return {
        "scenario": CALIBRATION_SCENARIO,
        "checkpoints": list(sorted_ckpts),
        "forecast_methods": list(forecast_methods),
        "results": results_by_forecast_and_strategy,
    }
