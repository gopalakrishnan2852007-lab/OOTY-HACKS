"""Multi-agent firefighting coordination engine integrated with FireSimulator.

Uses the existing FireSimulator API directly:
    - States: FireState.UNBURNED (0), BURNING (1), BURNED (2), CONTAINED (3)
    - Spread & context: sim.compute_ignition_probabilities(state), sim.compute_neighbor_features(state)
    - State updates: sim.apply_containment(state, burn_age, ContainmentAction(...))
    - Fire advance: sim.step(state, burn_age, rng)

Reproducibility & stochasticity:
    - Unit assignment, clustering, movement, tie-breaking, and suppression are
      100% deterministic.
    - The ONLY stochastic operation during multi-step runs is FireSimulator.step(),
      which draws uniform random numbers from `np.random.default_rng(seed)`.
    - Identical inputs and seeds produce bit-for-bit identical trajectories and logs.

Disclaimer:
    Coordinates synthetic cellular-automata agents for prototyping and decision
    support ONLY. NOT an autonomous real-world firefighting controller and NOT
    validated against real wildfire suppression operations.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from backend.simulation.config import ContainmentAction, FireState
from backend.simulation.fire_simulator import NEIGHBORS_8, FireSimulator


class UnitStatus(str, Enum):
    """Lifecycle states for a firefighting unit."""

    AVAILABLE = "AVAILABLE"
    MOVING = "MOVING"
    FIGHTING = "FIGHTING"
    COOLDOWN = "COOLDOWN"
    RETURNING = "RETURNING"


VALID_STATUS_TRANSITIONS: Dict[UnitStatus, Tuple[UnitStatus, ...]] = {
    UnitStatus.AVAILABLE: (UnitStatus.AVAILABLE, UnitStatus.MOVING, UnitStatus.FIGHTING, UnitStatus.RETURNING),
    UnitStatus.MOVING: (UnitStatus.MOVING, UnitStatus.FIGHTING, UnitStatus.AVAILABLE, UnitStatus.RETURNING),
    UnitStatus.FIGHTING: (UnitStatus.FIGHTING, UnitStatus.COOLDOWN, UnitStatus.MOVING, UnitStatus.AVAILABLE, UnitStatus.RETURNING),
    UnitStatus.COOLDOWN: (UnitStatus.COOLDOWN, UnitStatus.AVAILABLE, UnitStatus.RETURNING),
    UnitStatus.RETURNING: (UnitStatus.RETURNING, UnitStatus.AVAILABLE, UnitStatus.MOVING),
}


@dataclass(frozen=True)
class PredictiveV2Config:
    """Configurable parameters for predictive_interception_v2."""

    lookahead_steps: int = 2
    reassignment_margin: float = 0.35
    min_direct_attack_units: int = 1
    direct_attack_burning_threshold: int = 4
    barrier_lead_cells: float = 2.5
    barrier_half_span: int = 3
    distance_weight: float = 0.35
    slope_weight: float = 0.25

    def __post_init__(self) -> None:
        if self.lookahead_steps < 1:
            raise ValueError("lookahead_steps must be >= 1")
        if self.reassignment_margin < 0.0:
            raise ValueError("reassignment_margin must be >= 0.0")
        if self.min_direct_attack_units < 0:
            raise ValueError("min_direct_attack_units must be >= 0")
        if self.direct_attack_burning_threshold < 0:
            raise ValueError("direct_attack_burning_threshold must be >= 0")
        if self.barrier_lead_cells < 1.0:
            raise ValueError("barrier_lead_cells must be >= 1.0")
        if self.barrier_half_span < 1:
            raise ValueError("barrier_half_span must be >= 1")
        if self.distance_weight < 0.0 or self.slope_weight < 0.0:
            raise ValueError("distance_weight and slope_weight must be >= 0.0")


@dataclass
class FirefightingUnit:
    """State and capability definition for a single firefighting agent."""

    unit_id: str
    row: int
    col: int
    speed_cells_per_step: float = 2.0
    suppression_capacity: int = 4
    remaining_capacity: Optional[int] = None
    operating_range_cells: float = 1.5
    cooldown_steps: int = 2
    cooldown_remaining: int = 0
    status: UnitStatus = UnitStatus.AVAILABLE
    assigned_target: Optional[Tuple[int, int]] = None
    travel_distance_cells: float = 0.0
    travel_distance_m: float = 0.0
    cells_suppressed: int = 0
    base_position: Optional[Tuple[int, int]] = None
    assigned_role: Optional[str] = None
    assigned_reason: Optional[str] = None
    assigned_utility: float = 0.0

    def __post_init__(self) -> None:
        if not self.unit_id or not str(self.unit_id).strip():
            raise ValueError("unit_id must be a non-empty string")
        if isinstance(self.row, bool) or isinstance(self.col, bool):
            raise ValueError("row and col must be integers, not bool")
        self.row = int(self.row)
        self.col = int(self.col)
        if self.speed_cells_per_step <= 0.0 or not np.isfinite(self.speed_cells_per_step):
            raise ValueError(f"speed_cells_per_step must be positive, got {self.speed_cells_per_step}")
        if isinstance(self.suppression_capacity, bool) or int(self.suppression_capacity) < 1:
            raise ValueError(f"suppression_capacity must be an integer >= 1, got {self.suppression_capacity}")
        self.suppression_capacity = int(self.suppression_capacity)
        if self.remaining_capacity is None:
            self.remaining_capacity = self.suppression_capacity
        else:
            self.remaining_capacity = int(self.remaining_capacity)
            if not (0 <= self.remaining_capacity <= self.suppression_capacity):
                raise ValueError(
                    f"remaining_capacity ({self.remaining_capacity}) must be within [0, {self.suppression_capacity}]"
                )
        if self.operating_range_cells < 0.0 or not np.isfinite(self.operating_range_cells):
            raise ValueError(f"operating_range_cells must be non-negative, got {self.operating_range_cells}")
        if isinstance(self.cooldown_steps, bool) or int(self.cooldown_steps) < 0:
            raise ValueError(f"cooldown_steps must be an integer >= 0, got {self.cooldown_steps}")
        self.cooldown_steps = int(self.cooldown_steps)
        if isinstance(self.cooldown_remaining, bool) or int(self.cooldown_remaining) < 0:
            raise ValueError(f"cooldown_remaining must be >= 0, got {self.cooldown_remaining}")
        self.cooldown_remaining = int(self.cooldown_remaining)
        if not isinstance(self.status, UnitStatus):
            self.status = UnitStatus(self.status)
        if self.base_position is None:
            self.base_position = (self.row, self.col)
        else:
            self.base_position = (int(self.base_position[0]), int(self.base_position[1]))

    def validate_bounds(self, rows: int, cols: int) -> None:
        if not (0 <= self.row < rows and 0 <= self.col < cols):
            raise ValueError(
                f"Unit '{self.unit_id}' position ({self.row}, {self.col}) is outside grid ({rows}, {cols})"
            )
        br, bc = self.base_position  # type: ignore[misc]
        if not (0 <= br < rows and 0 <= bc < cols):
            raise ValueError(
                f"Unit '{self.unit_id}' base_position ({br}, {bc}) is outside grid ({rows}, {cols})"
            )

    def transition_to(self, new_status: UnitStatus) -> None:
        allowed = VALID_STATUS_TRANSITIONS[self.status]
        if new_status not in allowed:
            raise ValueError(
                f"Invalid status transition for unit '{self.unit_id}': "
                f"{self.status.value} -> {new_status.value}"
            )
        self.status = new_status

    def clone(self) -> "FirefightingUnit":
        return FirefightingUnit(
            unit_id=self.unit_id,
            row=self.row,
            col=self.col,
            speed_cells_per_step=self.speed_cells_per_step,
            suppression_capacity=self.suppression_capacity,
            remaining_capacity=self.remaining_capacity,
            operating_range_cells=self.operating_range_cells,
            cooldown_steps=self.cooldown_steps,
            cooldown_remaining=self.cooldown_remaining,
            status=self.status,
            assigned_target=self.assigned_target,
            travel_distance_cells=self.travel_distance_cells,
            travel_distance_m=self.travel_distance_m,
            cells_suppressed=self.cells_suppressed,
            base_position=self.base_position,
            assigned_role=self.assigned_role,
            assigned_reason=self.assigned_reason,
            assigned_utility=self.assigned_utility,
        )

    def snapshot(self, step_distance_cells: float = 0.0, step_distance_m: float = 0.0) -> Dict[str, Any]:
        return {
            "unit_id": self.unit_id,
            "row": self.row,
            "col": self.col,
            "status": self.status.value,
            "assigned_target": list(self.assigned_target) if self.assigned_target is not None else None,
            "assigned_role": self.assigned_role,
            "assigned_reason": self.assigned_reason,
            "remaining_capacity": self.remaining_capacity,
            "suppression_capacity": self.suppression_capacity,
            "cooldown_remaining": self.cooldown_remaining,
            "step_distance_cells": round(step_distance_cells, 4),
            "step_distance_m": round(step_distance_m, 2),
            "cumulative_distance_cells": round(self.travel_distance_cells, 4),
            "cumulative_distance_m": round(self.travel_distance_m, 2),
            "cells_suppressed_total": self.cells_suppressed,
        }


def _euclidean_distance(a: Tuple[int, int], b: Tuple[int, int]) -> float:
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def move_unit_toward(
    unit: FirefightingUnit,
    target: Tuple[int, int],
    rows: int,
    cols: int,
    cell_size_m: float,
) -> Tuple[float, float]:
    """Move a unit deterministically toward target without teleporting or leaving grid.

    Selects the reachable integer grid cell within Euclidean distance
    <= `unit.speed_cells_per_step` that minimizes remaining distance to `target`
    (tie-breaking deterministically by `(dist_to_target, row, col)`).
    """
    tr, tc = int(target[0]), int(target[1])
    if not (0 <= tr < rows and 0 <= tc < cols):
        raise ValueError(f"Target coordinate ({tr}, {tc}) is outside grid ({rows}, {cols})")
    unit.validate_bounds(rows, cols)

    curr = (unit.row, unit.col)
    if curr == (tr, tc):
        return 0.0, 0.0

    max_step = float(unit.speed_cells_per_step)
    rad = int(np.floor(max_step)) + 1
    best_cell = curr
    best_key = (_euclidean_distance(curr, (tr, tc)), curr[0], curr[1])

    r_lo = max(0, unit.row - rad)
    r_hi = min(rows - 1, unit.row + rad)
    c_lo = max(0, unit.col - rad)
    c_hi = min(cols - 1, unit.col + rad)

    for nr in range(r_lo, r_hi + 1):
        for nc in range(c_lo, c_hi + 1):
            step_d = float(np.hypot(nr - unit.row, nc - unit.col))
            if step_d > max_step + 1e-9:
                continue
            rem_d = float(np.hypot(tr - nr, tc - nc))
            key = (rem_d, nr, nc)
            if key < best_key:
                best_key = key
                best_cell = (nr, nc)

    actual_cells = _euclidean_distance(curr, best_cell)
    actual_m = actual_cells * float(cell_size_m)
    unit.row, unit.col = best_cell
    unit.travel_distance_cells += actual_cells
    unit.travel_distance_m += actual_m
    return actual_cells, actual_m


def _cluster_burning_incidents(
    burning_mask: np.ndarray,
) -> List[Dict[str, Any]]:
    """Group adjacent burning cells (8-connected) into distinct fire incidents."""
    rows, cols = burning_mask.shape
    visited = np.zeros_like(burning_mask, dtype=bool)
    incidents: List[Dict[str, Any]] = []
    incident_id = 0

    for r in range(rows):
        for c in range(cols):
            if not burning_mask[r, c] or visited[r, c]:
                continue
            queue: deque[Tuple[int, int]] = deque([(r, c)])
            visited[r, c] = True
            cells: List[Tuple[int, int]] = []
            while queue:
                cr, cc = queue.popleft()
                cells.append((cr, cc))
                for dr, dc, *_ in NEIGHBORS_8:
                    nr, nc = cr + dr, cc + dc
                    if 0 <= nr < rows and 0 <= nc < cols and burning_mask[nr, nc] and not visited[nr, nc]:
                        visited[nr, nc] = True
                        queue.append((nr, nc))
            centroid_r = round(float(np.mean([p[0] for p in cells])), 2)
            centroid_c = round(float(np.mean([p[1] for p in cells])), 2)
            incidents.append(
                {
                    "incident_id": incident_id,
                    "cell_count": len(cells),
                    "centroid": [centroid_r, centroid_c],
                    "cells": sorted(cells),
                }
            )
            incident_id += 1
    return incidents


def identify_fire_targets(
    sim: FireSimulator,
    state: np.ndarray,
    *,
    lookahead_steps: int = 2,
    top_k_risk: int = 32,
) -> Dict[str, Any]:
    """Identify burning incidents, active front, high-risk neighbors, and interception targets.

    Uses actual FireSimulator spread probabilities and environment fields ONLY.
    Never fabricates wind, terrain, or prediction values.
    """
    burning_mask = state == int(FireState.BURNING)
    unburned_mask = state == int(FireState.UNBURNED)
    burnable_mask = sim.env.fuel_type != 0

    incidents = _cluster_burning_incidents(burning_mask)
    active_burning_cells: List[Tuple[int, int]] = [
        (int(r), int(c)) for r, c in np.argwhere(burning_mask)
    ]

    nbr = sim.compute_neighbor_features(state)
    front_mask = unburned_mask & burnable_mask & (nbr["burning_neighbors_count"] > 0)
    fire_front_cells: List[Tuple[int, int]] = [
        (int(r), int(c)) for r, c in np.argwhere(front_mask)
    ]

    p_step1 = sim.compute_ignition_probabilities(state)
    front_scored = sorted(
        ((float(p_step1[r, c]), r, c) for r, c in fire_front_cells),
        key=lambda item: (-item[0], item[1], item[2]),
    )
    high_risk_neighbors: List[Tuple[Tuple[int, int], float]] = [
        ((r, c), round(prob, 4)) for prob, r, c in front_scored[:top_k_risk]
    ]

    # Deterministic expected-risk lookahead (no random draws, no fabricated data!)
    prediction_reliable = True
    prediction_reason = "ok"
    interception_candidates: List[Tuple[Tuple[int, int], float]] = []

    if not active_burning_cells:
        prediction_reliable = False
        prediction_reason = "no_active_burning_cells"
    elif not (
        np.all(np.isfinite(sim.env.wind_speed_ms))
        and np.all(np.isfinite(sim.env.wind_direction_deg))
        and np.all(np.isfinite(sim.env.elevation_m))
    ):
        prediction_reliable = False
        prediction_reason = "non_finite_environment_fields"
    else:
        # Iteratively propagate expected ignition risk without mutating `state`
        expected_burn = burning_mask.astype(np.float64)
        cumulative_risk = np.zeros_like(expected_burn)
        sim_state = state.copy()

        for _ in range(max(1, int(lookahead_steps))):
            p_curr = sim.compute_ignition_probabilities(sim_state)
            # Only unburned burnable cells qualify as interception firebreaks
            candidate_risk = np.where(unburned_mask & burnable_mask, p_curr, 0.0)
            cumulative_risk = np.maximum(cumulative_risk, candidate_risk)
            # Deterministically expand cells exceeding a modest propagation threshold
            expand = unburned_mask & burnable_mask & (p_curr >= 0.25)
            if not np.any(expand):
                break
            sim_state = np.where(expand, int(FireState.BURNING), sim_state)

        # Interception prefers cells at step 2+ (ahead of immediate front) if available,
        # falling back to highest-risk front cells when spread is slow.
        ahead_mask = unburned_mask & burnable_mask & (~front_mask) & (cumulative_risk > 0.0)
        if np.any(ahead_mask):
            pts = np.argwhere(ahead_mask)
            scored = sorted(
                ((float(cumulative_risk[int(r), int(c)]), int(r), int(c)) for r, c in pts),
                key=lambda item: (-item[0], item[1], item[2]),
            )
            interception_candidates = [((r, c), round(prob, 4)) for prob, r, c in scored[:top_k_risk]]
        elif high_risk_neighbors and high_risk_neighbors[0][1] > 0.0:
            interception_candidates = list(high_risk_neighbors)
        else:
            prediction_reliable = False
            prediction_reason = "zero_predicted_spread_probability"

    return {
        "incidents": incidents,
        "incident_count": len(incidents),
        "active_burning_cells": active_burning_cells,
        "fire_front_cells": fire_front_cells,
        "high_risk_neighbors": high_risk_neighbors,
        "interception_candidates": interception_candidates,
        "prediction_reliable": prediction_reliable,
        "prediction_reason": prediction_reason,
    }


def _bridge_to_4_connected(
    raw_cells: Sequence[Tuple[int, int]],
    rows: int,
    cols: int,
    fuel_type: np.ndarray,
) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
    """Convert an ordered polyline of grid cells into a 4-connected barrier (no diagonal gaps).

    Between any diagonal step (dr=+-1, dc=+-1), inserts an orthogonal corner
    cell so 8-connected fire cannot jump diagonally between adjacent barrier cells.
    Returns (connected_burnable_cells, non_burnable_or_skipped_cells).
    """
    if not raw_cells:
        return [], []
    connected: List[Tuple[int, int]] = []
    skipped_non_burnable: List[Tuple[int, int]] = []

    def add_cell(pt: Tuple[int, int]) -> None:
        r, c = pt
        if not (0 <= r < rows and 0 <= c < cols):
            return
        if int(fuel_type[r, c]) == 0:
            if pt not in skipped_non_burnable:
                skipped_non_burnable.append(pt)
            return
        if pt not in connected:
            connected.append(pt)

    prev: Optional[Tuple[int, int]] = None
    for pt in raw_cells:
        if prev is not None and abs(pt[0] - prev[0]) == 1 and abs(pt[1] - prev[1]) == 1:
            # Prefer orthogonal bridge inside bounds & burnable to prevent diagonal leakage
            bridge_a = (prev[0], pt[1])
            bridge_b = (pt[0], prev[1])
            if 0 <= bridge_a[0] < rows and 0 <= bridge_a[1] < cols and int(fuel_type[bridge_a[0], bridge_a[1]]) != 0:
                add_cell(bridge_a)
            elif 0 <= bridge_b[0] < rows and 0 <= bridge_b[1] < cols and int(fuel_type[bridge_b[0], bridge_b[1]]) != 0:
                add_cell(bridge_b)
        add_cell(pt)
        prev = pt

    return connected, skipped_non_burnable


def _check_4_connected(cells: Sequence[Tuple[int, int]]) -> bool:
    """Return True if every cell is orthogonally connected to the rest (no diagonal gaps)."""
    if len(cells) <= 1:
        return True
    cell_set = set(cells)
    visited = {cells[0]}
    queue: deque[Tuple[int, int]] = deque([cells[0]])
    while queue:
        r, c = queue.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nxt = (r + dr, c + dc)
            if nxt in cell_set and nxt not in visited:
                visited.add(nxt)
                queue.append(nxt)
    return len(visited) == len(cell_set)


def plan_contiguous_firebreak(
    sim: FireSimulator,
    state: np.ndarray,
    targets_info: Dict[str, Any],
    *,
    lead_cells: float = 2.5,
    half_span: int = 3,
) -> Dict[str, Any]:
    """Plan a 4-connected barrier perpendicular to the actual predicted propagation corridor.

    Uses ONLY real FireSimulator ignition probabilities and environment wind fields.
    Never fabricates wind or terrain values.
    """
    burning_cells: List[Tuple[int, int]] = targets_info["active_burning_cells"]
    if not burning_cells:
        return {
            "reliable": False,
            "reason": "no_active_burning_cells",
            "barrier_cells": [],
            "requested_cells_count": 0,
            "clipped_by_boundary": False,
            "clipped_cells_count": 0,
            "non_burnable_skipped_count": 0,
            "is_4_connected": True,
            "has_diagonal_gaps": False,
        }

    if not (
        np.all(np.isfinite(sim.env.wind_speed_ms))
        and np.all(np.isfinite(sim.env.wind_direction_deg))
        and np.all(np.isfinite(sim.env.elevation_m))
    ):
        return {
            "reliable": False,
            "reason": "non_finite_environment_fields",
            "barrier_cells": [],
            "requested_cells_count": 0,
            "clipped_by_boundary": False,
            "clipped_cells_count": 0,
            "non_burnable_skipped_count": 0,
            "is_4_connected": True,
            "has_diagonal_gaps": False,
        }

    burn_r = np.array([p[0] for p in burning_cells], dtype=np.float64)
    burn_c = np.array([p[1] for p in burning_cells], dtype=np.float64)
    centroid_r = float(np.mean(burn_r))
    centroid_c = float(np.mean(burn_c))

    # Derive propagation direction from probability-weighted front displacement
    p_grid = sim.compute_ignition_probabilities(state)
    unburned_burnable = (state == int(FireState.UNBURNED)) & (sim.env.fuel_type != 0)
    p_weights = np.where(unburned_burnable, p_grid, 0.0)
    total_p = float(np.sum(p_weights))

    dir_r, dir_c = 0.0, 0.0
    direction_source = "none"
    if total_p > 1e-6:
        pts = np.argwhere(p_weights > 0.0)
        ws = p_weights[pts[:, 0], pts[:, 1]]
        target_r = float(np.sum(pts[:, 0] * ws) / total_p)
        target_c = float(np.sum(pts[:, 1] * ws) / total_p)
        vr, vc = target_r - centroid_r, target_c - centroid_c
        mag = float(np.hypot(vr, vc))
        if mag > 1e-6:
            dir_r, dir_c = vr / mag, vc / mag
            direction_source = "probability_weighted_front"

    if direction_source == "none":
        u_east, v_north = sim.env.wind_toward_vectors()
        mean_u = float(np.mean(u_east[burn_r.astype(int), burn_c.astype(int)]))
        mean_v = float(np.mean(v_north[burn_r.astype(int), burn_c.astype(int)]))
        wmag = float(np.hypot(mean_u, mean_v))
        if wmag > 1e-6:
            dir_r, dir_c = -mean_v / wmag, mean_u / wmag
            direction_source = "observed_wind_toward_vector"

    if direction_source == "none":
        return {
            "reliable": False,
            "reason": "no_propagation_direction_from_probabilities_or_wind",
            "barrier_cells": [],
            "requested_cells_count": 0,
            "clipped_by_boundary": False,
            "clipped_cells_count": 0,
            "non_burnable_skipped_count": 0,
            "is_4_connected": True,
            "has_diagonal_gaps": False,
        }

    # Anchor ahead of the furthest burning cell along the propagation direction
    projections = (burn_r - centroid_r) * dir_r + (burn_c - centroid_c) * dir_c
    max_proj = float(np.max(projections))
    anchor_r = centroid_r + (max_proj + lead_cells) * dir_r
    anchor_c = centroid_c + (max_proj + lead_cells) * dir_c

    perp_r, perp_c = -dir_c, dir_r
    requested_raw: List[Tuple[int, int]] = []
    seen_req: Set[Tuple[int, int]] = set()
    # Sample at 0.5-cell spacing to ensure no missed intermediate pixel before 4-bridging
    sample_count = int(half_span * 4) + 1
    for offset in np.linspace(-half_span, half_span, sample_count):
        rr = int(round(anchor_r + offset * perp_r))
        cc = int(round(anchor_c + offset * perp_c))
        pt = (rr, cc)
        if pt not in seen_req:
            seen_req.add(pt)
            requested_raw.append(pt)

    in_bounds_raw = [pt for pt in requested_raw if 0 <= pt[0] < sim.rows and 0 <= pt[1] < sim.cols]
    clipped_count = len(requested_raw) - len(in_bounds_raw)
    clipped_by_boundary = clipped_count > 0

    connected_cells, skipped_nb = _bridge_to_4_connected(
        in_bounds_raw, sim.rows, sim.cols, sim.env.fuel_type
    )
    # Only keep unburned cells (never overwrite already burning/burned/contained cells)
    barrier_cells = [
        pt for pt in connected_cells if int(state[pt[0], pt[1]]) == int(FireState.UNBURNED)
    ]
    is_4_conn = _check_4_connected(barrier_cells)
    # A contiguous non-empty 4-connected barrier has zero diagonal gaps
    has_diag_gaps = not is_4_conn

    return {
        "reliable": len(barrier_cells) > 0,
        "reason": "ok" if barrier_cells else "no_unburned_burnable_barrier_cells_in_bounds",
        "direction_source": direction_source,
        "propagation_unit_dr_dc": [round(dir_r, 4), round(dir_c, 4)],
        "anchor_cell": [int(round(anchor_r)), int(round(anchor_c))],
        "requested_cells_count": len(requested_raw),
        "barrier_cells": barrier_cells,
        "clipped_by_boundary": clipped_by_boundary,
        "clipped_cells_count": clipped_count,
        "non_burnable_skipped_count": len(skipped_nb),
        "is_4_connected": is_4_conn,
        "has_diagonal_gaps": has_diag_gaps,
    }


@dataclass
class IncidentBarrierPlan:
    """Persistent 4-connected barrier plan tied to a single connected fire incident."""

    plan_id: int
    incident_id: int
    anchor_cell: Tuple[int, int]
    barrier_cells: List[Tuple[int, int]]
    initial_cell_count: int
    created_step: int
    reference_centroid: Tuple[float, float]
    propagation_unit_dr_dc: Tuple[float, float] = (0.0, 0.0)
    direction_source: str = "none"
    clipped_by_boundary: bool = False
    clipped_cells_count: int = 0
    non_burnable_skipped_count: int = 0
    is_4_connected: bool = True
    has_diagonal_gaps: bool = False
    status: str = "ACTIVE"  # ACTIVE | COMPLETED | INVALIDATED
    invalidation_reason: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "plan_id": self.plan_id,
            "incident_id": self.incident_id,
            "anchor_cell": list(self.anchor_cell),
            "barrier_cells": [list(c) for c in self.barrier_cells],
            "initial_cell_count": self.initial_cell_count,
            "created_step": self.created_step,
            "reference_centroid": [round(self.reference_centroid[0], 2), round(self.reference_centroid[1], 2)],
            "propagation_unit_dr_dc": [round(self.propagation_unit_dr_dc[0], 4), round(self.propagation_unit_dr_dc[1], 4)],
            "direction_source": self.direction_source,
            "clipped_by_boundary": self.clipped_by_boundary,
            "clipped_cells_count": self.clipped_cells_count,
            "non_burnable_skipped_count": self.non_burnable_skipped_count,
            "is_4_connected": self.is_4_connected,
            "has_diagonal_gaps": self.has_diagonal_gaps,
            "status": self.status,
            "invalidation_reason": self.invalidation_reason,
        }


@dataclass(frozen=True)
class PredictiveV2_1Config(PredictiveV2Config):
    """Configurable parameters for predictive_interception_v2_1."""

    plan_drift_invalidate_cells: float = 8.0
    plan_breach_fraction: float = 0.50
    backfill_direct_ratio_threshold: float = 0.85

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.plan_drift_invalidate_cells <= 0.0:
            raise ValueError("plan_drift_invalidate_cells must be > 0")
        if not (0.0 < self.plan_breach_fraction <= 1.0):
            raise ValueError("plan_breach_fraction must be within (0, 1]")
        if self.backfill_direct_ratio_threshold < 0.0:
            raise ValueError("backfill_direct_ratio_threshold must be >= 0")


def _plan_barrier_for_incident_cells(
    sim: FireSimulator,
    state: np.ndarray,
    incident: Dict[str, Any],
    *,
    plan_id: int,
    created_step: int,
    lead_cells: float = 2.5,
    half_span: int = 3,
) -> Optional[IncidentBarrierPlan]:
    """Create a 4-connected barrier plan strictly for ONE connected fire incident."""
    inc_cells: List[Tuple[int, int]] = incident["cells"]
    if not inc_cells:
        return None
    if not (
        np.all(np.isfinite(sim.env.wind_speed_ms))
        and np.all(np.isfinite(sim.env.wind_direction_deg))
        and np.all(np.isfinite(sim.env.elevation_m))
    ):
        return None

    burn_r = np.array([p[0] for p in inc_cells], dtype=np.float64)
    burn_c = np.array([p[1] for p in inc_cells], dtype=np.float64)
    centroid_r = float(np.mean(burn_r))
    centroid_c = float(np.mean(burn_c))

    # Local propagation direction strictly from neighbors of THIS incident + local wind
    p_grid = sim.compute_ignition_probabilities(state)
    inc_set = set(inc_cells)
    local_nbrs: List[Tuple[int, int, float]] = []
    seen_nbrs: Set[Tuple[int, int]] = set()
    for cr, cc in inc_cells:
        for dr, dc, *_ in NEIGHBORS_8:
            nr, nc = cr + dr, cc + dc
            if (
                0 <= nr < sim.rows
                and 0 <= nc < sim.cols
                and (nr, nc) not in seen_nbrs
                and (nr, nc) not in inc_set
                and int(state[nr, nc]) == int(FireState.UNBURNED)
                and int(sim.env.fuel_type[nr, nc]) != 0
            ):
                seen_nbrs.add((nr, nc))
                prob = float(p_grid[nr, nc])
                if prob > 0.0:
                    local_nbrs.append((nr, nc, prob))

    dir_r, dir_c = 0.0, 0.0
    direction_source = "none"
    if local_nbrs:
        tot_p = sum(item[2] for item in local_nbrs)
        if tot_p > 1e-6:
            tr = sum(item[0] * item[2] for item in local_nbrs) / tot_p
            tc = sum(item[1] * item[2] for item in local_nbrs) / tot_p
            vr, vc = tr - centroid_r, tc - centroid_c
            mag = float(np.hypot(vr, vc))
            if mag > 1e-6:
                dir_r, dir_c = vr / mag, vc / mag
                direction_source = "incident_probability_weighted_front"

    if direction_source == "none":
        u_east, v_north = sim.env.wind_toward_vectors()
        mean_u = float(np.mean(u_east[burn_r.astype(int), burn_c.astype(int)]))
        mean_v = float(np.mean(v_north[burn_r.astype(int), burn_c.astype(int)]))
        wmag = float(np.hypot(mean_u, mean_v))
        if wmag > 1e-6:
            dir_r, dir_c = -mean_v / wmag, mean_u / wmag
            direction_source = "incident_wind_toward_vector"

    if direction_source == "none":
        return None

    projections = (burn_r - centroid_r) * dir_r + (burn_c - centroid_c) * dir_c
    max_proj = float(np.max(projections))
    anchor_r = centroid_r + (max_proj + lead_cells) * dir_r
    anchor_c = centroid_c + (max_proj + lead_cells) * dir_c

    perp_r, perp_c = -dir_c, dir_r
    requested_raw: List[Tuple[int, int]] = []
    seen_req: Set[Tuple[int, int]] = set()
    for offset in np.linspace(-half_span, half_span, int(half_span * 4) + 1):
        rr = int(round(anchor_r + offset * perp_r))
        cc = int(round(anchor_c + offset * perp_c))
        pt = (rr, cc)
        if pt not in seen_req:
            seen_req.add(pt)
            requested_raw.append(pt)

    in_bounds_raw = [pt for pt in requested_raw if 0 <= pt[0] < sim.rows and 0 <= pt[1] < sim.cols]
    clipped_count = len(requested_raw) - len(in_bounds_raw)
    connected, skipped_nb = _bridge_to_4_connected(
        in_bounds_raw, sim.rows, sim.cols, sim.env.fuel_type
    )
    barrier_cells = [
        pt for pt in connected if int(state[pt[0], pt[1]]) == int(FireState.UNBURNED)
    ]
    if not barrier_cells:
        return None
    is_4_conn = _check_4_connected(barrier_cells)
    return IncidentBarrierPlan(
        plan_id=plan_id,
        incident_id=int(incident["incident_id"]),
        anchor_cell=(int(round(anchor_r)), int(round(anchor_c))),
        barrier_cells=barrier_cells,
        initial_cell_count=len(barrier_cells),
        created_step=created_step,
        reference_centroid=(centroid_r, centroid_c),
        propagation_unit_dr_dc=(dir_r, dir_c),
        direction_source=direction_source,
        clipped_by_boundary=clipped_count > 0,
        clipped_cells_count=clipped_count,
        non_burnable_skipped_count=len(skipped_nb),
        is_4_connected=is_4_conn,
        has_diagonal_gaps=not is_4_conn,
        status="ACTIVE",
    )


@dataclass(frozen=True)
class PredictiveV2_2Config(PredictiveV2_1Config):
    """Configurable parameters for predictive_interception_v2_2."""

    nose_priority_weight: float = 0.70
    threat_priority_weight: float = 0.30
    penetration_dot_threshold: float = 0.25
    penetration_lateral_radius: float = 4.0

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.nose_priority_weight < 0.0 or self.threat_priority_weight < 0.0:
            raise ValueError("nose_priority_weight and threat_priority_weight must be >= 0")
        if self.penetration_dot_threshold <= 0.0:
            raise ValueError("penetration_dot_threshold must be > 0")
        if self.penetration_lateral_radius < 1.0:
            raise ValueError("penetration_lateral_radius must be >= 1.0")


def _barrier_nose_priority(
    plan: IncidentBarrierPlan,
    pt: Tuple[int, int],
    p_grid: np.ndarray,
    cfg: PredictiveV2_2Config,
) -> float:
    """Score barrier cell urgency prioritizing the downwind crossing center over outer flanks.

    Derived strictly from each incident's own `anchor_cell` and
    `propagation_unit_dr_dc` (works for ANY wind direction, zero West-to-East assumption).
    """
    dir_r, dir_c = plan.propagation_unit_dr_dc
    perp_r, perp_c = -dir_c, dir_r
    ar, ac = plan.anchor_cell
    lateral_dist = abs((pt[0] - ar) * perp_r + (pt[1] - ac) * perp_c)
    center_score = 1.0 / (1.0 + 0.85 * lateral_dist)
    threat = float(p_grid[pt[0], pt[1]])
    return float(cfg.nose_priority_weight * center_score + cfg.threat_priority_weight * threat)


@dataclass(frozen=True)
class PredictiveV2_3Config(PredictiveV2_2Config):
    """Configurable parameters for predictive_interception_v2_3.

    Adds a resource-aware Direct-Attack-First gate on top of V2.2's
    downwind-nose-first barrier planning and breach-penetration invalidation.
    """

    small_fire_direct_threshold: int = 4
    high_front_direct_threshold: int = 10
    high_spread_prob_threshold: float = 0.45
    high_wind_direct_ms: float = 10.5
    extreme_wind_full_direct_ms: float = 12.0
    max_predictive_units_high_threat: int = 1
    allow_gate_override_moving_barrier: bool = True
    multi_incident_direct_reserve: bool = True

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.small_fire_direct_threshold < 0:
            raise ValueError("small_fire_direct_threshold must be >= 0")
        if self.high_front_direct_threshold < 1:
            raise ValueError("high_front_direct_threshold must be >= 1")
        if not (0.0 <= self.high_spread_prob_threshold <= 1.0):
            raise ValueError("high_spread_prob_threshold must be within [0, 1]")
        if self.high_wind_direct_ms < 0.0:
            raise ValueError("high_wind_direct_ms must be >= 0")
        if self.extreme_wind_full_direct_ms < self.high_wind_direct_ms:
            raise ValueError("extreme_wind_full_direct_ms must be >= high_wind_direct_ms")
        if self.max_predictive_units_high_threat < 0:
            raise ValueError("max_predictive_units_high_threat must be >= 0")


def evaluate_direct_attack_gate(
    sim: FireSimulator,
    state: np.ndarray,
    targets_info: Dict[str, Any],
    p_grid: np.ndarray,
    *,
    eligible_count: int,
    has_reliable_barriers: bool,
    cfg: PredictiveV2_3Config,
) -> Dict[str, Any]:
    """Evaluate active-fire threat and compute direct-attack vs predictive allocation.

    Uses strictly actual simulator state, ignition probabilities, and wind speed.
    Makes no assumptions about wind direction or scenario names.
    """
    active_burning: List[Tuple[int, int]] = list(targets_info["active_burning_cells"])
    front_cells: List[Tuple[int, int]] = list(targets_info["fire_front_cells"])
    incidents: List[Dict[str, Any]] = list(targets_info["incidents"])

    burning_count = len(active_burning)
    front_count = len(front_cells)
    incident_count = len(incidents)

    front_probs = (
        np.array([float(p_grid[r, c]) for r, c in front_cells], dtype=np.float64)
        if front_cells
        else np.zeros(0, dtype=np.float64)
    )
    max_spread_prob = float(np.max(front_probs)) if front_probs.size > 0 else 0.0
    mean_spread_prob = float(np.mean(front_probs)) if front_probs.size > 0 else 0.0

    burn_winds = (
        np.array([float(sim.env.wind_speed_ms[r, c]) for r, c in active_burning], dtype=np.float64)
        if active_burning
        else np.zeros(0, dtype=np.float64)
    )
    finite_winds = burn_winds[np.isfinite(burn_winds)]
    active_wind_mean = float(np.mean(finite_winds)) if finite_winds.size > 0 else 0.0
    active_wind_max = float(np.max(finite_winds)) if finite_winds.size > 0 else 0.0

    # Per-incident threat ranking (highest threat first)
    incident_threats: List[Dict[str, Any]] = []
    unburned_burnable = (state == int(FireState.UNBURNED)) & (sim.env.fuel_type != 0)
    for inc in incidents:
        inc_cells: List[Tuple[int, int]] = list(inc["cells"])
        inc_front_set: Set[Tuple[int, int]] = set()
        for cr, cc in inc_cells:
            for dr, dc, *_ in NEIGHBORS_8:
                nr, nc = cr + dr, cc + dc
                if 0 <= nr < sim.rows and 0 <= nc < sim.cols and unburned_burnable[nr, nc]:
                    inc_front_set.add((nr, nc))
        inc_probs = (
            np.array([float(p_grid[r, c]) for r, c in inc_front_set], dtype=np.float64)
            if inc_front_set
            else np.zeros(0, dtype=np.float64)
        )
        inc_w = np.array(
            [float(sim.env.wind_speed_ms[r, c]) for r, c in inc_cells], dtype=np.float64
        )
        inc_fw = inc_w[np.isfinite(inc_w)]
        i_smax = float(np.max(inc_probs)) if inc_probs.size > 0 else 0.0
        i_smean = float(np.mean(inc_probs)) if inc_probs.size > 0 else 0.0
        i_wmean = float(np.mean(inc_fw)) if inc_fw.size > 0 else 0.0
        threat_score = (
            len(inc_cells) * (0.40 + 0.60 * i_smean)
            + 0.50 * len(inc_front_set) * i_smax
            + 0.15 * i_wmean
        )
        incident_threats.append(
            {
                "incident_id": int(inc["incident_id"]),
                "burning_cells": len(inc_cells),
                "front_cells": len(inc_front_set),
                "max_spread_prob": round(i_smax, 4),
                "mean_spread_prob": round(i_smean, 4),
                "wind_mean_ms": round(i_wmean, 3),
                "threat_score": round(float(threat_score), 4),
                "cells": inc_cells,
            }
        )
    incident_threats.sort(key=lambda x: (-x["threat_score"], -x["burning_cells"], x["incident_id"]))

    gate_reasons: List[str] = []
    if burning_count == 0 or eligible_count <= 0:
        return {
            "gate_active": False,
            "gate_reasons": ["no_active_burning_or_eligible_units"],
            "burning_cells": burning_count,
            "front_cells": front_count,
            "incident_count": incident_count,
            "eligible_units": eligible_count,
            "max_spread_prob": round(max_spread_prob, 4),
            "mean_spread_prob": round(mean_spread_prob, 4),
            "active_wind_mean_ms": round(active_wind_mean, 3),
            "active_wind_max_ms": round(active_wind_max, 3),
            "desired_direct_units": 0,
            "predictive_allowed": False,
            "incident_threats": incident_threats,
        }

    # Base hybrid reserve (matches V2.2 floor when threat is moderate/low)
    desired_direct = max(cfg.min_direct_attack_units, eligible_count // 2)
    gate_active = False

    if not has_reliable_barriers:
        desired_direct = eligible_count
        gate_active = True
        gate_reasons.append("no_reliable_barriers")
    elif eligible_count == 1:
        desired_direct = 1
        gate_active = True
        gate_reasons.append("single_eligible_unit")
    else:
        # 1. Small/incipient active fire core: cover every burning cell first; surplus units may intercept
        if burning_count <= cfg.small_fire_direct_threshold:
            core_need = min(eligible_count, max(cfg.min_direct_attack_units, burning_count))
            if core_need > desired_direct:
                desired_direct = core_need
            gate_active = True
            gate_reasons.append(f"incipient_fire_core({burning_count}<={cfg.small_fire_direct_threshold})")

        # 2. Multi-incident contention: reserve at least 1 direct unit per active incident before barriers
        if cfg.multi_incident_direct_reserve and incident_count >= 2:
            inc_need = min(eligible_count, incident_count)
            if inc_need > desired_direct:
                desired_direct = inc_need
            gate_active = True
            gate_reasons.append(f"multi_incident_contention({incident_count}_incidents)")

        # 3. High spread / large front / high wind threat gating
        if (
            active_wind_mean >= cfg.extreme_wind_full_direct_ms
            and max_spread_prob >= cfg.high_spread_prob_threshold
        ):
            desired_direct = eligible_count
            gate_active = True
            gate_reasons.append(
                f"extreme_wind_overrun_risk(wind={active_wind_mean:.2f}>={cfg.extreme_wind_full_direct_ms:.1f},p={max_spread_prob:.2f})"
            )
        elif (
            front_count >= cfg.high_front_direct_threshold
            or max_spread_prob >= cfg.high_spread_prob_threshold
            or (active_wind_mean >= cfg.high_wind_direct_ms and burning_count >= 2)
        ):
            ht_need = max(
                cfg.min_direct_attack_units,
                eligible_count - cfg.max_predictive_units_high_threat,
            )
            if ht_need > desired_direct:
                desired_direct = ht_need
            gate_active = True
            if front_count >= cfg.high_front_direct_threshold:
                gate_reasons.append(f"large_front({front_count}>={cfg.high_front_direct_threshold})")
            if max_spread_prob >= cfg.high_spread_prob_threshold:
                gate_reasons.append(f"high_spread_prob({max_spread_prob:.2f}>={cfg.high_spread_prob_threshold:.2f})")
            if active_wind_mean >= cfg.high_wind_direct_ms and burning_count >= 2:
                gate_reasons.append(f"high_wind({active_wind_mean:.2f}>={cfg.high_wind_direct_ms:.1f})")

    desired_direct = min(eligible_count, max(cfg.min_direct_attack_units, desired_direct))
    predictive_allowed = has_reliable_barriers and (desired_direct < eligible_count)
    if not gate_reasons:
        gate_reasons.append("direct_coverage_sufficient")

    return {
        "gate_active": gate_active,
        "gate_reasons": gate_reasons,
        "burning_cells": burning_count,
        "front_cells": front_count,
        "incident_count": incident_count,
        "eligible_units": eligible_count,
        "max_spread_prob": round(max_spread_prob, 4),
        "mean_spread_prob": round(mean_spread_prob, 4),
        "active_wind_mean_ms": round(active_wind_mean, 3),
        "active_wind_max_ms": round(active_wind_max, 3),
        "desired_direct_units": desired_direct,
        "predictive_allowed": predictive_allowed,
        "incident_threats": incident_threats,
    }


@dataclass(frozen=True)
class PredictiveV2_4Config(PredictiveV2_3Config):
    """Configurable parameters for predictive_interception_v2_4.

    Addresses V2.3 diagnostic findings via:
        1. Normalised fire-front threat (probability- and fleet-weighted, not raw count)
        2. Utility- and reachability-safe gate overrides with full decision logging
        3. Continuous front-weighted wind threat (direction-agnostic, no brittle cutoff)
        4. Stronger hysteresis with stable local utility baseline
        5. Independent per-incident gating
    """

    normalized_front_threat_high: float = 0.35
    wind_reference_ms: float = 12.0
    continuous_wind_threat_high: float = 0.38
    continuous_wind_threat_extreme: float = 0.62
    direct_reassignment_margin: float = 0.70
    predictive_reassignment_margin: float = 0.55
    override_min_utility_ratio: float = 1.15
    override_close_barrier_ratio: float = 1.50
    override_protect_barrier_distance_cells: float = 3.0
    override_max_direct_distance_cells: float = 12.0
    urgent_unreachable_distance_cells: float = 20.0
    single_incident_allow_hybrid: bool = True

    def __post_init__(self) -> None:
        super().__post_init__()
        if not (0.0 <= self.normalized_front_threat_high <= 1.5):
            raise ValueError("normalized_front_threat_high must be within [0, 1.5]")
        if self.wind_reference_ms <= 0.0:
            raise ValueError("wind_reference_ms must be > 0")
        if self.continuous_wind_threat_high < 0.0:
            raise ValueError("continuous_wind_threat_high must be >= 0")
        if self.continuous_wind_threat_extreme < self.continuous_wind_threat_high:
            raise ValueError(
                "continuous_wind_threat_extreme must be >= continuous_wind_threat_high"
            )
        if self.direct_reassignment_margin < 0.0 or self.predictive_reassignment_margin < 0.0:
            raise ValueError("reassignment margins must be >= 0")
        if self.override_min_utility_ratio < 0.0:
            raise ValueError("override_min_utility_ratio must be >= 0")
        if self.override_close_barrier_ratio < self.override_min_utility_ratio:
            raise ValueError(
                "override_close_barrier_ratio must be >= override_min_utility_ratio"
            )
        if self.override_protect_barrier_distance_cells < 0.0:
            raise ValueError("override_protect_barrier_distance_cells must be >= 0")
        if self.override_max_direct_distance_cells <= 0.0:
            raise ValueError("override_max_direct_distance_cells must be > 0")
        if self.urgent_unreachable_distance_cells <= 0.0:
            raise ValueError("urgent_unreachable_distance_cells must be > 0")


def _plan_matches_incident(
    plan: IncidentBarrierPlan,
    incident: Dict[str, Any],
) -> bool:
    """Match an active barrier plan to a disconnected incident spatially."""
    if plan.incident_id == int(incident["incident_id"]):
        return True
    pr, pc = plan.reference_centroid
    ir, ic = incident["centroid"]
    assoc_radius = max(10.0, 2.5 * float(np.sqrt(max(1, int(incident["cell_count"])))))
    return _euclidean_distance((pr, pc), (float(ir), float(ic))) <= assoc_radius


def evaluate_per_incident_gates(
    sim: FireSimulator,
    state: np.ndarray,
    targets_info: Dict[str, Any],
    p_grid: np.ndarray,
    active_plans: Sequence[IncidentBarrierPlan],
    *,
    eligible_count: int,
    cfg: PredictiveV2_4Config,
) -> Dict[str, Any]:
    """Evaluate normalised front threat, continuous wind threat, and gating PER incident.

    Uses actual simulator state, spread probabilities, and wind speed only.
    No fixed wind direction and no scenario-name assumptions.
    """
    incidents: List[Dict[str, Any]] = list(targets_info["incidents"])
    incident_count = len(incidents)
    unburned_burnable = (state == int(FireState.UNBURNED)) & (sim.env.fuel_type != 0)
    fuel_mask = sim.env.fuel_type != 0

    if incident_count == 0 or eligible_count <= 0:
        return {
            "gate_active": False,
            "gate_reasons": ["no_active_burning_or_eligible_units"],
            "incident_count": incident_count,
            "eligible_units": eligible_count,
            "burning_cells": len(targets_info["active_burning_cells"]),
            "desired_direct_units": 0,
            "predictive_allowed": False,
            "incident_gates": [],
            "max_normalized_front_threat": 0.0,
            "max_continuous_wind_threat": 0.0,
        }

    incident_gates: List[Dict[str, Any]] = []
    for inc in incidents:
        iid = int(inc["incident_id"])
        inc_cells: List[Tuple[int, int]] = list(inc["cells"])
        front_set: Set[Tuple[int, int]] = set()
        for cr, cc in inc_cells:
            for dr, dc, *_ in NEIGHBORS_8:
                nr, nc = cr + dr, cc + dc
                if 0 <= nr < sim.rows and 0 <= nc < sim.cols and unburned_burnable[nr, nc]:
                    front_set.add((nr, nc))

        front_list = sorted(front_set)
        if front_list:
            f_probs = np.array([float(p_grid[r, c]) for r, c in front_list], dtype=np.float64)
            f_winds = np.array(
                [float(sim.env.wind_speed_ms[r, c]) for r, c in front_list], dtype=np.float64
            )
            f_winds = np.where(np.isfinite(f_winds), f_winds, 0.0)
            eligible_front_count = int(np.sum(f_probs > 0.0))
            expected_new_ignitions = float(np.sum(f_probs))
            mean_p = float(np.mean(f_probs))
            max_p = float(np.max(f_probs))
            if expected_new_ignitions > 1e-6:
                front_weighted_wind_ms = float(np.sum(f_probs * f_winds) / expected_new_ignitions)
            else:
                front_weighted_wind_ms = float(np.mean(f_winds))
        else:
            eligible_front_count = 0
            expected_new_ignitions = 0.0
            mean_p = 0.0
            max_p = 0.0
            inc_w = np.array(
                [float(sim.env.wind_speed_ms[r, c]) for r, c in inc_cells], dtype=np.float64
            )
            inc_fw = inc_w[np.isfinite(inc_w)]
            front_weighted_wind_ms = float(np.mean(inc_fw)) if inc_fw.size > 0 else 0.0

        # 1. Normalised fire-front threat (probability- and fleet-weighted, NOT raw count)
        spread_intensity = expected_new_ignitions / float(max(1, eligible_count))
        normalized_front_threat = (
            0.55 * mean_p + 0.45 * min(1.0, spread_intensity / 3.0)
        )

        # 3. Continuous front-weighted wind threat (direction-agnostic, no brittle cutoff)
        prob_factor = 0.65 * mean_p + 0.35 * max_p
        continuous_wind_threat = (front_weighted_wind_ms / cfg.wind_reference_ms) * prob_factor

        # Does THIS incident have at least one valid active barrier cell?
        matching_plans = [p for p in active_plans if _plan_matches_incident(p, inc)]
        has_inc_plan = any(
            int(state[pt[0], pt[1]]) == int(FireState.UNBURNED) and bool(fuel_mask[pt[0], pt[1]])
            for p in matching_plans
            for pt in p.barrier_cells
        )

        inc_reasons: List[str] = []
        if not has_inc_plan:
            inc_mode = "direct_only"
            inc_reasons.append("no_valid_incident_barrier")
        elif continuous_wind_threat >= cfg.continuous_wind_threat_extreme:
            inc_mode = "direct_only"
            inc_reasons.append(
                f"extreme_continuous_wind_threat({continuous_wind_threat:.2f}>={cfg.continuous_wind_threat_extreme:.2f})"
            )
        elif (
            cfg.multi_incident_direct_reserve
            and incident_count >= 2
            and eligible_count <= incident_count
        ):
            inc_mode = "direct_only"
            inc_reasons.append(f"multi_incident_fleet_saturated({incident_count}_inc/{eligible_count}_units)")
        elif (
            normalized_front_threat >= cfg.normalized_front_threat_high
            or continuous_wind_threat >= cfg.continuous_wind_threat_high
            or len(inc_cells) <= cfg.small_fire_direct_threshold
        ):
            inc_mode = "hybrid_contain"
            if normalized_front_threat >= cfg.normalized_front_threat_high:
                inc_reasons.append(
                    f"high_normalized_front_threat({normalized_front_threat:.2f}>={cfg.normalized_front_threat_high:.2f})"
                )
            if continuous_wind_threat >= cfg.continuous_wind_threat_high:
                inc_reasons.append(
                    f"high_continuous_wind_threat({continuous_wind_threat:.2f}>={cfg.continuous_wind_threat_high:.2f})"
                )
            if len(inc_cells) <= cfg.small_fire_direct_threshold:
                inc_reasons.append(
                    f"incipient_incident_core({len(inc_cells)}<={cfg.small_fire_direct_threshold})"
                )
        else:
            inc_mode = "predictive_eligible"
            inc_reasons.append("low_threat_predictive_allowed")

        inc_threat_score = (
            len(inc_cells) * (0.35 + 0.65 * mean_p)
            + 0.75 * expected_new_ignitions
            + 0.50 * continuous_wind_threat
        )
        incident_gates.append(
            {
                "incident_id": iid,
                "burning_cells": len(inc_cells),
                "front_cells": len(front_list),
                "eligible_front_cells": eligible_front_count,
                "expected_new_ignitions": round(expected_new_ignitions, 4),
                "mean_spread_prob": round(mean_p, 4),
                "max_spread_prob": round(max_p, 4),
                "spread_intensity": round(spread_intensity, 4),
                "normalized_front_threat": round(float(normalized_front_threat), 4),
                "front_weighted_wind_ms": round(front_weighted_wind_ms, 3),
                "continuous_wind_threat": round(float(continuous_wind_threat), 4),
                "has_valid_barrier_plan": has_inc_plan,
                "incident_mode": inc_mode,
                "predictive_allowed": inc_mode != "direct_only",
                "desired_direct_units": 0,  # filled below during fleet budgeting
                "gate_reasons": inc_reasons,
                "threat_score": round(float(inc_threat_score), 4),
                "cells": inc_cells,
            }
        )

    incident_gates.sort(key=lambda x: (-x["threat_score"], -x["burning_cells"], x["incident_id"]))

    # Allocate direct-attack reserve proportionally using each incident's OWN mode
    remaining = eligible_count
    for ig in incident_gates:
        if remaining <= 0:
            ig["desired_direct_units"] = 0
            continue
        if incident_count == 1:
            if ig["incident_mode"] == "direct_only" or eligible_count == 1:
                alloc = eligible_count
            elif ig["incident_mode"] == "hybrid_contain" and cfg.single_incident_allow_hybrid:
                alloc = max(
                    cfg.min_direct_attack_units,
                    eligible_count - max(1, cfg.max_predictive_units_high_threat),
                )
                # For very small calm single fires (e.g., 1 cell), 1 direct suffices
                if ig["burning_cells"] == 1 and ig["continuous_wind_threat"] < cfg.continuous_wind_threat_high:
                    alloc = 1
            elif ig["incident_mode"] == "predictive_eligible":
                alloc = max(cfg.min_direct_attack_units, min(ig["burning_cells"], max(1, eligible_count // 2)))
                if alloc >= eligible_count and ig["has_valid_barrier_plan"]:
                    alloc = max(cfg.min_direct_attack_units, eligible_count - 1)
            else:
                alloc = max(cfg.min_direct_attack_units, eligible_count - 1)
            ig["desired_direct_units"] = min(remaining, max(cfg.min_direct_attack_units, alloc))
            remaining -= ig["desired_direct_units"]
        else:
            # Multi-incident: guarantee 1 direct unit per incident (highest threat first)
            ig["desired_direct_units"] = 1
            remaining -= 1

    # Allocate any leftover direct slots ONLY to incidents whose own gate demands direct_only
    if remaining > 0 and incident_count >= 2:
        for ig in incident_gates:
            if remaining <= 0:
                break
            if ig["incident_mode"] == "direct_only":
                ig["desired_direct_units"] += 1
                remaining -= 1

    total_desired_direct = min(eligible_count, sum(int(ig["desired_direct_units"]) for ig in incident_gates))
    # For single-incident or multi-incident with surplus units, allow predictive on eligible incidents
    any_pred_allowed = any(bool(ig["predictive_allowed"]) for ig in incident_gates) and (
        total_desired_direct < eligible_count
    )
    summary_reasons: List[str] = []
    for ig in incident_gates:
        summary_reasons.append(f"inc{ig['incident_id']}:{ig['incident_mode']}({','.join(ig['gate_reasons'])})")

    return {
        "gate_active": any(ig["incident_mode"] != "predictive_eligible" for ig in incident_gates),
        "gate_reasons": summary_reasons,
        "incident_count": incident_count,
        "eligible_units": eligible_count,
        "burning_cells": len(targets_info["active_burning_cells"]),
        "desired_direct_units": total_desired_direct,
        "predictive_allowed": any_pred_allowed,
        "max_normalized_front_threat": round(
            max((ig["normalized_front_threat"] for ig in incident_gates), default=0.0), 4
        ),
        "max_continuous_wind_threat": round(
            max((ig["continuous_wind_threat"] for ig in incident_gates), default=0.0), 4
        ),
        "incident_gates": incident_gates,
    }


def detect_barrier_penetration(
    plan: IncidentBarrierPlan,
    state: np.ndarray,
    *,
    dot_threshold: float = 0.25,
    lateral_radius: float = 4.0,
) -> Optional[Dict[str, Any]]:
    """Detect genuine downwind penetration across an active barrier plan.

    Returns penetration details ONLY when:
      1. At least one cell in `plan.barrier_cells` is BURNING (1) or BURNED (2), AND
      2. At least one currently BURNING cell lies strictly on the DOWNWIND side
         of that breached barrier cell (positive dot product along the plan's
         actual propagation vector) within `lateral_radius` cells laterally.

    Does NOT trigger if a barrier cell merely ignites without downwind crossing.
    """
    dir_r, dir_c = plan.propagation_unit_dr_dc
    if float(np.hypot(dir_r, dir_c)) < 1e-6:
        return None
    perp_r, perp_c = -dir_c, dir_r

    breached_cells = [
        pt for pt in plan.barrier_cells
        if int(state[pt[0], pt[1]]) in (int(FireState.BURNING), int(FireState.BURNED))
    ]
    if not breached_cells:
        return None

    burning_pts = np.argwhere(state == int(FireState.BURNING))
    if len(burning_pts) == 0:
        return None

    for br, bc in breached_cells:
        for nr, nc in burning_pts:
            ir, ic = int(nr), int(nc)
            if (ir, ic) == (br, bc):
                continue
            dr, dc = float(ir - br), float(ic - bc)
            fwd = dr * dir_r + dc * dir_c
            lat = abs(dr * perp_r + dc * perp_c)
            if fwd > dot_threshold and lat <= lateral_radius and np.hypot(dr, dc) <= lateral_radius + 2.0:
                return {
                    "breached_cell": [br, bc],
                    "downwind_burning_cell": [ir, ic],
                    "forward_projection_cells": round(fwd, 3),
                    "lateral_offset_cells": round(lat, 3),
                }
    return None


def update_incident_barrier_plans(
    sim: FireSimulator,
    state: np.ndarray,
    incidents: Sequence[Dict[str, Any]],
    existing_plans: List[IncidentBarrierPlan],
    *,
    step_idx: int,
    next_plan_id: int,
    cfg: PredictiveV2_1Config,
    enable_penetration_check: bool = False,
) -> Tuple[List[IncidentBarrierPlan], int, List[Dict[str, Any]]]:
    """Maintain persistent barrier plans per incident, replacing only when invalidated."""
    events: List[Dict[str, Any]] = []
    active_plans = [p for p in existing_plans if p.status == "ACTIVE"]

    matched_incident_ids: Set[int] = set()
    kept_plans: List[IncidentBarrierPlan] = []

    for plan in active_plans:
        # Match to nearest current incident centroid within a sane spatial association radius
        best_inc: Optional[Dict[str, Any]] = None
        best_dist = float("inf")
        for inc in incidents:
            if int(inc["incident_id"]) in matched_incident_ids:
                continue
            ic_r, ic_c = float(inc["centroid"][0]), float(inc["centroid"][1])
            dist = float(np.hypot(ic_r - plan.reference_centroid[0], ic_c - plan.reference_centroid[1]))
            assoc_radius = max(12.0, 2.5 * float(np.sqrt(max(1, inc["cell_count"]))))
            if dist <= assoc_radius and dist < best_dist:
                best_dist = dist
                best_inc = inc

        if best_inc is None:
            plan.status = "COMPLETED"
            plan.invalidation_reason = "incident_extinguished_or_merged"
            events.append({"plan_id": plan.plan_id, "event": "COMPLETED", "reason": plan.invalidation_reason})
            continue

        matched_incident_ids.add(int(best_inc["incident_id"]))
        plan.incident_id = int(best_inc["incident_id"])

        remaining_unburned = [
            pt for pt in plan.barrier_cells
            if int(state[pt[0], pt[1]]) == int(FireState.UNBURNED) and int(sim.env.fuel_type[pt[0], pt[1]]) != 0
        ]
        breached_count = sum(
            1 for pt in plan.barrier_cells
            if int(state[pt[0], pt[1]]) in (int(FireState.BURNING), int(FireState.BURNED))
        )
        breached_frac = float(breached_count / max(1, plan.initial_cell_count))

        if enable_penetration_check and isinstance(cfg, PredictiveV2_2Config):
            pen = detect_barrier_penetration(
                plan,
                state,
                dot_threshold=cfg.penetration_dot_threshold,
                lateral_radius=cfg.penetration_lateral_radius,
            )
            if pen is not None:
                plan.status = "INVALIDATED"
                plan.invalidation_reason = (
                    f"barrier_penetration_detected (breached={pen['breached_cell']}, "
                    f"downwind={pen['downwind_burning_cell']})"
                )
                events.append(
                    {
                        "plan_id": plan.plan_id,
                        "timestep": step_idx,
                        "event": "INVALIDATED",
                        "reason": plan.invalidation_reason,
                        "penetration": pen,
                    }
                )
                matched_incident_ids.discard(int(best_inc["incident_id"]))
                continue

        if breached_frac >= cfg.plan_breach_fraction:
            plan.status = "INVALIDATED"
            plan.invalidation_reason = f"barrier_breached ({breached_count}/{plan.initial_cell_count})"
            events.append({"plan_id": plan.plan_id, "event": "INVALIDATED", "reason": plan.invalidation_reason})
            matched_incident_ids.discard(int(best_inc["incident_id"]))
            continue
        if not remaining_unburned:
            plan.status = "COMPLETED"
            plan.invalidation_reason = "all_barrier_cells_completed_or_consumed"
            events.append({"plan_id": plan.plan_id, "event": "COMPLETED", "reason": plan.invalidation_reason})
            continue
        if best_dist >= cfg.plan_drift_invalidate_cells:
            plan.status = "INVALIDATED"
            plan.invalidation_reason = f"incident_centroid_shifted ({best_dist:.1f} cells)"
            events.append({"plan_id": plan.plan_id, "event": "INVALIDATED", "reason": plan.invalidation_reason})
            matched_incident_ids.discard(int(best_inc["incident_id"]))
            continue

        # Plan stays ACTIVE & persistent (do NOT rebuild!)
        kept_plans.append(plan)

    # Create new plans ONLY for unmatched active incidents
    for inc in incidents:
        iid = int(inc["incident_id"])
        if iid in matched_incident_ids:
            continue
        new_plan = _plan_barrier_for_incident_cells(
            sim,
            state,
            inc,
            plan_id=next_plan_id,
            created_step=step_idx,
            lead_cells=cfg.barrier_lead_cells,
            half_span=cfg.barrier_half_span,
        )
        if new_plan is not None:
            kept_plans.append(new_plan)
            events.append({"plan_id": new_plan.plan_id, "incident_id": iid, "event": "CREATED"})
            next_plan_id += 1

    return kept_plans, next_plan_id, events


@dataclass
class MultiAgentResult:
    """Outputs and per-timestep logs from a multi-agent simulation run."""

    strategy_requested: str
    states: np.ndarray
    step_logs: List[Dict[str, Any]]
    final_units: List[FirefightingUnit]
    summary: Dict[str, Any]
    seed: int
    stochasticity_note: str = (
        "Unit coordination, clustering, movement, and suppression are deterministic; "
        "only FireSimulator.step() draws stochastic ignition samples using np.random.default_rng(seed)."
    )


class MultiAgentCoordinator:
    """Coordinates multiple firefighting units across a FireSimulator grid."""

    def __init__(self, sim: FireSimulator) -> None:
        self.sim = sim
        self.rows = sim.rows
        self.cols = sim.cols
        self.cell_size_m = sim.cell_size_m

    def _validate_units(self, units: Sequence[FirefightingUnit]) -> List[FirefightingUnit]:
        seen_ids: Set[str] = set()
        cloned: List[FirefightingUnit] = []
        for u in units:
            if u.unit_id in seen_ids:
                raise ValueError(f"Duplicate unit_id detected: '{u.unit_id}'")
            seen_ids.add(u.unit_id)
            c = u.clone()
            c.validate_bounds(self.rows, self.cols)
            cloned.append(c)
        return cloned

    def _assign_conventional(
        self,
        units: List[FirefightingUnit],
        targets_info: Dict[str, Any],
        reserved_targets: Set[Tuple[int, int]],
    ) -> None:
        """Nearest-active-fire assignment avoiding duplicate targets across units."""
        candidates: List[Tuple[int, int]] = list(targets_info["active_burning_cells"])
        # If fewer burning cells than idle units, include immediate fire-front cells
        if len(candidates) < len(units):
            seen = set(candidates)
            for pt in targets_info["fire_front_cells"]:
                if pt not in seen:
                    candidates.append(pt)
                    seen.add(pt)

        for unit in sorted(units, key=lambda u: u.unit_id):
            if unit.status in (UnitStatus.COOLDOWN, UnitStatus.RETURNING):
                continue
            if unit.remaining_capacity is None or unit.remaining_capacity <= 0:
                continue
            # Keep valid existing target reserved if still active/front
            if unit.assigned_target in candidates:
                continue

            avail = [pt for pt in candidates if pt not in reserved_targets]
            if not avail:
                unit.assigned_target = None
                continue

            best = min(
                avail,
                key=lambda pt: (_euclidean_distance((unit.row, unit.col), pt), pt[0], pt[1]),
            )
            unit.assigned_target = best
            reserved_targets.add(best)

    def _assign_predictive(
        self,
        units: List[FirefightingUnit],
        targets_info: Dict[str, Any],
        reserved_targets: Set[Tuple[int, int]],
    ) -> Tuple[str, bool, Optional[str]]:
        """Assign units to predicted interception cells using risk, slope, and distance."""
        if not targets_info["prediction_reliable"] or not targets_info["interception_candidates"]:
            self._assign_conventional(units, targets_info, reserved_targets)
            return (
                "conventional_nearest",
                True,
                f"fallback_from_predictive:{targets_info['prediction_reason']}",
            )

        candidates_with_prob: List[Tuple[Tuple[int, int], float]] = targets_info["interception_candidates"]
        candidate_cells = {pt for pt, _ in candidates_with_prob}
        slope_grid = self.sim.env.slope_deg

        for unit in sorted(units, key=lambda u: u.unit_id):
            if unit.status in (UnitStatus.COOLDOWN, UnitStatus.RETURNING):
                continue
            if unit.remaining_capacity is None or unit.remaining_capacity <= 0:
                continue
            if unit.assigned_target in candidate_cells:
                continue

            avail = [(pt, prob) for pt, prob in candidates_with_prob if pt not in reserved_targets]
            if not avail:
                unit.assigned_target = None
                continue

            def score_target(item: Tuple[Tuple[int, int], float]) -> Tuple[float, int, int]:
                pt, prob = item
                dist = _euclidean_distance((unit.row, unit.col), pt)
                # Incorporate actual terrain slope accessibility penalty only when finite
                slope_val = float(slope_grid[pt[0], pt[1]])
                slope_penalty = (slope_val / 45.0) if np.isfinite(slope_val) else 0.0
                utility = prob / (1.0 + 0.35 * dist + 0.25 * slope_penalty)
                return (-utility, pt[0], pt[1])

            best_pt, _ = min(avail, key=score_target)
            unit.assigned_target = best_pt
            reserved_targets.add(best_pt)

        return "predictive_interception", False, None

    def _assign_predictive_v2(
        self,
        units: List[FirefightingUnit],
        state: np.ndarray,
        targets_info: Dict[str, Any],
        reserved_targets: Set[Tuple[int, int]],
        v2_cfg: PredictiveV2Config,
        barrier_plan: Dict[str, Any],
    ) -> Tuple[str, bool, Optional[str], List[Dict[str, Any]]]:
        """Hybrid direct-attack + committed hysteresis + 4-connected firebreak strategy."""
        reassignments: List[Dict[str, Any]] = []
        active_burning: List[Tuple[int, int]] = list(targets_info["active_burning_cells"])
        front_cells: List[Tuple[int, int]] = list(targets_info["fire_front_cells"])
        barrier_cells: List[Tuple[int, int]] = list(barrier_plan.get("barrier_cells", []))

        # Explicit fallback when predictive information is unavailable
        if not active_burning and not front_cells:
            self._assign_conventional(units, targets_info, reserved_targets)
            for u in units:
                if u.assigned_target is not None:
                    u.assigned_role = "fallback_conventional"
                    u.assigned_reason = "no_active_burning_cells"
            return (
                "conventional_nearest",
                True,
                f"fallback_from_predictive_v2:{targets_info['prediction_reason']}",
                reassignments,
            )

        slope_grid = self.sim.env.slope_deg
        p_grid = self.sim.compute_ignition_probabilities(state)

        def _utility(unit: FirefightingUnit, pt: Tuple[int, int], role: str) -> float:
            dist = _euclidean_distance((unit.row, unit.col), pt)
            slope_val = float(slope_grid[pt[0], pt[1]])
            slope_pen = (slope_val / 45.0) if np.isfinite(slope_val) else 0.0
            if role == "direct_attack":
                # Active burning cells carry high base urgency weighted by adjacent ignition potential
                nbr_threat = float(np.max([
                    p_grid[pt[0] + dr, pt[1] + dc]
                    for dr, dc, *_ in NEIGHBORS_8
                    if 0 <= pt[0] + dr < self.rows and 0 <= pt[1] + dc < self.cols
                ] + [0.25]))
                base_val = 0.65 + 0.35 * nbr_threat
            else:
                base_val = max(0.15, float(p_grid[pt[0], pt[1]]))
                if pt in barrier_cells:
                    base_val = max(base_val, 0.45)
            return base_val / (1.0 + v2_cfg.distance_weight * dist + v2_cfg.slope_weight * slope_pen)

        # Eligible units (not cooling down or returning, with remaining capacity)
        eligible = [
            u for u in sorted(units, key=lambda x: x.unit_id)
            if u.status not in (UnitStatus.COOLDOWN, UnitStatus.RETURNING)
            and (u.remaining_capacity or 0) > 0
        ]

        # Decide how many eligible units should perform direct attack vs predictive containment
        if not active_burning:
            desired_direct = 0
        elif len(eligible) == 1:
            desired_direct = 1
        elif len(active_burning) <= v2_cfg.direct_attack_burning_threshold:
            # Small incipient fire: prioritize direct attack, reserving 1 unit for barrier if reliable
            desired_direct = max(v2_cfg.min_direct_attack_units, len(eligible) - (1 if barrier_plan.get("reliable") else 0))
        else:
            # Larger advancing fire: split fleet between direct suppression and contiguous barrier
            desired_direct = max(v2_cfg.min_direct_attack_units, len(eligible) // 2)
            if not barrier_plan.get("reliable"):
                desired_direct = len(eligible)

        direct_pool: List[Tuple[int, int]] = list(active_burning)
        contain_pool: List[Tuple[int, int]] = (
            list(barrier_cells) if barrier_plan.get("reliable") else [pt for pt, _ in targets_info["high_risk_neighbors"]]
        )

        # Count currently committed valid direct-attack units
        committed_direct_count = 0
        for u in eligible:
            if u.assigned_target is not None:
                if u.assigned_role == "direct_attack" and int(state[u.assigned_target[0], u.assigned_target[1]]) == int(FireState.BURNING):
                    committed_direct_count += 1

        for u in eligible:
            # 1. Target commitment & hysteresis check for already-assigned units
            if u.assigned_target is not None:
                old_tgt = u.assigned_target
                old_role = u.assigned_role or ("direct_attack" if int(state[old_tgt[0], old_tgt[1]]) == int(FireState.BURNING) else "predictive_containment")
                old_util = _utility(u, old_tgt, old_role)
                u.assigned_utility = round(old_util, 4)

                # Evaluate if a dramatically better unreserved target justifies overriding commitment
                pool_check = direct_pool if old_role == "direct_attack" else contain_pool
                avail_alt = [pt for pt in pool_check if pt not in reserved_targets and pt != old_tgt]
                if avail_alt:
                    best_alt = max(
                        avail_alt,
                        key=lambda pt: (_utility(u, pt, old_role), -pt[0], -pt[1]),
                    )
                    best_alt_util = _utility(u, best_alt, old_role)
                    if old_util > 0.0 and best_alt_util >= (1.0 + v2_cfg.reassignment_margin) * old_util:
                        # Only allow hysteresis override when strictly exceeding margin
                        reserved_targets.discard(old_tgt)
                        reserved_targets.add(best_alt)
                        reassignments.append(
                            {
                                "unit_id": u.unit_id,
                                "old_target": list(old_tgt),
                                "new_target": list(best_alt),
                                "reason": f"utility_margin_exceeded (>={v2_cfg.reassignment_margin:.2f})",
                                "old_utility": round(old_util, 4),
                                "new_utility": round(best_alt_util, 4),
                            }
                        )
                        u.assigned_target = best_alt
                        u.assigned_role = old_role
                        u.assigned_reason = f"hysteresis_override_margin_{v2_cfg.reassignment_margin:.2f}"
                        u.assigned_utility = round(best_alt_util, 4)
                continue

            # 2. Fresh assignment for unassigned unit based on hybrid role budget
            want_direct = committed_direct_count < desired_direct and any(
                pt not in reserved_targets for pt in direct_pool
            )
            if want_direct:
                avail_d = [pt for pt in direct_pool if pt not in reserved_targets]
                best_d = max(
                    avail_d,
                    key=lambda pt: (_utility(u, pt, "direct_attack"), -pt[0], -pt[1]),
                )
                u.assigned_target = best_d
                u.assigned_role = "direct_attack"
                u.assigned_reason = (
                    "incipient_fire_direct_attack"
                    if len(active_burning) <= v2_cfg.direct_attack_burning_threshold
                    else "hybrid_direct_suppression_slot"
                )
                u.assigned_utility = round(_utility(u, best_d, "direct_attack"), 4)
                reserved_targets.add(best_d)
                committed_direct_count += 1
            else:
                avail_c = [pt for pt in contain_pool if pt not in reserved_targets]
                if avail_c:
                    best_c = max(
                        avail_c,
                        key=lambda pt: (_utility(u, pt, "predictive_containment"), -pt[0], -pt[1]),
                    )
                    u.assigned_target = best_c
                    u.assigned_role = "predictive_containment"
                    u.assigned_reason = (
                        "contiguous_barrier_interception"
                        if best_c in barrier_cells
                        else "high_risk_front_interception"
                    )
                    u.assigned_utility = round(_utility(u, best_c, "predictive_containment"), 4)
                    reserved_targets.add(best_c)
                else:
                    # Fallback to any remaining unreserved active burning cell
                    avail_d = [pt for pt in direct_pool if pt not in reserved_targets]
                    if avail_d:
                        best_d = max(
                            avail_d,
                            key=lambda pt: (_utility(u, pt, "direct_attack"), -pt[0], -pt[1]),
                        )
                        u.assigned_target = best_d
                        u.assigned_role = "direct_attack"
                        u.assigned_reason = "direct_attack_no_unreserved_barrier_cells"
                        u.assigned_utility = round(_utility(u, best_d, "direct_attack"), 4)
                        reserved_targets.add(best_d)
                    else:
                        u.assigned_target = None
                        u.assigned_role = None
                        u.assigned_reason = "no_unreserved_targets_available"
                        u.assigned_utility = 0.0

        return "predictive_interception_v2", False, None, reassignments

    def _assign_predictive_v2_1(
        self,
        units: List[FirefightingUnit],
        state: np.ndarray,
        targets_info: Dict[str, Any],
        reserved_targets: Set[Tuple[int, int]],
        v2_1_cfg: PredictiveV2_1Config,
        active_plans: List[IncidentBarrierPlan],
    ) -> Tuple[str, bool, Optional[str], Dict[Tuple[str, Tuple[int, int]], str]]:
        """V2.1: persistent per-incident barriers + stable hysteresis + direct-attack backfill."""
        active_burning: List[Tuple[int, int]] = list(targets_info["active_burning_cells"])
        front_cells: List[Tuple[int, int]] = list(targets_info["fire_front_cells"])
        reason_notes: Dict[Tuple[str, Tuple[int, int]], str] = {}

        if not active_burning and not front_cells:
            self._assign_conventional(units, targets_info, reserved_targets)
            for u in units:
                if u.assigned_target is not None:
                    u.assigned_role = "fallback_conventional"
                    u.assigned_reason = "no_active_burning_cells"
                    reason_notes[(u.unit_id, u.assigned_target)] = "fallback_no_active_fire"
            return (
                "conventional_nearest",
                True,
                f"fallback_from_predictive_v2_1:{targets_info['prediction_reason']}",
                reason_notes,
            )

        # Gather all valid unburned cells across persistent incident barrier plans
        all_plan_barrier_cells: Set[Tuple[int, int]] = set()
        for plan in active_plans:
            for pt in plan.barrier_cells:
                if int(state[pt[0], pt[1]]) == int(FireState.UNBURNED) and int(self.sim.env.fuel_type[pt[0], pt[1]]) != 0:
                    all_plan_barrier_cells.add(pt)

        has_reliable_barriers = len(all_plan_barrier_cells) > 0
        slope_grid = self.sim.env.slope_deg
        p_grid = self.sim.compute_ignition_probabilities(state)

        def _stable_utility(
            unit: FirefightingUnit,
            pt: Tuple[int, int],
            role: str,
            *,
            is_committed_target: bool = False,
        ) -> float:
            dist = _euclidean_distance((unit.row, unit.col), pt)
            slope_val = float(slope_grid[pt[0], pt[1]])
            slope_pen = (slope_val / 45.0) if np.isfinite(slope_val) else 0.0
            if role == "direct_attack":
                nbr_threat = float(max(
                    [
                        p_grid[pt[0] + dr, pt[1] + dc]
                        for dr, dc, *_ in NEIGHBORS_8
                        if 0 <= pt[0] + dr < self.rows and 0 <= pt[1] + dc < self.cols
                    ]
                    + [0.25]
                ))
                base_val = 0.65 + 0.35 * nbr_threat
            else:
                # Stable baseline: NEVER drop the containment bonus on a valid committed cell!
                base_val = max(0.15, float(p_grid[pt[0], pt[1]]))
                if pt in all_plan_barrier_cells or is_committed_target:
                    base_val = max(base_val, 0.45)
            return base_val / (1.0 + v2_1_cfg.distance_weight * dist + v2_1_cfg.slope_weight * slope_pen)

        eligible = [
            u for u in sorted(units, key=lambda x: x.unit_id)
            if u.status not in (UnitStatus.COOLDOWN, UnitStatus.RETURNING)
            and (u.remaining_capacity or 0) > 0
        ]

        if not active_burning:
            desired_direct = 0
        elif len(eligible) == 1:
            desired_direct = 1
        elif len(active_burning) <= v2_1_cfg.direct_attack_burning_threshold:
            desired_direct = max(
                v2_1_cfg.min_direct_attack_units,
                len(eligible) - (1 if has_reliable_barriers else 0),
            )
        else:
            desired_direct = max(v2_1_cfg.min_direct_attack_units, len(eligible) // 2)
            if not has_reliable_barriers:
                desired_direct = len(eligible)

        direct_pool = list(active_burning)
        contain_pool = (
            sorted(all_plan_barrier_cells)
            if has_reliable_barriers
            else [pt for pt, _ in targets_info["high_risk_neighbors"]]
        )

        committed_direct_units = [
            u for u in eligible
            if u.assigned_target is not None
            and u.assigned_role == "direct_attack"
            and int(state[u.assigned_target[0], u.assigned_target[1]]) == int(FireState.BURNING)
        ]
        committed_direct_count = len(committed_direct_units)

        # Step A: Evaluate existing committed targets with STABLE hysteresis (no cliff!)
        for u in eligible:
            if u.assigned_target is None:
                continue
            old_tgt = u.assigned_target
            old_role = u.assigned_role or (
                "direct_attack"
                if int(state[old_tgt[0], old_tgt[1]]) == int(FireState.BURNING)
                else "predictive_containment"
            )
            old_util = _stable_utility(u, old_tgt, old_role, is_committed_target=True)
            u.assigned_utility = round(old_util, 4)

            pool_check = direct_pool if old_role == "direct_attack" else contain_pool
            avail_alt = [pt for pt in pool_check if pt not in reserved_targets and pt != old_tgt]
            if avail_alt:
                best_alt = max(
                    avail_alt,
                    key=lambda pt: (_stable_utility(u, pt, old_role), -pt[0], -pt[1]),
                )
                best_alt_util = _stable_utility(u, best_alt, old_role)
                if old_util > 0.0 and best_alt_util >= (1.0 + v2_1_cfg.reassignment_margin) * old_util:
                    reserved_targets.discard(old_tgt)
                    reserved_targets.add(best_alt)
                    u.assigned_target = best_alt
                    u.assigned_role = old_role
                    u.assigned_reason = f"utility_margin_exceeded (>={v2_1_cfg.reassignment_margin:.2f})"
                    u.assigned_utility = round(best_alt_util, 4)
                    reason_notes[(u.unit_id, best_alt)] = (
                        f"utility_margin_exceeded ({old_util:.3f}->{best_alt_util:.3f})"
                    )

        # Step B: Assign any UNASSIGNED eligible units first (prioritizing unfilled direct_attack slots)
        for u in eligible:
            if u.assigned_target is not None:
                continue
            want_direct = committed_direct_count < desired_direct and any(
                pt not in reserved_targets for pt in direct_pool
            )
            if want_direct:
                avail_d = [pt for pt in direct_pool if pt not in reserved_targets]
                best_d = max(
                    avail_d,
                    key=lambda pt: (_stable_utility(u, pt, "direct_attack"), -pt[0], -pt[1]),
                )
                util_d = _stable_utility(u, best_d, "direct_attack")
                u.assigned_target = best_d
                u.assigned_role = "direct_attack"
                u.assigned_reason = (
                    "incipient_fire_direct_attack"
                    if len(active_burning) <= v2_1_cfg.direct_attack_burning_threshold
                    else "hybrid_direct_suppression_slot"
                )
                u.assigned_utility = round(util_d, 4)
                reserved_targets.add(best_d)
                committed_direct_count += 1
            else:
                avail_c = [pt for pt in contain_pool if pt not in reserved_targets]
                if avail_c:
                    best_c = max(
                        avail_c,
                        key=lambda pt: (_stable_utility(u, pt, "predictive_containment"), -pt[0], -pt[1]),
                    )
                    util_c = _stable_utility(u, best_c, "predictive_containment")
                    u.assigned_target = best_c
                    u.assigned_role = "predictive_containment"
                    u.assigned_reason = (
                        "persistent_incident_barrier"
                        if best_c in all_plan_barrier_cells
                        else "high_risk_front_interception"
                    )
                    u.assigned_utility = round(util_c, 4)
                    reserved_targets.add(best_c)
                else:
                    avail_d = [pt for pt in direct_pool if pt not in reserved_targets]
                    if avail_d:
                        best_d = max(
                            avail_d,
                            key=lambda pt: (_stable_utility(u, pt, "direct_attack"), -pt[0], -pt[1]),
                        )
                        util_d = _stable_utility(u, best_d, "direct_attack")
                        u.assigned_target = best_d
                        u.assigned_role = "direct_attack"
                        u.assigned_reason = "direct_attack_no_unreserved_barrier_cells"
                        u.assigned_utility = round(util_d, 4)
                        reserved_targets.add(best_d)
                        committed_direct_count += 1
                    else:
                        u.assigned_target = None
                        u.assigned_role = None
                        u.assigned_reason = "no_unreserved_targets_available"
                        u.assigned_utility = 0.0

        # Step C: Direct-attack backfill if direct slot is still under-filled
        # (Only pulls a containment unit NOT already in range of its barrier and when utility justifies it!)
        while committed_direct_count < desired_direct:
            avail_d = [pt for pt in direct_pool if pt not in reserved_targets]
            if not avail_d:
                break
            contain_candidates = [
                u for u in eligible
                if u.assigned_role == "predictive_containment"
                and u.assigned_target is not None
                and _euclidean_distance((u.row, u.col), u.assigned_target) > u.operating_range_cells + 1e-9
            ]
            if not contain_candidates:
                break

            best_swap: Optional[Tuple[float, FirefightingUnit, Tuple[int, int], float, float]] = None
            for u in contain_candidates:
                c_tgt = u.assigned_target  # type: ignore[assignment]
                c_util = _stable_utility(u, c_tgt, "predictive_containment", is_committed_target=True)
                best_d = max(
                    avail_d,
                    key=lambda pt: (_stable_utility(u, pt, "direct_attack"), -pt[0], -pt[1]),
                )
                d_util = _stable_utility(u, best_d, "direct_attack")
                must_fill = committed_direct_count < v2_1_cfg.min_direct_attack_units
                if (
                    d_util >= v2_1_cfg.backfill_direct_ratio_threshold * c_util
                    or (must_fill and len(active_burning) <= v2_1_cfg.direct_attack_burning_threshold)
                ):
                    ratio = d_util / max(c_util, 1e-6)
                    if best_swap is None or ratio > best_swap[0]:
                        best_swap = (ratio, u, best_d, c_util, d_util)

            if best_swap is None:
                break

            _, chosen_u, chosen_d, old_cu, new_du = best_swap
            old_ct = chosen_u.assigned_target  # type: ignore[assignment]
            reserved_targets.discard(old_ct)
            reserved_targets.add(chosen_d)
            chosen_u.assigned_target = chosen_d
            chosen_u.assigned_role = "direct_attack"
            chosen_u.assigned_reason = "direct_attack_backfill"
            chosen_u.assigned_utility = round(new_du, 4)
            reason_notes[(chosen_u.unit_id, chosen_d)] = (
                f"direct_attack_backfill ({old_cu:.3f}->{new_du:.3f})"
            )
            committed_direct_count += 1

        return "predictive_interception_v2_1", False, None, reason_notes

    def _assign_predictive_v2_2(
        self,
        units: List[FirefightingUnit],
        state: np.ndarray,
        targets_info: Dict[str, Any],
        reserved_targets: Set[Tuple[int, int]],
        v2_2_cfg: PredictiveV2_2Config,
        active_plans: List[IncidentBarrierPlan],
    ) -> Tuple[str, bool, Optional[str], Dict[Tuple[str, Tuple[int, int]], str]]:
        """V2.2: downwind-nose-first barrier priority + breach-penetration invalidation."""
        active_burning: List[Tuple[int, int]] = list(targets_info["active_burning_cells"])
        front_cells: List[Tuple[int, int]] = list(targets_info["fire_front_cells"])
        reason_notes: Dict[Tuple[str, Tuple[int, int]], str] = {}

        if not active_burning and not front_cells:
            self._assign_conventional(units, targets_info, reserved_targets)
            for u in units:
                if u.assigned_target is not None:
                    u.assigned_role = "fallback_conventional"
                    u.assigned_reason = "no_active_burning_cells"
                    reason_notes[(u.unit_id, u.assigned_target)] = "fallback_no_active_fire"
            return (
                "conventional_nearest",
                True,
                f"fallback_from_predictive_v2_2:{targets_info['prediction_reason']}",
                reason_notes,
            )

        p_grid = self.sim.compute_ignition_probabilities(state)
        cell_nose_score: Dict[Tuple[int, int], float] = {}
        all_plan_barrier_cells: Set[Tuple[int, int]] = set()
        for plan in active_plans:
            for pt in plan.barrier_cells:
                if int(state[pt[0], pt[1]]) == int(FireState.UNBURNED) and int(self.sim.env.fuel_type[pt[0], pt[1]]) != 0:
                    all_plan_barrier_cells.add(pt)
                    sc = _barrier_nose_priority(plan, pt, p_grid, v2_2_cfg)
                    if pt not in cell_nose_score or sc > cell_nose_score[pt]:
                        cell_nose_score[pt] = sc

        has_reliable_barriers = len(all_plan_barrier_cells) > 0
        slope_grid = self.sim.env.slope_deg

        def _utility_v2_2(
            unit: FirefightingUnit,
            pt: Tuple[int, int],
            role: str,
            *,
            is_committed_target: bool = False,
        ) -> float:
            dist = _euclidean_distance((unit.row, unit.col), pt)
            slope_val = float(slope_grid[pt[0], pt[1]])
            slope_pen = (slope_val / 45.0) if np.isfinite(slope_val) else 0.0
            if role == "direct_attack":
                nbr_threat = float(max(
                    [
                        p_grid[pt[0] + dr, pt[1] + dc]
                        for dr, dc, *_ in NEIGHBORS_8
                        if 0 <= pt[0] + dr < self.rows and 0 <= pt[1] + dc < self.cols
                    ]
                    + [0.25]
                ))
                base_val = 0.65 + 0.35 * nbr_threat
            else:
                if pt in cell_nose_score:
                    base_val = 0.30 + 0.55 * cell_nose_score[pt]
                elif is_committed_target:
                    # Keep stable committed baseline (no cliff)
                    base_val = 0.45
                else:
                    base_val = max(0.15, float(p_grid[pt[0], pt[1]]))
            return base_val / (1.0 + v2_2_cfg.distance_weight * dist + v2_2_cfg.slope_weight * slope_pen)

        eligible = [
            u for u in sorted(units, key=lambda x: x.unit_id)
            if u.status not in (UnitStatus.COOLDOWN, UnitStatus.RETURNING)
            and (u.remaining_capacity or 0) > 0
        ]

        if not active_burning:
            desired_direct = 0
        elif len(eligible) == 1:
            desired_direct = 1
        elif len(active_burning) <= v2_2_cfg.direct_attack_burning_threshold:
            desired_direct = max(
                v2_2_cfg.min_direct_attack_units,
                len(eligible) - (1 if has_reliable_barriers else 0),
            )
        else:
            desired_direct = max(v2_2_cfg.min_direct_attack_units, len(eligible) // 2)
            if not has_reliable_barriers:
                desired_direct = len(eligible)

        direct_pool = list(active_burning)
        contain_pool = (
            sorted(
                all_plan_barrier_cells,
                key=lambda pt: (-cell_nose_score.get(pt, 0.0), pt[0], pt[1]),
            )
            if has_reliable_barriers
            else [pt for pt, _ in targets_info["high_risk_neighbors"]]
        )

        committed_direct_count = sum(
            1 for u in eligible
            if u.assigned_target is not None
            and u.assigned_role == "direct_attack"
            and int(state[u.assigned_target[0], u.assigned_target[1]]) == int(FireState.BURNING)
        )

        # Step A: Retain committed targets under stable hysteresis
        for u in eligible:
            if u.assigned_target is None:
                continue
            old_tgt = u.assigned_target
            old_role = u.assigned_role or (
                "direct_attack"
                if int(state[old_tgt[0], old_tgt[1]]) == int(FireState.BURNING)
                else "predictive_containment"
            )
            old_util = _utility_v2_2(u, old_tgt, old_role, is_committed_target=True)
            u.assigned_utility = round(old_util, 4)

            pool_check = direct_pool if old_role == "direct_attack" else contain_pool
            avail_alt = [pt for pt in pool_check if pt not in reserved_targets and pt != old_tgt]
            if avail_alt:
                best_alt = max(
                    avail_alt,
                    key=lambda pt: (_utility_v2_2(u, pt, old_role), -pt[0], -pt[1]),
                )
                best_alt_util = _utility_v2_2(u, best_alt, old_role)
                if old_util > 0.0 and best_alt_util >= (1.0 + v2_2_cfg.reassignment_margin) * old_util:
                    reserved_targets.discard(old_tgt)
                    reserved_targets.add(best_alt)
                    u.assigned_target = best_alt
                    u.assigned_role = old_role
                    u.assigned_reason = f"utility_margin_exceeded (>={v2_2_cfg.reassignment_margin:.2f})"
                    u.assigned_utility = round(best_alt_util, 4)
                    reason_notes[(u.unit_id, best_alt)] = (
                        f"utility_margin_exceeded ({old_util:.3f}->{best_alt_util:.3f})"
                    )

        # Step B: Assign unassigned eligible units (direct slots first, then nose-prioritized barrier cells)
        for u in eligible:
            if u.assigned_target is not None:
                continue
            want_direct = committed_direct_count < desired_direct and any(
                pt not in reserved_targets for pt in direct_pool
            )
            if want_direct:
                avail_d = [pt for pt in direct_pool if pt not in reserved_targets]
                best_d = max(
                    avail_d,
                    key=lambda pt: (_utility_v2_2(u, pt, "direct_attack"), -pt[0], -pt[1]),
                )
                util_d = _utility_v2_2(u, best_d, "direct_attack")
                u.assigned_target = best_d
                u.assigned_role = "direct_attack"
                u.assigned_reason = (
                    "incipient_fire_direct_attack"
                    if len(active_burning) <= v2_2_cfg.direct_attack_burning_threshold
                    else "hybrid_direct_suppression_slot"
                )
                u.assigned_utility = round(util_d, 4)
                reserved_targets.add(best_d)
                committed_direct_count += 1
            else:
                avail_c = [pt for pt in contain_pool if pt not in reserved_targets]
                if avail_c:
                    best_c = max(
                        avail_c,
                        key=lambda pt: (_utility_v2_2(u, pt, "predictive_containment"), -pt[0], -pt[1]),
                    )
                    util_c = _utility_v2_2(u, best_c, "predictive_containment")
                    u.assigned_target = best_c
                    u.assigned_role = "predictive_containment"
                    u.assigned_reason = (
                        "downwind_nose_first_barrier"
                        if best_c in all_plan_barrier_cells
                        else "high_risk_front_interception"
                    )
                    u.assigned_utility = round(util_c, 4)
                    reserved_targets.add(best_c)
                else:
                    avail_d = [pt for pt in direct_pool if pt not in reserved_targets]
                    if avail_d:
                        best_d = max(
                            avail_d,
                            key=lambda pt: (_utility_v2_2(u, pt, "direct_attack"), -pt[0], -pt[1]),
                        )
                        util_d = _utility_v2_2(u, best_d, "direct_attack")
                        u.assigned_target = best_d
                        u.assigned_role = "direct_attack"
                        u.assigned_reason = "direct_attack_no_unreserved_barrier_cells"
                        u.assigned_utility = round(util_d, 4)
                        reserved_targets.add(best_d)
                        committed_direct_count += 1
                    else:
                        u.assigned_target = None
                        u.assigned_role = None
                        u.assigned_reason = "no_unreserved_targets_available"
                        u.assigned_utility = 0.0

        # Step C: Direct-attack backfill if direct slots remain unfilled
        while committed_direct_count < desired_direct:
            avail_d = [pt for pt in direct_pool if pt not in reserved_targets]
            if not avail_d:
                break
            contain_candidates = [
                u for u in eligible
                if u.assigned_role == "predictive_containment"
                and u.assigned_target is not None
                and _euclidean_distance((u.row, u.col), u.assigned_target) > u.operating_range_cells + 1e-9
            ]
            if not contain_candidates:
                break
            best_swap: Optional[Tuple[float, FirefightingUnit, Tuple[int, int], float, float]] = None
            for u in contain_candidates:
                c_tgt = u.assigned_target  # type: ignore[assignment]
                c_util = _utility_v2_2(u, c_tgt, "predictive_containment", is_committed_target=True)
                best_d = max(
                    avail_d,
                    key=lambda pt: (_utility_v2_2(u, pt, "direct_attack"), -pt[0], -pt[1]),
                )
                d_util = _utility_v2_2(u, best_d, "direct_attack")
                must_fill = committed_direct_count < v2_2_cfg.min_direct_attack_units
                if (
                    d_util >= v2_2_cfg.backfill_direct_ratio_threshold * c_util
                    or (must_fill and len(active_burning) <= v2_2_cfg.direct_attack_burning_threshold)
                ):
                    ratio = d_util / max(c_util, 1e-6)
                    if best_swap is None or ratio > best_swap[0]:
                        best_swap = (ratio, u, best_d, c_util, d_util)
            if best_swap is None:
                break
            _, chosen_u, chosen_d, old_cu, new_du = best_swap
            old_ct = chosen_u.assigned_target  # type: ignore[assignment]
            reserved_targets.discard(old_ct)
            reserved_targets.add(chosen_d)
            chosen_u.assigned_target = chosen_d
            chosen_u.assigned_role = "direct_attack"
            chosen_u.assigned_reason = "direct_attack_backfill"
            chosen_u.assigned_utility = round(new_du, 4)
            reason_notes[(chosen_u.unit_id, chosen_d)] = (
                f"direct_attack_backfill ({old_cu:.3f}->{new_du:.3f})"
            )
            committed_direct_count += 1

        return "predictive_interception_v2_2", False, None, reason_notes

    def _assign_predictive_v2_3(
        self,
        units: List[FirefightingUnit],
        state: np.ndarray,
        targets_info: Dict[str, Any],
        reserved_targets: Set[Tuple[int, int]],
        v2_3_cfg: PredictiveV2_3Config,
        active_plans: List[IncidentBarrierPlan],
        *,
        remaining_steps: Optional[int] = None,
        total_steps: Optional[int] = None,
    ) -> Tuple[str, bool, Optional[str], Dict[Tuple[str, Tuple[int, int]], str], Dict[str, Any]]:
        """V2.3: Resource-aware direct-attack-first gating + threat-ordered multi-incident allocation.

        Preserves V2.2 downwind-nose-first barrier construction, persistent planning,
        and breach-penetration detection; activates predictive containment only when
        direct-attack coverage satisfies the evaluated active-fire threat gate.
        """
        active_burning: List[Tuple[int, int]] = list(targets_info["active_burning_cells"])
        front_cells: List[Tuple[int, int]] = list(targets_info["fire_front_cells"])
        reason_notes: Dict[Tuple[str, Tuple[int, int]], str] = {}

        if not active_burning and not front_cells:
            self._assign_conventional(units, targets_info, reserved_targets)
            for u in units:
                if u.assigned_target is not None:
                    u.assigned_role = "fallback_conventional"
                    u.assigned_reason = "no_active_burning_cells"
                    reason_notes[(u.unit_id, u.assigned_target)] = "fallback_no_active_fire"
            empty_gate = {
                "gate_active": False,
                "gate_reasons": ["no_active_burning_cells"],
                "burning_cells": 0,
                "front_cells": 0,
                "incident_count": 0,
                "eligible_units": 0,
                "max_spread_prob": 0.0,
                "mean_spread_prob": 0.0,
                "active_wind_mean_ms": 0.0,
                "active_wind_max_ms": 0.0,
                "desired_direct_units": 0,
                "assigned_direct_units": 0,
                "assigned_predictive_units": 0,
                "predictive_allowed": False,
                "incident_threats": [],
            }
            return (
                "conventional_nearest",
                True,
                f"fallback_from_predictive_v2_3:{targets_info['prediction_reason']}",
                reason_notes,
                empty_gate,
            )

        p_grid = self.sim.compute_ignition_probabilities(state)
        cell_nose_score: Dict[Tuple[int, int], float] = {}
        all_plan_barrier_cells: Set[Tuple[int, int]] = set()
        for plan in active_plans:
            for pt in plan.barrier_cells:
                if int(state[pt[0], pt[1]]) == int(FireState.UNBURNED) and int(self.sim.env.fuel_type[pt[0], pt[1]]) != 0:
                    all_plan_barrier_cells.add(pt)
                    sc = _barrier_nose_priority(plan, pt, p_grid, v2_3_cfg)
                    if pt not in cell_nose_score or sc > cell_nose_score[pt]:
                        cell_nose_score[pt] = sc

        has_reliable_barriers = len(all_plan_barrier_cells) > 0
        eligible = [
            u for u in sorted(units, key=lambda x: x.unit_id)
            if u.status not in (UnitStatus.COOLDOWN, UnitStatus.RETURNING)
            and (u.remaining_capacity or 0) > 0
        ]

        gate = evaluate_direct_attack_gate(
            self.sim,
            state,
            targets_info,
            p_grid,
            eligible_count=len(eligible),
            has_reliable_barriers=has_reliable_barriers,
            cfg=v2_3_cfg,
        )
        desired_direct = int(gate["desired_direct_units"])
        incident_threats: List[Dict[str, Any]] = gate["incident_threats"]
        gate_reason_str = ",".join(gate["gate_reasons"])

        # Map each burning cell to its incident id and threat score
        cell_to_inc: Dict[Tuple[int, int], int] = {}
        inc_threat_map: Dict[int, float] = {}
        max_inc_threat = max((it["threat_score"] for it in incident_threats), default=1.0) or 1.0
        for it in incident_threats:
            iid = int(it["incident_id"])
            inc_threat_map[iid] = float(it["threat_score"])
            for pt in it["cells"]:
                cell_to_inc[pt] = iid

        slope_grid = self.sim.env.slope_deg
        enforce_p0 = remaining_steps is not None and (total_steps is None or total_steps > 1)
        rem_steps_limit = float(remaining_steps) if remaining_steps is not None else float("inf")
        burn_dur_limit = float(self.sim.config.burn_duration_steps)

        def _eta_steps(unit: FirefightingUnit, pt: Tuple[int, int]) -> float:
            dist = _euclidean_distance((unit.row, unit.col), pt)
            return max(
                0.0,
                (dist - unit.operating_range_cells) / max(unit.speed_cells_per_step, 1e-6),
            )

        def _is_p0_feasible(unit: FirefightingUnit, pt: Tuple[int, int], role: str) -> bool:
            if not enforce_p0:
                return True
            eta = _eta_steps(unit, pt)
            if eta > rem_steps_limit + 1e-9:
                return False
            if role == "direct_attack" and eta > burn_dur_limit + 1e-9:
                return False
            return True

        def _utility_v2_3(
            unit: FirefightingUnit,
            pt: Tuple[int, int],
            role: str,
            *,
            is_committed_target: bool = False,
        ) -> float:
            dist = _euclidean_distance((unit.row, unit.col), pt)
            slope_val = float(slope_grid[pt[0], pt[1]])
            slope_pen = (slope_val / 45.0) if np.isfinite(slope_val) else 0.0
            if role == "direct_attack":
                nbr_threat = float(max(
                    [
                        p_grid[pt[0] + dr, pt[1] + dc]
                        for dr, dc, *_ in NEIGHBORS_8
                        if 0 <= pt[0] + dr < self.rows and 0 <= pt[1] + dc < self.cols
                    ]
                    + [0.25]
                ))
                iid = cell_to_inc.get(pt)
                inc_boost = 0.15 * (inc_threat_map.get(iid, 0.0) / max_inc_threat) if iid is not None else 0.0
                base_val = 0.65 + 0.35 * nbr_threat + inc_boost
            else:
                if pt in cell_nose_score:
                    base_val = 0.30 + 0.55 * cell_nose_score[pt]
                elif is_committed_target:
                    base_val = 0.45
                else:
                    base_val = max(0.15, float(p_grid[pt[0], pt[1]]))
            return base_val / (1.0 + v2_3_cfg.distance_weight * dist + v2_3_cfg.slope_weight * slope_pen)

        def _select_direct_target(
            unit: FirefightingUnit,
            avail_d: List[Tuple[int, int]],
            covered_incs: Set[int],
        ) -> Tuple[Tuple[int, int], float, str]:
            # Prefer highest-threat uncovered disconnected incident first to prevent starvation
            for it in incident_threats:
                iid = int(it["incident_id"])
                if iid in covered_incs:
                    continue
                inc_avail = [pt for pt in avail_d if cell_to_inc.get(pt) == iid]
                if inc_avail:
                    best_pt = max(
                        inc_avail,
                        key=lambda pt: (_utility_v2_3(unit, pt, "direct_attack"), -pt[0], -pt[1]),
                    )
                    return (
                        best_pt,
                        _utility_v2_3(unit, best_pt, "direct_attack"),
                        f"direct_attack_incident_priority(inc={iid},gate={gate_reason_str})",
                    )
            best_pt = max(
                avail_d,
                key=lambda pt: (_utility_v2_3(unit, pt, "direct_attack"), -pt[0], -pt[1]),
            )
            return (
                best_pt,
                _utility_v2_3(unit, best_pt, "direct_attack"),
                f"direct_attack_gate_slot({gate_reason_str})",
            )

        direct_pool = list(active_burning)
        contain_pool = (
            sorted(
                all_plan_barrier_cells,
                key=lambda pt: (-cell_nose_score.get(pt, 0.0), pt[0], pt[1]),
            )
            if has_reliable_barriers
            else [pt for pt, _ in targets_info["high_risk_neighbors"]]
        )

        # Track currently committed direct-attack units and covered incidents
        committed_direct_units = [
            u for u in eligible
            if u.assigned_target is not None
            and u.assigned_role == "direct_attack"
            and int(state[u.assigned_target[0], u.assigned_target[1]]) == int(FireState.BURNING)
        ]
        committed_direct_count = len(committed_direct_units)
        covered_incidents: Set[int] = {
            cell_to_inc[u.assigned_target]
            for u in committed_direct_units
            if u.assigned_target in cell_to_inc
        }

        # Step A: Retain committed targets under stable hysteresis (no unnecessary churn)
        for u in eligible:
            if u.assigned_target is None:
                continue
            old_tgt = u.assigned_target
            old_role = u.assigned_role or (
                "direct_attack"
                if int(state[old_tgt[0], old_tgt[1]]) == int(FireState.BURNING)
                else "predictive_containment"
            )
            if not _is_p0_feasible(u, old_tgt, old_role):
                reserved_targets.discard(old_tgt)
                u.assigned_target = None
                u.assigned_role = None
                u.assigned_reason = "rejected_unreachable_or_expired"
                u.assigned_utility = 0.0
                if old_role == "direct_attack" and old_tgt in cell_to_inc:
                    covered_incidents = {
                        cell_to_inc[x.assigned_target]
                        for x in eligible
                        if x.assigned_role == "direct_attack"
                        and x.assigned_target is not None
                        and x.assigned_target in cell_to_inc
                    }
                    committed_direct_count = sum(
                        1 for x in eligible if x.assigned_role == "direct_attack" and x.assigned_target is not None
                    )
                continue

            old_util = _utility_v2_3(u, old_tgt, old_role, is_committed_target=True)
            u.assigned_utility = round(old_util, 4)

            pool_check = direct_pool if old_role == "direct_attack" else contain_pool
            avail_alt = [
                pt
                for pt in pool_check
                if pt not in reserved_targets and pt != old_tgt and _is_p0_feasible(u, pt, old_role)
            ]
            if avail_alt:
                best_alt = max(
                    avail_alt,
                    key=lambda pt: (_utility_v2_3(u, pt, old_role), -pt[0], -pt[1]),
                )
                best_alt_util = _utility_v2_3(u, best_alt, old_role)
                if old_util > 0.0 and best_alt_util >= (1.0 + v2_3_cfg.reassignment_margin) * old_util:
                    reserved_targets.discard(old_tgt)
                    reserved_targets.add(best_alt)
                    u.assigned_target = best_alt
                    u.assigned_role = old_role
                    u.assigned_reason = f"utility_margin_exceeded (>={v2_3_cfg.reassignment_margin:.2f})"
                    u.assigned_utility = round(best_alt_util, 4)
                    reason_notes[(u.unit_id, best_alt)] = (
                        f"utility_margin_exceeded ({old_util:.3f}->{best_alt_util:.3f})"
                    )
                    if old_role == "direct_attack" and best_alt in cell_to_inc:
                        covered_incidents = {
                            cell_to_inc[x.assigned_target]
                            for x in eligible
                            if x.assigned_role == "direct_attack"
                            and x.assigned_target is not None
                            and x.assigned_target in cell_to_inc
                        }

        # Step B: Assign unassigned eligible units.
        # B1: Cover highest-threat uncovered disconnected incidents FIRST by selecting the
        # BEST (highest-utility / closest) unassigned unit for each incident, avoiding cross-map swaps.
        if committed_direct_count < desired_direct:
            for it in incident_threats:
                if committed_direct_count >= desired_direct:
                    break
                iid = int(it["incident_id"])
                if iid in covered_incidents:
                    continue
                unassigned = [u for u in eligible if u.assigned_target is None]
                if not unassigned:
                    break
                inc_avail = [pt for pt in direct_pool if pt not in reserved_targets and cell_to_inc.get(pt) == iid]
                if not inc_avail:
                    continue
                best_pair: Optional[Tuple[float, FirefightingUnit, Tuple[int, int]]] = None
                for u in unassigned:
                    feasible_inc = [pt for pt in inc_avail if _is_p0_feasible(u, pt, "direct_attack")]
                    if not feasible_inc:
                        continue
                    cand_pt = max(
                        feasible_inc,
                        key=lambda pt: (_utility_v2_3(u, pt, "direct_attack"), -pt[0], -pt[1]),
                    )
                    cand_util = _utility_v2_3(u, cand_pt, "direct_attack")
                    score_key = (cand_util, -_euclidean_distance((u.row, u.col), cand_pt))
                    if best_pair is None or score_key[0] > best_pair[0] + 1e-12:
                        best_pair = (cand_util, u, cand_pt)
                if best_pair is not None:
                    util_d, chosen_u, best_d = best_pair
                    chosen_u.assigned_target = best_d
                    chosen_u.assigned_role = "direct_attack"
                    chosen_u.assigned_reason = f"direct_attack_incident_priority(inc={iid},gate={gate_reason_str})"
                    chosen_u.assigned_utility = round(util_d, 4)
                    reserved_targets.add(best_d)
                    covered_incidents.add(iid)
                    committed_direct_count += 1

        # B2: Fill remaining direct-attack slots, then nose-first predictive containment when allowed.
        for u in eligible:
            if u.assigned_target is not None:
                continue
            avail_d = [
                pt for pt in direct_pool if pt not in reserved_targets and _is_p0_feasible(u, pt, "direct_attack")
            ]
            want_direct = committed_direct_count < desired_direct and len(avail_d) > 0
            if want_direct:
                best_d, util_d, d_reason = _select_direct_target(u, avail_d, covered_incidents)
                u.assigned_target = best_d
                u.assigned_role = "direct_attack"
                u.assigned_reason = d_reason
                u.assigned_utility = round(util_d, 4)
                reserved_targets.add(best_d)
                committed_direct_count += 1
                if best_d in cell_to_inc:
                    covered_incidents.add(cell_to_inc[best_d])
            elif gate["predictive_allowed"]:
                avail_c = [
                    pt
                    for pt in contain_pool
                    if pt not in reserved_targets and _is_p0_feasible(u, pt, "predictive_containment")
                ]
                if avail_c:
                    best_c = max(
                        avail_c,
                        key=lambda pt: (_utility_v2_3(u, pt, "predictive_containment"), -pt[0], -pt[1]),
                    )
                    util_c = _utility_v2_3(u, best_c, "predictive_containment")
                    u.assigned_target = best_c
                    u.assigned_role = "predictive_containment"
                    u.assigned_reason = (
                        f"predictive_allowed_direct_covered({committed_direct_count}/{desired_direct}):"
                        + ("downwind_nose_first_barrier" if best_c in all_plan_barrier_cells else "high_risk_front_interception")
                    )
                    u.assigned_utility = round(util_c, 4)
                    reserved_targets.add(best_c)
                elif avail_d:
                    best_d, util_d, _ = _select_direct_target(u, avail_d, covered_incidents)
                    u.assigned_target = best_d
                    u.assigned_role = "direct_attack"
                    u.assigned_reason = "direct_attack_no_unreserved_barrier_cells"
                    u.assigned_utility = round(util_d, 4)
                    reserved_targets.add(best_d)
                    committed_direct_count += 1
                    if best_d in cell_to_inc:
                        covered_incidents.add(cell_to_inc[best_d])
                else:
                    u.assigned_target = None
                    u.assigned_role = None
                    u.assigned_reason = "no_unreserved_targets_available"
                    u.assigned_utility = 0.0
            else:
                if avail_d:
                    best_d, util_d, d_reason = _select_direct_target(u, avail_d, covered_incidents)
                    u.assigned_target = best_d
                    u.assigned_role = "direct_attack"
                    u.assigned_reason = d_reason
                    u.assigned_utility = round(util_d, 4)
                    reserved_targets.add(best_d)
                    committed_direct_count += 1
                    if best_d in cell_to_inc:
                        covered_incidents.add(cell_to_inc[best_d])
                else:
                    # No unreserved burning cells left (e.g., 1 burning cell already covered by another unit);
                    # allow surplus unit to support nearest barrier/front instead of sitting idle.
                    avail_c = [
                        pt
                        for pt in contain_pool
                        if pt not in reserved_targets and _is_p0_feasible(u, pt, "predictive_containment")
                    ]
                    if avail_c and has_reliable_barriers:
                        best_c = max(
                            avail_c,
                            key=lambda pt: (_utility_v2_3(u, pt, "predictive_containment"), -pt[0], -pt[1]),
                        )
                        util_c = _utility_v2_3(u, best_c, "predictive_containment")
                        u.assigned_target = best_c
                        u.assigned_role = "predictive_containment"
                        u.assigned_reason = "surplus_unit_barrier_support_all_burning_covered"
                        u.assigned_utility = round(util_c, 4)
                        reserved_targets.add(best_c)
                    else:
                        u.assigned_target = None
                        u.assigned_role = None
                        u.assigned_reason = "no_unreserved_targets_available"
                        u.assigned_utility = 0.0

        # Step C: Gate-aware direct-attack backfill / override for moving barrier units
        while committed_direct_count < desired_direct:
            avail_d = [pt for pt in direct_pool if pt not in reserved_targets]
            if not avail_d:
                break
            contain_candidates = [
                u for u in eligible
                if u.assigned_role == "predictive_containment"
                and u.assigned_target is not None
                and _euclidean_distance((u.row, u.col), u.assigned_target) > u.operating_range_cells + 1e-9
            ]
            if not contain_candidates:
                break
            best_swap: Optional[Tuple[float, FirefightingUnit, Tuple[int, int], float, float, str]] = None
            for u in contain_candidates:
                avail_d_u = [pt for pt in avail_d if _is_p0_feasible(u, pt, "direct_attack")]
                if not avail_d_u:
                    continue
                c_tgt = u.assigned_target  # type: ignore[assignment]
                c_util = _utility_v2_3(u, c_tgt, "predictive_containment", is_committed_target=True)
                best_d, d_util, _ = _select_direct_target(u, avail_d_u, covered_incidents)
                must_override = bool(gate["gate_active"] and v2_3_cfg.allow_gate_override_moving_barrier)
                if must_override or d_util >= v2_3_cfg.backfill_direct_ratio_threshold * c_util:
                    ratio = d_util / max(c_util, 1e-6)
                    swap_tag = "direct_attack_gate_override" if must_override else "direct_attack_backfill"
                    if best_swap is None or ratio > best_swap[0]:
                        best_swap = (ratio, u, best_d, c_util, d_util, swap_tag)
            if best_swap is None:
                break
            _, chosen_u, chosen_d, old_cu, new_du, swap_tag = best_swap
            old_ct = chosen_u.assigned_target  # type: ignore[assignment]
            reserved_targets.discard(old_ct)
            reserved_targets.add(chosen_d)
            chosen_u.assigned_target = chosen_d
            chosen_u.assigned_role = "direct_attack"
            chosen_u.assigned_reason = f"{swap_tag}({gate_reason_str})"
            chosen_u.assigned_utility = round(new_du, 4)
            reason_notes[(chosen_u.unit_id, chosen_d)] = (
                f"{swap_tag} ({gate_reason_str}; {old_cu:.3f}->{new_du:.3f})"
            )
            committed_direct_count += 1
            if chosen_d in cell_to_inc:
                covered_incidents.add(cell_to_inc[chosen_d])

        gate["assigned_direct_units"] = sum(1 for u in eligible if u.assigned_role == "direct_attack")
        gate["assigned_predictive_units"] = sum(1 for u in eligible if u.assigned_role == "predictive_containment")
        gate["covered_incident_ids"] = sorted(covered_incidents)
        return "predictive_interception_v2_3", False, None, reason_notes, gate

    def _assign_predictive_v2_4(
        self,
        units: List[FirefightingUnit],
        state: np.ndarray,
        targets_info: Dict[str, Any],
        reserved_targets: Set[Tuple[int, int]],
        v2_4_cfg: PredictiveV2_4Config,
        active_plans: List[IncidentBarrierPlan],
    ) -> Tuple[str, bool, Optional[str], Dict[Tuple[str, Tuple[int, int]], str], Dict[str, Any]]:
        """V2.4: Normalised front threat, utility-safe overrides, continuous wind threat,
        stronger hysteresis, and independent per-incident gating.
        """
        active_burning: List[Tuple[int, int]] = list(targets_info["active_burning_cells"])
        front_cells: List[Tuple[int, int]] = list(targets_info["fire_front_cells"])
        reason_notes: Dict[Tuple[str, Tuple[int, int]], str] = {}
        override_decisions: List[Dict[str, Any]] = []

        if not active_burning and not front_cells:
            self._assign_conventional(units, targets_info, reserved_targets)
            for u in units:
                if u.assigned_target is not None:
                    u.assigned_role = "fallback_conventional"
                    u.assigned_reason = "no_active_burning_cells"
                    reason_notes[(u.unit_id, u.assigned_target)] = "fallback_no_active_fire"
            empty_gate = {
                "gate_active": False,
                "gate_reasons": ["no_active_burning_cells"],
                "incident_count": 0,
                "eligible_units": 0,
                "burning_cells": 0,
                "desired_direct_units": 0,
                "assigned_direct_units": 0,
                "assigned_predictive_units": 0,
                "predictive_allowed": False,
                "max_normalized_front_threat": 0.0,
                "max_continuous_wind_threat": 0.0,
                "incident_gates": [],
                "override_decisions": [],
            }
            return (
                "conventional_nearest",
                True,
                f"fallback_from_predictive_v2_4:{targets_info['prediction_reason']}",
                reason_notes,
                empty_gate,
            )

        p_grid = self.sim.compute_ignition_probabilities(state)
        eligible = [
            u for u in sorted(units, key=lambda x: x.unit_id)
            if u.status not in (UnitStatus.COOLDOWN, UnitStatus.RETURNING)
            and (u.remaining_capacity or 0) > 0
        ]

        gate = evaluate_per_incident_gates(
            self.sim,
            state,
            targets_info,
            p_grid,
            active_plans,
            eligible_count=len(eligible),
            cfg=v2_4_cfg,
        )
        incident_gates: List[Dict[str, Any]] = gate["incident_gates"]
        desired_direct = int(gate["desired_direct_units"])

        # Map each incident -> its gate mode and barrier cells
        inc_gate_map: Dict[int, Dict[str, Any]] = {int(ig["incident_id"]): ig for ig in incident_gates}
        cell_to_inc: Dict[Tuple[int, int], int] = {}
        for ig in incident_gates:
            iid = int(ig["incident_id"])
            for pt in ig["cells"]:
                cell_to_inc[pt] = iid

        # Collect valid barrier cells ONLY from incidents whose own gate allows predictive containment
        cell_nose_score: Dict[Tuple[int, int], float] = {}
        cell_plan_inc: Dict[Tuple[int, int], int] = {}
        allowed_barrier_cells: Set[Tuple[int, int]] = set()
        all_valid_barrier_cells: Set[Tuple[int, int]] = set()

        for plan in active_plans:
            matched_inc_id: Optional[int] = None
            for inc in targets_info["incidents"]:
                if _plan_matches_incident(plan, inc):
                    matched_inc_id = int(inc["incident_id"])
                    break
            inc_allows_pred = (
                bool(inc_gate_map[matched_inc_id]["predictive_allowed"])
                if matched_inc_id is not None and matched_inc_id in inc_gate_map
                else True
            )
            for pt in plan.barrier_cells:
                if (
                    int(state[pt[0], pt[1]]) == int(FireState.UNBURNED)
                    and int(self.sim.env.fuel_type[pt[0], pt[1]]) != 0
                ):
                    all_valid_barrier_cells.add(pt)
                    sc = _barrier_nose_priority(plan, pt, p_grid, v2_4_cfg)
                    if pt not in cell_nose_score or sc > cell_nose_score[pt]:
                        cell_nose_score[pt] = sc
                        if matched_inc_id is not None:
                            cell_plan_inc[pt] = matched_inc_id
                    if inc_allows_pred:
                        allowed_barrier_cells.add(pt)

        slope_grid = self.sim.env.slope_deg

        def _utility_v2_4(
            unit: FirefightingUnit,
            pt: Tuple[int, int],
            role: str,
            *,
            is_committed_target: bool = False,
        ) -> float:
            """Stable local utility (NO step-varying global threat-ratio denominator)."""
            dist = _euclidean_distance((unit.row, unit.col), pt)
            slope_val = float(slope_grid[pt[0], pt[1]])
            slope_pen = (slope_val / 45.0) if np.isfinite(slope_val) else 0.0
            if role == "direct_attack":
                nbr_threat = float(max(
                    [
                        p_grid[pt[0] + dr, pt[1] + dc]
                        for dr, dc, *_ in NEIGHBORS_8
                        if 0 <= pt[0] + dr < self.rows and 0 <= pt[1] + dc < self.cols
                    ]
                    + [0.25]
                ))
                base_val = 0.65 + 0.35 * nbr_threat
            else:
                if pt in cell_nose_score:
                    base_val = 0.35 + 0.55 * cell_nose_score[pt]
                elif is_committed_target:
                    base_val = 0.48
                else:
                    base_val = max(0.18, float(p_grid[pt[0], pt[1]]))
            return base_val / (1.0 + v2_4_cfg.distance_weight * dist + v2_4_cfg.slope_weight * slope_pen)

        def _select_direct_target(
            unit: FirefightingUnit,
            avail_d: List[Tuple[int, int]],
            covered_incs: Set[int],
        ) -> Tuple[Tuple[int, int], float, str]:
            for ig in incident_gates:
                iid = int(ig["incident_id"])
                if iid in covered_incs:
                    continue
                inc_avail = [pt for pt in avail_d if cell_to_inc.get(pt) == iid]
                if inc_avail:
                    best_pt = max(
                        inc_avail,
                        key=lambda pt: (_utility_v2_4(unit, pt, "direct_attack"), -pt[0], -pt[1]),
                    )
                    return (
                        best_pt,
                        _utility_v2_4(unit, best_pt, "direct_attack"),
                        f"direct_attack_inc{iid}({ig['incident_mode']})",
                    )
            best_pt = max(
                avail_d,
                key=lambda pt: (_utility_v2_4(unit, pt, "direct_attack"), -pt[0], -pt[1]),
            )
            iid_best = cell_to_inc.get(best_pt)
            mode_best = inc_gate_map[iid_best]["incident_mode"] if iid_best in inc_gate_map else "direct"
            return (
                best_pt,
                _utility_v2_4(unit, best_pt, "direct_attack"),
                f"direct_attack_inc{iid_best}({mode_best})",
            )

        direct_pool = list(active_burning)
        contain_pool = (
            sorted(
                allowed_barrier_cells,
                key=lambda pt: (-cell_nose_score.get(pt, 0.0), pt[0], pt[1]),
            )
            if allowed_barrier_cells
            else []
        )

        # Track committed direct units & covered incidents
        committed_direct_units = [
            u for u in eligible
            if u.assigned_target is not None
            and u.assigned_role == "direct_attack"
            and int(state[u.assigned_target[0], u.assigned_target[1]]) == int(FireState.BURNING)
        ]
        committed_direct_count = len(committed_direct_units)
        covered_incidents: Set[int] = {
            cell_to_inc[u.assigned_target]
            for u in committed_direct_units
            if u.assigned_target in cell_to_inc
        }

        # Step A: Stronger hysteresis with stable local utility; allow urgent switch only if unreachable
        for u in eligible:
            if u.assigned_target is None:
                continue
            old_tgt = u.assigned_target
            old_role = u.assigned_role or (
                "direct_attack"
                if int(state[old_tgt[0], old_tgt[1]]) == int(FireState.BURNING)
                else "predictive_containment"
            )
            old_dist = _euclidean_distance((u.row, u.col), old_tgt)
            old_util = _utility_v2_4(u, old_tgt, old_role, is_committed_target=True)
            u.assigned_utility = round(old_util, 4)

            is_urgent_unreachable = old_dist > v2_4_cfg.urgent_unreachable_distance_cells
            margin = (
                v2_4_cfg.direct_reassignment_margin
                if old_role == "direct_attack"
                else v2_4_cfg.predictive_reassignment_margin
            )
            pool_check = direct_pool if old_role == "direct_attack" else contain_pool
            avail_alt = [pt for pt in pool_check if pt not in reserved_targets and pt != old_tgt]
            if avail_alt:
                best_alt = max(
                    avail_alt,
                    key=lambda pt: (_utility_v2_4(u, pt, old_role), -pt[0], -pt[1]),
                )
                best_alt_util = _utility_v2_4(u, best_alt, old_role)
                should_switch = is_urgent_unreachable or (
                    old_util > 0.0 and best_alt_util >= (1.0 + margin) * old_util
                )
                if should_switch:
                    sw_reason = (
                        f"urgent_unreachable_target(dist={old_dist:.1f}>{v2_4_cfg.urgent_unreachable_distance_cells:.1f})"
                        if is_urgent_unreachable
                        else f"utility_margin_exceeded (>={margin:.2f}; {old_util:.3f}->{best_alt_util:.3f})"
                    )
                    reserved_targets.discard(old_tgt)
                    reserved_targets.add(best_alt)
                    u.assigned_target = best_alt
                    u.assigned_role = old_role
                    u.assigned_reason = sw_reason
                    u.assigned_utility = round(best_alt_util, 4)
                    reason_notes[(u.unit_id, best_alt)] = sw_reason
                    if old_role == "direct_attack" and best_alt in cell_to_inc:
                        covered_incidents = {
                            cell_to_inc[x.assigned_target]
                            for x in eligible
                            if x.assigned_role == "direct_attack"
                            and x.assigned_target is not None
                            and x.assigned_target in cell_to_inc
                        }

        # Step B1: Incident-first direct coverage (match closest/best unassigned unit per uncovered incident)
        if committed_direct_count < desired_direct:
            for ig in incident_gates:
                if committed_direct_count >= desired_direct:
                    break
                iid = int(ig["incident_id"])
                if iid in covered_incidents:
                    continue
                unassigned = [u for u in eligible if u.assigned_target is None]
                if not unassigned:
                    break
                inc_avail = [pt for pt in direct_pool if pt not in reserved_targets and cell_to_inc.get(pt) == iid]
                if not inc_avail:
                    continue
                best_pair: Optional[Tuple[float, FirefightingUnit, Tuple[int, int]]] = None
                for u in unassigned:
                    cand_pt = max(
                        inc_avail,
                        key=lambda pt: (_utility_v2_4(u, pt, "direct_attack"), -pt[0], -pt[1]),
                    )
                    cand_util = _utility_v2_4(u, cand_pt, "direct_attack")
                    if best_pair is None or cand_util > best_pair[0] + 1e-12:
                        best_pair = (cand_util, u, cand_pt)
                if best_pair is not None:
                    util_d, chosen_u, best_d = best_pair
                    chosen_u.assigned_target = best_d
                    chosen_u.assigned_role = "direct_attack"
                    chosen_u.assigned_reason = f"direct_attack_inc{iid}({ig['incident_mode']})"
                    chosen_u.assigned_utility = round(util_d, 4)
                    reserved_targets.add(best_d)
                    covered_incidents.add(iid)
                    committed_direct_count += 1

        # Step B2: Fill remaining direct slots, then per-incident allowed predictive barriers
        for u in eligible:
            if u.assigned_target is not None:
                continue
            avail_d = [pt for pt in direct_pool if pt not in reserved_targets]
            want_direct = committed_direct_count < desired_direct and len(avail_d) > 0
            if want_direct:
                best_d, util_d, d_reason = _select_direct_target(u, avail_d, covered_incidents)
                u.assigned_target = best_d
                u.assigned_role = "direct_attack"
                u.assigned_reason = d_reason
                u.assigned_utility = round(util_d, 4)
                reserved_targets.add(best_d)
                committed_direct_count += 1
                if best_d in cell_to_inc:
                    covered_incidents.add(cell_to_inc[best_d])
            else:
                avail_c = [pt for pt in contain_pool if pt not in reserved_targets]
                if avail_c:
                    best_c = max(
                        avail_c,
                        key=lambda pt: (_utility_v2_4(u, pt, "predictive_containment"), -pt[0], -pt[1]),
                    )
                    util_c = _utility_v2_4(u, best_c, "predictive_containment")
                    p_iid = cell_plan_inc.get(best_c)
                    p_mode = inc_gate_map[p_iid]["incident_mode"] if p_iid in inc_gate_map else "predictive_eligible"
                    u.assigned_target = best_c
                    u.assigned_role = "predictive_containment"
                    u.assigned_reason = f"predictive_inc{p_iid}({p_mode},direct_covered={committed_direct_count}/{desired_direct})"
                    u.assigned_utility = round(util_c, 4)
                    reserved_targets.add(best_c)
                elif avail_d:
                    best_d, util_d, d_reason = _select_direct_target(u, avail_d, covered_incidents)
                    u.assigned_target = best_d
                    u.assigned_role = "direct_attack"
                    u.assigned_reason = f"{d_reason}_no_allowed_barrier"
                    u.assigned_utility = round(util_d, 4)
                    reserved_targets.add(best_d)
                    committed_direct_count += 1
                    if best_d in cell_to_inc:
                        covered_incidents.add(cell_to_inc[best_d])
                else:
                    u.assigned_target = None
                    u.assigned_role = None
                    u.assigned_reason = "no_unreserved_targets_available"
                    u.assigned_utility = 0.0

        # Step C: Utility- and reachability-safe gate overrides (with full decision logging)
        while committed_direct_count < desired_direct:
            avail_d = [pt for pt in direct_pool if pt not in reserved_targets]
            if not avail_d:
                break
            contain_candidates = [
                u for u in eligible
                if u.assigned_role == "predictive_containment"
                and u.assigned_target is not None
                and _euclidean_distance((u.row, u.col), u.assigned_target) > u.operating_range_cells + 1e-9
            ]
            if not contain_candidates:
                break
            best_swap: Optional[Tuple[float, FirefightingUnit, Tuple[int, int], float, float, float, float, str]] = None
            for u in contain_candidates:
                c_tgt = u.assigned_target  # type: ignore[assignment]
                c_valid = (
                    int(state[c_tgt[0], c_tgt[1]]) == int(FireState.UNBURNED)
                    and int(self.sim.env.fuel_type[c_tgt[0], c_tgt[1]]) != 0
                )
                c_dist = _euclidean_distance((u.row, u.col), c_tgt)
                c_util = _utility_v2_4(u, c_tgt, "predictive_containment", is_committed_target=True)
                best_d, d_util, _ = _select_direct_target(u, avail_d, covered_incidents)
                d_dist = _euclidean_distance((u.row, u.col), best_d)
                d_iid = cell_to_inc.get(best_d)
                d_mode = inc_gate_map[d_iid]["incident_mode"] if d_iid in inc_gate_map else "hybrid_contain"
                p_iid = cell_plan_inc.get(c_tgt)
                p_mode = inc_gate_map[p_iid]["incident_mode"] if p_iid in inc_gate_map else "predictive_eligible"

                req_ratio = (
                    v2_4_cfg.override_close_barrier_ratio
                    if c_dist <= v2_4_cfg.override_protect_barrier_distance_cells
                    else v2_4_cfg.override_min_utility_ratio
                )
                if not c_valid:
                    approved, dec_reason = True, "predictive_target_invalid"
                elif d_dist > v2_4_cfg.override_max_direct_distance_cells:
                    approved = False
                    dec_reason = (
                        f"blocked_direct_unreachable(d_dist={d_dist:.1f}>"
                        f"{v2_4_cfg.override_max_direct_distance_cells:.1f})"
                    )
                elif d_util < req_ratio * c_util:
                    approved = False
                    dec_reason = (
                        f"blocked_inferior_direct_utility(d={d_util:.3f}<"
                        f"{req_ratio:.2f}*{c_util:.3f};c_dist={c_dist:.1f})"
                    )
                elif d_mode != "direct_only" and p_mode != "direct_only" and c_dist + 1.5 < d_dist:
                    approved = False
                    dec_reason = (
                        f"blocked_closer_valid_barrier(c_dist={c_dist:.1f}<d_dist={d_dist:.1f})"
                    )
                else:
                    approved = True
                    dec_reason = (
                        f"approved_utility_safe_override(d={d_util:.3f}>={req_ratio:.2f}*{c_util:.3f},"
                        f"d_dist={d_dist:.1f},c_dist={c_dist:.1f})"
                    )

                override_decisions.append(
                    {
                        "unit_id": u.unit_id,
                        "predictive_target": list(c_tgt),
                        "direct_target": list(best_d),
                        "predictive_valid": c_valid,
                        "predictive_dist_cells": round(c_dist, 3),
                        "direct_dist_cells": round(d_dist, 3),
                        "predictive_util": round(c_util, 4),
                        "direct_util": round(d_util, 4),
                        "decision": "APPROVED" if approved else "BLOCKED",
                        "reason": dec_reason,
                    }
                )
                if approved:
                    ratio = d_util / max(c_util, 1e-6)
                    if best_swap is None or ratio > best_swap[0]:
                        best_swap = (ratio, u, best_d, c_util, d_util, c_dist, d_dist, dec_reason)

            if best_swap is None:
                break
            _, chosen_u, chosen_d, old_cu, new_du, _, _, dec_reason = best_swap
            old_ct = chosen_u.assigned_target  # type: ignore[assignment]
            reserved_targets.discard(old_ct)
            reserved_targets.add(chosen_d)
            chosen_u.assigned_target = chosen_d
            chosen_u.assigned_role = "direct_attack"
            chosen_u.assigned_reason = f"direct_attack_override:{dec_reason}"
            chosen_u.assigned_utility = round(new_du, 4)
            reason_notes[(chosen_u.unit_id, chosen_d)] = f"direct_attack_override ({dec_reason})"
            committed_direct_count += 1
            if chosen_d in cell_to_inc:
                covered_incidents.add(cell_to_inc[chosen_d])

        gate["assigned_direct_units"] = sum(1 for u in eligible if u.assigned_role == "direct_attack")
        gate["assigned_predictive_units"] = sum(1 for u in eligible if u.assigned_role == "predictive_containment")
        gate["covered_incident_ids"] = sorted(covered_incidents)
        gate["override_decisions"] = override_decisions
        gate["allowed_barrier_cells_count"] = len(allowed_barrier_cells)
        gate["total_valid_barrier_cells_count"] = len(all_valid_barrier_cells)
        return "predictive_interception_v2_4", False, None, reason_notes, gate

    def _try_suppress(
        self,
        unit: FirefightingUnit,
        state: np.ndarray,
        burn_age: np.ndarray,
        step_idx: int,
        executed_strategy: str,
    ) -> List[Dict[str, Any]]:
        """Suppress target cell (if within effective operating range, capacity, and not on cooldown)."""
        actions_log: List[Dict[str, Any]] = []
        if unit.assigned_target is None:
            return actions_log
        if unit.cooldown_remaining > 0 or (unit.remaining_capacity or 0) <= 0:
            return actions_log

        tr, tc = unit.assigned_target
        dist = _euclidean_distance((unit.row, unit.col), (tr, tc))
        if dist > unit.operating_range_cells + 1e-9:
            return actions_log

        curr_val = int(state[tr, tc])
        if curr_val == int(FireState.BURNING):
            action_type = "direct_suppression"
            action = ContainmentAction(step=step_idx, cells=((tr, tc),), suppress_burning=True)
        elif curr_val == int(FireState.UNBURNED) and int(self.sim.env.fuel_type[tr, tc]) != 0:
            action_type = (
                "predictive_firebreak"
                if executed_strategy in (
                    "predictive_interception",
                    "predictive_interception_v2",
                    "predictive_interception_v2_1",
                    "predictive_interception_v2_2",
                    "predictive_interception_v2_3",
                    "predictive_interception_v2_4",
                )
                else "preventive_firebreak"
            )
            action = ContainmentAction(step=step_idx, cells=((tr, tc),), suppress_burning=False)
        else:
            unit.assigned_target = None
            unit.assigned_role = None
            unit.assigned_reason = "target_no_longer_valid"
            unit.assigned_utility = 0.0
            return actions_log

        applied = self.sim.apply_containment(state, burn_age, action)
        if applied > 0:
            unit.transition_to(UnitStatus.FIGHTING)
            unit.remaining_capacity = int(unit.remaining_capacity) - applied
            unit.cells_suppressed += applied
            unit.assigned_target = None
            unit.assigned_role = None
            unit.assigned_reason = "task_completed"
            unit.assigned_utility = 0.0
            actions_log.append(
                {
                    "unit_id": unit.unit_id,
                    "cell": [tr, tc],
                    "prev_state": curr_val,
                    "new_state": int(state[tr, tc]),
                    "action_type": action_type,
                }
            )
            if unit.remaining_capacity <= 0:
                unit.cooldown_remaining = unit.cooldown_steps
                if unit.cooldown_remaining > 0:
                    unit.transition_to(UnitStatus.COOLDOWN)
                elif (unit.row, unit.col) != unit.base_position:
                    unit.transition_to(UnitStatus.RETURNING)
                else:
                    unit.remaining_capacity = unit.suppression_capacity
                    unit.transition_to(UnitStatus.AVAILABLE)
        return actions_log

    def run(
        self,
        initial_state: np.ndarray,
        units: Sequence[FirefightingUnit],
        num_steps: int,
        *,
        strategy: str = "conventional_nearest",
        seed: int = 42,
        lookahead_steps: int = 2,
        v2_config: Optional[PredictiveV2Config] = None,
        v2_1_config: Optional[PredictiveV2_1Config] = None,
        v2_2_config: Optional[PredictiveV2_2Config] = None,
        v2_3_config: Optional[PredictiveV2_3Config] = None,
        v2_4_config: Optional[PredictiveV2_4Config] = None,
    ) -> MultiAgentResult:
        """Execute a complete multi-agent firefighting simulation."""
        if strategy not in (
            "conventional_nearest",
            "predictive_interception",
            "predictive_interception_v2",
            "predictive_interception_v2_1",
            "predictive_interception_v2_2",
            "predictive_interception_v2_3",
            "predictive_interception_v2_4",
        ):
            raise ValueError(
                f"Unknown strategy '{strategy}'. Use 'conventional_nearest', "
                "'predictive_interception', 'predictive_interception_v2', "
                "'predictive_interception_v2_1', 'predictive_interception_v2_2', "
                "'predictive_interception_v2_3', or 'predictive_interception_v2_4'."
            )
        if num_steps < 1:
            raise ValueError(f"num_steps must be >= 1, got {num_steps}")

        v2_cfg = v2_config or PredictiveV2Config(lookahead_steps=lookahead_steps)
        v2_1_cfg = v2_1_config or PredictiveV2_1Config(lookahead_steps=lookahead_steps)
        v2_2_cfg = v2_2_config or PredictiveV2_2Config(lookahead_steps=lookahead_steps)
        v2_3_cfg = v2_3_config or PredictiveV2_3Config(lookahead_steps=lookahead_steps)
        v2_4_cfg = v2_4_config or PredictiveV2_4Config(lookahead_steps=lookahead_steps)
        rng = np.random.default_rng(int(seed))
        state = np.asarray(initial_state, dtype=np.int8).copy()
        if state.shape != (self.rows, self.cols):
            raise ValueError(f"initial_state must have shape {(self.rows, self.cols)}, got {state.shape}")
        burn_age = np.zeros((self.rows, self.cols), dtype=np.int32)
        active_units = self._validate_units(units)

        states = np.zeros((num_steps + 1, self.rows, self.cols), dtype=np.int8)
        states[0] = state
        step_logs: List[Dict[str, Any]] = []
        cumulative_capacity_used = 0
        fallback_count = 0
        total_reassignments = 0
        zero_action_steps = 0
        containment_time_step: Optional[int] = None

        # Persistent per-incident barrier plans (used only by predictive_interception_v2_1)
        persistent_plans: List[IncidentBarrierPlan] = []
        next_plan_id = 1

        for t in range(num_steps):
            # Capture pre-step committed targets & validity for UNIFIED accounting across ALL strategies
            pre_step_targets: Dict[str, Optional[Tuple[int, int]]] = {}
            pre_step_valid: Dict[str, bool] = {}
            for u in active_units:
                tgt = u.assigned_target
                pre_step_targets[u.unit_id] = tgt
                if tgt is not None:
                    tr, tc = tgt
                    pre_step_valid[u.unit_id] = (
                        0 <= tr < self.rows
                        and 0 <= tc < self.cols
                        and int(state[tr, tc]) in (int(FireState.UNBURNED), int(FireState.BURNING))
                        and int(self.sim.env.fuel_type[tr, tc]) != 0
                    )
                else:
                    pre_step_valid[u.unit_id] = False

            # 1. Tick cooldowns and handle returning units at base
            for u in active_units:
                if u.status == UnitStatus.COOLDOWN:
                    if u.cooldown_remaining > 0:
                        u.cooldown_remaining -= 1
                    if u.cooldown_remaining == 0:
                        if (u.remaining_capacity or 0) <= 0:
                            u.transition_to(UnitStatus.RETURNING)
                        else:
                            u.transition_to(UnitStatus.AVAILABLE)

            # 2. Identify active targets (clustered incidents, front, predicted interception)
            eff_lookahead = (
                v2_4_cfg.lookahead_steps
                if strategy == "predictive_interception_v2_4"
                else (
                    v2_3_cfg.lookahead_steps
                    if strategy == "predictive_interception_v2_3"
                    else (
                        v2_2_cfg.lookahead_steps
                        if strategy == "predictive_interception_v2_2"
                        else (v2_1_cfg.lookahead_steps if strategy == "predictive_interception_v2_1" else v2_cfg.lookahead_steps)
                    )
                )
            )
            targets_info = identify_fire_targets(self.sim, state, lookahead_steps=eff_lookahead)

            # Clear stale assigned targets that are already burned, contained, or invalid
            stale_reasons_map: Dict[str, str] = {}
            reserved: Set[Tuple[int, int]] = set()
            for u in active_units:
                if u.assigned_target is not None:
                    tr, tc = u.assigned_target
                    t_state = int(state[tr, tc])
                    stale_reason: Optional[str] = None
                    if t_state == int(FireState.BURNED):
                        stale_reason = "target_already_burned"
                    elif t_state == int(FireState.CONTAINED):
                        stale_reason = "target_already_contained"
                    elif int(self.sim.env.fuel_type[tr, tc]) == 0:
                        stale_reason = "target_non_burnable"
                    if stale_reason is not None:
                        stale_reasons_map[u.unit_id] = stale_reason
                        u.assigned_target = None
                        u.assigned_role = None
                        u.assigned_reason = stale_reason
                        u.assigned_utility = 0.0
                    else:
                        reserved.add(u.assigned_target)

            # 3. Run target assignment strategy
            barrier_plan: Optional[Dict[str, Any]] = None
            plan_events: List[Dict[str, Any]] = []
            strategy_reason_notes: Dict[Tuple[str, Tuple[int, int]], str] = {}

            if strategy == "conventional_nearest":
                self._assign_conventional(active_units, targets_info, reserved)
                exec_strategy, fallback_used, fallback_reason = "conventional_nearest", False, None
            elif strategy == "predictive_interception":
                exec_strategy, fallback_used, fallback_reason = self._assign_predictive(
                    active_units, targets_info, reserved
                )
                if fallback_used:
                    fallback_count += 1
            elif strategy == "predictive_interception_v2":
                barrier_plan = plan_contiguous_firebreak(
                    self.sim,
                    state,
                    targets_info,
                    lead_cells=v2_cfg.barrier_lead_cells,
                    half_span=v2_cfg.barrier_half_span,
                )
                exec_strategy, fallback_used, fallback_reason, v2_reassign = self._assign_predictive_v2(
                    active_units, state, targets_info, reserved, v2_cfg, barrier_plan
                )
                for ev in v2_reassign:
                    if ev.get("new_target") is not None:
                        strategy_reason_notes[(ev["unit_id"], tuple(ev["new_target"]))] = ev["reason"]
                if fallback_used:
                    fallback_count += 1
            elif strategy == "predictive_interception_v2_1":
                persistent_plans, next_plan_id, plan_events = update_incident_barrier_plans(
                    self.sim,
                    state,
                    targets_info["incidents"],
                    persistent_plans,
                    step_idx=t + 1,
                    next_plan_id=next_plan_id,
                    cfg=v2_1_cfg,
                )
                exec_strategy, fallback_used, fallback_reason, strategy_reason_notes = self._assign_predictive_v2_1(
                    active_units, state, targets_info, reserved, v2_1_cfg, persistent_plans
                )
                barrier_plan = {
                    "active_plans": [p.to_dict() for p in persistent_plans],
                    "active_plan_count": len(persistent_plans),
                    "plan_events": plan_events,
                }
                if fallback_used:
                    fallback_count += 1
            elif strategy == "predictive_interception_v2_2":
                persistent_plans, next_plan_id, plan_events = update_incident_barrier_plans(
                    self.sim,
                    state,
                    targets_info["incidents"],
                    persistent_plans,
                    step_idx=t + 1,
                    next_plan_id=next_plan_id,
                    cfg=v2_2_cfg,
                    enable_penetration_check=True,
                )
                exec_strategy, fallback_used, fallback_reason, strategy_reason_notes = self._assign_predictive_v2_2(
                    active_units, state, targets_info, reserved, v2_2_cfg, persistent_plans
                )
                barrier_plan = {
                    "active_plans": [p.to_dict() for p in persistent_plans],
                    "active_plan_count": len(persistent_plans),
                    "plan_events": plan_events,
                }
                if fallback_used:
                    fallback_count += 1
            elif strategy == "predictive_interception_v2_3":
                persistent_plans, next_plan_id, plan_events = update_incident_barrier_plans(
                    self.sim,
                    state,
                    targets_info["incidents"],
                    persistent_plans,
                    step_idx=t + 1,
                    next_plan_id=next_plan_id,
                    cfg=v2_3_cfg,
                    enable_penetration_check=True,
                )
                exec_strategy, fallback_used, fallback_reason, strategy_reason_notes, gate_info = self._assign_predictive_v2_3(
                    active_units,
                    state,
                    targets_info,
                    reserved,
                    v2_3_cfg,
                    persistent_plans,
                    remaining_steps=num_steps - t,
                    total_steps=num_steps,
                )
                barrier_plan = {
                    "active_plans": [p.to_dict() for p in persistent_plans],
                    "active_plan_count": len(persistent_plans),
                    "plan_events": plan_events,
                    "gating": gate_info,
                }
                if fallback_used:
                    fallback_count += 1
            else:
                persistent_plans, next_plan_id, plan_events = update_incident_barrier_plans(
                    self.sim,
                    state,
                    targets_info["incidents"],
                    persistent_plans,
                    step_idx=t + 1,
                    next_plan_id=next_plan_id,
                    cfg=v2_4_cfg,
                    enable_penetration_check=True,
                )
                exec_strategy, fallback_used, fallback_reason, strategy_reason_notes, gate_info = self._assign_predictive_v2_4(
                    active_units, state, targets_info, reserved, v2_4_cfg, persistent_plans
                )
                barrier_plan = {
                    "active_plans": [p.to_dict() for p in persistent_plans],
                    "active_plan_count": len(persistent_plans),
                    "plan_events": plan_events,
                    "gating": gate_info,
                }
                if fallback_used:
                    fallback_count += 1

            # 3b. UNIFIED reassignment accounting across ALL strategies (computed once post-assign, pre-suppression!)
            step_reassignments: List[Dict[str, Any]] = []
            for u in sorted(active_units, key=lambda x: x.unit_id):
                prev_tgt = pre_step_targets[u.unit_id]
                new_tgt = u.assigned_target
                if prev_tgt is not None and new_tgt is not None and new_tgt != prev_tgt:
                    reason = (
                        stale_reasons_map.get(u.unit_id)
                        or strategy_reason_notes.get((u.unit_id, new_tgt))
                        or f"{exec_strategy}_target_switch"
                    )
                    step_reassignments.append(
                        {
                            "timestep": t + 1,
                            "unit_id": u.unit_id,
                            "old_target": list(prev_tgt),
                            "new_target": list(new_tgt),
                            "reason": reason,
                            "old_target_still_valid": pre_step_valid[u.unit_id],
                        }
                    )
                    total_reassignments += 1
                elif prev_tgt is not None and new_tgt is None and u.unit_id in stale_reasons_map:
                    step_reassignments.append(
                        {
                            "timestep": t + 1,
                            "unit_id": u.unit_id,
                            "old_target": list(prev_tgt),
                            "new_target": None,
                            "reason": stale_reasons_map[u.unit_id],
                            "old_target_still_valid": False,
                        }
                    )

            # 4. Move units & perform suppression actions
            step_suppression_actions: List[Dict[str, Any]] = []
            step_unit_snapshots: List[Dict[str, Any]] = []
            step_cap_used = 0

            for u in sorted(active_units, key=lambda x: x.unit_id):
                d_cells, d_m = 0.0, 0.0
                if u.status == UnitStatus.COOLDOWN:
                    pass
                elif u.status == UnitStatus.RETURNING:
                    d_cells, d_m = move_unit_toward(
                        u, u.base_position, self.rows, self.cols, self.cell_size_m  # type: ignore[arg-type]
                    )
                    if (u.row, u.col) == u.base_position:
                        u.remaining_capacity = u.suppression_capacity
                        u.assigned_target = None
                        u.transition_to(UnitStatus.AVAILABLE)
                elif u.assigned_target is not None:
                    dist_to_target = _euclidean_distance((u.row, u.col), u.assigned_target)
                    if dist_to_target > u.operating_range_cells + 1e-9:
                        u.transition_to(UnitStatus.MOVING)
                        d_cells, d_m = move_unit_toward(
                            u, u.assigned_target, self.rows, self.cols, self.cell_size_m
                        )
                    # Suppress immediately if now within operating range
                    actions = self._try_suppress(u, state, burn_age, t, exec_strategy)
                    if actions:
                        step_suppression_actions.extend(actions)
                        step_cap_used += len(actions)
                    elif u.status == UnitStatus.FIGHTING and u.assigned_target is None:
                        u.transition_to(UnitStatus.AVAILABLE)
                else:
                    if u.status in (UnitStatus.MOVING, UnitStatus.FIGHTING):
                        u.transition_to(UnitStatus.AVAILABLE)

                step_unit_snapshots.append(u.snapshot(d_cells, d_m))

            cumulative_capacity_used += step_cap_used

            # 5. Advance wildfire via FireSimulator.step() (sole stochastic step)
            next_state, next_burn_age, _, newly_ignited = self.sim.step(state, burn_age, rng)
            states[t + 1] = next_state
            state = next_state
            burn_age = next_burn_age

            cell_area_ha = (self.cell_size_m * self.cell_size_m) / 10_000.0
            burning_cnt = int(np.sum(state == int(FireState.BURNING)))
            burned_cnt = int(np.sum(state == int(FireState.BURNED)))
            contained_cnt = int(np.sum(state == int(FireState.CONTAINED)))
            unburned_cnt = int(np.sum(state == int(FireState.UNBURNED)))

            if step_cap_used == 0:
                zero_action_steps += 1
            if burning_cnt == 0 and containment_time_step is None:
                containment_time_step = t + 1

            step_logs.append(
                {
                    "timestep": t + 1,
                    "time_minutes": (t + 1) * self.sim.env.timestep_minutes,
                    "strategy_requested": strategy,
                    "strategy_executed": exec_strategy,
                    "fallback_used": fallback_used,
                    "fallback_reason": fallback_reason,
                    "fire_summary": {
                        "unburned_cells": unburned_cnt,
                        "burning_cells": burning_cnt,
                        "burned_cells": burned_cnt,
                        "contained_cells": contained_cnt,
                        "newly_ignited_cells": int(np.sum(newly_ignited)),
                        "incident_count": targets_info["incident_count"],
                        "affected_area_ha": round((burning_cnt + burned_cnt) * cell_area_ha, 2),
                    },
                    "units": step_unit_snapshots,
                    "suppression_actions": step_suppression_actions,
                    "reassignments": step_reassignments,
                    "barrier_plan": barrier_plan,
                    "resource_consumption": {
                        "capacity_used_this_step": step_cap_used,
                        "cumulative_capacity_used": cumulative_capacity_used,
                        "total_remaining_capacity": int(
                            sum(u.remaining_capacity or 0 for u in active_units)
                        ),
                    },
                }
            )

        final_fire = step_logs[-1]["fire_summary"]
        action_counts: Dict[str, int] = {}
        for log in step_logs:
            for act in log["suppression_actions"]:
                at = act["action_type"]
                action_counts[at] = action_counts.get(at, 0) + 1

        summary = {
            "strategy_requested": strategy,
            "num_steps": num_steps,
            "num_units": len(active_units),
            "fallback_steps": fallback_count,
            "total_cells_suppressed": int(sum(u.cells_suppressed for u in active_units)),
            "action_type_counts": action_counts,
            "target_reassignments": total_reassignments,
            "zero_action_steps": zero_action_steps,
            "containment_time_step": containment_time_step,
            "containment_time_minutes": (
                containment_time_step * self.sim.env.timestep_minutes
                if containment_time_step is not None
                else None
            ),
            "total_travel_distance_cells": round(
                float(sum(u.travel_distance_cells for u in active_units)), 4
            ),
            "total_travel_distance_m": round(
                float(sum(u.travel_distance_m for u in active_units)), 2
            ),
            "final_burning_cells": final_fire["burning_cells"],
            "final_burned_cells": final_fire["burned_cells"],
            "final_contained_cells": final_fire["contained_cells"],
            "final_affected_area_ha": final_fire["affected_area_ha"],
        }
        return MultiAgentResult(
            strategy_requested=strategy,
            states=states,
            step_logs=step_logs,
            final_units=active_units,
            summary=summary,
            seed=int(seed),
        )


def compare_strategies(
    sim: FireSimulator,
    initial_state: np.ndarray,
    units: Sequence[FirefightingUnit],
    num_steps: int,
    *,
    seed: int = 42,
    lookahead_steps: int = 2,
    v2_config: Optional[PredictiveV2Config] = None,
) -> Dict[str, Any]:
    """Compare no-intervention baseline, conventional, predictive V1, and predictive V2."""
    no_int = sim.run(initial_state, num_steps=num_steps, seed=seed)
    no_int_final = no_int.step_summaries[-1]

    coord = MultiAgentCoordinator(sim)
    conv = coord.run(
        initial_state, units, num_steps=num_steps, strategy="conventional_nearest", seed=seed
    )
    pred_v2 = coord.run(
        initial_state,
        units,
        num_steps=num_steps,
        strategy="predictive_interception_v2",
        seed=seed,
        lookahead_steps=lookahead_steps,
        v2_config=v2_config,
    )
    return {
        "seed": int(seed),
        "num_steps": int(num_steps),
        "no_intervention": {
            "final_burning_cells": no_int_final["burning_cells"],
            "final_burned_cells": no_int_final["burned_cells"],
            "final_contained_cells": no_int_final["contained_cells"],
            "final_affected_area_ha": no_int_final["affected_area_ha"],
        },
        "conventional_nearest": conv.summary,
        "predictive_interception_v2": pred_v2.summary,
    }
