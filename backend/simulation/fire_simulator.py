"""Cellular-automata wildfire simulator (explicit synthetic approximation).

States:
    0 = unburned
    1 = burning
    2 = burned
    3 = contained (firebreak / suppressed barrier)

Spread model documentation:
    At each 10-minute timestep, every unburned cell j evaluates independent
    ignition attempts from each currently burning Moore neighbour i (8-connected):

        p(i -> j) = clip(
            base_spread_prob
            * distance_factor(i, j)
            * fuel_multiplier(fuel_j)
            * vegetation_factor(vegetation_density_j)
            * moisture_factor(fuel_moisture_j)
            * weather_factor(temperature_j, humidity_j)
            * wind_factor(wind_toward_j, step_unit_ij)
            * slope_factor((elev_j - elev_i) / distance_ij),
            0.0,
            max_pairwise_prob,
        )

        P(ignite_j) = 1 - prod_{i burning neighbour} (1 - p(i -> j))

    This is an explicit, configurable synthetic approximation for prototyping.
    It is NOT a scientifically validated physical wildfire spread model.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from backend.data.adapter import StandardizedEnvironment
from backend.simulation.config import ContainmentAction, FireState, SpreadModelConfig


# (dr, dc, is_diagonal, unit_east, unit_north)
# Array convention: row increases South (dr=+1 -> South), col increases East (dc=+1 -> East).
_SQRT2_INV = 1.0 / float(np.sqrt(2.0))
NEIGHBORS_8: Tuple[Tuple[int, int, bool, float, float], ...] = (
    (-1, 0, False, 0.0, 1.0),              # North
    (-1, 1, True, _SQRT2_INV, _SQRT2_INV), # North-East
    (0, 1, False, 1.0, 0.0),               # East
    (1, 1, True, _SQRT2_INV, -_SQRT2_INV), # South-East
    (1, 0, False, 0.0, -1.0),              # South
    (1, -1, True, -_SQRT2_INV, -_SQRT2_INV), # South-West
    (0, -1, False, -1.0, 0.0),             # West
    (-1, -1, True, -_SQRT2_INV, _SQRT2_INV), # North-West
)


def _shift_from_neighbor(arr: np.ndarray, dr: int, dc: int, fill_value: float = 0.0) -> np.ndarray:
    """Return an array aligned with target cell j holding values from neighbour j - (dr, dc).

    If (dr, dc) is the step FROM burning neighbour i TO target cell j, then
    i = (r - dr, c - dc).
    """
    rows, cols = arr.shape
    out = np.full_like(arr, fill_value)

    src_r_start = max(0, -dr)
    src_r_end = min(rows, rows - dr)
    src_c_start = max(0, -dc)
    src_c_end = min(cols, cols - dc)

    dst_r_start = max(0, dr)
    dst_r_end = min(rows, rows + dr)
    dst_c_start = max(0, dc)
    dst_c_end = min(cols, cols + dc)

    out[dst_r_start:dst_r_end, dst_c_start:dst_c_end] = arr[
        src_r_start:src_r_end, src_c_start:src_c_end
    ]
    return out


@dataclass
class SimulationResult:
    """Full trajectory and per-step summaries from one simulation run."""

    states: np.ndarray               # shape (num_steps + 1, rows, cols), int8
    ignition_probs: np.ndarray       # shape (num_steps, rows, cols), float32
    newly_ignited: np.ndarray        # shape (num_steps, rows, cols), bool
    step_summaries: List[Dict[str, float]]
    environment: StandardizedEnvironment
    config: SpreadModelConfig
    seed: int


class FireSimulator:
    """Cellular-automata wildfire simulator driven by StandardizedEnvironment."""

    def __init__(
        self,
        environment: StandardizedEnvironment,
        config: Optional[SpreadModelConfig] = None,
    ) -> None:
        self.env = environment
        self.config = config or SpreadModelConfig()
        self.rows = environment.grid_rows
        self.cols = environment.grid_cols
        self.cell_size_m = environment.cell_size_m
        self._precompute_target_factors()

    def _precompute_target_factors(self) -> None:
        """Precompute cell-local multiplicative spread factors (independent of state)."""
        cfg = self.config
        env = self.env

        # Fuel class multiplier table
        fuel_mult = np.zeros((self.rows, self.cols), dtype=np.float64)
        for code, mult in cfg.fuel_multipliers.items():
            fuel_mult[env.fuel_type == int(code)] = float(mult)

        # Vegetation factor (non-burnable cells already have fuel_mult == 0)
        veg_factor = cfg.veg_min_factor + cfg.veg_density_weight * env.vegetation_density

        # Fuel moisture exponential damping
        moisture_factor = np.exp(-cfg.moisture_decay * env.fuel_moisture)

        # Temperature & humidity scaling
        weather_raw = np.exp(
            cfg.temp_coeff * (env.temperature_c - cfg.temp_ref_c)
            - cfg.humidity_coeff * (env.humidity_pct - cfg.humidity_ref_pct)
        )
        weather_factor = np.clip(weather_raw, cfg.weather_factor_min, cfg.weather_factor_max)

        self._base_cell_factor = (
            cfg.base_spread_prob * fuel_mult * veg_factor * moisture_factor * weather_factor
        )
        self._wind_u_east, self._wind_v_north = env.wind_toward_vectors()

    def compute_ignition_probabilities(self, state: np.ndarray) -> np.ndarray:
        """Compute P(cell j ignites in next 10-min step) given current state grid."""
        cfg = self.config
        elev = self.env.elevation_m
        burning_mask = state == int(FireState.BURNING)
        unburned_mask = state == int(FireState.UNBURNED)

        no_ignition_prob = np.ones((self.rows, self.cols), dtype=np.float64)

        for dr, dc, is_diag, u_step, v_step in NEIGHBORS_8:
            nbr_burning = _shift_from_neighbor(burning_mask.astype(np.int8), dr, dc, fill_value=0)
            active = (nbr_burning == 1) & unburned_mask
            if not np.any(active):
                continue

            dist_m = self.cell_size_m * (np.sqrt(2.0) if is_diag else 1.0)
            dist_factor = cfg.diagonal_distance_factor if is_diag else 1.0

            # Directional wind alignment: wind_toward . step_unit_ij (speed included)
            wind_proj_ms = self._wind_u_east * u_step + self._wind_v_north * v_step
            wind_factor = np.clip(
                np.exp(cfg.wind_speed_coeff * wind_proj_ms),
                cfg.wind_factor_min,
                cfg.wind_factor_max,
            )

            # Directional slope grade: positive uphill (elev_j > elev_i) accelerates spread
            nbr_elev = _shift_from_neighbor(elev, dr, dc, fill_value=np.nan)
            grade = np.where(np.isfinite(nbr_elev), (elev - nbr_elev) / dist_m, 0.0)
            slope_factor = np.clip(
                np.exp(cfg.slope_coeff * grade),
                cfg.slope_factor_min,
                cfg.slope_factor_max,
            )

            p_ij = np.clip(
                self._base_cell_factor * dist_factor * wind_factor * slope_factor,
                0.0,
                cfg.max_pairwise_prob,
            )
            no_ignition_prob = np.where(active, no_ignition_prob * (1.0 - p_ij), no_ignition_prob)

        ignition_prob = np.where(unburned_mask, 1.0 - no_ignition_prob, 0.0)
        return np.clip(ignition_prob, 0.0, 1.0)

    def compute_neighbor_features(self, state: np.ndarray) -> Dict[str, np.ndarray]:
        """Compute current-timestep neighbourhood features without any future leakage."""
        elev = self.env.elevation_m
        burning = (state == int(FireState.BURNING)).astype(np.int32)
        burned = (state == int(FireState.BURNED)).astype(np.int32)
        contained = (state == int(FireState.CONTAINED)).astype(np.int32)

        burning_cardinal = np.zeros((self.rows, self.cols), dtype=np.int32)
        burning_diagonal = np.zeros((self.rows, self.cols), dtype=np.int32)
        burned_count = np.zeros((self.rows, self.cols), dtype=np.int32)
        contained_count = np.zeros((self.rows, self.cols), dtype=np.int32)

        max_uphill_slope = np.full((self.rows, self.cols), -np.inf, dtype=np.float64)
        max_downwind_align = np.full((self.rows, self.cols), -np.inf, dtype=np.float64)

        wind_speed_safe = np.maximum(self.env.wind_speed_ms, 1e-9)
        wind_unit_u = np.where(self.env.wind_speed_ms > 1e-9, self._wind_u_east / wind_speed_safe, 0.0)
        wind_unit_v = np.where(self.env.wind_speed_ms > 1e-9, self._wind_v_north / wind_speed_safe, 0.0)

        for dr, dc, is_diag, u_step, v_step in NEIGHBORS_8:
            nbr_b = _shift_from_neighbor(burning, dr, dc, fill_value=0)
            if is_diag:
                burning_diagonal += nbr_b
            else:
                burning_cardinal += nbr_b

            burned_count += _shift_from_neighbor(burned, dr, dc, fill_value=0)
            contained_count += _shift_from_neighbor(contained, dr, dc, fill_value=0)

            active = nbr_b == 1
            if np.any(active):
                dist_m = self.cell_size_m * (np.sqrt(2.0) if is_diag else 1.0)
                nbr_elev = _shift_from_neighbor(elev, dr, dc, fill_value=np.nan)
                grade = np.where(np.isfinite(nbr_elev), (elev - nbr_elev) / dist_m, 0.0)
                max_uphill_slope = np.where(active, np.maximum(max_uphill_slope, grade), max_uphill_slope)

                align = wind_unit_u * u_step + wind_unit_v * v_step
                max_downwind_align = np.where(
                    active, np.maximum(max_downwind_align, align), max_downwind_align
                )

        total_burning = burning_cardinal + burning_diagonal
        max_uphill_slope = np.where(total_burning > 0, max_uphill_slope, 0.0)
        max_downwind_align = np.where(total_burning > 0, max_downwind_align, 0.0)

        return {
            "burning_neighbors_count": total_burning,
            "burning_cardinal_count": burning_cardinal,
            "burning_diagonal_count": burning_diagonal,
            "burned_neighbors_count": burned_count,
            "contained_neighbors_count": contained_count,
            "max_uphill_burning_slope": max_uphill_slope,
            "max_downwind_alignment": max_downwind_align,
        }

    def create_initial_state(
        self,
        ignition_points: Iterable[Tuple[int, int]],
        initial_contained: Optional[Iterable[Tuple[int, int]]] = None,
    ) -> np.ndarray:
        """Build an initial grid state with specified ignition and containment cells."""
        state = np.full((self.rows, self.cols), int(FireState.UNBURNED), dtype=np.int8)
        if initial_contained:
            for r, c in initial_contained:
                self._check_bounds(r, c)
                state[r, c] = int(FireState.CONTAINED)
        for r, c in ignition_points:
            self._check_bounds(r, c)
            if state[r, c] == int(FireState.CONTAINED):
                continue
            if int(self.env.fuel_type[r, c]) == 0:
                # Shift ignored? Raise explicitly so scenarios don't silently ignite water/rock.
                raise ValueError(
                    f"Ignition point ({r}, {c}) is on a non-burnable cell (fuel_type=0)"
                )
            state[r, c] = int(FireState.BURNING)
        return state

    def apply_containment(
        self, state: np.ndarray, burn_age: np.ndarray, action: ContainmentAction
    ) -> int:
        """Apply a containment action; returns count of newly contained cells."""
        applied = 0
        for r, c in action.cells:
            if not (0 <= r < self.rows and 0 <= c < self.cols):
                continue
            curr = int(state[r, c])
            if curr == int(FireState.UNBURNED) or (
                action.suppress_burning and curr == int(FireState.BURNING)
            ):
                state[r, c] = int(FireState.CONTAINED)
                burn_age[r, c] = 0
                applied += 1
        return applied

    def step(
        self,
        state: np.ndarray,
        burn_age: np.ndarray,
        rng: np.random.Generator,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Advance the simulation by one 10-minute timestep.

        Returns:
            (next_state, next_burn_age, ignition_prob_grid, newly_ignited_mask)
        """
        ignition_prob = self.compute_ignition_probabilities(state)
        draws = rng.random((self.rows, self.cols))
        newly_ignited = (state == int(FireState.UNBURNED)) & (draws < ignition_prob)

        next_state = state.copy()
        next_burn_age = burn_age.copy()

        # Existing burning cells age and transition to burned once duration completes
        burning_mask = state == int(FireState.BURNING)
        next_burn_age[burning_mask] += 1
        burn_out = burning_mask & (next_burn_age >= self.config.burn_duration_steps)
        next_state[burn_out] = int(FireState.BURNED)
        next_burn_age[burn_out] = 0

        # Newly ignited cells begin burning with age 0
        next_state[newly_ignited] = int(FireState.BURNING)
        next_burn_age[newly_ignited] = 0

        return next_state, next_burn_age, ignition_prob, newly_ignited

    def run(
        self,
        initial_state: np.ndarray,
        num_steps: int,
        seed: int,
        containment_actions: Sequence[ContainmentAction] = (),
    ) -> SimulationResult:
        """Run a complete reproducible wildfire simulation."""
        rng = np.random.default_rng(int(seed))
        state = np.asarray(initial_state, dtype=np.int8).copy()
        burn_age = np.zeros((self.rows, self.cols), dtype=np.int32)

        actions_by_step: Dict[int, List[ContainmentAction]] = {}
        for action in containment_actions:
            actions_by_step.setdefault(int(action.step), []).append(action)

        states = np.zeros((num_steps + 1, self.rows, self.cols), dtype=np.int8)
        ignition_probs = np.zeros((num_steps, self.rows, self.cols), dtype=np.float32)
        newly_ignited_all = np.zeros((num_steps, self.rows, self.cols), dtype=bool)
        states[0] = state

        summaries: List[Dict[str, float]] = [self._summarize_state(0, state, 0, 0)]

        for t in range(num_steps):
            contained_added = 0
            if t in actions_by_step:
                for action in actions_by_step[t]:
                    contained_added += self.apply_containment(state, burn_age, action)
                states[t] = state

            next_state, next_burn_age, p_grid, newly_ignited = self.step(state, burn_age, rng)
            ignition_probs[t] = p_grid.astype(np.float32)
            newly_ignited_all[t] = newly_ignited
            states[t + 1] = next_state

            state = next_state
            burn_age = next_burn_age
            summaries.append(
                self._summarize_state(t + 1, state, int(np.sum(newly_ignited)), contained_added)
            )

        return SimulationResult(
            states=states,
            ignition_probs=ignition_probs,
            newly_ignited=newly_ignited_all,
            step_summaries=summaries,
            environment=self.env,
            config=self.config,
            seed=int(seed),
        )

    def _summarize_state(
        self, step_idx: int, state: np.ndarray, newly_ignited: int, newly_contained: int
    ) -> Dict[str, float]:
        cell_area_ha = (self.cell_size_m * self.cell_size_m) / 10_000.0
        unburned = int(np.sum(state == int(FireState.UNBURNED)))
        burning = int(np.sum(state == int(FireState.BURNING)))
        burned = int(np.sum(state == int(FireState.BURNED)))
        contained = int(np.sum(state == int(FireState.CONTAINED)))
        return {
            "timestep": step_idx,
            "time_minutes": step_idx * self.env.timestep_minutes,
            "unburned_cells": unburned,
            "burning_cells": burning,
            "burned_cells": burned,
            "contained_cells": contained,
            "newly_ignited_cells": newly_ignited,
            "newly_contained_cells": newly_contained,
            "affected_area_ha": round((burning + burned) * cell_area_ha, 2),
        }

    def _check_bounds(self, r: int, c: int) -> None:
        if not (0 <= r < self.rows and 0 <= c < self.cols):
            raise ValueError(
                f"Cell coordinate ({r}, {c}) out of bounds for grid ({self.rows}, {self.cols})"
            )
