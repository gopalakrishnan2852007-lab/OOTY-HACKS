"""Probabilistic hidden-wildfire-state reconstruction engine for BLACKOUT Phase 2.

Outputs per cell (64x64 grid):
    - p_burning: float64 in [0, 1] — belief that cell is actively burning at cutoff T
    - p_affected: float64 in [0, 1] — cumulative belief cell has burned/is burning by T
    - uncertainty: float64 in [0, 1] — explicit epistemic/observation uncertainty
    - observation_count: int32 — count of valid causal thermal packets for cell up to T
    - latest_observation_age: float64 — T - max(event_step) among valid packets, or NaN if unobserved
    - reconstruction_provenance: object string distinguishing observed vs propagated vs unobserved

Hard invariants enforced strictly on EVERY reconstructed checkpoint:
    1. Only packets with available_step <= T are consumed (zero future leakage).
    2. Rock / non-burnable cells ALWAYS have p_burning = 0.0 and p_affected = 0.0.
    3. p_affected(T) >= p_affected(T_prev) monotonically across checkpoints.
    4. 0.0 <= p_burning(T) <= p_affected(T) <= 1.0.
    5. Unobserved cells remain distinguishable from confidently unaffected cells
       (observation_count == 0, latest_observation_age == NaN, higher uncertainty,
        explicit provenance).
    6. `quality_hint` is NEVER used as a calibrated reliability probability.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from backend.blackout.reliability import (
    SourceReliabilityModel,
    _weighted_median,
)
from backend.blackout.schemas import (
    CELL_SIZE_M,
    GRID_COLS,
    GRID_ROWS,
    cell_id_to_row_col,
)
from backend.blackout.temporal_processor import (
    CausalSnapshot,
    TemporalObservationProcessor,
)
from backend.blackout.terrain_adapter import CleanedTerrainGrid
from backend.blackout.transition_model import HistoricalTransitionModel
from backend.blackout.weather_field import (
    WeatherFieldState,
    build_causal_weather_field,
)


# 8-connected Moore neighborhood: (dr, dc, dist_m, unit_east, unit_north)
_SQRT2_INV = 1.0 / float(np.sqrt(2.0))
_NEIGHBORS_8: Tuple[Tuple[int, int, float, float, float], ...] = (
    (-1, 0, CELL_SIZE_M, 0.0, 1.0),
    (-1, 1, CELL_SIZE_M * float(np.sqrt(2.0)), _SQRT2_INV, _SQRT2_INV),
    (0, 1, CELL_SIZE_M, 1.0, 0.0),
    (1, 1, CELL_SIZE_M * float(np.sqrt(2.0)), _SQRT2_INV, -_SQRT2_INV),
    (1, 0, CELL_SIZE_M, 0.0, -1.0),
    (1, -1, CELL_SIZE_M * float(np.sqrt(2.0)), -_SQRT2_INV, -_SQRT2_INV),
    (0, -1, CELL_SIZE_M, -1.0, 0.0),
    (-1, -1, CELL_SIZE_M * float(np.sqrt(2.0)), -_SQRT2_INV, _SQRT2_INV),
)


def _shift_from_neighbor(arr: np.ndarray, dr: int, dc: int, fill_value: float = 0.0) -> np.ndarray:
    rows, cols = arr.shape
    out = np.full((rows, cols), fill_value, dtype=np.float64)
    src_r0, src_r1 = max(0, -dr), min(rows, rows - dr)
    src_c0, src_c1 = max(0, -dc), min(cols, cols - dc)
    dst_r0, dst_r1 = max(0, dr), min(rows, rows + dr)
    dst_c0, dst_c1 = max(0, dc), min(cols, cols + dc)
    out[dst_r0:dst_r1, dst_c0:dst_c1] = arr[src_r0:src_r1, src_c0:src_c1]
    return out


@dataclass
class ReconstructedState:
    """Hidden wildfire belief state reconstructed causally at (scenario_id, cutoff_step)."""

    scenario_id: str
    cutoff_step: int
    method: str
    p_burning: np.ndarray                     # (64, 64) float64 in [0, 1]
    p_affected: np.ndarray                    # (64, 64) float64 in [0, 1]
    uncertainty: np.ndarray                   # (64, 64) float64 in [0, 1]
    observation_count: np.ndarray             # (64, 64) int32
    latest_observation_age: np.ndarray        # (64, 64) float64 (NaN if unobserved)
    reconstruction_provenance: np.ndarray     # (64, 64) object strings
    weather_field: Optional[WeatherFieldState] = None
    notes: List[str] = field(default_factory=list)

    def validate_invariants(
        self,
        terrain: CleanedTerrainGrid,
        prev_state: Optional["ReconstructedState"] = None,
    ) -> None:
        """Hard runtime assertion enforcing physical and temporal invariants."""
        for name in ("p_burning", "p_affected", "uncertainty"):
            arr = getattr(self, name)
            if arr.shape != (GRID_ROWS, GRID_COLS):
                raise AssertionError(f"{name} shape mismatch: {arr.shape}")
            if not np.all(np.isfinite(arr)):
                raise AssertionError(f"{name} contains NaN or Inf")
            if np.any((arr < 0.0) | (arr > 1.0)):
                raise AssertionError(f"{name} contains values outside [0, 1]")

        if np.any(self.p_burning > self.p_affected + 1e-12):
            raise AssertionError("Invariant violated: p_burning > p_affected")
        if np.any(self.p_burning[terrain.non_burnable_mask] > 0.0):
            raise AssertionError("Invariant violated: p_burning > 0 on rock/non-burnable cell")
        if np.any(self.p_affected[terrain.non_burnable_mask] > 0.0):
            raise AssertionError("Invariant violated: p_affected > 0 on rock/non-burnable cell")
        if prev_state is not None:
            if np.any(self.p_affected + 1e-12 < prev_state.p_affected):
                raise AssertionError("Invariant violated: p_affected decreased across checkpoints")

    def to_dataframe(self) -> pd.DataFrame:
        """Flatten 64x64 reconstructed state into canonical cell-level DataFrame."""
        rows, cols = np.meshgrid(
            np.arange(GRID_ROWS, dtype=np.int32),
            np.arange(GRID_COLS, dtype=np.int32),
            indexing="ij",
        )
        cids = [f"C{int(r) * GRID_COLS + int(c):04d}" for r, c in zip(rows.ravel(), cols.ravel())]
        return pd.DataFrame(
            {
                "scenario_id": self.scenario_id,
                "cutoff_step": int(self.cutoff_step),
                "cell_id": cids,
                "row": rows.ravel(),
                "col": cols.ravel(),
                "p_burning": self.p_burning.ravel(),
                "p_affected": self.p_affected.ravel(),
                "uncertainty": self.uncertainty.ravel(),
                "observation_count": self.observation_count.ravel(),
                "latest_observation_age": self.latest_observation_age.ravel(),
                "reconstruction_provenance": self.reconstruction_provenance.ravel(),
            }
        )


def _aggregate_cell_thermal(
    causal_thermal_df: pd.DataFrame,
    *,
    mode: str = "equal_weight",
    reliability: Optional[SourceReliabilityModel],
    recent_window_steps: int = 4,
    recency_half_life_steps: float = 2.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Summarize valid causal thermal observations per cell (burning + cumulative peak signals).

    Modes:
        - 'latest_only': single most recent valid observation (no multi-source fusion)
        - 'equal_weight': equal-weight recency-decayed robust median fusion
        - 'reliability_weighted': CAL01 reliability-weighted recency-decayed median fusion
    """
    obs_count = np.zeros((GRID_ROWS, GRID_COLS), dtype=np.int32)
    latest_age = np.full((GRID_ROWS, GRID_COLS), np.nan, dtype=np.float64)
    recent_burn_est = np.full((GRID_ROWS, GRID_COLS), np.nan, dtype=np.float64)
    peak_aff_est = np.full((GRID_ROWS, GRID_COLS), np.nan, dtype=np.float64)
    obs_mad = np.zeros((GRID_ROWS, GRID_COLS), dtype=np.float64)
    has_recent = np.zeros((GRID_ROWS, GRID_COLS), dtype=bool)
    has_conflict = np.zeros((GRID_ROWS, GRID_COLS), dtype=bool)

    valid = causal_thermal_df[causal_thermal_df["is_valid_thermal"]].copy()
    if valid.empty:
        return obs_count, latest_age, recent_burn_est, peak_aff_est, obs_mad, has_recent, has_conflict

    decay_k = float(np.log(2.0) / max(recency_half_life_steps, 0.5))

    for cid, grp in valid.groupby("cell_id"):
        r, c = cell_id_to_row_col(str(cid))
        vals = grp["thermal_norm"].to_numpy(dtype=np.float64)
        ages = grp["obs_age_steps"].to_numpy(dtype=np.float64)
        obs_count[r, c] = int(len(vals))
        latest_age[r, c] = float(ages.min())

        if mode == "latest_only":
            g_latest = grp.sort_values(["event_step", "available_step"], ascending=[False, False]).iloc[0]
            fused_now = float(np.clip(float(g_latest["thermal_norm"]), 0.0, 1.0))
            peak_aff_est[r, c] = float(np.clip(float(vals.max()), 0.0, 1.0))
            recent_burn_est[r, c] = fused_now
            obs_mad[r, c] = float(np.median(np.abs(vals - fused_now)))
            has_recent[r, c] = bool(ages.min() <= recent_window_steps)
            has_conflict[r, c] = bool(float(vals.max() - vals.min()) >= 0.30)
            continue

        src_w = (
            np.array(
                [reliability.weight_for(str(s)) if reliability is not None else 1.0 for s in grp["source_id"]],
                dtype=np.float64,
            )
            if mode == "reliability_weighted"
            else np.ones(len(vals), dtype=np.float64)
        )

        # Peak historical thermal signal tracks cumulative affected_now (noise-resistant via 85th pct)
        peak_aff_est[r, c] = float(np.clip(np.quantile(vals, 0.85) if len(vals) >= 3 else vals.max(), 0.0, 1.0))

        # Recency-weighted median tracks current active burning_now
        rec_w = np.exp(-decay_k * np.maximum(ages, 0.0))
        eff_w = np.maximum(src_w * rec_w, 1e-6)
        fused_now = _weighted_median(vals, eff_w)
        recent_burn_est[r, c] = float(np.clip(fused_now, 0.0, 1.0))
        obs_mad[r, c] = float(np.median(np.abs(vals - fused_now)))
        has_recent[r, c] = bool(ages.min() <= recent_window_steps)
        has_conflict[r, c] = bool(float(vals.max() - vals.min()) >= 0.30)

    return obs_count, latest_age, recent_burn_est, peak_aff_est, obs_mad, has_recent, has_conflict


def _thermal_to_burning_prob(signal: np.ndarray) -> np.ndarray:
    """Monotonic, conservative mapping from normalized thermal reading [0, 1] -> p_burning.

    Grounded in audit findings: thermal readings on unaffected cells average ~0.18-0.24
    while actively burning cells average ~0.74-0.79 (not raw identity probability!).
    """
    return 1.0 / (1.0 + np.exp(-6.5 * (signal - 0.56)))


def _thermal_to_affected_prob(peak_signal: np.ndarray) -> np.ndarray:
    """Conservative mapping from historical peak thermal reading -> cumulative p_affected."""
    return 1.0 / (1.0 + np.exp(-6.0 * (peak_signal - 0.54)))


def _simple_physics_pairwise_prob(
    terrain: CleanedTerrainGrid,
    weather: WeatherFieldState,
    dr: int,
    dc: int,
    dist_m: float,
    unit_east: float,
    unit_north: float,
) -> np.ndarray:
    """Simple, explicitly documented physics-informed prior (isolated from FireSimulator)."""
    elev_i = _shift_from_neighbor(terrain.elevation_m, dr, dc, fill_value=0.0)
    slope_grade = (terrain.elevation_m - elev_i) / dist_m
    slope_factor = np.clip(1.0 + 1.8 * slope_grade, 0.45, 2.2)

    wind_proj = weather.wind_u_east_ms * unit_east + weather.wind_v_north_ms * unit_north
    wind_factor = np.exp(0.11 * np.clip(wind_proj, -10.0, 18.0))

    dist_factor = 1.0 if dist_m <= 105.0 else 0.72
    moist_factor = np.exp(-3.2 * terrain.fuel_moisture)
    fuel_factor = 0.35 + 0.85 * terrain.fuel_density
    base = 0.24
    p = base * dist_factor * fuel_factor * moist_factor * wind_factor * slope_factor
    return np.clip(p, 0.0, 0.75)


def _propagate_one_step(
    p_burn: np.ndarray,
    p_aff: np.ndarray,
    terrain: CleanedTerrainGrid,
    weather: WeatherFieldState,
    *,
    historical_model: Optional[HistoricalTransitionModel] = None,
    burn_retention: float = 0.74,
) -> Tuple[np.ndarray, np.ndarray]:
    """Advance soft (p_burn, p_aff) belief grids one 10-minute step causally."""
    no_ignite_prob = np.ones((GRID_ROWS, GRID_COLS), dtype=np.float64)

    for dr, dc, dist_m, ue, un in _NEIGHBORS_8:
        nb_burn = _shift_from_neighbor(p_burn, dr, dc, fill_value=0.0)
        if historical_model is not None:
            elev_i = _shift_from_neighbor(terrain.elevation_m, dr, dc, fill_value=0.0)
            slope_deg = np.degrees(np.arctan((terrain.elevation_m - elev_i) / dist_m))
            wind_toward = weather.wind_u_east_ms * ue + weather.wind_v_north_ms * un
            p_pair = historical_model.predict_pairwise(
                terrain.fuel_density,
                terrain.fuel_moisture,
                slope_deg,
                wind_toward,
                np.full((GRID_ROWS, GRID_COLS), dist_m, dtype=np.float64),
            )
        else:
            p_pair = _simple_physics_pairwise_prob(terrain, weather, dr, dc, dist_m, ue, un)

        no_ignite_prob *= (1.0 - np.clip(nb_burn * p_pair, 0.0, 0.99))

    p_ignite = (1.0 - no_ignite_prob) * terrain.burnable_mask.astype(np.float64)
    p_new_burn = (1.0 - p_aff) * p_ignite
    p_burn_next = np.clip(p_burn * burn_retention + p_new_burn, 0.0, 1.0)
    p_aff_next = np.clip(p_aff + p_new_burn, 0.0, 1.0)

    # Hard physical constraints
    p_burn_next[terrain.non_burnable_mask] = 0.0
    p_aff_next[terrain.non_burnable_mask] = 0.0
    p_burn_next = np.minimum(p_burn_next, p_aff_next)
    return p_burn_next, p_aff_next


class HiddenStateReconstructor:
    """Reconstructs 64x64 hidden wildfire state causally under noisy/delayed sensors."""

    def __init__(
        self,
        processor: TemporalObservationProcessor,
        terrain: CleanedTerrainGrid,
        *,
        initial_ignition_cell: str = "C2015",
    ) -> None:
        self.processor = processor
        self.terrain = terrain
        self.init_row, self.init_col = cell_id_to_row_col(initial_ignition_cell)

    def _reconstruct_direct_thermal(
        self,
        snap: CausalSnapshot,
        *,
        method: str,
        agg_mode: str,
        reliability: Optional[SourceReliabilityModel],
        prev_state: Optional[ReconstructedState],
    ) -> ReconstructedState:
        """Methods A/B/C: observation-driven baseline without spatial fire propagation."""
        obs_cnt, latest_age, burn_est, peak_est, obs_mad, has_recent, has_conflict = _aggregate_cell_thermal(
            snap.thermal_packets,
            mode=agg_mode,
            reliability=reliability,
        )
        observed_mask = obs_cnt > 0
        # Explicitly neutral/uncertain prior on unobserved cells (NOT confidently zero!)
        p_burn = np.full((GRID_ROWS, GRID_COLS), 0.04, dtype=np.float64)
        p_aff = np.full((GRID_ROWS, GRID_COLS), 0.08, dtype=np.float64)
        unc = np.full((GRID_ROWS, GRID_COLS), 0.85, dtype=np.float64)
        prov = np.full((GRID_ROWS, GRID_COLS), "unobserved_prior", dtype=object)

        if np.any(observed_mask):
            b_obs = _thermal_to_burning_prob(np.where(observed_mask, burn_est, 0.0))
            a_obs = _thermal_to_affected_prob(np.where(observed_mask, peak_est, 0.0))
            # Soft recency pull toward neutral when observation is stale
            age_safe = np.where(observed_mask, np.nan_to_num(latest_age, nan=12.0), 12.0)
            freshness = np.exp(-0.08 * np.maximum(age_safe, 0.0))
            p_burn[observed_mask] = (
                freshness[observed_mask] * b_obs[observed_mask]
                + (1.0 - freshness[observed_mask]) * 0.05
            )
            p_aff[observed_mask] = a_obs[observed_mask]
            unc[observed_mask] = np.clip(
                0.20 + 0.03 * np.minimum(age_safe[observed_mask], 12.0) + 0.9 * obs_mad[observed_mask],
                0.08,
                0.95,
            )
            prov[observed_mask] = np.where(
                has_conflict[observed_mask],
                "observed_conflict_fused",
                np.where(has_recent[observed_mask], "observed_recent", "observed_stale"),
            )

        # Known initial ignition cell at step 0 is affected by definition
        p_aff[self.init_row, self.init_col] = max(p_aff[self.init_row, self.init_col], 1.0)

        # Enforce monotonicity & hard bounds
        if prev_state is not None:
            p_aff = np.maximum(p_aff, prev_state.p_affected)
        p_burn = np.minimum(p_burn, p_aff)
        p_burn[self.terrain.non_burnable_mask] = 0.0
        p_aff[self.terrain.non_burnable_mask] = 0.0
        unc[self.terrain.non_burnable_mask] = 0.0
        prov[self.terrain.non_burnable_mask] = "non_burnable_rock"

        state = ReconstructedState(
            scenario_id=snap.scenario_id,
            cutoff_step=snap.cutoff_step,
            method=method,
            p_burning=np.clip(p_burn, 0.0, 1.0),
            p_affected=np.clip(p_aff, 0.0, 1.0),
            uncertainty=np.clip(unc, 0.0, 1.0),
            observation_count=obs_cnt,
            latest_observation_age=latest_age,
            reconstruction_provenance=prov,
            notes=[
                "Unobserved cells retain explicit high uncertainty (0.85) and 'unobserved_prior' provenance.",
                "quality_hint is NOT used as a reliability probability.",
            ],
        )
        state.validate_invariants(self.terrain, prev_state=prev_state)
        return state

    def _reconstruct_physics_informed(
        self,
        snap: CausalSnapshot,
        *,
        method: str,
        reliability: Optional[SourceReliabilityModel],
        historical_model: Optional[HistoricalTransitionModel],
        prev_state: Optional[ReconstructedState],
        obs_weight_burn: float = 0.60,
        obs_weight_aff: float = 0.50,
    ) -> ReconstructedState:
        """Method D: causal step-by-step propagation + IDW weather + conservative thermal fusion."""
        start_step = 0 if prev_state is None else int(prev_state.cutoff_step)
        if prev_state is None:
            p_burn = np.zeros((GRID_ROWS, GRID_COLS), dtype=np.float64)
            p_aff = np.zeros((GRID_ROWS, GRID_COLS), dtype=np.float64)
            p_burn[self.init_row, self.init_col] = 1.0
            p_aff[self.init_row, self.init_col] = 1.0
        else:
            p_burn = prev_state.p_burning.copy()
            p_aff = prev_state.p_affected.copy()

        # Propagate strictly using packets available by snap.cutoff_step (NO future packets!)
        # For each intermediate step t, slice weather packets to available_step <= snap.cutoff_step
        # AND event_step <= t so step-by-step wind shifts reflect true historical timing!
        last_weather: Optional[WeatherFieldState] = None
        for step_t in range(start_step + 1, snap.cutoff_step + 1):
            w_sub = snap.weather_packets[snap.weather_packets["event_step"] <= step_t]
            w_field = build_causal_weather_field(w_sub, cutoff_step=snap.cutoff_step, target_step=step_t)
            last_weather = w_field
            p_burn, p_aff = _propagate_one_step(
                p_burn,
                p_aff,
                self.terrain,
                w_field,
                historical_model=historical_model,
            )

        # Save pure propagated prior before thermal observation assimilation
        prior_burn = p_burn.copy()
        prior_aff = p_aff.copy()

        obs_cnt, latest_age, burn_est, peak_est, obs_mad, has_recent, has_conflict = _aggregate_cell_thermal(
            snap.thermal_packets,
            mode=("reliability_weighted" if reliability is not None else "equal_weight"),
            reliability=reliability,
        )
        observed_mask = obs_cnt > 0
        prov = np.full((GRID_ROWS, GRID_COLS), "propagated_unobserved", dtype=object)
        unc = np.clip(0.30 + 0.55 * (1.0 - np.abs(2.0 * prior_aff - 1.0)), 0.25, 0.90)

        if np.any(observed_mask):
            b_obs = _thermal_to_burning_prob(np.where(observed_mask, burn_est, 0.0))
            a_obs = _thermal_to_affected_prob(np.where(observed_mask, peak_est, 0.0))
            age_safe = np.where(observed_mask, np.nan_to_num(latest_age, nan=12.0), 12.0)
            freshness = np.exp(-0.07 * np.maximum(age_safe, 0.0))
            # Reduce assimilation weight slightly when sources conflict
            conflict_damp = np.where(has_conflict, 0.72, 1.0)
            wb = obs_weight_burn * freshness * conflict_damp
            wa = obs_weight_aff * np.maximum(freshness, 0.45) * conflict_damp

            p_burn = prior_burn.copy()
            p_aff = prior_aff.copy()
            p_burn[observed_mask] = (1.0 - wb[observed_mask]) * prior_burn[observed_mask] + wb[observed_mask] * b_obs[observed_mask]
            # Cumulative affected belief updated conservatively while keeping monotonicity below
            p_aff[observed_mask] = (1.0 - wa[observed_mask]) * prior_aff[observed_mask] + wa[observed_mask] * a_obs[observed_mask]

            # Track uncertainty: lower when freshly corroborated, higher when conflicting/stale
            disagree_pen = np.abs(prior_aff - a_obs) * 0.25
            unc[observed_mask] = np.clip(
                0.15 + 0.025 * np.minimum(age_safe[observed_mask], 12.0) + 0.75 * obs_mad[observed_mask] + disagree_pen[observed_mask],
                0.08,
                0.95,
            )
            prov[observed_mask] = np.where(
                has_conflict[observed_mask],
                "propagated_plus_conflict_fused",
                np.where(has_recent[observed_mask], "propagated_plus_recent_obs", "propagated_plus_stale_obs"),
            )

        # Ensure known ignition remains affected
        p_aff[self.init_row, self.init_col] = max(p_aff[self.init_row, self.init_col], 1.0)

        # Hard temporal & physical invariants
        if prev_state is not None:
            p_aff = np.maximum(p_aff, prev_state.p_affected)
        p_burn = np.minimum(p_burn, p_aff)
        p_burn[self.terrain.non_burnable_mask] = 0.0
        p_aff[self.terrain.non_burnable_mask] = 0.0
        unc[self.terrain.non_burnable_mask] = 0.0
        prov[self.terrain.non_burnable_mask] = "non_burnable_rock"

        state = ReconstructedState(
            scenario_id=snap.scenario_id,
            cutoff_step=snap.cutoff_step,
            method=method,
            p_burning=np.clip(p_burn, 0.0, 1.0),
            p_affected=np.clip(p_aff, 0.0, 1.0),
            uncertainty=np.clip(unc, 0.0, 1.0),
            observation_count=obs_cnt,
            latest_observation_age=latest_age,
            reconstruction_provenance=prov,
            weather_field=last_weather,
            notes=[
                "Causal step-by-step propagation using only available_step <= T weather packets.",
                "Unobserved cells retain explicit 'propagated_unobserved' provenance and elevated uncertainty.",
                "quality_hint is NOT used as a reliability probability.",
            ],
        )
        state.validate_invariants(self.terrain, prev_state=prev_state)
        return state

    def reconstruct_sequence(
        self,
        scenario_id: str,
        checkpoint_steps: Tuple[int, ...] = (18, 30, 42, 54, 66),
        *,
        method: str = "physics_informed_simple",
        reliability: Optional[SourceReliabilityModel] = None,
        historical_model: Optional[HistoricalTransitionModel] = None,
    ) -> List[ReconstructedState]:
        """Reconstruct ordered sequence of checkpoints strictly causally."""
        steps_sorted = tuple(sorted(int(s) for s in checkpoint_steps))
        states: List[ReconstructedState] = []
        prev: Optional[ReconstructedState] = None

        for T in steps_sorted:
            snap = self.processor.get_snapshot(scenario_id, T)
            if method == "thermal_only":
                cur = self._reconstruct_direct_thermal(
                    snap, method=method, agg_mode="latest_only", reliability=None, prev_state=prev
                )
            elif method == "equal_weight_fusion":
                cur = self._reconstruct_direct_thermal(
                    snap, method=method, agg_mode="equal_weight", reliability=None, prev_state=prev
                )
            elif method == "reliability_weighted_fusion":
                cur = self._reconstruct_direct_thermal(
                    snap, method=method, agg_mode="reliability_weighted", reliability=reliability, prev_state=prev
                )
            elif method == "physics_informed_simple":
                cur = self._reconstruct_physics_informed(
                    snap, method=method, reliability=reliability, historical_model=None, prev_state=prev
                )
            elif method == "physics_informed_historical":
                cur = self._reconstruct_physics_informed(
                    snap, method=method, reliability=reliability, historical_model=historical_model, prev_state=prev
                )
            else:
                raise ValueError(f"Unknown reconstruction method: {method!r}")
            states.append(cur)
            prev = cur
        return states
