"""Probabilistic 30-minute and 60-minute wildfire forecasting engine for BLACKOUT Phase 3.

Produces 64x64 cell-level forecasts at checkpoint T using ONLY causal inputs
(available_step <= T, valid terrain, historical priors available at T, and
causally extrapolated weather).

Strict invariants:
    1. Zero future leakage: only packets with available_step <= T are used.
    2. Never uses calibration_truth as runtime features or BLIND01/BLIND02 truth.
    3. Non-burnable (rock) cells ALWAYS have p_burning_now == 0.0,
       p_affected_now == 0.0, p_new_affected_30m == 0.0, p_new_affected_60m == 0.0.
    4. Cells already definitively affected at T (p_affected_now >= 1 - 1e-9)
       have p_new_affected_30m == 0.0 and p_new_affected_60m == 0.0.
    5. Monotonic horizons: p_new_affected_60m >= p_new_affected_30m and
       uncertainty_60m >= uncertainty_30m.
    6. Rolling-origin validation on CAL01 fits calibration/hybrid models strictly
       on checkpoints < T, reporting cold-start T=18 separately.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from backend.blackout.reliability import (
    SourceReliabilityModel,
    calibrate_sources_cal01_only,
)
from backend.blackout.schemas import (
    CALIBRATION_SCENARIO,
    CHECKPOINT_STEPS,
    GRID_COLS,
    GRID_ROWS,
    cell_id_to_row_col,
    load_blackout_table,
    load_calibration_truth_only,
)
from backend.blackout.state_reconstructor import (
    _NEIGHBORS_8,
    HiddenStateReconstructor,
    ReconstructedState,
    _propagate_one_step,
    _shift_from_neighbor,
)
from backend.blackout.temporal_processor import (
    CausalSnapshot,
    TemporalObservationProcessor,
)
from backend.blackout.terrain_adapter import (
    CleanedTerrainGrid,
    build_cleaned_terrain_grid,
)
from backend.blackout.transition_model import (
    HistoricalTransitionModel,
    _fit_logistic_newton,
    _sigmoid,
    fit_historical_transition_model,
)
from backend.blackout.weather_field import (
    WeatherFieldState,
    build_causal_weather_field,
)
from backend.simulation.metrics import evaluate_binary_predictions


FORECAST_MODELS: Tuple[str, ...] = (
    "persistence",
    "physics_spread",
    "historical_spread",
    "hybrid_probabilistic",
)

FORECAST_OUTPUT_COLUMNS: Tuple[str, ...] = (
    "scenario_id",
    "checkpoint_step",
    "row",
    "col",
    "p_burning_now",
    "p_affected_now",
    "p_new_affected_30m",
    "p_new_affected_60m",
    "uncertainty_30m",
    "uncertainty_60m",
    "burnable",
    "model_id",
    "provenance",
)


@dataclass
class ForecastResult:
    """Cell-level 30m (3-step) and 60m (6-step) wildfire forecast at (scenario_id, checkpoint_step)."""

    scenario_id: str
    checkpoint_step: int
    model_id: str
    p_burning_now: np.ndarray        # (64, 64) float64 in [0, 1]
    p_affected_now: np.ndarray       # (64, 64) float64 in [0, 1]
    p_new_affected_30m: np.ndarray   # (64, 64) float64 in [0, 1]
    p_new_affected_60m: np.ndarray   # (64, 64) float64 in [0, 1]
    uncertainty_30m: np.ndarray      # (64, 64) float64 in [0, 1]
    uncertainty_60m: np.ndarray      # (64, 64) float64 in [0, 1]
    burnable: np.ndarray             # (64, 64) bool
    provenance: np.ndarray           # (64, 64) object strings
    reconstructed_state: Optional[ReconstructedState] = None
    weather_field: Optional[WeatherFieldState] = None
    notes: List[str] = field(default_factory=list)

    def validate_invariants(self, terrain: CleanedTerrainGrid) -> None:
        shape = (GRID_ROWS, GRID_COLS)
        for name, arr in (
            ("p_burning_now", self.p_burning_now),
            ("p_affected_now", self.p_affected_now),
            ("p_new_affected_30m", self.p_new_affected_30m),
            ("p_new_affected_60m", self.p_new_affected_60m),
            ("uncertainty_30m", self.uncertainty_30m),
            ("uncertainty_60m", self.uncertainty_60m),
        ):
            if arr.shape != shape:
                raise ValueError(f"{name} shape {arr.shape} != {shape}")
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"{name} contains non-finite values")
            if float(arr.min()) < -1e-9 or float(arr.max()) > 1.0 + 1e-9:
                raise ValueError(f"{name} out of [0, 1]: [{arr.min()}, {arr.max()}]")

        if np.any(self.p_burning_now > self.p_affected_now + 1e-9):
            raise ValueError("Invariant violated: p_burning_now > p_affected_now")
        if np.any(self.p_new_affected_60m + 1e-9 < self.p_new_affected_30m):
            raise ValueError("Invariant violated: p_new_affected_60m < p_new_affected_30m")
        if np.any(self.uncertainty_60m + 1e-9 < self.uncertainty_30m):
            raise ValueError("Invariant violated: uncertainty_60m < uncertainty_30m")

        nb = terrain.non_burnable_mask
        for name, arr in (
            ("p_burning_now", self.p_burning_now),
            ("p_affected_now", self.p_affected_now),
            ("p_new_affected_30m", self.p_new_affected_30m),
            ("p_new_affected_60m", self.p_new_affected_60m),
        ):
            if np.any(arr[nb] != 0.0):
                raise ValueError(f"Non-burnable cell has non-zero {name}")

        def_aff = self.p_affected_now >= 1.0 - 1e-9
        if np.any(self.p_new_affected_30m[def_aff] != 0.0) or np.any(
            self.p_new_affected_60m[def_aff] != 0.0
        ):
            raise ValueError("Definitively affected cell has non-zero p_new_affected")

    def to_dataframe(self) -> pd.DataFrame:
        rr, cc = np.meshgrid(np.arange(GRID_ROWS), np.arange(GRID_COLS), indexing="ij")
        return pd.DataFrame(
            {
                "scenario_id": self.scenario_id,
                "checkpoint_step": int(self.checkpoint_step),
                "row": rr.ravel().astype(np.int32),
                "col": cc.ravel().astype(np.int32),
                "p_burning_now": self.p_burning_now.ravel().astype(np.float64),
                "p_affected_now": self.p_affected_now.ravel().astype(np.float64),
                "p_new_affected_30m": self.p_new_affected_30m.ravel().astype(np.float64),
                "p_new_affected_60m": self.p_new_affected_60m.ravel().astype(np.float64),
                "uncertainty_30m": self.uncertainty_30m.ravel().astype(np.float64),
                "uncertainty_60m": self.uncertainty_60m.ravel().astype(np.float64),
                "burnable": self.burnable.ravel().astype(bool),
                "model_id": self.model_id,
                "provenance": self.provenance.ravel().astype(object),
            },
            columns=list(FORECAST_OUTPUT_COLUMNS),
        )


def _compute_neighbor_features(
    p_burning: np.ndarray,
    p_affected: np.ndarray,
    weather: WeatherFieldState,
) -> Dict[str, np.ndarray]:
    """Compute causal spatial neighbor burning/affected and wind-aligned exposure features."""
    nbr_burns = []
    nbr_affs = []
    wind_aligned_burn = np.zeros((GRID_ROWS, GRID_COLS), dtype=np.float64)

    w_u = weather.wind_u_east_ms
    w_v = weather.wind_v_north_ms
    w_spd = np.maximum(weather.wind_speed_ms, 1e-6)
    w_ue = w_u / w_spd
    w_vn = w_v / w_spd

    for dr, dc, _dist_m, unit_e, unit_n in _NEIGHBORS_8:
        nb_b = _shift_from_neighbor(p_burning, dr, dc, fill_value=0.0)
        nb_a = _shift_from_neighbor(p_affected, dr, dc, fill_value=0.0)
        nbr_burns.append(nb_b)
        nbr_affs.append(nb_a)
        # Neighbor (r-dr, c-dc) -> target (r, c) vector is (unit_e, unit_n)
        cos_align = np.clip(w_ue * unit_e + w_vn * unit_n, -1.0, 1.0)
        wind_weight = 0.5 + 0.5 * np.maximum(cos_align, 0.0) * np.minimum(w_spd / 10.0, 1.5)
        wind_aligned_burn = np.maximum(wind_aligned_burn, nb_b * wind_weight)

    stack_b = np.stack(nbr_burns, axis=0)
    stack_a = np.stack(nbr_affs, axis=0)
    return {
        "max_nbr_burn": np.max(stack_b, axis=0),
        "mean_nbr_burn": np.mean(stack_b, axis=0),
        "max_nbr_aff": np.max(stack_a, axis=0),
        "mean_nbr_aff": np.mean(stack_a, axis=0),
        "wind_aligned_burn": np.clip(wind_aligned_burn, 0.0, 1.5),
    }


def _compute_forecast_uncertainty(
    recon: ReconstructedState,
    weather: WeatherFieldState,
    terrain: CleanedTerrainGrid,
) -> Tuple[np.ndarray, np.ndarray]:
    """Explicit 5-component causal forecast uncertainty for 30m and 60m horizons."""
    obs_unc = np.clip(recon.uncertainty, 0.0, 1.0)
    unobserved = recon.observation_count == 0
    age_safe = np.where(unobserved, 24.0, np.nan_to_num(recon.latest_observation_age, nan=24.0))
    staleness_unc = 1.0 - np.exp(-0.08 * np.maximum(age_safe, 0.0))

    weather_unc = np.clip(weather.uncertainty, 0.0, 1.0)
    terrain_unc = np.clip(
        1.0 - 0.5 * (terrain.fuel_density_confidence + terrain.fuel_moisture_confidence),
        0.0,
        1.0,
    )

    base_unc = (
        0.42 * obs_unc
        + 0.18 * staleness_unc
        + 0.22 * weather_unc
        + 0.18 * terrain_unc
    )
    # Unobserved cells retain elevated floor uncertainty
    base_unc = np.where(unobserved, np.maximum(base_unc, 0.55), base_unc)

    u30 = np.clip(base_unc + 0.08, 0.02, 0.98)
    u60 = np.clip(u30 + 0.08 + 0.06 * weather_unc, 0.02, 0.99)
    u60 = np.maximum(u60, u30)

    # Non-burnable cells have zero spread ambiguity (known rock)
    u30 = np.where(terrain.non_burnable_mask, 0.02, u30)
    u60 = np.where(terrain.non_burnable_mask, 0.03, u60)
    return u30.astype(np.float64), u60.astype(np.float64)


def _apply_target_masks(
    p_30: np.ndarray,
    p_60: np.ndarray,
    p_affected_now: np.ndarray,
    terrain: CleanedTerrainGrid,
) -> Tuple[np.ndarray, np.ndarray]:
    """Enforce burnability, already-affected zeroing, [0,1] bounds, and 60m >= 30m."""
    p_30_c = np.clip(p_30, 0.0, 1.0)
    p_60_c = np.clip(p_60, 0.0, 1.0)
    p_60_c = np.maximum(p_60_c, p_30_c)

    def_aff = p_affected_now >= 1.0 - 1e-9
    mask_zero = terrain.non_burnable_mask | def_aff
    p_30_c = np.where(mask_zero, 0.0, p_30_c)
    p_60_c = np.where(mask_zero, 0.0, p_60_c)
    return p_30_c.astype(np.float64), p_60_c.astype(np.float64)


@dataclass
class HybridCalibrationModel:
    """Pure-NumPy logistic calibration model fit strictly on prior CAL01 checkpoints."""

    feature_names: Tuple[str, ...]
    mean_30: np.ndarray
    std_30: np.ndarray
    weights_30: np.ndarray
    intercept_30: float
    mean_60: np.ndarray
    std_60: np.ndarray
    weights_60: np.ndarray
    intercept_60: float
    train_checkpoints: Tuple[int, ...]
    n_train_rows: int

    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        X_30 = (X - self.mean_30) / self.std_30
        X_60 = (X - self.mean_60) / self.std_60
        p30 = _sigmoid(X_30 @ self.weights_30 + self.intercept_30)
        p60 = _sigmoid(X_60 @ self.weights_60 + self.intercept_60)
        return np.clip(p30, 0.0, 1.0), np.clip(p60, 0.0, 1.0)


def _extract_hybrid_feature_matrix(
    recon: ReconstructedState,
    weather: WeatherFieldState,
    terrain: CleanedTerrainGrid,
    p_phys_30: np.ndarray,
    p_phys_60: np.ndarray,
) -> Tuple[np.ndarray, Tuple[str, ...]]:
    """Build causal per-cell feature matrix (4096, D) for hybrid calibration."""
    nbr = _compute_neighbor_features(recon.p_burning, recon.p_affected, weather)
    unobs = (recon.observation_count == 0).astype(np.float64)
    feats = [
        ("p_burning_now", recon.p_burning),
        ("p_affected_now", recon.p_affected),
        ("p_phys_30", p_phys_30),
        ("p_phys_60", p_phys_60),
        ("max_nbr_burn", nbr["max_nbr_burn"]),
        ("mean_nbr_burn", nbr["mean_nbr_burn"]),
        ("max_nbr_aff", nbr["max_nbr_aff"]),
        ("wind_aligned_burn", nbr["wind_aligned_burn"]),
        ("wind_speed_ms", weather.wind_speed_ms),
        ("humidity_pct", weather.humidity_pct / 100.0),
        ("fuel_density", terrain.fuel_density),
        ("fuel_moisture", terrain.fuel_moisture),
        ("slope_norm", terrain.slope_deg / 45.0),
        ("obs_uncertainty", recon.uncertainty),
        ("is_unobserved", unobs),
    ]
    names = tuple(k for k, _ in feats)
    X = np.column_stack([arr.ravel().astype(np.float64) for _, arr in feats])
    return X, names


def _fit_hybrid_model(
    X_list: Sequence[np.ndarray],
    y30_list: Sequence[np.ndarray],
    y60_list: Sequence[np.ndarray],
    mask_list: Sequence[np.ndarray],
    feature_names: Tuple[str, ...],
    train_checkpoints: Tuple[int, ...],
    l2: float = 8.0,
) -> Optional[HybridCalibrationModel]:
    if not X_list:
        return None
    X_all = np.vstack([x[m] for x, m in zip(X_list, mask_list)])
    y30_all = np.concatenate([y[m] for y, m in zip(y30_list, mask_list)]).astype(np.float64)
    y60_all = np.concatenate([y[m] for y, m in zip(y60_list, mask_list)]).astype(np.float64)
    if len(y30_all) < 100 or int(y30_all.sum()) < 5 or int(y60_all.sum()) < 5:
        return None

    mean = X_all.mean(axis=0)
    std = np.where(X_all.std(axis=0) > 1e-6, X_all.std(axis=0), 1.0)
    X_std = (X_all - mean) / std
    w30, b30 = _fit_logistic_newton(X_std, y30_all, l2=l2, max_iter=30)
    w60, b60 = _fit_logistic_newton(X_std, y60_all, l2=l2, max_iter=30)
    return HybridCalibrationModel(
        feature_names=feature_names,
        mean_30=mean,
        std_30=std,
        weights_30=w30,
        intercept_30=b30,
        mean_60=mean,
        std_60=std,
        weights_60=w60,
        intercept_60=b60,
        train_checkpoints=train_checkpoints,
        n_train_rows=int(len(y30_all)),
    )


class ProbabilisticForecastEngine:
    """Causal 30m and 60m wildfire forecast engine with 4 comparable baselines."""

    def __init__(
        self,
        processor: TemporalObservationProcessor,
        terrain: CleanedTerrainGrid,
        *,
        historical_model: Optional[HistoricalTransitionModel] = None,
        initial_ignition_cell: str = "C2015",
    ) -> None:
        self.processor = processor
        self.terrain = terrain
        self.historical_model = historical_model
        self.initial_ignition_cell = initial_ignition_cell
        self.reconstructor = HiddenStateReconstructor(
            processor, terrain, initial_ignition_cell=initial_ignition_cell
        )

    def _rollout_spread(
        self,
        snap: CausalSnapshot,
        recon: ReconstructedState,
        *,
        use_historical: bool,
        horizon_steps: int = 6,
        burn_retention: float = 0.72,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Causal multi-step rollout returning (p_new_30m, p_new_60m) on [0, 1]."""
        p_b = recon.p_burning.copy()
        p_a = recon.p_affected.copy()
        p_a_30 = p_a.copy()

        for h in range(1, horizon_steps + 1):
            w_h = build_causal_weather_field(
                snap.weather_packets,
                cutoff_step=snap.cutoff_step,
                target_step=snap.cutoff_step + h,
            )
            p_b, p_a = _propagate_one_step(
                p_b,
                p_a,
                self.terrain,
                w_h,
                historical_model=self.historical_model if use_historical else None,
                burn_retention=burn_retention,
            )
            if h == 3:
                p_a_30 = p_a.copy()

        p_new_30 = np.clip(p_a_30 - recon.p_affected, 0.0, 1.0)
        p_new_60 = np.clip(p_a - recon.p_affected, 0.0, 1.0)
        return p_new_30, p_new_60

    def forecast_checkpoint(
        self,
        scenario_id: str,
        checkpoint_step: int,
        *,
        model_id: str = "physics_spread",
        reliability: Optional[SourceReliabilityModel] = None,
        hybrid_model: Optional[HybridCalibrationModel] = None,
        prev_recon_state: Optional[ReconstructedState] = None,
    ) -> ForecastResult:
        if model_id not in FORECAST_MODELS:
            raise ValueError(f"Unsupported model_id '{model_id}'. Expected one of {FORECAST_MODELS}")

        snap = self.processor.get_snapshot(scenario_id, checkpoint_step)
        snap.assert_zero_leakage()

        recon_list = self.reconstructor.reconstruct_sequence(
            scenario_id,
            [checkpoint_step],
            method="reliability_weighted_fusion",
            reliability=reliability,
        )
        recon = recon_list[0]
        if prev_recon_state is not None:
            recon.p_affected = np.maximum(recon.p_affected, prev_recon_state.p_affected)
            recon.p_burning = np.minimum(recon.p_burning, recon.p_affected)
            recon.p_affected[self.terrain.non_burnable_mask] = 0.0
            recon.p_burning[self.terrain.non_burnable_mask] = 0.0

        weather_now = recon.weather_field or build_causal_weather_field(
            snap.weather_packets, cutoff_step=checkpoint_step, target_step=checkpoint_step
        )
        u30, u60 = _compute_forecast_uncertainty(recon, weather_now, self.terrain)
        notes: List[str] = [
            f"causal_cutoff={checkpoint_step}",
            f"weather_method={weather_now.method}",
            f"valid_stations={weather_now.n_valid_stations_used}",
        ]
        prov = recon.reconstruction_provenance.copy()

        if model_id == "persistence":
            nbr = _compute_neighbor_features(recon.p_burning, recon.p_affected, weather_now)
            p_reach_30 = np.clip(0.35 * nbr["max_nbr_burn"] + 0.15 * nbr["mean_nbr_burn"], 0.0, 1.0)
            p_reach_60 = np.clip(0.55 * nbr["max_nbr_burn"] + 0.25 * nbr["mean_nbr_burn"], 0.0, 1.0)
            p30 = (1.0 - recon.p_affected) * p_reach_30
            p60 = (1.0 - recon.p_affected) * p_reach_60
            prov = np.where(self.terrain.non_burnable_mask, "non_burnable", "persistence_causal")

        elif model_id == "physics_spread":
            p30, p60 = self._rollout_spread(snap, recon, use_historical=False)
            prov = np.where(self.terrain.non_burnable_mask, "non_burnable", "physics_causal_rollout")

        elif model_id == "historical_spread":
            if self.historical_model is None:
                raise ValueError("historical_spread requires a fitted HistoricalTransitionModel")
            p30, p60 = self._rollout_spread(snap, recon, use_historical=True)
            prov = np.where(self.terrain.non_burnable_mask, "non_burnable", "historical_causal_rollout")

        else:  # hybrid_probabilistic
            p_phys_30, p_phys_60 = self._rollout_spread(snap, recon, use_historical=False)
            if hybrid_model is None:
                nbr = _compute_neighbor_features(recon.p_burning, recon.p_affected, weather_now)
                p_pers_30 = (1.0 - recon.p_affected) * np.clip(
                    0.35 * nbr["max_nbr_burn"] + 0.15 * nbr["mean_nbr_burn"], 0.0, 1.0
                )
                p_pers_60 = (1.0 - recon.p_affected) * np.clip(
                    0.55 * nbr["max_nbr_burn"] + 0.25 * nbr["mean_nbr_burn"], 0.0, 1.0
                )
                p30 = 0.65 * p_phys_30 + 0.35 * p_pers_30
                p60 = 0.65 * p_phys_60 + 0.35 * p_pers_60
                prov = np.where(
                    self.terrain.non_burnable_mask, "non_burnable", "hybrid_cold_start_prior"
                )
                notes.append("hybrid_cold_start_fallback=true")
            else:
                X, _ = _extract_hybrid_feature_matrix(
                    recon, weather_now, self.terrain, p_phys_30, p_phys_60
                )
                pred30, pred60 = hybrid_model.predict(X)
                pred30_g = pred30.reshape((GRID_ROWS, GRID_COLS))
                pred60_g = pred60.reshape((GRID_ROWS, GRID_COLS))
                p30 = (1.0 - recon.p_affected) * pred30_g
                p60 = (1.0 - recon.p_affected) * pred60_g
                prov = np.where(
                    self.terrain.non_burnable_mask, "non_burnable", "hybrid_rolling_origin_calibrated"
                )
                notes.append(f"hybrid_train_checkpoints={list(hybrid_model.train_checkpoints)}")

        p30, p60 = _apply_target_masks(p30, p60, recon.p_affected, self.terrain)
        res = ForecastResult(
            scenario_id=scenario_id,
            checkpoint_step=int(checkpoint_step),
            model_id=model_id,
            p_burning_now=recon.p_burning.copy(),
            p_affected_now=recon.p_affected.copy(),
            p_new_affected_30m=p30,
            p_new_affected_60m=p60,
            uncertainty_30m=u30,
            uncertainty_60m=u60,
            burnable=self.terrain.burnable_mask.copy(),
            provenance=prov,
            reconstructed_state=recon,
            weather_field=weather_now,
            notes=notes,
        )
        res.validate_invariants(self.terrain)
        return res


def _compute_ece_10bin(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    bins = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    n = max(len(y_true), 1)
    for lo, hi in zip(bins[:-1], bins[1:]):
        if hi == 1.0:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        if np.any(mask):
            ece += (float(mask.sum()) / n) * abs(float(y_true[mask].mean()) - float(y_prob[mask].mean()))
    return float(ece)


def _score_forecast_arrays(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    burnable_flat: np.ndarray,
    obs_count_flat: np.ndarray,
    affected_now_true_flat: np.ndarray,
) -> Dict[str, Any]:
    y_t = y_true.astype(np.int32)
    y_p = np.clip(y_prob.astype(np.float64), 0.0, 1.0)
    overall = evaluate_binary_predictions(y_t, y_p, threshold=0.5)["metrics"]
    overall["ece_10bin"] = _compute_ece_10bin(y_t, y_p)

    # Burnable & not-already-affected cells (the true at-risk population)
    at_risk = burnable_flat & (affected_now_true_flat == 0)
    at_risk_res = (
        evaluate_binary_predictions(y_t[at_risk], y_p[at_risk], threshold=0.5)["metrics"]
        if np.any(at_risk) and len(np.unique(y_t[at_risk])) > 1
        else {"brier_score": float(np.mean((y_p[at_risk] - y_t[at_risk]) ** 2))}
    )

    unobs = obs_count_flat == 0
    obs = obs_count_flat > 0
    unobs_brier = float(np.mean((y_p[unobs] - y_t[unobs]) ** 2)) if np.any(unobs) else None
    obs_brier = float(np.mean((y_p[obs] - y_t[obs]) ** 2)) if np.any(obs) else None
    unobs_pr_auc = (
        evaluate_binary_predictions(y_t[unobs], y_p[unobs], threshold=0.5)["metrics"][
            "pr_auc_average_precision"
        ]
        if np.any(unobs) and len(np.unique(y_t[unobs])) > 1
        else None
    )
    obs_pr_auc = (
        evaluate_binary_predictions(y_t[obs], y_p[obs], threshold=0.5)["metrics"][
            "pr_auc_average_precision"
        ]
        if np.any(obs) and len(np.unique(y_t[obs])) > 1
        else None
    )

    nb_violations = int(np.sum(y_p[~burnable_flat] > 0.0))
    truly_unaff_burnable = burnable_flat & (affected_now_true_flat == 0) & (y_t == 0)
    false_spread_mean_p = (
        float(np.mean(y_p[truly_unaff_burnable])) if np.any(truly_unaff_burnable) else 0.0
    )

    return {
        "n_cells": int(len(y_t)),
        "positives": int(y_t.sum()),
        "brier_score": float(overall["brier_score"]),
        "pr_auc_average_precision": float(overall["pr_auc_average_precision"]),
        "roc_auc": overall["roc_auc"],
        "precision": float(overall["precision"]),
        "recall": float(overall["recall"]),
        "f1": float(overall["f1"]),
        "ece_10bin": float(overall["ece_10bin"]),
        "at_risk_brier": float(at_risk_res["brier_score"]),
        "unobserved_brier": unobs_brier,
        "unobserved_pr_auc": unobs_pr_auc,
        "observed_brier": obs_brier,
        "observed_pr_auc": obs_pr_auc,
        "non_burnable_violations": nb_violations,
        "false_spread_unaffected_mean_p": false_spread_mean_p,
    }


def _truth_grids_at_checkpoint(
    cal_truth: pd.DataFrame,
    checkpoint_step: int,
) -> Dict[str, np.ndarray]:
    sub = cal_truth[cal_truth["cutoff_step"] == int(checkpoint_step)]
    if len(sub) != GRID_ROWS * GRID_COLS:
        raise ValueError(f"Expected 4096 CAL01 truth rows at T={checkpoint_step}, got {len(sub)}")
    aff_now = np.zeros((GRID_ROWS, GRID_COLS), dtype=np.int32)
    new3 = np.zeros((GRID_ROWS, GRID_COLS), dtype=np.int32)
    new6 = np.zeros((GRID_ROWS, GRID_COLS), dtype=np.int32)
    for cid, a_v, n3_v, n6_v in zip(
        sub["cell_id"], sub["affected_now"], sub["new_affected_3"], sub["new_affected_6"]
    ):
        r, c = cell_id_to_row_col(str(cid))
        aff_now[r, c] = int(a_v)
        new3[r, c] = int(n3_v)
        new6[r, c] = int(n6_v)
    return {
        "affected_now": aff_now.ravel(),
        "new_affected_3": new3.ravel(),
        "new_affected_6": new6.ravel(),
    }


def run_rolling_origin_cal01_evaluation(
    *,
    checkpoints: Sequence[int] = CHECKPOINT_STEPS,
) -> Dict[str, Any]:
    """Run strictly causal rolling-origin evaluation on CAL01 across all 4 baselines.

    At checkpoint T:
        - Source reliability is calibrated ONLY on checkpoints < T (at T=18: uniform fallback).
        - Hybrid model is trained ONLY on causal feature/label pairs from checkpoints < T
          (at T=18: cold-start prior fallback).
        - Cold-start (T=18) is reported separately from rolling-origin (T > 18).
    """
    terrain_raw = load_blackout_table("core_reference/terrain.csv")
    thermal_raw = load_blackout_table("thermal_packets.csv")
    weather_raw = load_blackout_table("weather_packets.csv")
    hist_raw = load_blackout_table("core_reference/historical_transitions.csv")
    cal_truth = load_calibration_truth_only()

    terrain = build_cleaned_terrain_grid(terrain_raw)
    processor = TemporalObservationProcessor(thermal_raw, weather_raw)
    hist_model = fit_historical_transition_model(hist_raw)
    engine = ProbabilisticForecastEngine(
        processor, terrain, historical_model=hist_model
    )
    cal01_thermal_norm = processor.thermal_df[processor.thermal_df["scenario_id"] == CALIBRATION_SCENARIO]

    sorted_ckpts = tuple(sorted(int(c) for c in checkpoints))
    burnable_flat = terrain.burnable_mask.ravel()

    # Accumulators for hybrid rolling-origin training (strictly past checkpoints < T)
    hist_X: List[np.ndarray] = []
    hist_y30: List[np.ndarray] = []
    hist_y60: List[np.ndarray] = []
    hist_masks: List[np.ndarray] = []
    hist_ckpts: List[int] = []
    feature_names: Optional[Tuple[str, ...]] = None

    per_model_ckpt_results: Dict[str, Dict[int, Dict[str, Any]]] = {m: {} for m in FORECAST_MODELS}
    per_model_rolling_arrays: Dict[str, Dict[str, List[np.ndarray]]] = {
        m: {
            "y30": [],
            "p30": [],
            "y60": [],
            "p60": [],
            "burn": [],
            "obs": [],
            "aff": [],
        }
        for m in FORECAST_MODELS
    }

    for T in sorted_ckpts:
        past_ckpts = tuple(c for c in sorted_ckpts if c < T)
        if past_ckpts:
            rel_model = calibrate_sources_cal01_only(
                cal01_thermal_norm, cal_truth, train_cutoffs=past_ckpts
            )
        else:
            rel_model = None

        hybrid_model = (
            _fit_hybrid_model(
                hist_X,
                hist_y30,
                hist_y60,
                hist_masks,
                feature_names or (),
                tuple(hist_ckpts),
            )
            if past_ckpts
            else None
        )

        truth_T = _truth_grids_at_checkpoint(cal_truth, T)
        snap_T = processor.get_snapshot(CALIBRATION_SCENARIO, T)
        snap_T.assert_zero_leakage()

        # Run all 4 baselines at T with identical causal inputs
        recon_for_hist: Optional[ReconstructedState] = None
        weather_for_hist: Optional[WeatherFieldState] = None
        phys30_for_hist: Optional[np.ndarray] = None
        phys60_for_hist: Optional[np.ndarray] = None

        for model_id in FORECAST_MODELS:
            f_res = engine.forecast_checkpoint(
                CALIBRATION_SCENARIO,
                T,
                model_id=model_id,
                reliability=rel_model,
                hybrid_model=hybrid_model,
            )
            obs_flat = f_res.reconstructed_state.observation_count.ravel()
            p30_flat = f_res.p_new_affected_30m.ravel()
            p60_flat = f_res.p_new_affected_60m.ravel()

            if model_id == "physics_spread":
                recon_for_hist = f_res.reconstructed_state
                weather_for_hist = f_res.weather_field
                phys30_for_hist = f_res.p_new_affected_30m
                phys60_for_hist = f_res.p_new_affected_60m

            m30 = _score_forecast_arrays(
                truth_T["new_affected_3"],
                p30_flat,
                burnable_flat=burnable_flat,
                obs_count_flat=obs_flat,
                affected_now_true_flat=truth_T["affected_now"],
            )
            m60 = _score_forecast_arrays(
                truth_T["new_affected_6"],
                p60_flat,
                burnable_flat=burnable_flat,
                obs_count_flat=obs_flat,
                affected_now_true_flat=truth_T["affected_now"],
            )
            per_model_ckpt_results[model_id][T] = {
                "30m": m30,
                "60m": m60,
                "cold_start": len(past_ckpts) == 0,
            }
            if len(past_ckpts) > 0:
                acc = per_model_rolling_arrays[model_id]
                acc["y30"].append(truth_T["new_affected_3"])
                acc["p30"].append(p30_flat)
                acc["y60"].append(truth_T["new_affected_6"])
                acc["p60"].append(p60_flat)
                acc["burn"].append(burnable_flat)
                acc["obs"].append(obs_flat)
                acc["aff"].append(truth_T["affected_now"])

        # After scoring T, append T's causal features & truth labels for FUTURE checkpoints > T
        if recon_for_hist is not None and weather_for_hist is not None:
            X_T, f_names = _extract_hybrid_feature_matrix(
                recon_for_hist,
                weather_for_hist,
                terrain,
                phys30_for_hist,
                phys60_for_hist,
            )
            feature_names = f_names
            train_mask = burnable_flat & (recon_for_hist.p_affected.ravel() < 0.95)
            hist_X.append(X_T)
            hist_y30.append(truth_T["new_affected_3"])
            hist_y60.append(truth_T["new_affected_6"])
            hist_masks.append(train_mask)
            hist_ckpts.append(T)

    # Pooled rolling-origin (T > 18) and wind-shift regime summaries
    rolling_summary: Dict[str, Dict[str, Any]] = {}
    cold_start_summary: Dict[str, Dict[str, Any]] = {}
    regime_summary: Dict[str, Dict[str, Any]] = {}
    regimes = {
        "early_T18": (18,),
        "mid_T30_T42": (30, 42),
        "late_T54_T66": (54, 66),
    }

    for model_id in FORECAST_MODELS:
        acc = per_model_rolling_arrays[model_id]
        rolling_summary[model_id] = {
            "30m": _score_forecast_arrays(
                np.concatenate(acc["y30"]),
                np.concatenate(acc["p30"]),
                burnable_flat=np.concatenate(acc["burn"]),
                obs_count_flat=np.concatenate(acc["obs"]),
                affected_now_true_flat=np.concatenate(acc["aff"]),
            ),
            "60m": _score_forecast_arrays(
                np.concatenate(acc["y60"]),
                np.concatenate(acc["p60"]),
                burnable_flat=np.concatenate(acc["burn"]),
                obs_count_flat=np.concatenate(acc["obs"]),
                affected_now_true_flat=np.concatenate(acc["aff"]),
            ),
        }
        cold_start_summary[model_id] = per_model_ckpt_results[model_id][sorted_ckpts[0]]
        regime_summary[model_id] = {
            r_name: {
                "30m_brier": float(
                    np.mean([per_model_ckpt_results[model_id][c]["30m"]["brier_score"] for c in r_ckpts if c in per_model_ckpt_results[model_id]])
                ),
                "30m_pr_auc": float(
                    np.mean([per_model_ckpt_results[model_id][c]["30m"]["pr_auc_average_precision"] for c in r_ckpts if c in per_model_ckpt_results[model_id]])
                ),
                "60m_brier": float(
                    np.mean([per_model_ckpt_results[model_id][c]["60m"]["brier_score"] for c in r_ckpts if c in per_model_ckpt_results[model_id]])
                ),
                "60m_pr_auc": float(
                    np.mean([per_model_ckpt_results[model_id][c]["60m"]["pr_auc_average_precision"] for c in r_ckpts if c in per_model_ckpt_results[model_id]])
                ),
            }
            for r_name, r_ckpts in regimes.items()
        }

    # Select best baseline per horizon using rolling-origin Brier (primary) & PR-AUC
    best_30m = min(
        FORECAST_MODELS,
        key=lambda m: (
            rolling_summary[m]["30m"]["brier_score"],
            -rolling_summary[m]["30m"]["pr_auc_average_precision"],
        ),
    )
    best_60m = min(
        FORECAST_MODELS,
        key=lambda m: (
            rolling_summary[m]["60m"]["brier_score"],
            -rolling_summary[m]["60m"]["pr_auc_average_precision"],
        ),
    )

    return {
        "scenario": CALIBRATION_SCENARIO,
        "checkpoints": list(sorted_ckpts),
        "rolling_origin_checkpoints": [c for c in sorted_ckpts if c > sorted_ckpts[0]],
        "cold_start_checkpoint": sorted_ckpts[0],
        "selected_baseline_30m": best_30m,
        "selected_baseline_60m": best_60m,
        "rolling_origin_summary": rolling_summary,
        "cold_start_summary": cold_start_summary,
        "wind_shift_regime_summary": regime_summary,
        "per_checkpoint": {
            m: {str(k): v for k, v in d.items()} for m, d in per_model_ckpt_results.items()
        },
    }
