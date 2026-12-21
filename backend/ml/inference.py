"""Fail-safe, lazy-loading ML inference sidecar for FIRELINE AI.

Design guarantees:
    1. ZERO eager imports of ``scikit-learn`` or ``joblib``.
    2. Never crashes or disables ``FireSimulator`` / ``MultiAgentCoordinator``
       when model loading fails (including Windows Application Control DLL blocks).
    3. Never silently substitutes another model or fabricates probabilities.
    4. Returns ``available=False`` and ``p_ml=None`` whenever ML cannot execute.
    5. Validates exact 16 training features and their ordering, rejects forbidden
       leakage columns (e.g. ``next_state``), and rejects non-finite/malformed data.
    6. Applies deterministic masking outside the classifier:
         - non-burnable cells (``fuel_type == 0``) -> 0.0
         - non-frontier cells (``burning_neighbors_count == 0``) -> 0.0
         - non-unburned cells (``state != 0``) -> 0.0
    7. Keeps ``p_physics``, ``p_ml``, and ``p_combined`` independently accessible.
       Probability blending is DISABLED by default (``p_combined=None``).
    8. Preserves explicit synthetic-data provenance (``is_synthetic=True``,
       ``validated_on_real_wildfires=False``).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from backend.simulation.config import FireState, GRID_COLS, GRID_ROWS
from backend.simulation.fire_simulator import FireSimulator


DEFAULT_MODEL_PATH = Path("models/fire_spread_baseline_selected.joblib")
DEFAULT_METADATA_PATH = Path("models/fire_spread_baseline_metadata.json")
SELECTED_MODEL_ID = "gb_regularized"

NUMERIC_FEATURES: Tuple[str, ...] = (
    "elevation_m",
    "slope_deg",
    "vegetation_density",
    "fuel_moisture",
    "temperature_c",
    "humidity_pct",
    "wind_speed_ms",
    "wind_u_ms",
    "wind_v_ms",
    "burning_cardinal_count",
    "burning_diagonal_count",
    "burned_neighbors_count",
    "contained_neighbors_count",
    "max_uphill_burning_slope",
    "max_downwind_alignment",
)

CATEGORICAL_FEATURES: Tuple[str, ...] = ("fuel_type",)

FEATURE_COLUMNS: Tuple[str, ...] = NUMERIC_FEATURES + CATEGORICAL_FEATURES

EXPECTED_FUEL_CATEGORIES: Tuple[int, ...] = (1, 2, 3, 4)

FORBIDDEN_COLUMNS: Tuple[str, ...] = (
    "next_state",
    "next_step_ignited",
    "scenario_id",
    "timestep",
    "time_minutes",
    "row",
    "col",
    "x_m",
    "y_m",
    "current_state",
    "wind_direction_deg",
    "burning_neighbors_count",
)

SYNTHETIC_DISCLAIMER = (
    "Model trained strictly on synthetic FireSimulator data; NOT validated "
    "against real-world wildfires. Advisory decision-support output only."
)


@dataclass
class MLModelStatus:
    """Explicit runtime availability & provenance metadata for the ML sidecar."""

    available: bool
    status: str  # unloaded | ready | unavailable
    model_id: Optional[str] = None
    family: Optional[str] = None
    is_synthetic: bool = True
    validated_on_real_wildfires: bool = False
    reason: Optional[str] = None
    error_type: Optional[str] = None
    error_message: Optional[str] = None
    feature_count: int = len(FEATURE_COLUMNS)
    target_column: str = "next_step_ignited"
    disclaimer: str = SYNTHETIC_DISCLAIMER

    def to_dict(self) -> Dict[str, Any]:
        return {
            "available": self.available,
            "status": self.status,
            "model_id": self.model_id,
            "family": self.family,
            "is_synthetic": self.is_synthetic,
            "validated_on_real_wildfires": self.validated_on_real_wildfires,
            "reason": self.reason,
            "error_type": self.error_type,
            "error_message": self.error_message,
            "feature_count": self.feature_count,
            "target_column": self.target_column,
            "disclaimer": self.disclaimer,
        }


@dataclass
class HybridPredictionResult:
    """Side-by-side physics and ML probability grids (strictly independent).

    ``p_combined`` is always ``None`` unless an evaluated blending strategy is
    explicitly enabled in a future phase.
    """

    p_physics: np.ndarray
    p_ml: Optional[np.ndarray]
    p_combined: Optional[np.ndarray]
    probability_mode: str  # physics_only | ml_unavailable | hybrid_compare
    available: bool
    active_frontier_mask: np.ndarray
    non_burnable_mask: np.ndarray
    cells_scored_ml: int
    cells_masked_non_burnable: int
    cells_masked_non_frontier: int
    cells_masked_non_unburned: int
    inference_ms: Optional[float]
    ml_status: MLModelStatus
    notes: List[str] = field(default_factory=list)

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "available": self.available,
            "probability_mode": self.probability_mode,
            "p_physics_shape": list(self.p_physics.shape),
            "p_ml_present": self.p_ml is not None,
            "p_combined_present": self.p_combined is not None,
            "cells_scored_ml": self.cells_scored_ml,
            "cells_masked_non_burnable": self.cells_masked_non_burnable,
            "cells_masked_non_frontier": self.cells_masked_non_frontier,
            "cells_masked_non_unburned": self.cells_masked_non_unburned,
            "inference_ms": self.inference_ms,
            "ml_status": self.ml_status.to_dict(),
            "notes": list(self.notes),
        }


def validate_feature_frame(
    df: pd.DataFrame,
    *,
    expected_columns: Tuple[str, ...] = FEATURE_COLUMNS,
) -> None:
    """Strictly validate ML feature DataFrame schema, ordering, leakage, and finiteness.

    Raises ``ValueError`` on any mismatch or malformed input.
    """
    if not isinstance(df, pd.DataFrame):
        raise ValueError(f"Expected pandas.DataFrame, got {type(df).__name__}.")

    actual_cols = list(df.columns)
    forbidden_present = sorted(set(actual_cols).intersection(FORBIDDEN_COLUMNS))
    if forbidden_present:
        raise ValueError(
            f"Forbidden/leakage columns rejected from ML features: {forbidden_present}"
        )

    missing = [c for c in expected_columns if c not in actual_cols]
    if missing:
        raise ValueError(f"Missing required ML feature column(s): {missing}")

    extra = [c for c in actual_cols if c not in expected_columns]
    if extra:
        raise ValueError(f"Unexpected extra ML feature column(s): {extra}")

    if tuple(actual_cols) != tuple(expected_columns):
        raise ValueError(
            "ML feature column order mismatch. "
            f"Expected {list(expected_columns)}, got {actual_cols}."
        )

    if len(df) == 0:
        return

    for col in expected_columns:
        arr = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64)
        if not np.isfinite(arr).all():
            raise ValueError(
                f"Feature column '{col}' contains NaN, non-numeric, or infinite values."
            )


def compute_eligibility_masks(
    sim: FireSimulator,
    state: np.ndarray,
    neighbor_features: Optional[Dict[str, np.ndarray]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute deterministic masks for ML scoring.

    Returns ``(eligible_mask, unburned_mask, burnable_mask, frontier_mask, non_burnable_mask)``.
    """
    if not isinstance(state, np.ndarray):
        raise ValueError(f"state must be a numpy.ndarray, got {type(state).__name__}.")
    expected_shape = (sim.rows, sim.cols)
    if state.shape != expected_shape:
        raise ValueError(
            f"Expected state shape {expected_shape}, got {state.shape}."
        )
    if (sim.rows, sim.cols) != (GRID_ROWS, GRID_COLS):
        raise ValueError(
            f"Expected {GRID_ROWS}x{GRID_COLS} simulation grid, got {expected_shape}."
        )
    if not np.isin(state, [0, 1, 2, 3]).all():
        raise ValueError("state grid contains invalid cell values outside {0, 1, 2, 3}.")

    nf = neighbor_features if neighbor_features is not None else sim.compute_neighbor_features(state)
    unburned_mask = state == int(FireState.UNBURNED)
    non_burnable_mask = sim.env.fuel_type == 0
    burnable_mask = ~non_burnable_mask
    frontier_mask = nf["burning_neighbors_count"] > 0
    eligible_mask = unburned_mask & burnable_mask & frontier_mask
    return eligible_mask, unburned_mask, burnable_mask, frontier_mask, non_burnable_mask


def build_feature_frame_from_simulator(
    sim: FireSimulator,
    state: np.ndarray,
    *,
    neighbor_features: Optional[Dict[str, np.ndarray]] = None,
    eligible_mask: Optional[np.ndarray] = None,
) -> Tuple[pd.DataFrame, np.ndarray]:
    """Build exact 16-column feature DataFrame strictly for eligible cells."""
    nf = neighbor_features if neighbor_features is not None else sim.compute_neighbor_features(state)
    if eligible_mask is None:
        eligible_mask, *_ = compute_eligibility_masks(sim, state, neighbor_features=nf)

    r_idx, c_idx = np.where(eligible_mask)
    if len(r_idx) == 0:
        empty_df = pd.DataFrame({col: np.array([], dtype=np.float64) for col in FEATURE_COLUMNS})
        empty_df["fuel_type"] = empty_df["fuel_type"].astype(np.int64)
        return empty_df, eligible_mask

    env = sim.env
    wind_u_east, wind_v_north = env.wind_toward_vectors()
    data: Dict[str, Any] = {
        "elevation_m": env.elevation_m[r_idx, c_idx],
        "slope_deg": env.slope_deg[r_idx, c_idx],
        "vegetation_density": env.vegetation_density[r_idx, c_idx],
        "fuel_moisture": env.fuel_moisture[r_idx, c_idx],
        "temperature_c": env.temperature_c[r_idx, c_idx],
        "humidity_pct": env.humidity_pct[r_idx, c_idx],
        "wind_speed_ms": env.wind_speed_ms[r_idx, c_idx],
        "wind_u_ms": wind_u_east[r_idx, c_idx],
        "wind_v_ms": wind_v_north[r_idx, c_idx],
        "burning_cardinal_count": nf["burning_cardinal_count"][r_idx, c_idx],
        "burning_diagonal_count": nf["burning_diagonal_count"][r_idx, c_idx],
        "burned_neighbors_count": nf["burned_neighbors_count"][r_idx, c_idx],
        "contained_neighbors_count": nf["contained_neighbors_count"][r_idx, c_idx],
        "max_uphill_burning_slope": nf["max_uphill_burning_slope"][r_idx, c_idx],
        "max_downwind_alignment": nf["max_downwind_alignment"][r_idx, c_idx],
        "fuel_type": env.fuel_type[r_idx, c_idx].astype(np.int64),
    }
    df = pd.DataFrame(data, columns=list(FEATURE_COLUMNS))
    validate_feature_frame(df, expected_columns=FEATURE_COLUMNS)
    return df, eligible_mask


def _default_joblib_loader(model_path: Path) -> Any:
    """Lazy joblib/sklearn loader — never executed at module import time."""
    import joblib  # noqa: PLC0415

    return joblib.load(model_path)


class IgnitionProbabilitySidecar:
    """Lazy, fail-safe sidecar returning independent ``p_physics`` and ``p_ml``.

    Parameters
    ----------
    model_path:
        Path to the selected ``gb_regularized`` joblib artifact.
    metadata_path:
        Path to the matching JSON metadata file.
    expected_model_id:
        Guard ensuring no other model is silently substituted.
    loader:
        Optional injectable loader strictly for isolated unit testing.
    """

    def __init__(
        self,
        model_path: Path = DEFAULT_MODEL_PATH,
        metadata_path: Path = DEFAULT_METADATA_PATH,
        *,
        expected_model_id: str = SELECTED_MODEL_ID,
        loader: Optional[Callable[[Path], Any]] = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.metadata_path = Path(metadata_path)
        self.expected_model_id = expected_model_id
        self._loader = loader or _default_joblib_loader

        self._load_attempted: bool = False
        self._pipeline: Any = None
        self._metadata: Optional[Dict[str, Any]] = None
        self._status = MLModelStatus(
            available=False,
            status="unloaded",
            model_id=None,
            family=None,
            is_synthetic=True,
            validated_on_real_wildfires=False,
            reason="lazy_not_loaded_yet",
        )

    @property
    def status(self) -> MLModelStatus:
        return self._status

    def ensure_loaded(self) -> MLModelStatus:
        """Lazily load metadata + model artifact once; never raises."""
        if self._load_attempted:
            return self._status
        self._load_attempted = True

        # 1. Validate metadata JSON first (no sklearn import required)
        if not self.metadata_path.exists() or not self.metadata_path.is_file():
            self._status = MLModelStatus(
                available=False,
                status="unavailable",
                reason="metadata_file_missing",
                error_type="FileNotFoundError",
                error_message="Model metadata JSON file was not found.",
            )
            return self._status

        try:
            meta = json.loads(self.metadata_path.read_text(encoding="utf-8"))
            if not isinstance(meta, dict):
                raise ValueError("Model metadata JSON must be an object.")
            meta_model_id = str(meta.get("model_id", ""))
            if meta_model_id != self.expected_model_id:
                raise ValueError(
                    f"Model mismatch: expected '{self.expected_model_id}', "
                    f"metadata specifies '{meta_model_id}'. Refusing silent substitution."
                )
            meta_features = tuple(meta.get("feature_columns", []))
            if meta_features != FEATURE_COLUMNS:
                raise ValueError(
                    f"Metadata feature_columns mismatch: expected {list(FEATURE_COLUMNS)}, "
                    f"got {list(meta_features)}."
                )
            if meta.get("target_column") != "next_step_ignited":
                raise ValueError(
                    f"Unexpected target_column '{meta.get('target_column')}'."
                )
            forbidden_in_meta = sorted(set(meta_features).intersection(FORBIDDEN_COLUMNS))
            if forbidden_in_meta:
                raise ValueError(
                    f"Forbidden columns present in metadata: {forbidden_in_meta}"
                )
            self._metadata = meta
        except (OSError, ValueError, TypeError, KeyError) as exc:
            self._status = MLModelStatus(
                available=False,
                status="unavailable",
                reason="metadata_validation_failed",
                error_type=type(exc).__name__,
                error_message=str(exc),
            )
            return self._status

        # 2. Check model artifact exists
        if not self.model_path.exists() or not self.model_path.is_file():
            self._status = MLModelStatus(
                available=False,
                status="unavailable",
                model_id=str(meta.get("model_id")),
                family=str(meta.get("family", "")),
                is_synthetic=bool(meta.get("is_synthetic", True)),
                validated_on_real_wildfires=bool(meta.get("validated_on_real_wildfires", False)),
                reason="model_artifact_missing",
                error_type="FileNotFoundError",
                error_message="Model joblib artifact file was not found.",
            )
            return self._status

        # 3. Attempt lazy joblib/sklearn unpickling; catch DLL/WDAC/Import/OS errors cleanly
        try:
            bundle = self._loader(self.model_path)
            if isinstance(bundle, dict):
                pipeline = bundle.get("pipeline")
                bundle_meta = bundle.get("metadata") or {}
                if bundle_meta and bundle_meta.get("model_id") not in (None, self.expected_model_id):
                    raise ValueError(
                        f"Bundle model_id '{bundle_meta.get('model_id')}' does not match "
                        f"expected '{self.expected_model_id}'."
                    )
                if bundle_meta.get("feature_columns") and tuple(bundle_meta["feature_columns"]) != FEATURE_COLUMNS:
                    raise ValueError("Bundle feature_columns do not match expected training order.")
            else:
                pipeline = bundle

            if pipeline is None or not callable(getattr(pipeline, "predict_proba", None)):
                raise ValueError("Loaded model object does not expose callable predict_proba().")

            self._pipeline = pipeline
            self._status = MLModelStatus(
                available=True,
                status="ready",
                model_id=str(meta["model_id"]),
                family=str(meta.get("family", "GradientBoosting")),
                is_synthetic=bool(meta.get("is_synthetic", True)),
                validated_on_real_wildfires=bool(meta.get("validated_on_real_wildfires", False)),
                reason=None,
                feature_count=len(FEATURE_COLUMNS),
                target_column=str(meta["target_column"]),
            )
            return self._status
        except (ImportError, OSError) as exc:
            msg = str(exc)
            reason = (
                "sklearn_dll_blocked_by_os_policy"
                if ("Application Control" in msg or "DLL load failed" in msg)
                else "model_runtime_import_or_os_error"
            )
            self._pipeline = None
            self._status = MLModelStatus(
                available=False,
                status="unavailable",
                model_id=str(meta.get("model_id")),
                family=str(meta.get("family", "")),
                is_synthetic=bool(meta.get("is_synthetic", True)),
                validated_on_real_wildfires=bool(meta.get("validated_on_real_wildfires", False)),
                reason=reason,
                error_type=type(exc).__name__,
                error_message=msg,
            )
            return self._status
        except (ValueError, KeyError, TypeError, AttributeError, RuntimeError) as exc:
            self._pipeline = None
            self._status = MLModelStatus(
                available=False,
                status="unavailable",
                model_id=str(meta.get("model_id")),
                family=str(meta.get("family", "")),
                is_synthetic=bool(meta.get("is_synthetic", True)),
                validated_on_real_wildfires=bool(meta.get("validated_on_real_wildfires", False)),
                reason="model_artifact_invalid",
                error_type=type(exc).__name__,
                error_message=str(exc),
            )
            return self._status

    def predict(
        self,
        sim: FireSimulator,
        state: np.ndarray,
        *,
        blend_enabled: bool = False,
    ) -> HybridPredictionResult:
        """Compute ``p_physics`` (always) and ``p_ml`` (only when artifact loaded).

        Never modifies ``sim`` or ``state`` and never raises on ML load failure.
        """
        if blend_enabled:
            raise NotImplementedError(
                "Probability blending (p_combined) is intentionally disabled until "
                "offline calibration and ablation validate blending weights."
            )

        nf = sim.compute_neighbor_features(state)
        (
            eligible_mask,
            unburned_mask,
            _burnable_mask,
            frontier_mask,
            non_burnable_mask,
        ) = compute_eligibility_masks(sim, state, neighbor_features=nf)

        # Physics probability is ALWAYS computed cleanly regardless of ML status
        p_physics = np.asarray(sim.compute_ignition_probabilities(state), dtype=np.float64)
        p_physics = np.clip(p_physics, 0.0, 1.0)
        p_physics[non_burnable_mask] = 0.0
        p_physics[~unburned_mask] = 0.0

        n_non_burnable = int(np.sum(non_burnable_mask))
        n_non_frontier = int(np.sum(~frontier_mask))
        n_non_unburned = int(np.sum(~unburned_mask))

        status = self.ensure_loaded()
        if not status.available or self._pipeline is None:
            return HybridPredictionResult(
                p_physics=p_physics,
                p_ml=None,
                p_combined=None,
                probability_mode="physics_only",
                available=False,
                active_frontier_mask=eligible_mask,
                non_burnable_mask=non_burnable_mask,
                cells_scored_ml=0,
                cells_masked_non_burnable=n_non_burnable,
                cells_masked_non_frontier=n_non_frontier,
                cells_masked_non_unburned=n_non_unburned,
                inference_ms=None,
                ml_status=status,
                notes=[
                    f"ML unavailable ({status.reason}); physics probabilities unaffected.",
                    "Probability blending disabled (p_combined=None).",
                    SYNTHETIC_DISCLAIMER,
                ],
            )

        t0 = time.perf_counter()
        feat_df, mask = build_feature_frame_from_simulator(
            sim, state, neighbor_features=nf, eligible_mask=eligible_mask
        )
        p_ml = np.zeros((sim.rows, sim.cols), dtype=np.float64)
        n_scored = int(len(feat_df))

        if n_scored > 0:
            raw_proba = np.asarray(self._pipeline.predict_proba(feat_df), dtype=np.float64)
            if raw_proba.ndim != 2 or raw_proba.shape != (n_scored, 2):
                raise ValueError(
                    f"Expected predict_proba output shape ({n_scored}, 2), got {raw_proba.shape}."
                )
            pos_proba = raw_proba[:, 1]
            if not np.isfinite(pos_proba).all():
                raise ValueError("Model returned NaN or infinite ignition probabilities.")
            r_idx, c_idx = np.where(mask)
            p_ml[r_idx, c_idx] = np.clip(pos_proba, 0.0, 1.0)

        # Enforce deterministic post-prediction masking defensively
        p_ml[non_burnable_mask] = 0.0
        p_ml[~frontier_mask] = 0.0
        p_ml[~unburned_mask] = 0.0
        infer_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        return HybridPredictionResult(
            p_physics=p_physics,
            p_ml=p_ml,
            p_combined=None,
            probability_mode="hybrid_compare",
            available=True,
            active_frontier_mask=eligible_mask,
            non_burnable_mask=non_burnable_mask,
            cells_scored_ml=n_scored,
            cells_masked_non_burnable=n_non_burnable,
            cells_masked_non_frontier=n_non_frontier,
            cells_masked_non_unburned=n_non_unburned,
            inference_ms=infer_ms,
            ml_status=status,
            notes=[
                "p_physics and p_ml returned independently; p_combined disabled by default.",
                "Deterministic masking applied outside classifier for non-burnable, non-frontier, and non-unburned cells.",
                SYNTHETIC_DISCLAIMER,
            ],
        )
