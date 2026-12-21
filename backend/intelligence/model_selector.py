"""Modular model/method selection and safe runtime probing.

Selects analytical, statistical, clustering, simulation, or ML approaches
based on dataset properties and actual runtime environment constraints.

SECURITY & HONESTY:
    - Does NOT bypass Windows Application Control or OS security policies.
    - Probes scikit-learn lazily and records exact error if blocked.
    - Never claims a model trained unless fitting actually succeeded.
    - Uses pure-NumPy implementations for unsupervised risk scoring, k-means
      risk grouping, and optional statistical checks.
"""

from __future__ import annotations

import importlib
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from backend.data.adapter import StandardizedEnvironment
from backend.simulation.config import ContainmentAction, FireState, SpreadModelConfig
from backend.simulation.fire_simulator import FireSimulator


def probe_sklearn_runtime() -> Dict[str, Any]:
    """Safely test whether scikit-learn's ensemble extension can load in this OS."""
    try:
        mod = importlib.import_module("sklearn.ensemble")
        available = hasattr(mod, "RandomForestClassifier")
        return {
            "available": available,
            "reason": "ok" if available else "RandomForestClassifier_missing",
            "error": None,
        }
    except Exception as exc:  # noqa: BLE001 — exact OS/DLL ImportError surfaced honestly
        return {
            "available": False,
            "reason": "blocked_or_unavailable",
            "error": f"{type(exc).__name__}: {exc}",
        }


def select_method(
    df: pd.DataFrame,
    task_report: Dict[str, Any],
    validation_report: Dict[str, Any],
    *,
    allow_ml_training: bool = False,
    probe_sklearn: bool = False,
) -> Dict[str, Any]:
    """Select the most appropriate analytical/modeling method for the dataset."""
    primary_task = task_report["primary_task"]
    supervised_ok = bool(task_report["supervised_learning_possible"])
    target_assess = task_report.get("target_assessment", {})
    n_rows = int(len(df))
    ca_ready = bool(validation_report.get("grid_simulation_ready", False))
    imbalance_ratio = target_assess.get("majority_to_minority_ratio")

    sklearn_status: Dict[str, Any]
    if probe_sklearn:
        sklearn_status = probe_sklearn_runtime()
    else:
        sklearn_status = {
            "available": False,
            "reason": "not_probed_training_disabled",
            "error": None,
        }

    candidates_evaluated: List[Dict[str, Any]] = [
        {
            "method": "random_forest_classifier",
            "eligible": bool(supervised_ok and n_rows >= 50),
            "selected": False,
            "reason": (
                "Disabled by policy (full ML training deferred)"
                if not allow_ml_training
                else (
                    "Runtime blocked/unavailable: " + str(sklearn_status.get("error") or sklearn_status.get("reason"))
                    if not sklearn_status["available"]
                    else "Eligible and runtime available"
                )
            ),
        },
        {
            "method": "physics_informed_ca_simulation",
            "eligible": ca_ready,
            "selected": False,
            "reason": "Complete validated 2D environment grid present" if ca_ready else "Incomplete or non-grid environment data",
        },
        {
            "method": "pure_numpy_risk_index_and_kmeans",
            "eligible": "spatial_fire_risk_estimation" in task_report["supported_tasks"],
            "selected": False,
            "reason": "Works offline without target labels or sklearn",
        },
        {
            "method": "statistical_descriptive_baseline",
            "eligible": True,
            "selected": False,
            "reason": "Always available for profiling, correlation, and baseline summaries",
        },
    ]

    if primary_task == "fire_spread_forecasting" and ca_ready:
        selected = "physics_informed_ca_simulation"
        rationale = (
            "Dataset supplies a complete validated 2D environment grid; using the "
            "explicit, configurable cellular-automata simulator (synthetic approximation) "
            "plus relative environmental risk ranking."
        )
    elif primary_task == "ignition_prediction" and supervised_ok and allow_ml_training and sklearn_status["available"]:
        selected = "random_forest_classifier"
        rationale = "Valid binary labels and sklearn runtime verified."
    elif "spatial_fire_risk_estimation" in task_report["supported_tasks"]:
        selected = "pure_numpy_risk_index_and_kmeans"
        if supervised_ok and not allow_ml_training:
            rationale = (
                "Supervised labels are valid, but full ML training is intentionally deferred "
                "until the scikit-learn environment restriction is resolved. Running transparent "
                "pure-NumPy risk estimation, unsupervised k-means grouping, and statistical baseline."
            )
        else:
            rationale = (
                "Running transparent pure-NumPy multi-factor risk index and unsupervised "
                "k-means grouping using only actually present environmental fields."
            )
    else:
        selected = "statistical_descriptive_baseline"
        rationale = (
            "Insufficient features or valid target labels for predictive modeling or "
            "spatial risk grouping; running descriptive statistical & data-quality analysis."
        )

    for cand in candidates_evaluated:
        if cand["method"] == selected:
            cand["selected"] = True

    return {
        "selected_method": selected,
        "rationale": rationale,
        "primary_task": primary_task,
        "dataset_rows": n_rows,
        "class_imbalance_ratio": imbalance_ratio,
        "sklearn_runtime_status": sklearn_status,
        "ml_training_executed": False,
        "candidates_evaluated": candidates_evaluated,
        "notes": [
            "Correlation/risk scores reflect association or heuristic weighting, NOT causal proof.",
            "No model accuracy is claimed unless an actual training and held-out evaluation run succeeds.",
        ],
    }


def compute_transparent_risk_index(
    df: pd.DataFrame,
    schema_report: Dict[str, Any],
) -> Tuple[Optional[np.ndarray], Dict[str, Any]]:
    """Compute a documented, relative [0, 1] environmental risk index from present fields ONLY.

    Never fabricates missing variables. Each available feature is min-max scaled
    across the observed dataset and oriented so higher values mean higher relative
    wildfire susceptibility (e.g., lower moisture/humidity -> higher score).
    """
    inferred = schema_report.get("inferred_mappings", {})
    high_conf = schema_report.get("high_confidence_mapping", {})

    # (canonical, weight, higher_is_riskier)
    factor_defs: Tuple[Tuple[str, float, bool], ...] = (
        ("fuel_moisture", 0.24, False),
        ("humidity_pct", 0.16, False),
        ("wind_speed_ms", 0.20, True),
        ("temperature_c", 0.14, True),
        ("vegetation_density", 0.14, True),
        ("slope_deg", 0.12, True),
    )

    used_factors: List[Dict[str, Any]] = []
    missing_factors: List[str] = []
    weighted_sum = np.zeros(len(df), dtype=np.float64)
    total_weight = 0.0
    valid_count_per_row = np.zeros(len(df), dtype=np.int32)

    for canonical, weight, higher_is_riskier in factor_defs:
        col = high_conf.get(canonical) or (
            inferred[canonical]["source_column"]
            if canonical in inferred and inferred[canonical]["confidence"] >= 0.60
            else None
        )
        if col is None or col not in df.columns or not pd.api.types.is_numeric_dtype(df[col]):
            missing_factors.append(canonical)
            continue

        raw = df[col].to_numpy(dtype=np.float64)
        finite_mask = np.isfinite(raw)
        if np.sum(finite_mask) < 2:
            missing_factors.append(canonical)
            continue

        lo = float(np.min(raw[finite_mask]))
        hi = float(np.max(raw[finite_mask]))
        if hi - lo < 1e-12:
            # Constant feature provides no relative separation; exclude and report
            missing_factors.append(f"{canonical}(constant)")
            continue

        norm = np.zeros(len(df), dtype=np.float64)
        norm[finite_mask] = (raw[finite_mask] - lo) / (hi - lo)
        if not higher_is_riskier:
            norm[finite_mask] = 1.0 - norm[finite_mask]

        weighted_sum[finite_mask] += weight * norm[finite_mask]
        total_weight += weight
        valid_count_per_row[finite_mask] += 1
        used_factors.append(
            {
                "canonical_field": canonical,
                "source_column": col,
                "weight": weight,
                "direction": "higher_is_riskier" if higher_is_riskier else "lower_is_riskier",
                "observed_min": round(lo, 4),
                "observed_max": round(hi, 4),
                "non_missing_rows": int(np.sum(finite_mask)),
            }
        )

    if total_weight <= 0.0 or not used_factors:
        return None, {
            "computed": False,
            "reason": "no_varying_numeric_environmental_factors_available",
            "used_factors": [],
            "missing_or_excluded_factors": missing_factors,
        }

    # Normalize only by total weight of actually present factors (do NOT impute missing!)
    denom = np.zeros(len(df), dtype=np.float64)
    for item in used_factors:
        col = item["source_column"]
        finite_mask = np.isfinite(df[col].to_numpy(dtype=np.float64))
        denom[finite_mask] += item["weight"]

    risk_scores = np.full(len(df), np.nan, dtype=np.float64)
    ok = denom > 0.0
    risk_scores[ok] = weighted_sum[ok] / denom[ok]

    # Respect non-burnable fuel_type == 0 if unambiguously identified
    fuel_col = high_conf.get("fuel_type")
    if fuel_col and fuel_col in df.columns and pd.api.types.is_numeric_dtype(df[fuel_col]):
        fuel_vals = df[fuel_col].to_numpy(dtype=np.float64)
        risk_scores = np.where(np.isfinite(fuel_vals) & (fuel_vals == 0), 0.0, risk_scores)

    return risk_scores, {
        "computed": True,
        "interpretation": "Relative heuristic susceptibility index within this dataset [0..1]; NOT a calibrated ignition probability.",
        "used_factors": used_factors,
        "missing_or_excluded_factors": missing_factors,
        "rows_with_score": int(np.sum(np.isfinite(risk_scores))),
        "rows_missing_score": int(np.sum(~np.isfinite(risk_scores))),
        "mean_risk_score": round(float(np.nanmean(risk_scores)), 4) if np.any(np.isfinite(risk_scores)) else None,
        "p90_risk_score": round(float(np.nanpercentile(risk_scores, 90)), 4) if np.any(np.isfinite(risk_scores)) else None,
    }


def pure_numpy_kmeans(
    features: np.ndarray,
    *,
    k: int = 3,
    max_iter: int = 50,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Simple reproducible pure-NumPy k-means clustering for unsupervised grouping."""
    X = np.asarray(features, dtype=np.float64)
    n_samples = X.shape[0]
    k_eff = min(max(1, k), n_samples)
    rng = np.random.default_rng(int(seed))

    # Standardize columns (zero mean, unit std)
    means = np.mean(X, axis=0)
    stds = np.std(X, axis=0)
    stds = np.where(stds < 1e-12, 1.0, stds)
    Xs = (X - means) / stds

    init_idx = rng.choice(n_samples, size=k_eff, replace=False)
    centers = Xs[init_idx].copy()
    labels = np.zeros(n_samples, dtype=np.int32)

    for _ in range(max_iter):
        dists = np.linalg.norm(Xs[:, None, :] - centers[None, :, :], axis=2)
        new_labels = np.argmin(dists, axis=1).astype(np.int32)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for c in range(k_eff):
            members = Xs[labels == c]
            if len(members) > 0:
                centers[c] = np.mean(members, axis=0)

    return labels, centers


def run_unsupervised_grouping(
    df: pd.DataFrame,
    risk_scores: np.ndarray,
    risk_meta: Dict[str, Any],
    *,
    k: int = 3,
    seed: int = 42,
) -> Dict[str, Any]:
    """Group records into relative risk tiers using pure-NumPy k-means."""
    used_cols = [f["source_column"] for f in risk_meta.get("used_factors", [])]
    if not used_cols or len(df) < k:
        return {"executed": False, "reason": "insufficient_rows_or_features_for_clustering"}

    X = df[used_cols].to_numpy(dtype=np.float64)
    valid_mask = np.all(np.isfinite(X), axis=1) & np.isfinite(risk_scores)
    if int(np.sum(valid_mask)) < k:
        return {"executed": False, "reason": "too_few_complete_rows_for_clustering"}

    labels, _ = pure_numpy_kmeans(X[valid_mask], k=k, seed=seed)
    valid_risks = risk_scores[valid_mask]

    clusters: List[Dict[str, Any]] = []
    for c in range(k):
        mask_c = labels == c
        if not np.any(mask_c):
            continue
        clusters.append(
            {
                "cluster_id": int(c),
                "count": int(np.sum(mask_c)),
                "mean_relative_risk": round(float(np.mean(valid_risks[mask_c])), 4),
            }
        )
    clusters.sort(key=lambda item: item["mean_relative_risk"], reverse=True)
    tier_names = ["high_relative_risk", "moderate_relative_risk", "low_relative_risk"]
    for idx, cl in enumerate(clusters):
        cl["tier_label"] = tier_names[idx] if idx < len(tier_names) else f"tier_{idx}"

    return {
        "executed": True,
        "method": "pure_numpy_kmeans",
        "features_used": used_cols,
        "rows_clustered": int(np.sum(valid_mask)),
        "rows_skipped_due_to_missing": int(np.sum(~valid_mask)),
        "clusters": clusters,
    }


def run_ca_containment_comparison(
    env: StandardizedEnvironment,
    *,
    ignition_point: Tuple[int, int],
    num_steps: int = 12,
    seed: int = 42,
    spread_config: Optional[SpreadModelConfig] = None,
) -> Dict[str, Any]:
    """Compare baseline no-intervention vs downwind firebreak via CA simulator."""
    cfg = spread_config or SpreadModelConfig()
    sim = FireSimulator(env, config=cfg)

    r0, c0 = ignition_point
    if int(env.fuel_type[r0, c0]) == 0:
        br, bc = np.nonzero(env.fuel_type != 0)
        if len(br) == 0:
            return {"executed": False, "reason": "no_burnable_cells_in_grid"}
        idx = int(np.argmin((br - r0) ** 2 + (bc - c0) ** 2))
        r0, c0 = int(br[idx]), int(bc[idx])

    init_state = sim.create_initial_state(((r0, c0),))
    base_res = sim.run(init_state, num_steps=num_steps, seed=seed)

    # Determine mean downwind direction (blowing TOWARD) in grid coordinates (dr, dc)
    u_east, v_north = env.wind_toward_vectors()
    mean_u = float(np.mean(u_east))
    mean_v = float(np.mean(v_north))
    vec_mag = float(np.hypot(mean_u, mean_v))
    if vec_mag < 1e-6:
        dir_r, dir_c = 0.0, 1.0
    else:
        dir_r, dir_c = -mean_v / vec_mag, mean_u / vec_mag

    # Build a perpendicular downwind firebreak ~5 cells ahead at step 2
    perp_r, perp_c = -dir_c, dir_r
    ignition_on_grid_edge = bool(
        r0 == 0 or r0 == env.grid_rows - 1 or c0 == 0 or c0 == env.grid_cols - 1
    )
    center_r = int(np.clip(round(r0 + 5.0 * dir_r), 0, env.grid_rows - 1))
    center_c = int(np.clip(round(c0 + 5.0 * dir_c), 0, env.grid_cols - 1))
    requested_cells = []
    break_cells = []
    for offset in range(-6, 7):
        rr = int(round(center_r + offset * perp_r))
        cc = int(round(center_c + offset * perp_c))
        requested_cells.append((rr, cc))
        if 0 <= rr < env.grid_rows and 0 <= cc < env.grid_cols:
            break_cells.append((rr, cc))
    unique_requested = tuple(dict.fromkeys(requested_cells))
    unique_break = tuple(dict.fromkeys(break_cells))
    clipped_count = len(unique_requested) - len(unique_break)
    clipped_by_boundary = clipped_count > 0

    contained_res = sim.run(
        init_state,
        num_steps=num_steps,
        seed=seed,
        containment_actions=(ContainmentAction(step=2, cells=unique_break, suppress_burning=False),),
    )

    base_final = base_res.step_summaries[-1]
    cont_final = contained_res.step_summaries[-1]
    area_saved = round(float(base_final["affected_area_ha"] - cont_final["affected_area_ha"]), 2)

    return {
        "executed": True,
        "method_label": "physics_informed_ca_simulation (synthetic approximation — unvalidated)",
        "simulation_disclaimer": "Synthetic CA approximation only; NOT a validated real-world fire forecast.",
        "ignition_point": [r0, c0],
        "ignition_on_grid_edge": ignition_on_grid_edge,
        "num_steps": num_steps,
        "timestep_minutes": env.timestep_minutes,
        "strategies": [
            {
                "strategy": "no_intervention_baseline",
                "final_burning_cells": base_final["burning_cells"],
                "final_burned_cells": base_final["burned_cells"],
                "final_contained_cells": base_final["contained_cells"],
                "final_affected_area_ha": base_final["affected_area_ha"],
            },
            {
                "strategy": "downwind_firebreak_step_2",
                "requested_barrier_cells": len(unique_requested),
                "firebreak_cell_count": len(unique_break),
                "clipped_by_grid_boundary": clipped_by_boundary,
                "clipped_cells_count": clipped_count,
                "firebreak_sample_cells": [list(c) for c in unique_break[:5]],
                "final_burning_cells": cont_final["burning_cells"],
                "final_burned_cells": cont_final["burned_cells"],
                "final_contained_cells": cont_final["contained_cells"],
                "final_affected_area_ha": cont_final["affected_area_ha"],
                "simulated_area_difference_ha": area_saved,
            },
        ],
    }
