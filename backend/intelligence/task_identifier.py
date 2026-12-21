"""Automatic wildfire task identification engine.

Evaluates all 7 task categories against actual dataset evidence:
    1. ignition_prediction
    2. fire_spread_forecasting
    3. spatial_fire_risk_estimation
    4. fire_progression_analysis
    5. resource_allocation
    6. fire_containment_planning
    7. dataset_quality_analysis

Never claims supervised prediction is supported when valid target labels are
missing, constant, or insufficient. Uses ZERO scikit-learn imports.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


_ENV_RISK_FIELDS: Tuple[str, ...] = (
    "elevation_m",
    "slope_deg",
    "vegetation_density",
    "fuel_type",
    "fuel_moisture",
    "temperature_c",
    "humidity_pct",
    "wind_speed_ms",
    "wind_direction_deg",
)

_MIN_SUPERVISED_ROWS = 30
_MIN_MINORITY_CLASS_COUNT = 5


def _assess_label_column(df: pd.DataFrame, col_name: Optional[str]) -> Dict[str, Any]:
    if not col_name or col_name not in df.columns:
        return {"exists": False, "valid_for_supervised": False, "reason": "no_target_column"}
    non_null = df[col_name].dropna()
    if non_null.empty:
        return {"exists": True, "valid_for_supervised": False, "reason": "all_values_missing"}
    vc = non_null.value_counts()
    nunique = int(len(vc))
    if nunique < 2:
        return {
            "exists": True,
            "valid_for_supervised": False,
            "reason": f"single_class_only:{vc.index.tolist()}",
            "unique_values": nunique,
        }
    if nunique > 10:
        return {
            "exists": True,
            "valid_for_supervised": False,
            "reason": f"high_cardinality_not_discrete_label:{nunique}",
            "unique_values": nunique,
        }
    min_count = int(vc.min())
    total = int(len(non_null))
    valid = (total >= _MIN_SUPERVISED_ROWS) and (min_count >= _MIN_MINORITY_CLASS_COUNT)
    return {
        "exists": True,
        "valid_for_supervised": valid,
        "unique_values": nunique,
        "total_non_null": total,
        "minority_count": min_count,
        "majority_to_minority_ratio": round(float(vc.max() / min_count), 4) if min_count > 0 else None,
        "reason": "valid_discrete_labels" if valid else "insufficient_samples_or_minority_class",
    }


def identify_tasks(
    df: pd.DataFrame,
    schema_report: Dict[str, Any],
    profile: Dict[str, Any],
    validation_report: Dict[str, Any],
) -> Dict[str, Any]:
    """Identify which wildfire intelligence tasks the dataset actually supports."""
    inferred = schema_report.get("inferred_mappings", {})
    high_conf = schema_report.get("high_confidence_mapping", {})
    n_rows = int(len(df))

    def get_col(canonical: str) -> Optional[str]:
        return high_conf.get(canonical) or (
            inferred[canonical]["source_column"]
            if canonical in inferred and inferred[canonical]["confidence"] >= 0.60
            else None
        )

    available_env = [f for f in _ENV_RISK_FIELDS if get_col(f) is not None]
    missing_env = [f for f in _ENV_RISK_FIELDS if f not in available_env]

    has_lat_lon = get_col("latitude") is not None and get_col("longitude") is not None
    has_row_col = get_col("row") is not None and get_col("col") is not None
    has_spatial = has_lat_lon or has_row_col

    time_col = get_col("observation_datetime") or get_col("timestep")
    has_temporal = time_col is not None and df[time_col].dropna().nunique() >= 2
    has_status = get_col("fire_status") is not None
    has_scenario = get_col("scenario_id") is not None

    occ_col = get_col("fire_occurrence")
    occ_status = _assess_label_column(df, occ_col)
    explicitly_mapped_fields = set(schema_report.get("explicitly_mapped_fields", []))
    target_ambiguities = [
        amb
        for amb in schema_report.get("ambiguities", [])
        if amb.get("canonical_field") == "fire_occurrence"
    ]
    target_is_ambiguous = bool(target_ambiguities) and ("fire_occurrence" not in explicitly_mapped_fields)
    target_label_confirmed = bool(occ_status["valid_for_supervised"]) and not target_is_ambiguous
    if target_is_ambiguous:
        occ_status["ambiguous"] = True
        occ_status["label_confirmation_status"] = "ambiguous_requires_confirmation"
        occ_status["competing_candidates"] = target_ambiguities[0].get("candidates", [])
    elif occ_status["valid_for_supervised"]:
        occ_status["ambiguous"] = False
        occ_status["label_confirmation_status"] = (
            "explicitly_mapped" if "fire_occurrence" in explicitly_mapped_fields else "high_confidence"
        )

    # Check if full 64x64 CA simulation grid is possible without fabricating fields
    can_simulate_grid = (
        has_row_col
        and len(missing_env) == 0
        and validation_report.get("grid_simulation_ready", False)
    )

    candidates: List[Dict[str, Any]] = []

    # 1. Ignition prediction
    ign_missing: List[str] = []
    if not occ_status["valid_for_supervised"]:
        ign_missing.append(f"valid_binary_target ({occ_status['reason']})")
    if target_is_ambiguous:
        ign_missing.append("operator_confirmation_of_ambiguous_target_column")
    if len(available_env) < 2:
        ign_missing.append("at_least_2_environmental_features")
    ign_supported = occ_status["valid_for_supervised"] and len(available_env) >= 2
    ign_conf = (
        0.55
        if (ign_supported and target_is_ambiguous)
        else (0.85 if (ign_supported and len(available_env) >= 5) else (0.65 if ign_supported else 0.15))
    )
    if not ign_supported:
        ign_strategy = "unsupported_fallback_to_risk_estimation_or_quality_analysis"
    elif target_is_ambiguous:
        ign_strategy = "confirm_target_column_before_supervised_training"
    elif has_scenario:
        ign_strategy = "scenario_grouped_supervised_classification"
    else:
        ign_strategy = "supervised_classification_with_imbalance_metrics"
    candidates.append(
        {
            "task": "ignition_prediction",
            "supported": ign_supported,
            "confidence": ign_conf,
            "required_inputs": ["valid_binary_fire_occurrence_label", "environmental_features"],
            "available_inputs": (
                ([f"target:{occ_col}" + (" (AMBIGUOUS)" if target_is_ambiguous else "")] if occ_status["exists"] else [])
                + available_env
            ),
            "missing_information": ign_missing,
            "evidence": [
                f"target_assessment={occ_status['reason']}",
                f"target_label_confirmed={target_label_confirmed}",
                f"available_env_features={len(available_env)}/{len(_ENV_RISK_FIELDS)}",
                f"num_records={n_rows}",
            ],
            "recommended_strategy": ign_strategy,
        }
    )

    # 2. Fire spread forecasting
    spread_supported = can_simulate_grid or (
        occ_status["valid_for_supervised"] and has_status and has_temporal and has_spatial
    )
    spread_missing: List[str] = []
    if not has_spatial:
        spread_missing.append("spatial_coordinates (row/col or lat/lon)")
    if not (has_temporal or can_simulate_grid):
        spread_missing.append("temporal_sequence (timestep or observation_datetime)")
    if not (has_status or can_simulate_grid):
        spread_missing.append("current_fire_status")
    if not can_simulate_grid:
        spread_missing.append("complete_validated_env_grid_for_CA_simulation")
    candidates.append(
        {
            "task": "fire_spread_forecasting",
            "supported": spread_supported,
            "confidence": 0.88 if (spread_supported and can_simulate_grid) else (0.72 if spread_supported else 0.20),
            "required_inputs": ["spatial_coordinates", "fire_status_or_ignition", "temporal_sequence_or_full_env_grid"],
            "available_inputs": (
                (["spatial_grid" if has_row_col else "lat_lon"] if has_spatial else [])
                + (["fire_status"] if has_status else [])
                + ([f"time:{time_col}"] if has_temporal else [])
                + available_env
            ),
            "missing_information": spread_missing,
            "evidence": [
                f"has_spatial={has_spatial}",
                f"has_temporal={has_temporal}",
                f"has_fire_status={has_status}",
                f"ca_grid_ready={can_simulate_grid}",
            ],
            "recommended_strategy": (
                "physics_informed_ca_simulation_plus_supervised_surrogate"
                if (can_simulate_grid and occ_status["valid_for_supervised"])
                else ("physics_informed_ca_simulation" if can_simulate_grid else ("temporal_spread_modeling" if spread_supported else "unsupported_missing_spatiotemporal_inputs"))
            ),
        }
    )

    # 3. Spatial fire-risk estimation (works WITHOUT target labels via multi-factor / clustering!)
    risk_supported = len(available_env) >= 2 and n_rows >= 5
    risk_missing = [f for f in ("fuel_moisture", "vegetation_density", "wind_speed_ms", "temperature_c", "humidity_pct", "slope_deg") if f in missing_env]
    if not has_spatial:
        risk_missing.append("spatial_coordinates (limits map-level visualization)")
    candidates.append(
        {
            "task": "spatial_fire_risk_estimation",
            "supported": risk_supported,
            "confidence": round(min(0.90, 0.35 + 0.08 * len(available_env) + (0.12 if has_spatial else 0.0)), 2)
            if risk_supported
            else 0.15,
            "required_inputs": ["at_least_2_environmental_features", "optional_spatial_coordinates"],
            "available_inputs": available_env + (["spatial_coords"] if has_spatial else []),
            "missing_information": risk_missing,
            "evidence": [
                f"available_env_features={len(available_env)}/{len(_ENV_RISK_FIELDS)}",
                f"has_spatial={has_spatial}",
                f"num_records={n_rows}",
            ],
            "recommended_strategy": (
                "unsupervised_risk_index_and_kmeans_grouping"
                if risk_supported
                else "insufficient_data_fallback_to_dataset_quality_analysis"
            ),
        }
    )

    # 4. Fire progression analysis
    prog_supported = has_temporal and (has_status or occ_status["exists"]) and n_rows >= 3
    prog_missing: List[str] = []
    if not has_temporal:
        prog_missing.append("temporal_column_with_>=2_distinct_values")
    if not (has_status or occ_status["exists"]):
        prog_missing.append("fire_status_or_occurrence_column")
    candidates.append(
        {
            "task": "fire_progression_analysis",
            "supported": prog_supported,
            "confidence": 0.80 if prog_supported else 0.15,
            "required_inputs": ["temporal_column", "fire_status_or_occurrence"],
            "available_inputs": (
                ([f"time:{time_col}"] if has_temporal else [])
                + (["fire_status"] if has_status else [])
                + ([f"target:{occ_col}"] if occ_status["exists"] else [])
            ),
            "missing_information": prog_missing,
            "evidence": [f"has_temporal={has_temporal}", f"has_status={has_status}", f"has_occurrence={occ_status['exists']}"],
            "recommended_strategy": (
                "temporal_state_progression_analysis" if prog_supported else "unsupported_missing_temporal_or_status"
            ),
        }
    )

    # 5. Resource allocation (prioritization supported if spatial + risk; logistics/travel times NOT available)
    alloc_supported = has_spatial and risk_supported
    alloc_missing = [
        "available_crew_and_equipment_counts (must be supplied as operator input)",
        "road_network_and_travel_times",
        "water_source_locations",
    ]
    if not has_spatial:
        alloc_missing.insert(0, "spatial_coordinates")
    candidates.append(
        {
            "task": "resource_allocation",
            "supported": alloc_supported,
            "confidence": 0.55 if alloc_supported else 0.10,
            "required_inputs": ["spatial_coordinates", "risk_scores_or_active_fire_front"],
            "available_inputs": (["spatial_coords"] if has_spatial else []) + available_env,
            "missing_information": alloc_missing,
            "evidence": [
                "priority_ranking_feasible_from_risk_only=True" if alloc_supported else "priority_ranking_feasible=False",
                "operational_logistics_present=False",
            ],
            "recommended_strategy": (
                "risk_weighted_priority_allocation_with_explicit_limitations"
                if alloc_supported
                else "unsupported_missing_spatial_or_risk_inputs"
            ),
        }
    )

    # 6. Fire containment planning
    contain_supported = can_simulate_grid
    contain_missing = [] if can_simulate_grid else [
        "complete_validated_env_grid",
        "initial_burning_or_ignition_cells",
        "suppression_effectiveness_and_breakover_data",
    ]
    if can_simulate_grid:
        contain_missing.append("real_world_suppression_resource_limits_and_breakover_validation")
    candidates.append(
        {
            "task": "fire_containment_planning",
            "supported": contain_supported,
            "confidence": 0.72 if contain_supported else 0.15,
            "required_inputs": ["complete_validated_env_grid", "active_or_simulated_ignition_cells"],
            "available_inputs": available_env + (["grid_row_col"] if has_row_col else []),
            "missing_information": contain_missing,
            "evidence": [f"ca_grid_ready={can_simulate_grid}", f"has_status={has_status}"],
            "recommended_strategy": (
                "comparative_ca_firebreak_simulation"
                if contain_supported
                else "unsupported_without_complete_spatial_grid"
            ),
        }
    )

    # 7. Dataset quality analysis (ALWAYS supported as baseline audit!)
    candidates.append(
        {
            "task": "dataset_quality_analysis",
            "supported": True,
            "confidence": 0.99,
            "required_inputs": ["any_tabular_dataset"],
            "available_inputs": [f"{n_rows}_rows", f"{len(df.columns)}_columns"],
            "missing_information": [],
            "evidence": [
                f"missing_cells={profile.get('missing_values', {}).get('total_missing_cells', 0)}",
                f"duplicate_rows={profile.get('duplicates', {}).get('exact_duplicate_rows', 0)}",
                f"ambiguities={len(schema_report.get('ambiguities', []))}",
            ],
            "recommended_strategy": "exploratory_profiling_and_schema_quality_audit",
        }
    )

    # Select primary task cleanly by priority among supported tasks
    priority_order = [
        "fire_spread_forecasting",
        "ignition_prediction",
        "spatial_fire_risk_estimation",
        "fire_progression_analysis",
        "fire_containment_planning",
        "resource_allocation",
        "dataset_quality_analysis",
    ]
    supported_tasks = [c for c in candidates if c["supported"]]
    supported_by_name = {c["task"]: c for c in supported_tasks}
    primary_task = next(
        (supported_by_name[name] for name in priority_order if name in supported_by_name),
        candidates[-1],
    )

    supervised_possible = bool(occ_status["valid_for_supervised"])
    return {
        "primary_task": primary_task["task"],
        "primary_confidence": primary_task["confidence"],
        "primary_recommended_strategy": primary_task["recommended_strategy"],
        "supervised_learning_possible": supervised_possible,
        "target_label_confirmed": target_label_confirmed,
        "target_ambiguities": target_ambiguities,
        "target_column_used": occ_col if occ_status["exists"] else None,
        "target_assessment": occ_status,
        "supported_tasks": [c["task"] for c in supported_tasks],
        "unsupported_tasks": [c["task"] for c in candidates if not c["supported"]],
        "task_assessments": candidates,
        "fallback_note": (
            None
            if target_label_confirmed
            else (
                "Target column has competing/ambiguous schema candidates; do NOT train until explicitly confirmed via --schema-mapping."
                if target_is_ambiguous
                else "No valid supervised target labels found; system will NOT fabricate labels or claim supervised training. Using non-supervised analytical/risk/simulation fallback."
            )
        ),
    }
