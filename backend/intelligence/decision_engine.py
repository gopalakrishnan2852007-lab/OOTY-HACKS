"""Evidence-based wildfire decision-support engine.

Produces prioritized high-risk cells/regions, observed active fire-front
locations, risk-weighted resource allocation guidance, interception candidate
cells, and containment comparisons ONLY from actually available data and real
simulator outputs.

SAFETY:
    - Decision-support only — never executes real-world firefighting actions.
    - Never invents probabilities, travel times, crew counts, or containment results.
    - Explicitly reports uncertainty and missing operational information.
    - Uses ZERO scikit-learn imports.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


def _get_col(schema_report: Dict[str, Any], canonical: str) -> Optional[str]:
    high_conf = schema_report.get("high_confidence_mapping", {})
    inferred = schema_report.get("inferred_mappings", {})
    if canonical in high_conf:
        return high_conf[canonical]
    if canonical in inferred and inferred[canonical]["confidence"] >= 0.60:
        return inferred[canonical]["source_column"]
    return None


def _safe_coord(val: Any, as_int: bool = False) -> Any:
    if pd.isna(val):
        return None
    try:
        num = float(val)
        if not np.isfinite(num):
            return str(val)
        if as_int and num.is_integer():
            return int(num)
        return num
    except (TypeError, ValueError):
        return str(val)


def generate_decisions(
    df: pd.DataFrame,
    schema_report: Dict[str, Any],
    task_report: Dict[str, Any],
    risk_scores: Optional[np.ndarray],
    risk_meta: Dict[str, Any],
    grouping_result: Dict[str, Any],
    simulation_result: Optional[Dict[str, Any]] = None,
    *,
    top_n: int = 10,
    available_teams: Optional[int] = None,
) -> Dict[str, Any]:
    """Generate transparent, uncertainty-aware wildfire decision recommendations."""
    if available_teams is not None and (isinstance(available_teams, bool) or int(available_teams) < 0):
        raise ValueError(f"available_teams must be a non-negative integer, got {available_teams}")

    row_col = _get_col(schema_report, "row")
    col_col = _get_col(schema_report, "col")
    lat_col = _get_col(schema_report, "latitude")
    lon_col = _get_col(schema_report, "longitude")
    status_col = _get_col(schema_report, "fire_status")
    occ_col = _get_col(schema_report, "fire_occurrence")
    scenario_col = _get_col(schema_report, "scenario_id")
    timestep_col = _get_col(schema_report, "timestep")

    scenario_count = (
        int(df[scenario_col].dropna().nunique())
        if scenario_col and scenario_col in df.columns
        else 1
    )
    timestep_count = (
        int(df[timestep_col].dropna().nunique())
        if timestep_col and timestep_col in df.columns
        else 1
    )
    is_pooled_multi_scenario = scenario_count > 1 or timestep_count > 1

    limitations: List[str] = [
        "Decision-support recommendations only; requires human incident commander verification.",
        "No road network, travel time, water source, or real-time crew GPS data were provided.",
    ]
    if risk_meta.get("missing_or_excluded_factors"):
        limitations.append(
            f"Risk index excluded missing/constant fields: {risk_meta['missing_or_excluded_factors']}"
        )
    if not risk_meta.get("computed"):
        limitations.append("Relative risk scoring could not be computed due to missing environmental fields.")
    if schema_report.get("unit_warnings"):
        limitations.append(
            f"Unit warnings detected on {len(schema_report['unit_warnings'])} field(s); raw values were preserved without conversion."
        )

    high_risk_cells: List[Dict[str, Any]] = []
    high_risk_regions: List[Dict[str, Any]] = []
    if risk_scores is not None and np.any(np.isfinite(risk_scores)):
        finite_idx = np.nonzero(np.isfinite(risk_scores))[0]
        ranked_idx = finite_idx[np.argsort(-risk_scores[finite_idx])][:top_n]
        for idx in ranked_idx:
            rec: Dict[str, Any] = {
                "record_index": int(idx),
                "relative_risk_index": round(float(risk_scores[idx]), 4),
            }
            if row_col and row_col in df.columns:
                rec["row"] = _safe_coord(df.iloc[idx][row_col], as_int=True)
            if col_col and col_col in df.columns:
                rec["col"] = _safe_coord(df.iloc[idx][col_col], as_int=True)
            if lat_col and lat_col in df.columns:
                rec["latitude"] = _safe_coord(df.iloc[idx][lat_col])
            if lon_col and lon_col in df.columns:
                rec["longitude"] = _safe_coord(df.iloc[idx][lon_col])
            if scenario_col and scenario_col in df.columns:
                rec["scenario_id"] = str(df.iloc[idx][scenario_col])
            high_risk_cells.append(rec)

        # Regional quadrant summary when grid row/col exists
        if row_col and col_col and row_col in df.columns and col_col in df.columns:
            r_vals = pd.to_numeric(df[row_col], errors="coerce").to_numpy(dtype=np.float64)
            c_vals = pd.to_numeric(df[col_col], errors="coerce").to_numpy(dtype=np.float64)
            valid_rc = np.isfinite(r_vals) & np.isfinite(c_vals) & np.isfinite(risk_scores)
            if np.any(valid_rc):
                r_mid = float(np.median(r_vals[valid_rc]))
                c_mid = float(np.median(c_vals[valid_rc]))
                quadrants = [
                    ("NW", (r_vals < r_mid) & (c_vals < c_mid)),
                    ("NE", (r_vals < r_mid) & (c_vals >= c_mid)),
                    ("SW", (r_vals >= r_mid) & (c_vals < c_mid)),
                    ("SE", (r_vals >= r_mid) & (c_vals >= c_mid)),
                ]
                for q_name, q_mask in quadrants:
                    m = valid_rc & q_mask
                    if np.any(m):
                        high_risk_regions.append(
                            {
                                "region": q_name,
                                "record_count": int(np.sum(m)),
                                "mean_relative_risk": round(float(np.mean(risk_scores[m])), 4),
                                "p90_relative_risk": round(float(np.percentile(risk_scores[m], 90)), 4),
                            }
                        )
                high_risk_regions.sort(key=lambda x: x["mean_relative_risk"], reverse=True)

    # Fire-front estimation from actual observed status / burning neighbors (positional indexing!)
    fire_front: Dict[str, Any] = {"detected": False, "reason": "no_fire_status_or_burning_neighbor_data"}
    if status_col and status_col in df.columns and "burning_neighbors_count" in df.columns:
        status_vals = pd.to_numeric(df[status_col], errors="coerce").to_numpy(dtype=np.float64)
        nbr_vals = pd.to_numeric(df["burning_neighbors_count"], errors="coerce").to_numpy(dtype=np.float64)
        front_pos = np.nonzero((status_vals == 0) & (nbr_vals > 0))[0]
        count = int(front_pos.size)
        samples: List[Dict[str, Any]] = []
        for pos in front_pos[:top_n]:
            pos_int = int(pos)
            r = df.iloc[pos_int]
            item: Dict[str, Any] = {"record_position": pos_int}
            if row_col and row_col in df.columns:
                item["row"] = _safe_coord(r[row_col], as_int=True)
            if col_col and col_col in df.columns:
                item["col"] = _safe_coord(r[col_col], as_int=True)
            if scenario_col and scenario_col in df.columns:
                item["scenario_id"] = str(r[scenario_col])
            item["burning_neighbors_count"] = int(nbr_vals[pos_int])
            if risk_scores is not None and np.isfinite(risk_scores[pos_int]):
                item["relative_risk_index"] = round(float(risk_scores[pos_int]), 4)
            samples.append(item)
        fire_front = {
            "detected": count > 0,
            "method": "observed_unburned_cells_adjacent_to_burning_cells",
            "front_cell_count": count,
            "pooled_multi_scenario_or_timestep": is_pooled_multi_scenario,
            "scenario_count": scenario_count,
            "timestep_count": timestep_count,
            "sample_cells": samples,
        }
    elif occ_col and occ_col in df.columns:
        pos_mask = pd.to_numeric(df[occ_col], errors="coerce") == 1
        pos_count = int(pos_mask.sum())
        fire_front = {
            "detected": pos_count > 0,
            "method": "observed_positive_occurrence_records_only (no neighbor topology)",
            "positive_record_count": pos_count,
            "pooled_multi_scenario_or_timestep": is_pooled_multi_scenario,
            "scenario_count": scenario_count,
            "timestep_count": timestep_count,
        }

    # Resource allocation (strictly proportional to regional risk; NO fake travel times!)
    resource_allocation: Dict[str, Any]
    if high_risk_regions:
        if available_teams is None:
            resource_allocation = {
                "supported": True,
                "allocation_basis": "relative_regional_risk_share_only",
                "available_teams_provided": None,
                "regional_priority_shares": _compute_shares(high_risk_regions),
                "note": "Supply --available-teams <N> to compute integer team counts. No travel times or logistics assumed.",
            }
        else:
            shares = _compute_shares(high_risk_regions)
            allocated = _allocate_integer_teams(shares, int(available_teams))
            resource_allocation = {
                "supported": True,
                "allocation_basis": "relative_regional_risk_share_only",
                "available_teams_provided": int(available_teams),
                "regional_allocations": allocated,
                "note": "Proportional heuristic allocation only; adjust for access roads, travel times, and safety zones.",
            }
    else:
        resource_allocation = {
            "supported": False,
            "reason": "insufficient_spatial_or_risk_data_for_regional_allocation",
        }

    # Interception locations from CA simulation (if executed) or top fire-front cells
    interception: Dict[str, Any]
    if simulation_result and simulation_result.get("executed"):
        fb_strat = simulation_result["strategies"][1]
        interception = {
            "supported": True,
            "source": "physics_informed_ca_simulation_synthetic_approx",
            "suggested_strategy": fb_strat["strategy"],
            "sample_cells": fb_strat["firebreak_sample_cells"],
            "total_barrier_cells": fb_strat["firebreak_cell_count"],
            "requested_barrier_cells": fb_strat.get("requested_barrier_cells"),
            "clipped_by_grid_boundary": fb_strat.get("clipped_by_grid_boundary", False),
            "clipped_cells_count": fb_strat.get("clipped_cells_count", 0),
            "simulated_area_difference_ha": fb_strat["simulated_area_difference_ha"],
            "uncertainty_note": simulation_result["simulation_disclaimer"],
        }
        if fb_strat.get("clipped_by_grid_boundary"):
            limitations.append(
                f"Simulated downwind firebreak was clipped by the grid boundary ({fb_strat['firebreak_cell_count']}/{fb_strat['requested_barrier_cells']} requested cells stayed in bounds)."
            )
    elif fire_front.get("detected") and fire_front.get("sample_cells"):
        interception = {
            "supported": True,
            "source": "observed_fire_front_priority_cells",
            "sample_cells": fire_front["sample_cells"][:5],
            "uncertainty_note": "Derived from observed front adjacency only; not simulation-verified.",
        }
    else:
        interception = {
            "supported": False,
            "reason": "no_validated_grid_simulation_or_active_fire_front_available",
        }

    # Concise recommended actions grounded in evidence
    actions: List[str] = []
    if schema_report.get("ambiguities") or schema_report.get("unit_warnings"):
        actions.append(
            "Review ambiguous schema mappings and unit warnings before running predictive training or operational decisions."
        )
    if high_risk_regions:
        top_reg = high_risk_regions[0]
        actions.append(
            f"Prioritize monitoring in region {top_reg['region']} (highest mean relative risk index: {top_reg['mean_relative_risk']})."
        )
    if fire_front.get("detected"):
        rec_count = fire_front.get("front_cell_count", fire_front.get("positive_record_count"))
        if fire_front.get("pooled_multi_scenario_or_timestep"):
            actions.append(
                f"Review {rec_count} pooled front/positive records across {scenario_count} scenario(s) and {timestep_count} timestep(s) individually (not a single active fire front)."
            )
        else:
            actions.append(
                f"Inspect {rec_count} active front/positive records with human incident personnel."
            )
    if not task_report.get("supervised_learning_possible"):
        actions.append(
            "Collect verified binary/discrete fire-outcome labels before attempting supervised ignition/spread training."
        )
    elif not task_report.get("target_label_confirmed", True):
        actions.append(
            "Confirm the target column explicitly via --schema-mapping before training because competing candidate labels were detected."
        )
    if simulation_result and simulation_result.get("executed"):
        fb_strat = simulation_result["strategies"][1]
        clip_note = (
            f"; firebreak clipped at grid boundary ({fb_strat['firebreak_cell_count']}/{fb_strat['requested_barrier_cells']} cells)"
            if fb_strat.get("clipped_by_grid_boundary")
            else ""
        )
        actions.append(
            f"Compare simulated downwind firebreak against baseline (simulated difference: {fb_strat['simulated_area_difference_ha']} ha under synthetic approximation{clip_note})."
        )
    if not actions:
        actions.append("Improve dataset completeness (missing fields or insufficient rows limit decision outputs).")

    return {
        "decision_support_disclaimer": "Advisory output only. Not an autonomous firefighting controller.",
        "high_risk_cells_top_n": high_risk_cells,
        "high_risk_regions": high_risk_regions,
        "fire_front_estimation": fire_front,
        "risk_grouping_summary": grouping_result,
        "resource_allocation": resource_allocation,
        "interception_suggestions": interception,
        "containment_strategy_comparison": simulation_result or {
            "executed": False,
            "reason": "no_complete_validated_environment_grid_available",
        },
        "recommended_actions": actions,
        "limitations_and_uncertainty": limitations,
    }


def _compute_shares(regions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    total = sum(max(0.0, float(r["mean_relative_risk"])) for r in regions)
    if total <= 0.0:
        equal = round(1.0 / len(regions), 4)
        return [{**r, "priority_share": equal} for r in regions]
    return [
        {**r, "priority_share": round(max(0.0, float(r["mean_relative_risk"])) / total, 4)}
        for r in regions
    ]


def _allocate_integer_teams(
    shares: List[Dict[str, Any]], available_teams: int
) -> List[Dict[str, Any]]:
    if isinstance(available_teams, bool) or int(available_teams) < 0:
        raise ValueError(f"available_teams must be a non-negative integer, got {available_teams}")
    n = int(available_teams)
    raw = [s["priority_share"] * n for s in shares]
    floors = [int(x) for x in raw]
    remainder = n - sum(floors)
    order = sorted(range(len(raw)), key=lambda i: raw[i] - floors[i], reverse=True)
    for idx in order[:remainder]:
        floors[idx] += 1
    return [
        {
            "region": s["region"],
            "mean_relative_risk": s["mean_relative_risk"],
            "priority_share": s["priority_share"],
            "allocated_teams": floors[i],
        }
        for i, s in enumerate(shares)
    ]
