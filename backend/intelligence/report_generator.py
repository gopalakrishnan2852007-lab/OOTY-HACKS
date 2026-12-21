"""Structured JSON and human-readable Markdown report exporter.

Contains all required FIRELINE AI intelligence report sections while explicitly
communicating limitations, uncertainty, and non-autonomous advisory status.
Uses ZERO scikit-learn imports.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Tuple


def _json_default(obj: Any) -> Any:
    if hasattr(obj, "item"):
        return obj.item()
    return str(obj)


def render_markdown_report(report: Dict[str, Any]) -> str:
    """Render a concise, human-readable Markdown report from the structured dict."""
    meta = report["report_metadata"]
    ds = report["dataset_summary"]
    dq = report["data_quality_findings"]
    task = report["identified_task"]
    schema = report["detected_feature_mappings"]
    method = report["model_or_method_selected"]
    findings = report["analytical_findings"]
    decisions = report["decisions"]
    evaluation = report["evaluation_metrics"]
    limits = report["limitations_and_uncertainty"]

    method_display = method["selected_method"]
    if method_display == "physics_informed_ca_simulation":
        method_display = "physics_informed_ca_simulation (synthetic approximation — unvalidated)"

    lines = [
        "# FIRELINE AI — Autonomous Intelligence Report",
        "",
        f"> **Advisory Notice:** {decisions.get('decision_support_disclaimer', 'Decision-support only.')}",
        "",
        f"- **Dataset:** `{ds['file_path']}` (`{ds['file_type']}`)",
        f"- **Data Source Tag:** `{meta['data_source']}`",
        f"- **Records × Columns:** `{ds['num_records']}` × `{ds['num_columns']}`",
        f"- **Primary Identified Task:** `{task['primary_task']}` (confidence: `{task['primary_confidence']}`)",
        f"- **Selected Method:** `{method_display}`",
        f"- **Supervised ML Training Executed:** `{method['ml_training_executed']}`",
        "",
        "## 1. Data Quality Findings",
        "",
        f"- Missing cells: `{dq['total_missing_cells']}` across `{len(dq['columns_with_missing'])}` column(s)",
        f"- Duplicate rows: `{dq['duplicate_records']}`",
        f"- Invalid coordinate issues: `{len(dq['coordinate_issues'])}`",
        f"- Grid simulation ready: `{dq['grid_simulation_ready']}`",
        "",
    ]

    if dq["warnings"]:
        lines.append("**Quality Warnings:**")
        for w in dq["warnings"]:
            lines.append(f"- {w}")
        lines.append("")

    lines.extend(["## 2. Detected Feature Mappings", ""])
    inferred = schema.get("inferred_mappings", {})
    if inferred:
        lines.append("| Canonical Field | Source Column | Confidence | Status | Unit Warning |")
        lines.append("| --- | --- | ---: | --- | --- |")
        for canonical, info in sorted(inferred.items()):
            uw = info.get("unit_warning") or "—"
            lines.append(
                f"| `{canonical}` | `{info['source_column']}` | {info['confidence']:.2f} | `{info['status']}` | {uw} |"
            )
    else:
        lines.append("No confident semantic mappings detected.")
    lines.append("")

    if schema.get("unrecognized_columns"):
        lines.append(
            f"**Unrecognized columns (preserved raw):** `{schema['unrecognized_columns']}`"
        )
        lines.append("")

    lines.extend(
        [
            "## 3. Task Identification",
            "",
            f"- **Primary Task:** `{task['primary_task']}` → strategy: `{task['primary_recommended_strategy']}`",
            f"- **Supervised Learning Possible:** `{task['supervised_learning_possible']}`",
            f"- **Target Label Confirmed:** `{task.get('target_label_confirmed', False)}`",
            f"- **Supported Tasks:** `{task['supported_tasks']}`",
            f"- **Unsupported Tasks:** `{task['unsupported_tasks']}`",
        ]
    )
    if task.get("target_ambiguities"):
        lines.append("**Target Column Ambiguities:**")
        for amb in task["target_ambiguities"]:
            lines.append(
                f"- `{amb.get('canonical_field')}` ({amb.get('reason')}): `{amb.get('candidates')}`"
            )
    if task.get("fallback_note"):
        lines.append(f"- **Fallback Note:** {task['fallback_note']}")
    lines.append("")

    lines.extend(
        [
            "## 4. Method Selection & Analytical Findings",
            "",
            f"- **Selected Method:** `{method_display}`",
            f"- **Rationale:** {method['rationale']}",
            f"- **scikit-learn Runtime:** `{method['sklearn_runtime_status']['reason']}`",
        ]
    )
    risk_meta = findings.get("risk_index", {})
    if risk_meta.get("computed"):
        lines.append(
            f"- **Relative Risk Index (heuristic, NOT calibrated probability):** mean=`{risk_meta['mean_risk_score']}`, p90=`{risk_meta['p90_risk_score']}`, factors=`{[f['canonical_field'] for f in risk_meta['used_factors']]}`"
        )
    else:
        lines.append(f"- **Relative Risk Index:** Not computed ({risk_meta.get('reason')})")

    sim = findings.get("ca_simulation")
    if sim and sim.get("executed"):
        base_s, fb_s = sim["strategies"][0], sim["strategies"][1]
        clip_msg = (
            f" — **boundary clipped:** `{fb_s['firebreak_cell_count']}/{fb_s['requested_barrier_cells']}` barrier cells in bounds"
            if fb_s.get("clipped_by_grid_boundary")
            else ""
        )
        lines.append(
            f"- **CA Simulation Comparison (Synthetic Approx., unvalidated):** ignition=`{sim['ignition_point']}` (edge=`{sim.get('ignition_on_grid_edge', False)}`), baseline=`{base_s['final_affected_area_ha']} ha` vs downwind firebreak=`{fb_s['final_affected_area_ha']} ha` (diff: `{fb_s['simulated_area_difference_ha']} ha`{clip_msg})"
        )
    lines.append("")

    lines.extend(["## 5. High-Risk Regions & Recommended Actions", ""])
    regions = decisions.get("high_risk_regions", [])
    if regions:
        lines.append("| Region | Records | Mean Rel. Risk | P90 Rel. Risk |")
        lines.append("| --- | ---: | ---: | ---: |")
        for reg in regions:
            lines.append(
                f"| `{reg['region']}` | {reg['record_count']} | {reg['mean_relative_risk']} | {reg['p90_relative_risk']} |"
            )
        lines.append("")

    lines.append("**Recommended Actions:**")
    for act in decisions.get("recommended_actions", []):
        lines.append(f"- {act}")
    lines.append("")

    alloc = decisions.get("resource_allocation", {})
    lines.extend(["## 6. Resource Allocation", ""])
    if alloc.get("supported"):
        lines.append(f"- Basis: `{alloc.get('allocation_basis')}`")
        if alloc.get("available_teams_provided") is not None:
            lines.append(f"- Available teams provided: `{alloc['available_teams_provided']}`")
        if alloc.get("regional_allocations"):
            lines.extend(
                [
                    "",
                    "| Region | Mean Rel. Risk | Priority Share | Allocated Teams |",
                    "| --- | ---: | ---: | ---: |",
                ]
            )
            for ra in alloc["regional_allocations"]:
                lines.append(
                    f"| `{ra['region']}` | {ra['mean_relative_risk']} | {ra['priority_share']} | {ra['allocated_teams']} |"
                )
            lines.append("")
        elif alloc.get("regional_priority_shares"):
            lines.extend(
                [
                    "",
                    "| Region | Mean Rel. Risk | Priority Share |",
                    "| --- | ---: | ---: |",
                ]
            )
            for rs in alloc["regional_priority_shares"]:
                lines.append(
                    f"| `{rs['region']}` | {rs['mean_relative_risk']} | {rs['priority_share']} |"
                )
            lines.append("")
        lines.append(f"- Note: {alloc.get('note')}")
    else:
        lines.append(f"- Not supported: `{alloc.get('reason')}`")
    lines.append("")

    lines.extend(["## 7. Evaluation Metrics", ""])
    if evaluation.get("evaluated"):
        m = evaluation["report"]["metrics"]
        base_z = evaluation["report"]["baselines"]["always_negative"]
        lines.append(f"- **Evaluation Type:** `{evaluation['evaluation_type']}`")
        lines.append(
            f"- **Evaluation Subset:** `{evaluation.get('evaluation_subset', 'unspecified')}` (`{evaluation.get('rows_evaluated')}` / `{evaluation.get('total_dataset_rows')}` rows)"
        )
        lines.append(f"- **Note:** {evaluation.get('score_warning', 'Heuristic diagnostic only.')}")
        lines.append("")
        lines.extend(
            [
                "| Metric | Heuristic Index (thr=0.5) | Always-Negative Baseline |",
                "| --- | ---: | ---: |",
                f"| Accuracy | {m['accuracy']} | {base_z['accuracy']} |",
                f"| Balanced Accuracy | {m['balanced_accuracy']} | {base_z['balanced_accuracy']} |",
                f"| Precision | {m['precision']} | {base_z['precision']} |",
                f"| Recall | {m['recall']} | {base_z['recall']} |",
                f"| F1 | {m['f1']} | {base_z['f1']} |",
                f"| PR-AUC (Average Precision) | {m['pr_auc_average_precision']} | {base_z['pr_auc_no_skill_prevalence']} (prevalence) |",
                f"| ROC-AUC | {m['roc_auc']} | {base_z['roc_auc_random_chance']} (chance) |",
            ]
        )
    else:
        lines.append(f"- Not evaluated: `{evaluation.get('reason')}`")
    lines.append("")

    lines.extend(["## 8. Limitations & Uncertainty", ""])
    for lim in limits:
        lines.append(f"- {lim}")
    lines.append("")

    return "\n".join(lines)


def export_reports(
    report: Dict[str, Any],
    output_dir: Path,
    *,
    basename: str = "fireline_intelligence_report",
) -> Tuple[Path, Path]:
    """Export both machine-readable JSON and human-readable Markdown reports."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / f"{basename}.json"
    md_path = out / f"{basename}.md"

    json_path.write_text(
        json.dumps(report, indent=2, default=_json_default),
        encoding="utf-8",
    )
    md_path.write_text(render_markdown_report(report), encoding="utf-8")
    return json_path, md_path
