"""Central 10-stage autonomous wildfire intelligence orchestrator.

Pipeline stages (each independently callable and testable):
    1. Data ingestion          (stage_1_ingest)
    2. Profiling               (stage_2_profile)
    3. Schema inference        (stage_3_infer_schema)
    4. Data validation         (stage_4_validate)
    5. Task identification     (stage_5_identify_tasks)
    6. Model/method selection  (stage_6_select_method)
    7. Analysis / simulation   (stage_7_analyze_or_simulate)
    8. Decision generation     (stage_8_decide)
    9. Evaluation              (stage_9_evaluate)
   10. Report generation       (stage_10_export)

SAFETY:
    - Never overwrites existing synthetic outputs under data/synthetic/.
    - Never fabricates missing environmental values, target labels, or metrics.
    - Respects Windows Application Control (does not eagerly import sklearn).
    - Full ML training is OFF by default (`allow_ml_training=False`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from backend.data.adapter import (
    REQUIRED_ENV_FIELDS,
    StandardizedEnvironment,
    compute_slope_deg,
)
from backend.data.profiler import profile_dataframe
from backend.data.schema_mapping import (
    DatasetSchemaMapping,
    apply_schema_mapping,
    load_schema_mapping,
)
from backend.intelligence.decision_engine import generate_decisions
from backend.intelligence.ingestion import IngestedDataset, ingest_file
from backend.intelligence.model_selector import (
    compute_transparent_risk_index,
    run_ca_containment_comparison,
    run_unsupervised_grouping,
    select_method,
)
from backend.intelligence.report_generator import export_reports
from backend.intelligence.schema_inference import infer_schema
from backend.intelligence.task_identifier import identify_tasks
from backend.simulation.config import CELL_SIZE_M, FuelType, TIMESTEP_MINUTES
from backend.simulation.metrics import evaluate_binary_predictions


class AutonomousIntelligenceOrchestrator:
    """Executes all 10 intelligence stages independently or end-to-end."""

    def stage_1_ingest(self, input_path: Path) -> IngestedDataset:
        return ingest_file(Path(input_path))

    def stage_2_profile(
        self,
        ingested: IngestedDataset,
        *,
        data_source: str = "unknown_official",
        target_column: Optional[str] = None,
        scenario_column: Optional[str] = None,
        schema_mapping_report: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        # Map external tags cleanly to profiler's strict synthetic/official separation
        profiler_source = "synthetic" if data_source == "synthetic" else "official"
        eff_target = target_column
        if eff_target is None and "next_step_ignited" in ingested.df.columns:
            eff_target = "next_step_ignited"
        eff_scenario = scenario_column
        if eff_scenario is None and "scenario_id" in ingested.df.columns:
            eff_scenario = "scenario_id"
        return profile_dataframe(
            ingested.df,
            dataset_name=str(ingested.file_path),
            data_source=profiler_source,
            target_column=eff_target,
            scenario_column=eff_scenario,
            schema_mapping_report=schema_mapping_report,
        )

    def stage_3_infer_schema(
        self,
        df: pd.DataFrame,
        *,
        explicit_mapping: Optional[DatasetSchemaMapping] = None,
    ) -> Dict[str, Any]:
        report = infer_schema(df)
        explicitly_mapped_fields: List[str] = []
        if explicit_mapping is not None and explicit_mapping.column_mapping:
            for canonical in explicit_mapping.column_mapping.keys():
                if canonical not in df.columns:
                    continue
                # Map schema_mapping target names cleanly to semantic concepts
                concept = "fire_occurrence" if canonical == "next_step_ignited" else (
                    "fire_status" if canonical == "current_state" else canonical
                )
                explicitly_mapped_fields.append(concept)
                report["high_confidence_mapping"][concept] = canonical
                prev = report["inferred_mappings"].get(concept, {})
                report["inferred_mappings"][concept] = {
                    "source_column": canonical,
                    "canonical_field": concept,
                    "confidence": 1.0,
                    "evidence": list(prev.get("evidence", [])) + ["explicit_schema_mapping_override"],
                    "unit_warning": prev.get("unit_warning"),
                    "expected_unit": prev.get("expected_unit"),
                    "status": "explicitly_mapped",
                    "competing_columns": prev.get("competing_columns", []),
                    "raw_values_preserved": False if canonical in explicit_mapping.unit_conversions else True,
                }
            # Preserve ambiguity warnings for auditability; record which fields were explicitly mapped
            report["explicitly_mapped_fields"] = sorted(set(explicitly_mapped_fields))
        else:
            report["explicitly_mapped_fields"] = []
        return report

    def stage_4_validate(
        self,
        df: pd.DataFrame,
        schema_report: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Validate coordinates, finiteness, and whether CA grid simulation is safe."""
        warnings: List[str] = []
        coord_issues: List[str] = []
        high_conf = schema_report.get("high_confidence_mapping", {})
        inferred = schema_report.get("inferred_mappings", {})

        if df.empty:
            return {
                "is_empty": True,
                "coordinate_issues": ["Dataset has 0 rows"],
                "warnings": ["Empty dataset; analysis cannot proceed beyond schema/quality report."],
                "grid_simulation_ready": False,
                "validated_environment": None,
            }

        # Check lat/lon bounds if present
        for name, lo, hi in (("latitude", -90.0, 90.0), ("longitude", -180.0, 180.0)):
            col = high_conf.get(name) or (
                inferred[name]["source_column"] if name in inferred else None
            )
            if col and col in df.columns:
                vals = pd.to_numeric(df[col], errors="coerce")
                bad_non_num = int(vals.isna().sum() - df[col].isna().sum())
                bad_oob = int(((vals < lo) | (vals > hi)).sum())
                if bad_non_num > 0:
                    coord_issues.append(f"{col}: {bad_non_num} non-numeric {name} value(s)")
                if bad_oob > 0:
                    coord_issues.append(f"{col}: {bad_oob} value(s) outside [{lo}, {hi}]")

        # Check grid row/col validity if present
        row_col = high_conf.get("row")
        col_col = high_conf.get("col")
        has_valid_grid_coords = False
        grid_rows = 0
        grid_cols = 0
        if row_col and col_col and row_col in df.columns and col_col in df.columns:
            r_num = pd.to_numeric(df[row_col], errors="coerce")
            c_num = pd.to_numeric(df[col_col], errors="coerce")
            if r_num.isna().any() or c_num.isna().any():
                coord_issues.append("Grid row/col contains NaN or non-numeric entries")
            else:
                r_arr = r_num.to_numpy(dtype=np.float64)
                c_arr = c_num.to_numpy(dtype=np.float64)
                if np.any(r_arr < 0) or np.any(c_arr < 0):
                    coord_issues.append("Grid row/col contains negative coordinates")
                elif not (np.all(np.floor(r_arr) == r_arr) and np.all(np.floor(c_arr) == c_arr)):
                    coord_issues.append("Grid row/col contains non-integer coordinates")
                else:
                    # Only unique single-snapshot grid qualifies directly for CA simulation
                    dup_pairs = int(
                        pd.DataFrame({"r": r_arr.astype(int), "c": c_arr.astype(int)})
                        .duplicated()
                        .sum()
                    )
                    grid_rows = int(np.max(r_arr)) + 1
                    grid_cols = int(np.max(c_arr)) + 1
                    if dup_pairs == 0 and len(df) == grid_rows * grid_cols and grid_rows >= 4 and grid_cols >= 4:
                        has_valid_grid_coords = True
                    elif dup_pairs > 0:
                        warnings.append(
                            f"Grid contains {dup_pairs} repeated (row, col) pairs (multi-timestep or duplicate rows); direct single-grid CA simulation skipped."
                        )

        if coord_issues:
            warnings.extend(coord_issues)
        if schema_report.get("ambiguities"):
            warnings.append(f"{len(schema_report['ambiguities'])} ambiguous schema mapping(s) detected.")
        if schema_report.get("unit_warnings"):
            warnings.append(f"{len(schema_report['unit_warnings'])} unit mismatch warning(s) detected; raw values preserved.")
        if schema_report.get("unrecognized_columns"):
            warnings.append(f"{len(schema_report['unrecognized_columns'])} unrecognized column(s) preserved raw.")

        # Build StandardizedEnvironment ONLY when all required fields are unambiguously high-confidence and valid
        validated_env: Optional[StandardizedEnvironment] = None
        grid_simulation_ready = False
        if has_valid_grid_coords and not coord_issues:
            needed = [f for f in REQUIRED_ENV_FIELDS if f != "slope_deg"]
            if all(f in high_conf for f in needed):
                try:
                    tmp = df.copy()
                    rename_map = {high_conf[k]: k for k in (*needed, "row", "col")}
                    if "slope_deg" in high_conf:
                        rename_map[high_conf["slope_deg"]] = "slope_deg"
                    tmp = tmp.rename(columns=rename_map)
                    tmp = tmp.sort_values(["row", "col"]).reset_index(drop=True)
                    if "slope_deg" not in tmp.columns:
                        elev_2d = tmp["elevation_m"].to_numpy(dtype=np.float64).reshape((grid_rows, grid_cols))
                        tmp["slope_deg"] = compute_slope_deg(elev_2d, CELL_SIZE_M).ravel()
                    # Only construct if fuel codes are valid ints in FuelType
                    valid_fuel_codes = {int(ft) for ft in FuelType}
                    if set(pd.to_numeric(tmp["fuel_type"], errors="raise").unique()).issubset(valid_fuel_codes):
                        validated_env = StandardizedEnvironment.from_dataframe(
                            tmp,
                            source_name="orchestrator_validated_grid",
                            is_synthetic=False,
                            grid_rows=grid_rows,
                            grid_cols=grid_cols,
                            cell_size_m=CELL_SIZE_M,
                            timestep_minutes=TIMESTEP_MINUTES,
                        )
                        grid_simulation_ready = True
                except Exception as exc:  # noqa: BLE001 — surface validation failure honestly
                    warnings.append(f"Grid environment validation skipped CA simulation: {type(exc).__name__}: {exc}")

        return {
            "is_empty": False,
            "coordinate_issues": coord_issues,
            "warnings": warnings,
            "grid_simulation_ready": grid_simulation_ready,
            "validated_grid_shape": [grid_rows, grid_cols] if grid_simulation_ready else None,
            "validated_environment": validated_env,
        }

    def stage_5_identify_tasks(
        self,
        df: pd.DataFrame,
        schema_report: Dict[str, Any],
        profile: Dict[str, Any],
        validation_report: Dict[str, Any],
    ) -> Dict[str, Any]:
        return identify_tasks(df, schema_report, profile, validation_report)

    def stage_6_select_method(
        self,
        df: pd.DataFrame,
        task_report: Dict[str, Any],
        validation_report: Dict[str, Any],
        *,
        allow_ml_training: bool = False,
        probe_sklearn: bool = False,
    ) -> Dict[str, Any]:
        return select_method(
            df,
            task_report,
            validation_report,
            allow_ml_training=allow_ml_training,
            probe_sklearn=probe_sklearn,
        )

    def stage_7_analyze_or_simulate(
        self,
        df: pd.DataFrame,
        schema_report: Dict[str, Any],
        validation_report: Dict[str, Any],
        *,
        seed: int = 42,
        sim_steps: int = 12,
    ) -> Tuple[Optional[np.ndarray], Dict[str, Any]]:
        if df.empty:
            return None, {
                "risk_index": {"computed": False, "reason": "empty_dataset"},
                "unsupervised_grouping": {"executed": False, "reason": "empty_dataset"},
                "ca_simulation": {"executed": False, "reason": "empty_dataset"},
            }

        risk_scores, risk_meta = compute_transparent_risk_index(df, schema_report)
        if risk_scores is not None:
            grouping = run_unsupervised_grouping(df, risk_scores, risk_meta, k=3, seed=seed)
        else:
            grouping = {"executed": False, "reason": risk_meta.get("reason", "no_risk_scores")}

        env: Optional[StandardizedEnvironment] = validation_report.get("validated_environment")
        sim_result: Dict[str, Any] = {
            "executed": False,
            "reason": "no_complete_validated_environment_grid_available",
        }
        if env is not None:
            # Start simulation at highest relative risk burnable cell (or grid center)
            ign_pt = (env.grid_rows // 2, env.grid_cols // 2)
            if risk_scores is not None and np.any(np.isfinite(risk_scores)):
                row_col = schema_report["high_confidence_mapping"]["row"]
                col_col = schema_report["high_confidence_mapping"]["col"]
                best_idx = int(np.nanargmax(risk_scores))
                ign_pt = (int(df.iloc[best_idx][row_col]), int(df.iloc[best_idx][col_col]))
            sim_result = run_ca_containment_comparison(
                env,
                ignition_point=ign_pt,
                num_steps=sim_steps,
                seed=seed,
            )

        return risk_scores, {
            "risk_index": risk_meta,
            "unsupervised_grouping": grouping,
            "ca_simulation": sim_result,
        }

    def stage_8_decide(
        self,
        df: pd.DataFrame,
        schema_report: Dict[str, Any],
        task_report: Dict[str, Any],
        risk_scores: Optional[np.ndarray],
        analysis_findings: Dict[str, Any],
        *,
        top_n: int = 10,
        available_teams: Optional[int] = None,
    ) -> Dict[str, Any]:
        return generate_decisions(
            df,
            schema_report,
            task_report,
            risk_scores,
            analysis_findings["risk_index"],
            analysis_findings["unsupervised_grouping"],
            analysis_findings["ca_simulation"],
            top_n=top_n,
            available_teams=available_teams,
        )

    def stage_9_evaluate(
        self,
        df: pd.DataFrame,
        task_report: Dict[str, Any],
        risk_scores: Optional[np.ndarray],
        schema_report: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Evaluate heuristic risk index against observed binary labels if valid.

        Evaluates the documented active frontier subset when status and
        burning_neighbors_count are available. Explicitly labeled as NON-ML
        heuristic diagnostic — never claimed as trained ML accuracy or
        calibrated ignition probability.
        """
        if not task_report.get("supervised_learning_possible"):
            return {
                "evaluated": False,
                "reason": "no_valid_binary_labels_for_evaluation",
            }
        target_col = task_report.get("target_column_used")
        if target_col is None or target_col not in df.columns or risk_scores is None:
            return {
                "evaluated": False,
                "reason": "missing_target_or_risk_scores",
            }

        raw_y = pd.to_numeric(df[target_col], errors="coerce").to_numpy(dtype=np.float64)
        base_mask = np.isfinite(raw_y) & np.isfinite(risk_scores) & np.isin(raw_y, [0.0, 1.0])

        status_col = None
        if schema_report:
            hc = schema_report.get("high_confidence_mapping", {})
            inf = schema_report.get("inferred_mappings", {})
            status_col = hc.get("fire_status") or (
                inf["fire_status"]["source_column"]
                if "fire_status" in inf and inf["fire_status"]["confidence"] >= 0.60
                else None
            )

        if status_col and status_col in df.columns and "burning_neighbors_count" in df.columns:
            st_vals = pd.to_numeric(df[status_col], errors="coerce").to_numpy(dtype=np.float64)
            bn_vals = pd.to_numeric(df["burning_neighbors_count"], errors="coerce").to_numpy(dtype=np.float64)
            mask = base_mask & (st_vals == 0) & (bn_vals > 0)
            subset_label = f"active_frontier_only ({status_col} == 0 and burning_neighbors_count > 0)"
        else:
            mask = base_mask
            subset_label = "all_valid_binary_rows (frontier columns unavailable)"

        if int(np.sum(mask)) == 0 or len(np.unique(raw_y[mask])) < 2:
            return {
                "evaluated": False,
                "evaluation_subset": subset_label,
                "rows_evaluated": int(np.sum(mask)),
                "total_dataset_rows": int(len(df)),
                "reason": "insufficient_valid_binary_pairs_for_evaluation",
            }

        rep = evaluate_binary_predictions(
            raw_y[mask].astype(np.int8),
            np.clip(risk_scores[mask], 0.0, 1.0),
            threshold=0.5,
        )
        return {
            "evaluated": True,
            "evaluation_type": "heuristic_relative_risk_index_vs_observed_label_NOT_trained_ML_or_calibrated_probability",
            "evaluation_subset": subset_label,
            "rows_evaluated": int(np.sum(mask)),
            "total_dataset_rows": int(len(df)),
            "target_label_confirmed": bool(task_report.get("target_label_confirmed", False)),
            "score_warning": "Heuristic relative risk index [0..1] is NOT a calibrated probability or trained ML prediction.",
            "report": rep,
        }

    def stage_10_export(
        self,
        report: Dict[str, Any],
        output_dir: Path,
        *,
        basename: str = "fireline_intelligence_report",
    ) -> Tuple[Path, Path]:
        return export_reports(report, Path(output_dir), basename=basename)

    def run(
        self,
        input_path: Path,
        *,
        data_source: str = "official",
        schema_mapping_path: Optional[Path] = None,
        output_dir: Optional[Path] = None,
        basename: str = "fireline_intelligence_report",
        available_teams: Optional[int] = None,
        allow_ml_training: bool = False,
        probe_sklearn: bool = False,
        seed: int = 42,
        sim_steps: int = 12,
        top_n: int = 10,
    ) -> Dict[str, Any]:
        """Run all 10 stages end-to-end and optionally export JSON + Markdown reports."""
        if available_teams is not None and (isinstance(available_teams, bool) or int(available_teams) < 0):
            raise ValueError(f"available_teams must be a non-negative integer, got {available_teams}")

        ingested = self.stage_1_ingest(input_path)
        working_df = ingested.df
        explicit_mapping: Optional[DatasetSchemaMapping] = None
        mapping_report: Optional[Dict[str, Any]] = None
        if schema_mapping_path is not None:
            explicit_mapping = load_schema_mapping(Path(schema_mapping_path))
            working_df, mapping_report = apply_schema_mapping(
                ingested.df,
                explicit_mapping,
                target_column="next_step_ignited" if "next_step_ignited" in explicit_mapping.column_mapping else None,
            )

        schema_report = self.stage_3_infer_schema(working_df, explicit_mapping=explicit_mapping)
        if mapping_report is not None:
            schema_report["schema_mapping_applied"] = mapping_report

        inferred_map = schema_report.get("inferred_mappings", {})
        hc_map = schema_report.get("high_confidence_mapping", {})
        prof_target = hc_map.get("fire_occurrence") or (
            inferred_map["fire_occurrence"]["source_column"]
            if "fire_occurrence" in inferred_map
            else None
        )
        prof_scenario = hc_map.get("scenario_id") or (
            inferred_map["scenario_id"]["source_column"]
            if "scenario_id" in inferred_map
            else None
        )
        working_ingested = IngestedDataset(
            df=working_df,
            summary=ingested.summary,
            file_path=ingested.file_path,
            file_type=ingested.file_type,
        )
        profile = self.stage_2_profile(
            working_ingested,
            data_source=data_source,
            target_column=prof_target,
            scenario_column=prof_scenario,
            schema_mapping_report=mapping_report,
        )
        validation_report = self.stage_4_validate(working_df, schema_report)
        task_report = self.stage_5_identify_tasks(
            working_df, schema_report, profile, validation_report
        )
        method_report = self.stage_6_select_method(
            working_df,
            task_report,
            validation_report,
            allow_ml_training=allow_ml_training,
            probe_sklearn=probe_sklearn,
        )
        risk_scores, findings = self.stage_7_analyze_or_simulate(
            working_df,
            schema_report,
            validation_report,
            seed=seed,
            sim_steps=sim_steps,
        )
        decisions = self.stage_8_decide(
            working_df,
            schema_report,
            task_report,
            risk_scores,
            findings,
            top_n=top_n,
            available_teams=available_teams,
        )
        evaluation = self.stage_9_evaluate(working_df, task_report, risk_scores, schema_report=schema_report)

        limitations = list(decisions.get("limitations_and_uncertainty", []))
        if data_source == "synthetic":
            limitations.append(
                "Synthetic dataset input: results are NOT validated against real-world wildfires."
            )
        limitations.append(
            "Observed correlations and heuristic risk indices do NOT establish causal relationships."
        )
        if not method_report["ml_training_executed"]:
            limitations.append(
                "No supervised ML model was trained during this run; ML metrics are NOT reported."
            )

        report: Dict[str, Any] = {
            "report_metadata": {
                "platform": "FIRELINE AI",
                "data_source": data_source,
                "seed": seed,
            },
            "dataset_summary": ingested.summary,
            "data_quality_findings": {
                "total_missing_cells": ingested.summary["missing_values"]["total_missing_cells"],
                "columns_with_missing": ingested.summary["missing_values"]["columns_with_missing"],
                "duplicate_records": ingested.summary["duplicate_records"],
                "coordinate_issues": validation_report["coordinate_issues"],
                "warnings": validation_report["warnings"],
                "grid_simulation_ready": validation_report["grid_simulation_ready"],
                "validated_grid_shape": validation_report.get("validated_grid_shape"),
            },
            "profile_summary": {
                "shape": profile["shape"],
                "class_distribution": profile.get("class_distribution"),
                "frontier_class_distribution": profile.get("frontier_class_distribution"),
                "scenario_distribution": profile.get("scenario_distribution"),
            },
            "detected_feature_mappings": schema_report,
            "identified_task": task_report,
            "model_or_method_selected": method_report,
            "analytical_findings": findings,
            "decisions": decisions,
            "evaluation_metrics": evaluation,
            "limitations_and_uncertainty": limitations,
        }

        if output_dir is not None:
            json_path, md_path = self.stage_10_export(report, output_dir, basename=basename)
            report["exported_files"] = {
                "json_report": str(json_path),
                "markdown_report": str(md_path),
            }

        return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="FIRELINE AI 10-stage autonomous wildfire intelligence orchestrator."
    )
    parser.add_argument("--input", type=Path, required=True, help="CSV, JSON, JSONL, or Excel path")
    parser.add_argument(
        "--data-source",
        choices=("synthetic", "official"),
        default="official",
    )
    parser.add_argument(
        "--schema-mapping",
        type=Path,
        default=None,
        help="Optional JSON schema mapping file (from backend/data/schema_mapping.py)",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("reports/intelligence"))
    parser.add_argument("--basename", type=str, default="fireline_intelligence_report")
    parser.add_argument("--available-teams", type=int, default=None)
    parser.add_argument("--sim-steps", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--probe-sklearn",
        action="store_true",
        help="Safely test whether sklearn can load without bypassing OS policies",
    )
    args = parser.parse_args()

    orch = AutonomousIntelligenceOrchestrator()
    report = orch.run(
        args.input,
        data_source=args.data_source,
        schema_mapping_path=args.schema_mapping,
        output_dir=args.output_dir,
        basename=args.basename,
        available_teams=args.available_teams,
        allow_ml_training=False,
        probe_sklearn=args.probe_sklearn,
        seed=args.seed,
        sim_steps=args.sim_steps,
    )
    print(
        json.dumps(
            {
                "primary_task": report["identified_task"]["primary_task"],
                "selected_method": report["model_or_method_selected"]["selected_method"],
                "ml_training_executed": report["model_or_method_selected"]["ml_training_executed"],
                "grid_simulation_ready": report["data_quality_findings"]["grid_simulation_ready"],
                "exported_files": report.get("exported_files"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
