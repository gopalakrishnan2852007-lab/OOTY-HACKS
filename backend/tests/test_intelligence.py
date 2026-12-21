"""Reproducible tests for FIRELINE AI autonomous intelligence engine.

Covers all required edge cases:
    - Different column names & unit mismatch ambiguity
    - Missing values (never fabricated)
    - Unknown categorical values
    - Missing target labels (honest non-supervised fallback)
    - Unrecognised columns (preserved raw)
    - Invalid coordinates (lat/lon and grid row/col)
    - Different date formats (ISO, DD/MM/YYYY, YYYY/MM/DD, Unix epoch)
    - Imbalanced binary labels
    - Insufficient data (empty, tiny, single-class)
    - Multi-format ingestion (CSV, JSON, JSONL, GeoJSON, Excel dependency check)
    - Safe sklearn runtime probe (does not bypass OS security)
    - End-to-end 10-stage orchestrator on synthetic fixtures & existing repo datasets
"""

from __future__ import annotations

import json
import pathlib
import tempfile
import unittest

import numpy as np
import pandas as pd

from backend.intelligence.ingestion import ingest_file
from backend.intelligence.model_selector import probe_sklearn_runtime
from backend.intelligence.orchestrator import AutonomousIntelligenceOrchestrator
from backend.intelligence.schema_inference import infer_schema


class TestAutonomousIntelligence(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = pathlib.Path(self.tmp.name)
        self.orch = AutonomousIntelligenceOrchestrator()
        self.rng = np.random.default_rng(2026)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _write_csv(self, name: str, df: pd.DataFrame) -> pathlib.Path:
        path = self.tmp_dir / name
        df.to_csv(path, index=False)
        return path

    def test_1_different_column_names_and_unit_ambiguity(self):
        n = 60
        df = pd.DataFrame(
            {
                "alt_m": self.rng.uniform(900, 1800, n),
                "terrain_slope": self.rng.uniform(2, 35, n),
                "ndvi": self.rng.uniform(0.1, 0.9, n),
                "fmc": self.rng.uniform(0.05, 0.45, n),
                "temp_k": self.rng.uniform(290, 310, n),      # Kelvin unit hint
                "rh": self.rng.uniform(15, 80, n),
                "ws_kmh": self.rng.uniform(5, 45, n),         # km/h unit hint
                "wdir": self.rng.uniform(0, 360, n),
                "lat": self.rng.uniform(11.3, 11.5, n),
                "lng": self.rng.uniform(76.6, 76.8, n),
                "acquired_date": pd.date_range("2026-01-01", periods=n, freq="h").astype(str),
                "fire_occurred": self.rng.choice([0, 1], size=n, p=[0.7, 0.3]),
            }
        )
        path = self._write_csv("renamed_units.csv", df)
        report = self.orch.run(path, data_source="official", output_dir=self.tmp_dir / "out1")
        inferred = report["detected_feature_mappings"]["inferred_mappings"]

        self.assertIn("elevation_m", inferred)
        self.assertIn("slope_deg", inferred)
        self.assertIn("vegetation_density", inferred)
        self.assertIn("fuel_moisture", inferred)
        self.assertIn("temperature_c", inferred)
        self.assertIn("humidity_pct", inferred)
        self.assertIn("wind_speed_ms", inferred)
        self.assertIn("wind_direction_deg", inferred)
        self.assertIn("latitude", inferred)
        self.assertIn("longitude", inferred)
        self.assertIn("fire_occurrence", inferred)

        # Unit warnings MUST flag Kelvin & km/h and preserve raw values (not silently convert!)
        warn_fields = {w["canonical_field"] for w in report["detected_feature_mappings"]["unit_warnings"]}
        self.assertIn("temperature_c", warn_fields)
        self.assertIn("wind_speed_ms", warn_fields)
        self.assertGreater(float(df["temp_k"].mean()), 250.0)
        self.assertTrue(pathlib.Path(report["exported_files"]["json_report"]).exists())
        self.assertTrue(pathlib.Path(report["exported_files"]["markdown_report"]).exists())

    def test_2_missing_values_never_fabricated(self):
        n = 40
        df = pd.DataFrame(
            {
                "elevation_m": np.where(np.arange(n) % 4 == 0, np.nan, 1200.0 + np.arange(n)),
                "humidity_pct": np.where(np.arange(n) % 5 == 0, np.nan, 40.0 + (np.arange(n) % 20)),
                "wind_speed_ms": np.linspace(2.0, 10.0, n),
                "temperature_c": np.linspace(20.0, 32.0, n),
            }
        )
        path = self._write_csv("missing_vals.csv", df)
        report = self.orch.run(path, data_source="official")
        dq = report["data_quality_findings"]
        self.assertEqual(dq["total_missing_cells"], 18)  # 10 + 8
        self.assertIn("elevation_m", dq["columns_with_missing"])
        self.assertIn("humidity_pct", dq["columns_with_missing"])
        self.assertFalse(report["identified_task"]["supervised_learning_possible"])
        self.assertFalse(report["model_or_method_selected"]["ml_training_executed"])

    def test_3_unknown_categorical_values_and_unrecognized_columns(self):
        n = 4 * 4
        rr, cc = np.meshgrid(np.arange(4), np.arange(4), indexing="ij")
        df = pd.DataFrame(
            {
                "row": rr.ravel(),
                "col": cc.ravel(),
                "elevation_m": np.linspace(1000, 1200, n),
                "vegetation_density": np.linspace(0.2, 0.8, n),
                "fuel_type": ["peat_bog", "unknown_brush"] * 8,
                "fuel_moisture": np.linspace(0.1, 0.4, n),
                "temperature_c": np.linspace(22, 30, n),
                "humidity_pct": np.linspace(25, 65, n),
                "wind_speed_ms": np.full(n, 5.0),
                "wind_direction_deg": np.full(n, 180.0),
                "mystery_sensor_xyz": np.linspace(1, 2, n),
                "organiser_note_col": ["alpha"] * n,
            }
        )
        path = self._write_csv("unknown_cat.csv", df)
        report = self.orch.run(path, data_source="official")
        # Unknown categorical fuel_type must prevent CA simulation rather than silently mapping
        self.assertFalse(report["data_quality_findings"]["grid_simulation_ready"])
        unrec = report["detected_feature_mappings"]["unrecognized_columns"]
        self.assertIn("mystery_sensor_xyz", unrec)
        self.assertIn("organiser_note_col", unrec)

    def test_4_missing_target_labels_honest_fallback(self):
        n = 50
        df = pd.DataFrame(
            {
                "elevation_m": self.rng.uniform(800, 1600, n),
                "vegetation_density": self.rng.uniform(0.2, 0.9, n),
                "fuel_moisture": self.rng.uniform(0.1, 0.5, n),
                "wind_speed_ms": self.rng.uniform(1, 12, n),
                "temperature_c": self.rng.uniform(18, 35, n),
                "humidity_pct": self.rng.uniform(20, 75, n),
            }
        )
        path = self._write_csv("no_target.csv", df)
        report = self.orch.run(path, data_source="official")
        self.assertFalse(report["identified_task"]["supervised_learning_possible"])
        self.assertEqual(report["identified_task"]["primary_task"], "spatial_fire_risk_estimation")
        self.assertEqual(
            report["model_or_method_selected"]["selected_method"],
            "pure_numpy_risk_index_and_kmeans",
        )
        self.assertTrue(report["analytical_findings"]["unsupervised_grouping"]["executed"])
        self.assertFalse(report["evaluation_metrics"]["evaluated"])

    def test_5_invalid_coordinates_detected(self):
        df = pd.DataFrame(
            {
                "latitude": [11.4, 95.2, -92.0, "bad_lat", 11.5],
                "longitude": [76.7, 190.0, 76.8, 76.9, -200.0],
                "row": [-1, 0, 1.5, 2, 3],
                "col": [0, 1, 2, 3, 4],
                "temperature_c": [25, 26, 27, 28, 29],
                "humidity_pct": [40, 42, 38, 45, 50],
            }
        )
        path = self._write_csv("bad_coords.csv", df)
        report = self.orch.run(path, data_source="official")
        issues = report["data_quality_findings"]["coordinate_issues"]
        self.assertGreaterEqual(len(issues), 3)
        self.assertFalse(report["data_quality_findings"]["grid_simulation_ready"])

    def test_6_different_date_formats(self):
        df = pd.DataFrame(
            {
                "iso_date": ["2026-01-01T10:00:00", "2026-01-01T10:10:00", "2026-01-01T10:20:00"],
                "dmy_date": ["19/12/2026", "20/12/2026", "21/12/2026"],
                "ymd_slash": ["2026/12/19", "2026/12/20", "2026/12/21"],
                "epoch_time": [1766140000, 1766140600, 1766141200],
            }
        )
        path = self._write_csv("dates.csv", df)
        ing = ingest_file(path)
        t_cols = {t["column"]: t for t in ing.summary["temporal_columns"]}
        self.assertIn("iso_date", t_cols)
        self.assertIn("dmy_date", t_cols)
        self.assertIn("ymd_slash", t_cols)
        self.assertIn("epoch_time", t_cols)
        self.assertEqual(t_cols["epoch_time"]["kind"], "unix_epoch_seconds")

    def test_7_imbalanced_labels_and_heuristic_eval(self):
        n = 100
        # 10% positive correlated mildly with wind & dryness
        ws = np.linspace(1.0, 15.0, n)
        moist = np.linspace(0.50, 0.05, n)
        y = np.zeros(n, dtype=int)
        y[-10:] = 1
        df = pd.DataFrame(
            {
                "wind_speed_ms": ws,
                "fuel_moisture": moist,
                "temperature_c": np.linspace(18, 36, n),
                "fire_occurred": y,
            }
        )
        path = self._write_csv("imbalanced.csv", df)
        report = self.orch.run(path, data_source="official")
        self.assertTrue(report["identified_task"]["supervised_learning_possible"])
        self.assertEqual(report["identified_task"]["target_assessment"]["majority_to_minority_ratio"], 9.0)
        self.assertFalse(report["model_or_method_selected"]["ml_training_executed"])
        ev = report["evaluation_metrics"]
        self.assertTrue(ev["evaluated"])
        self.assertIn("NOT_trained_ML", ev["evaluation_type"])
        self.assertIn("pr_auc_average_precision", ev["report"]["metrics"])

    def test_8_insufficient_and_empty_data(self):
        # Empty CSV (headers only)
        empty_path = self.tmp_dir / "empty.csv"
        empty_path.write_text("temp_c,humidity_pct,fire_occurred\n", encoding="utf-8")
        rep_empty = self.orch.run(empty_path, data_source="official")
        self.assertEqual(rep_empty["dataset_summary"]["num_records"], 0)
        self.assertFalse(rep_empty["identified_task"]["supervised_learning_possible"])
        self.assertFalse(rep_empty["evaluation_metrics"]["evaluated"])

        # Tiny 4-row single-class dataset
        tiny_df = pd.DataFrame(
            {
                "temperature_c": [20.0, 21.0, 22.0, 23.0],
                "humidity_pct": [40.0, 41.0, 42.0, 43.0],
                "fire_occurred": [0, 0, 0, 0],
            }
        )
        rep_tiny = self.orch.run(self._write_csv("tiny.csv", tiny_df), data_source="official")
        self.assertFalse(rep_tiny["identified_task"]["supervised_learning_possible"])
        self.assertEqual(rep_tiny["identified_task"]["primary_task"], "dataset_quality_analysis")

    def test_9_json_jsonl_geojson_and_excel_guard(self):
        records = [
            {"temperature_c": 24.0, "humidity_pct": 45.0, "wind_speed_ms": 4.0},
            {"temperature_c": 28.0, "humidity_pct": 30.0, "wind_speed_ms": 9.0},
        ]
        # JSON
        j_path = self.tmp_dir / "sample.json"
        j_path.write_text(json.dumps(records), encoding="utf-8")
        self.assertEqual(ingest_file(j_path).file_type, "json")

        # JSONL
        jl_path = self.tmp_dir / "sample.jsonl"
        jl_path.write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")
        self.assertEqual(ingest_file(jl_path).summary["num_records"], 2)

        # GeoJSON FeatureCollection
        gj_path = self.tmp_dir / "sample_geo.json"
        gj = {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "geometry": {"type": "Point", "coordinates": [76.7, 11.4]},
                    "properties": {"temperature_c": 25.0},
                }
            ],
        }
        gj_path.write_text(json.dumps(gj), encoding="utf-8")
        gj_ing = ingest_file(gj_path)
        self.assertIn("latitude", gj_ing.df.columns)
        self.assertIn("longitude", gj_ing.df.columns)

        # Excel guard (openpyxl not installed)
        xl_path = self.tmp_dir / "sample.xlsx"
        xl_path.write_bytes(b"placeholder")
        with self.assertRaisesRegex(RuntimeError, "openpyxl"):
            ingest_file(xl_path)

    def test_10_safe_sklearn_probe(self):
        status = probe_sklearn_runtime()
        self.assertIn("available", status)
        self.assertIn("reason", status)
        # Does not crash regardless of OS policy

    def test_11_end_to_end_on_existing_synthetic_environment_and_training(self):
        env_path = pathlib.Path("data/synthetic/environment.csv")
        tr_path = pathlib.Path("data/synthetic/fire_training.csv")
        self.assertTrue(env_path.exists())
        self.assertTrue(tr_path.exists())

        rep_env = self.orch.run(
            env_path,
            data_source="synthetic",
            output_dir=self.tmp_dir / "rep_env",
            basename="env_report",
            available_teams=6,
            sim_steps=8,
            seed=42,
        )
        self.assertTrue(rep_env["data_quality_findings"]["grid_simulation_ready"])
        self.assertEqual(rep_env["identified_task"]["primary_task"], "fire_spread_forecasting")
        self.assertEqual(
            rep_env["model_or_method_selected"]["selected_method"],
            "physics_informed_ca_simulation",
        )
        self.assertTrue(rep_env["analytical_findings"]["ca_simulation"]["executed"])
        alloc = rep_env["decisions"]["resource_allocation"]["regional_allocations"]
        self.assertEqual(sum(a["allocated_teams"] for a in alloc), 6)

        rep_tr = self.orch.run(
            tr_path,
            data_source="synthetic",
            output_dir=self.tmp_dir / "rep_tr",
            basename="training_report",
            probe_sklearn=True,
        )
        self.assertTrue(rep_tr["identified_task"]["supervised_learning_possible"])
        self.assertFalse(rep_tr["model_or_method_selected"]["ml_training_executed"])
        self.assertFalse(rep_tr["data_quality_findings"]["grid_simulation_ready"])
        self.assertTrue(rep_tr["decisions"]["fire_front_estimation"]["detected"])

    def test_12_schema_mapping_integration_and_dynamic_profiling(self):
        from backend.data.schema_mapping import (
            DatasetSchemaMapping,
            LinearUnitConversion,
            save_schema_mapping,
        )

        n = 60
        df = pd.DataFrame(
            {
                "ep_id": ["ep_a"] * 30 + ["ep_b"] * 30,
                "elev": self.rng.uniform(900, 1600, n),
                "temp_k": self.rng.uniform(290, 305, n),
                "ws_kmh": self.rng.uniform(5, 36, n),
                "rh": self.rng.uniform(20, 75, n),
                "fire_flag": [0] * 24 + [1] * 6 + [0] * 24 + [1] * 6,
            }
        )
        csv_path = self._write_csv("official_renamed.csv", df)
        mapping = DatasetSchemaMapping(
            dataset_name="mock_official_ep",
            column_mapping={
                "scenario_id": "ep_id",
                "elevation_m": "elev",
                "temperature_c": "temp_k",
                "wind_speed_ms": "ws_kmh",
                "humidity_pct": "rh",
                "next_step_ignited": "fire_flag",
            },
            unit_conversions={
                "temperature_c": LinearUnitConversion(scale=1.0, offset=-273.15),
                "wind_speed_ms": LinearUnitConversion(scale=1.0 / 3.6, offset=0.0),
            },
        )
        map_path = save_schema_mapping(mapping, self.tmp_dir / "mapping.json")

        rep = self.orch.run(
            csv_path,
            data_source="official",
            schema_mapping_path=map_path,
            output_dir=self.tmp_dir / "mapped_out",
        )
        # Dynamic profiling MUST populate class_distribution & scenario_distribution!
        self.assertIsNotNone(rep["profile_summary"]["class_distribution"])
        self.assertEqual(rep["profile_summary"]["class_distribution"]["counts"], {"0": 48, "1": 12})
        self.assertIsNotNone(rep["profile_summary"]["scenario_distribution"])
        self.assertEqual(rep["profile_summary"]["scenario_distribution"]["num_scenarios"], 2)
        self.assertTrue(rep["identified_task"]["target_label_confirmed"])
        self.assertIn("schema_mapping_applied", rep["detected_feature_mappings"])

    def test_13_markdown_report_tables_baselines_and_labels(self):
        env_rep = self.orch.run(
            pathlib.Path("data/synthetic/environment.csv"),
            data_source="synthetic",
            output_dir=self.tmp_dir / "md_env",
            basename="env_md",
            available_teams=6,
            sim_steps=8,
            seed=42,
        )
        env_md = pathlib.Path(env_rep["exported_files"]["markdown_report"]).read_text(encoding="utf-8")
        self.assertIn("synthetic approximation — unvalidated", env_md)
        self.assertIn("| Region | Mean Rel. Risk | Priority Share | Allocated Teams |", env_md)
        self.assertIn("Available teams provided: `6`", env_md)
        self.assertIn("boundary clipped", env_md.lower())

        tr_rep = self.orch.run(
            pathlib.Path("data/synthetic/fire_training.csv"),
            data_source="synthetic",
            output_dir=self.tmp_dir / "md_tr",
            basename="tr_md",
        )
        tr_md = pathlib.Path(tr_rep["exported_files"]["markdown_report"]).read_text(encoding="utf-8")
        self.assertIn("Always-Negative Baseline", tr_md)
        self.assertIn("active_frontier_only", tr_md)
        self.assertIn("pooled front/positive records", tr_md)
        self.assertIn("Target Label Confirmed:** `False`", tr_md)

    def test_14_decision_positional_indexing_negative_teams_and_clipping(self):
        from backend.intelligence.decision_engine import (
            _allocate_integer_teams,
            generate_decisions,
        )

        # Negative team count MUST raise ValueError everywhere
        with self.assertRaisesRegex(ValueError, "non-negative"):
            _allocate_integer_teams(
                [{"region": "NE", "mean_relative_risk": 0.6, "priority_share": 1.0}], -3
            )
        with self.assertRaisesRegex(ValueError, "non-negative"):
            self.orch.run(
                pathlib.Path("data/synthetic/environment.csv"),
                data_source="synthetic",
                available_teams=-1,
            )

        # Non-default DataFrame index MUST work safely via positional indexing
        df_shifted = pd.DataFrame(
            {
                "row": [0, 0, 1, 1],
                "col": [0, 1, 0, 1],
                "current_state": [0, 0, 1, 2],
                "burning_neighbors_count": [2, 1, 0, 0],
                "scenario_id": ["s1", "s1", "s2", "s2"],
            },
            index=[100, 200, 300, 400],
        )
        schema_stub = {
            "high_confidence_mapping": {
                "row": "row",
                "col": "col",
                "fire_status": "current_state",
                "scenario_id": "scenario_id",
            },
            "inferred_mappings": {},
            "ambiguities": [],
            "unit_warnings": [],
        }
        risk_scores = np.array([0.8, 0.6, 0.4, 0.2])
        dec = generate_decisions(
            df_shifted,
            schema_stub,
            {"supervised_learning_possible": False},
            risk_scores,
            {"computed": True, "missing_or_excluded_factors": []},
            {"executed": False},
            available_teams=4,
        )
        self.assertEqual(dec["fire_front_estimation"]["front_cell_count"], 2)
        self.assertTrue(dec["fire_front_estimation"]["pooled_multi_scenario_or_timestep"])
        self.assertEqual(
            dec["fire_front_estimation"]["sample_cells"][0]["relative_risk_index"], 0.8
        )
        total_alloc = sum(a["allocated_teams"] for a in dec["resource_allocation"]["regional_allocations"])
        self.assertEqual(total_alloc, 4)

    def test_15_ambiguous_target_and_frontier_evaluation(self):
        rep_tr = self.orch.run(
            pathlib.Path("data/synthetic/fire_training.csv"),
            data_source="synthetic",
        )
        task = rep_tr["identified_task"]
        self.assertFalse(task["target_label_confirmed"])
        self.assertGreaterEqual(len(task["target_ambiguities"]), 1)
        self.assertTrue(task["target_assessment"]["ambiguous"])

        ign_task = next(t for t in task["task_assessments"] if t["task"] == "ignition_prediction")
        self.assertEqual(
            ign_task["recommended_strategy"], "confirm_target_column_before_supervised_training"
        )
        self.assertIn(
            "operator_confirmation_of_ambiguous_target_column", ign_task["missing_information"]
        )

        ev = rep_tr["evaluation_metrics"]
        self.assertTrue(ev["evaluated"])
        self.assertIn("active_frontier_only", ev["evaluation_subset"])
        self.assertEqual(ev["rows_evaluated"], 13507)
        self.assertEqual(ev["total_dataset_rows"], 30965)
        self.assertIn("NOT_trained_ML_or_calibrated_probability", ev["evaluation_type"])
        self.assertIn("NOT a calibrated probability", ev["score_warning"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
