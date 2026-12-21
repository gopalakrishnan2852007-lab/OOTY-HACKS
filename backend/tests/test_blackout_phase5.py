"""Dedicated unit & artifact verification tests for BLACKOUT Phase 5 blind evaluation."""

import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from backend.blackout.blind_evaluator import DEFAULT_BLIND_OUTPUT_DIR
from backend.blackout.containment_optimizer import (
    CONTAINMENT_STRATEGIES,
    allocate_units_for_checkpoint,
    load_blackout_units,
)
from backend.blackout.forecast_engine import FORECAST_OUTPUT_COLUMNS, ProbabilisticForecastEngine
from backend.blackout.schemas import (
    BLIND_SCENARIOS,
    CALIBRATION_SCENARIO,
    CHECKPOINT_STEPS,
    GRID_COLS,
    GRID_ROWS,
    load_blackout_table,
    load_calibration_truth_only,
)
from backend.blackout.temporal_processor import TemporalObservationProcessor
from backend.blackout.terrain_adapter import build_cleaned_terrain_grid


class TestBlackoutPhase5(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.out_dir = DEFAULT_BLIND_OUTPUT_DIR
        cls.terrain = build_cleaned_terrain_grid(load_blackout_table("core_reference/terrain.csv"))
        cls.cal_truth = load_calibration_truth_only()
        cls.units = load_blackout_units()

    def test_1_blind_data_isolation(self) -> None:
        self.assertEqual(set(self.cal_truth["scenario_id"].astype(str).unique()), {CALIBRATION_SCENARIO})
        for b_scen in BLIND_SCENARIOS:
            c_path = self.out_dir / f"{b_scen}_containment.json"
            payload = json.loads(c_path.read_text(encoding="utf-8"))
            self.assertFalse(payload["actual_outcome_available"])
            for ckpt_data in payload["per_checkpoint"].values():
                for s_data in ckpt_data["strategies"].values():
                    self.assertIsNone(s_data["actual_outcome"])

    def test_2_checkpoint_causality_on_blind_packets(self) -> None:
        proc = TemporalObservationProcessor(
            load_blackout_table("thermal_packets.csv"),
            load_blackout_table("weather_packets.csv"),
        )
        for b_scen in BLIND_SCENARIOS:
            for T in CHECKPOINT_STEPS:
                snap = proc.get_snapshot(b_scen, T)
                snap.assert_zero_leakage()
                if not snap.thermal_packets.empty:
                    self.assertLessEqual(int(snap.thermal_packets["available_step"].max()), T)
                if not snap.weather_packets.empty:
                    self.assertLessEqual(int(snap.weather_packets["available_step"].max()), T)

    def test_3_and_4_output_completeness_and_forecast_invariants(self) -> None:
        expected_files = (
            "BLIND01_forecasts.csv",
            "BLIND02_forecasts.csv",
            "BLIND01_containment.json",
            "BLIND02_containment.json",
            "blind_validation_report.json",
            "blind_run_manifest.json",
        )
        for fname in expected_files:
            self.assertTrue((self.out_dir / fname).exists(), f"Missing artifact: {fname}")

        nb_flat = self.terrain.non_burnable_mask.ravel()
        for b_scen in BLIND_SCENARIOS:
            df = pd.read_csv(self.out_dir / f"{b_scen}_forecasts.csv")
            self.assertEqual(len(df), len(CHECKPOINT_STEPS) * GRID_ROWS * GRID_COLS)
            self.assertEqual(tuple(df.columns), FORECAST_OUTPUT_COLUMNS)
            for T in CHECKPOINT_STEPS:
                sub = df[df["checkpoint_step"] == T]
                self.assertEqual(len(sub), GRID_ROWS * GRID_COLS)
                self.assertFalse(sub.duplicated(subset=["row", "col"]).any())
                p30 = sub["p_new_affected_30m"].to_numpy(dtype=np.float64)
                p60 = sub["p_new_affected_60m"].to_numpy(dtype=np.float64)
                paff = sub["p_affected_now"].to_numpy(dtype=np.float64)
                self.assertTrue(np.all(p60 + 1e-9 >= p30))
                self.assertTrue(np.all(p30[nb_flat] == 0.0))
                self.assertTrue(np.all(p60[nb_flat] == 0.0))
                def_aff = paff >= 1.0 - 1e-9
                self.assertTrue(np.all(p30[def_aff] == 0.0))
                self.assertTrue(np.all(p60[def_aff] == 0.0))

    def test_5_resource_constraints_in_blind_containment(self) -> None:
        self.assertEqual(len(self.units), 6)
        for b_scen in BLIND_SCENARIOS:
            payload = json.loads((self.out_dir / f"{b_scen}_containment.json").read_text(encoding="utf-8"))
            self.assertEqual(payload["units_count"], 6)
            for ckpt_data in payload["per_checkpoint"].values():
                for strat in CONTAINMENT_STRATEGIES:
                    s_data = ckpt_data["strategies"][strat]
                    self.assertEqual(s_data["cooldown_violations"], 0)
                    self.assertEqual(s_data["allocation_conflicts"], 0)
                    allocs = s_data["allocations"]
                    self.assertEqual(len(allocs), 6)
                    targets = [
                        (a["target_row"], a["target_col"])
                        for a in allocs
                        if a["target_row"] is not None
                    ]
                    self.assertEqual(len(targets), len(set(targets)))
                    for r_t, c_t in targets:
                        self.assertTrue(self.terrain.burnable_mask[r_t, c_t])

    def test_6_and_7_deterministic_reproducibility_and_offline_execution(self) -> None:
        manifest = json.loads((self.out_dir / "blind_run_manifest.json").read_text(encoding="utf-8"))
        val_rep = json.loads((self.out_dir / "blind_validation_report.json").read_text(encoding="utf-8"))
        self.assertTrue(val_rep["offline_execution"])
        self.assertTrue(val_rep["blind_isolation_verified"])
        self.assertIn("archive_sha256", manifest)
        self.assertEqual(len(manifest["output_files_sha256"]), 5)

        proc = TemporalObservationProcessor(
            load_blackout_table("thermal_packets.csv"),
            load_blackout_table("weather_packets.csv"),
        )
        eng = ProbabilisticForecastEngine(proc, self.terrain)
        f1 = eng.forecast_checkpoint("BLIND01", 18, model_id="physics_spread")
        f2 = eng.forecast_checkpoint("BLIND01", 18, model_id="physics_spread")
        np.testing.assert_array_equal(f1.p_new_affected_30m, f2.p_new_affected_30m)
        np.testing.assert_array_equal(f1.p_new_affected_60m, f2.p_new_affected_60m)
        p1 = allocate_units_for_checkpoint(
            strategy="uncertainty_aware",
            units=[u.copy() for u in self.units],
            recon=f1.reconstructed_state,
            forecast=f1,
            terrain=self.terrain,
            weather_now=f1.weather_field,
        )
        p2 = allocate_units_for_checkpoint(
            strategy="uncertainty_aware",
            units=[u.copy() for u in self.units],
            recon=f2.reconstructed_state,
            forecast=f2,
            terrain=self.terrain,
            weather_now=f2.weather_field,
        )
        self.assertEqual(
            [(d.target_row, d.target_col, d.utility) for d in p1.decisions],
            [(d.target_row, d.target_col, d.utility) for d in p2.decisions],
        )


if __name__ == "__main__":
    unittest.main()
