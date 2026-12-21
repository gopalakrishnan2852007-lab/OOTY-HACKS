"""Dedicated tests for BLACKOUT Phase 6 unified offline CLI pipeline."""

import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

from backend.blackout.cli import main as cli_main
from backend.blackout.forecast_engine import FORECAST_OUTPUT_COLUMNS
from backend.blackout.schemas import (
    CHECKPOINT_STEPS,
    GRID_COLS,
    GRID_ROWS,
    SCENARIO_IDS,
    row_col_to_cell_id,
)


def _build_synthetic_archive_tables() -> Dict[str, pd.DataFrame]:
    terrain_rows = []
    for r in range(GRID_ROWS):
        for c in range(GRID_COLS):
            lc = "rock" if (r < 2 and c < 2) else "shrub"
            terrain_rows.append(
                {
                    "cell_id": row_col_to_cell_id(r, c),
                    "row": r,
                    "col": c,
                    "x_m": float(c * 100.0),
                    "y_m": float(r * 100.0),
                    "elevation": 100.0 + r * 0.5,
                    "elevation_unit": "m",
                    "slope_deg": 10.0,
                    "aspect_deg": 90.0,
                    "land_cover": lc,
                    "fuel_density": np.nan if lc == "rock" else 0.75,
                    "fuel_moisture": np.nan if lc == "rock" else 0.25,
                }
            )
    terrain_df = pd.DataFrame(terrain_rows)

    catalog_df = pd.DataFrame(
        [
            {"scenario_id": "CAL01", "split": "calibration", "initial_step": 0, "last_truth_step": 72, "initial_ignition_cell": "C2015"},
            {"scenario_id": "BLIND01", "split": "blind", "initial_step": 0, "last_truth_step": 72, "initial_ignition_cell": "C2015"},
            {"scenario_id": "BLIND02", "split": "blind", "initial_step": 0, "last_truth_step": 72, "initial_ignition_cell": "C2015"},
        ]
    )

    ckpt_rows = []
    for sc in SCENARIO_IDS:
        for T in CHECKPOINT_STEPS:
            ckpt_rows.append(
                {
                    "scenario_id": sc,
                    "cutoff_step": T,
                    "cutoff_minute": T * 10,
                    "forecast_horizon_steps_1": 3,
                    "forecast_horizon_steps_2": 6,
                }
            )
    ckpt_df = pd.DataFrame(ckpt_rows)

    cal_truth_rows = []
    for T in CHECKPOINT_STEPS:
        for idx in range(GRID_ROWS * GRID_COLS):
            r, c = idx // GRID_COLS, idx % GRID_COLS
            cid = row_col_to_cell_id(r, c)
            burnable = 0 if (r < 2 and c < 2) else 1
            aff = 1 if (burnable and 30 <= r <= 32 and 30 <= c <= 32) else 0
            new3 = 1 if (burnable and not aff and r == 33 and 30 <= c <= 33) else 0
            new6 = 1 if (burnable and not aff and (new3 or (r == 34 and 30 <= c <= 33))) else 0
            cal_truth_rows.append(
                {
                    "scenario_id": "CAL01",
                    "cutoff_step": T,
                    "cell_id": cid,
                    "burning_now": aff,
                    "affected_now": aff,
                    "new_affected_3": new3,
                    "new_affected_6": new6,
                    "burnable": burnable,
                }
            )
    cal_truth_df = pd.DataFrame(cal_truth_rows)

    th_rows = []
    wx_rows = []
    pid = 0
    for sc in SCENARIO_IDS:
        for T in CHECKPOINT_STEPS:
            th_rows.append(
                {
                    "packet_id": f"TH_{pid}",
                    "scenario_id": sc,
                    "source_id": "SAT_A",
                    "cell_id": "C2015",
                    "event_step": T,
                    "available_step": T,
                    "thermal_value": 0.90,
                    "thermal_unit": "fraction",
                    "quality_hint": 0.9,
                }
            )
            pid += 1
            th_rows.append(
                {
                    "packet_id": f"TH_{pid}",
                    "scenario_id": sc,
                    "source_id": "DRONE_A",
                    "cell_id": row_col_to_cell_id(50, 50),
                    "event_step": T,
                    "available_step": T,
                    "thermal_value": 0.08,
                    "thermal_unit": "fraction",
                    "quality_hint": 0.9,
                }
            )
            pid += 1
            wx_rows.append(
                {
                    "packet_id": f"WX_{sc}_{T}",
                    "scenario_id": sc,
                    "station_id": "ST_1",
                    "x_m": 1500.0,
                    "y_m": 2000.0,
                    "event_step": T,
                    "available_step": T,
                    "wind_speed": 30.0,
                    "speed_unit": "km/h",
                    "wind_from_deg": 270.0,
                    "temp_c": 31.0,
                    "humidity_pct": 24.0,
                    "quality_hint": 0.9,
                }
            )

    resources_df = pd.DataFrame(
        [
            {"unit_id": "U1", "start_cell": "C0000", "speed_m_per_min": 90, "capacity_cells": 8, "cooldown_min": 30},
            {"unit_id": "U2", "start_cell": "C0063", "speed_m_per_min": 80, "capacity_cells": 10, "cooldown_min": 40},
            {"unit_id": "U3", "start_cell": "C4032", "speed_m_per_min": 70, "capacity_cells": 12, "cooldown_min": 45},
            {"unit_id": "U4", "start_cell": "C4095", "speed_m_per_min": 100, "capacity_cells": 6, "cooldown_min": 25},
            {"unit_id": "U5", "start_cell": "C0032", "speed_m_per_min": 60, "capacity_cells": 14, "cooldown_min": 50},
            {"unit_id": "U6", "start_cell": "C2048", "speed_m_per_min": 85, "capacity_cells": 9, "cooldown_min": 35},
        ]
    )

    rng = np.random.default_rng(11)
    n_h = 80
    hist_df = pd.DataFrame(
        {
            "scenario_id": np.arange(n_h) % 8,
            "fuel_density": rng.uniform(0.2, 0.9, n_h),
            "moisture": rng.uniform(0.1, 0.6, n_h),
            "slope_deg": rng.uniform(-10.0, 20.0, n_h),
            "wind_toward_target_ms": rng.uniform(-8.0, 10.0, n_h),
            "distance_m": rng.choice([100.0, 141.421356], n_h),
            "ignited_next_step": rng.integers(0, 2, n_h),
        }
    )

    return {
        "calibration_truth.csv": cal_truth_df,
        "checkpoints.csv": ckpt_df,
        "core_reference/historical_transitions.csv": hist_df,
        "core_reference/resources.csv": resources_df,
        "core_reference/terrain.csv": terrain_df,
        "core_reference/weather.csv": pd.DataFrame([{"step": 0, "temp_c": 30.0}]),
        "scenario_catalog.csv": catalog_df,
        "sensor_sources.csv": pd.DataFrame([{"source_id": "SAT_A"}, {"source_id": "DRONE_A"}]),
        "thermal_packets.csv": pd.DataFrame(th_rows),
        "weather_packets.csv": pd.DataFrame(wx_rows),
    }


def _write_zip(path: Path, tables: Dict[str, pd.DataFrame]) -> None:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, df in tables.items():
            buf = io.StringIO()
            df.to_csv(buf, index=False)
            zf.writestr(name, buf.getvalue())


class TestBlackoutPhase6(unittest.TestCase):
    def test_1_cli_end_to_end_and_determinism(self) -> None:
        tables = _build_synthetic_archive_tables()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            zip_path = tmp_path / "synthetic_blackout.zip"
            _write_zip(zip_path, tables)

            out1 = tmp_path / "run1"
            out2 = tmp_path / "run2"
            rc1 = cli_main(
                [
                    "--archive",
                    str(zip_path),
                    "--output-dir",
                    str(out1),
                    "--forecast-model",
                    "physics_spread",
                    "--allow-unpinned-archive",
                ]
            )
            rc2 = cli_main(
                [
                    "--archive",
                    str(zip_path),
                    "--output-dir",
                    str(out2),
                    "--forecast-model",
                    "physics_spread",
                    "--allow-unpinned-archive",
                ]
            )
            self.assertEqual(rc1, 0)
            self.assertEqual(rc2, 0)

            m1 = json.loads((out1 / "run_manifest.json").read_text(encoding="utf-8"))
            m2 = json.loads((out2 / "run_manifest.json").read_text(encoding="utf-8"))
            rep1 = json.loads((out1 / "offline_pipeline_report.json").read_text(encoding="utf-8"))
            self.assertEqual(rep1["status"], "PASSED")
            self.assertTrue(rep1["offline_execution"])
            self.assertEqual(m1["seed"], 42)
            self.assertIn("git_commit", m1)

            for sc in SCENARIO_IDS:
                fname = f"{sc}_forecasts.csv"
                self.assertEqual(m1["output_files_sha256"][fname], m2["output_files_sha256"][fname])
                df = pd.read_csv(out1 / fname)
                self.assertEqual(len(df), len(CHECKPOINT_STEPS) * GRID_ROWS * GRID_COLS)
                self.assertEqual(tuple(df.columns), FORECAST_OUTPUT_COLUMNS)

                cname = f"{sc}_containment.json"
                self.assertEqual(m1["output_files_sha256"][cname], m2["output_files_sha256"][cname])

    def test_2_missing_archive_fails_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rc = cli_main(
                [
                    "--archive",
                    str(Path(tmp) / "does_not_exist.zip"),
                    "--output-dir",
                    str(Path(tmp) / "out"),
                ]
            )
            self.assertEqual(rc, 1)

    def test_3_incomplete_grid_rejected(self) -> None:
        tables = _build_synthetic_archive_tables()
        tables["core_reference/terrain.csv"] = tables["core_reference/terrain.csv"].iloc[:-5].copy()
        with tempfile.TemporaryDirectory() as tmp:
            zip_path = Path(tmp) / "bad_grid.zip"
            _write_zip(zip_path, tables)
            rc = cli_main(
                [
                    "--archive",
                    str(zip_path),
                    "--output-dir",
                    str(Path(tmp) / "out"),
                    "--allow-unpinned-archive",
                ]
            )
            self.assertEqual(rc, 1)

    def test_4_invalid_checkpoints_rejected(self) -> None:
        tables = _build_synthetic_archive_tables()
        ckpt = tables["checkpoints.csv"]
        tables["checkpoints.csv"] = ckpt[ckpt["cutoff_step"] != 66].copy()
        with tempfile.TemporaryDirectory() as tmp:
            zip_path = Path(tmp) / "bad_ckpt.zip"
            _write_zip(zip_path, tables)
            rc = cli_main(
                [
                    "--archive",
                    str(zip_path),
                    "--output-dir",
                    str(Path(tmp) / "out"),
                    "--allow-unpinned-archive",
                ]
            )
            self.assertEqual(rc, 1)

    def test_5_blind_truth_leakage_rejected(self) -> None:
        tables = _build_synthetic_archive_tables()
        leaked = tables["calibration_truth.csv"].head(2).copy()
        leaked["scenario_id"] = "BLIND01"
        tables["calibration_truth.csv"] = pd.concat(
            [tables["calibration_truth.csv"], leaked], ignore_index=True
        )
        with tempfile.TemporaryDirectory() as tmp:
            zip_path = Path(tmp) / "leaked_truth.zip"
            _write_zip(zip_path, tables)
            rc = cli_main(
                [
                    "--archive",
                    str(zip_path),
                    "--output-dir",
                    str(Path(tmp) / "out"),
                    "--allow-unpinned-archive",
                ]
            )
            self.assertEqual(rc, 1)

    def test_6_unpinned_archive_rejected_by_default(self) -> None:
        tables = _build_synthetic_archive_tables()
        with tempfile.TemporaryDirectory() as tmp:
            zip_path = Path(tmp) / "unpinned.zip"
            _write_zip(zip_path, tables)
            rc = cli_main(
                [
                    "--archive",
                    str(zip_path),
                    "--output-dir",
                    str(Path(tmp) / "out"),
                ]
            )
            self.assertEqual(rc, 1)


if __name__ == "__main__":
    unittest.main()
