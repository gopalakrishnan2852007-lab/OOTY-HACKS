"""Dedicated unit & archive-integration tests for BLACKOUT Phase 1.

Covers:
    1. Arrival-time causality & future-packet exclusion across ALL 15 checkpoints.
    2. Invalid timestamp rejection (NaN, non-integer, negative, available_step < event_step).
    3. Exact duplicate packet_id removal & conflicting duplicate packet_id rejection.
    4. Unit normalization (thermal pct->fraction, wind km/h->m/s).
    5. Sentinel (-999) and NaN / out-of-range rejection preserving raw columns.
    6. Invalid wind direction rejection (400.0, 721.0, -999 — NEVER modulo 360).
    7. Conflicting multi-source observation detection & robust weighted-median fusion.
    8. Explicit uncalibrated quality_hint safeguard + CAL01-only calibration rejecting blind truth.
    9. Terrain exact deduplication, conflicting duplicate reporting, ft->m conversion,
       rock-based non-burnable mask (NOT fuel_density==0), and field-specific imputation provenance.
"""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from backend.blackout.normalization import (
    normalize_thermal_packets,
    normalize_weather_packets,
)
from backend.blackout.reliability import (
    calibrate_sources_cal01_only,
    detect_thermal_conflicts,
    detect_weather_conflicts,
    fuse_thermal_observations,
    fuse_weather_observations,
)
from backend.blackout.schemas import (
    BLACKOUT_ARCHIVE_PATH,
    CHECKPOINT_STEPS,
    SCENARIO_IDS,
    cell_id_to_row_col,
    load_blackout_table,
    load_calibration_truth_only,
    verify_archive_sha256,
)
from backend.blackout.temporal_processor import TemporalObservationProcessor
from backend.blackout.terrain_adapter import build_cleaned_terrain_grid


class TestBlackoutPhase1(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        verify_archive_sha256(BLACKOUT_ARCHIVE_PATH)
        cls.terrain_raw = load_blackout_table("core_reference/terrain.csv")
        cls.thermal_raw = load_blackout_table("thermal_packets.csv")
        cls.weather_raw = load_blackout_table("weather_packets.csv")
        cls.cal_truth = load_calibration_truth_only()
        cls.processor = TemporalObservationProcessor(cls.thermal_raw, cls.weather_raw)
        cls.terrain = build_cleaned_terrain_grid(cls.terrain_raw)

    def test_1_arrival_time_causality_all_15_checkpoints(self) -> None:
        summaries = self.processor.audit_all_checkpoints(CHECKPOINT_STEPS, SCENARIO_IDS)
        self.assertEqual(len(summaries), 15)
        for sid in SCENARIO_IDS:
            prev_t = -1
            prev_w = -1
            for T in CHECKPOINT_STEPS:
                snap = self.processor.get_snapshot(sid, T)
                snap.assert_zero_leakage()
                self.assertGreater(snap.thermal_delayed_included_count, 0)
                self.assertGreater(snap.weather_delayed_included_count, 0)
                # Packet count is strictly non-decreasing as cutoff T increases
                self.assertGreaterEqual(len(snap.thermal_packets), prev_t)
                self.assertGreaterEqual(len(snap.weather_packets), prev_w)
                prev_t = len(snap.thermal_packets)
                prev_w = len(snap.weather_packets)
                # event_step preserved separately from available_step
                if len(snap.thermal_packets) > 0:
                    delayed = snap.thermal_packets[snap.thermal_packets["arrival_delay_steps"] > 0]
                    self.assertTrue(
                        (delayed["available_step"] > delayed["event_step"]).all()
                    )

    def test_2_future_packet_with_past_event_step_is_excluded(self) -> None:
        # Packet occurred at step 10 (<= T=18) but arrives at step 22 (> T=18) -> MUST be excluded!
        t_df = pd.DataFrame(
            [
                {
                    "scenario_id": "CAL01",
                    "packet_id": "P_OK",
                    "source_id": "DRONE_A",
                    "cell_id": "C0001",
                    "event_step": 10,
                    "available_step": 12,
                    "thermal_value": 0.8,
                    "thermal_unit": "fraction",
                    "quality_hint": 0.9,
                },
                {
                    "scenario_id": "CAL01",
                    "packet_id": "P_LATE_LEAK",
                    "source_id": "SAT_A",
                    "cell_id": "C0001",
                    "event_step": 10,
                    "available_step": 22,
                    "thermal_value": 0.95,
                    "thermal_unit": "fraction",
                    "quality_hint": 1.0,
                },
            ]
        )
        w_df = pd.DataFrame(
            [
                {
                    "scenario_id": "CAL01",
                    "packet_id": "W_OK",
                    "station_id": "S01",
                    "event_step": 12,
                    "available_step": 15,
                    "x_m": 350,
                    "y_m": 350,
                    "wind_speed": 10.0,
                    "speed_unit": "m/s",
                    "wind_from_deg": 90.0,
                    "temp_c": 25.0,
                    "humidity_pct": 40.0,
                },
                {
                    "scenario_id": "CAL01",
                    "packet_id": "W_LATE_LEAK",
                    "station_id": "S01",
                    "event_step": 12,
                    "available_step": 20,
                    "x_m": 350,
                    "y_m": 350,
                    "wind_speed": 20.0,
                    "speed_unit": "m/s",
                    "wind_from_deg": 270.0,
                    "temp_c": 30.0,
                    "humidity_pct": 20.0,
                },
            ]
        )
        proc = TemporalObservationProcessor(t_df, w_df)
        s18 = proc.get_snapshot("CAL01", 18)
        self.assertEqual(list(s18.thermal_packets["packet_id"]), ["P_OK"])
        self.assertEqual(s18.thermal_excluded_future_count, 1)
        self.assertEqual(list(s18.weather_packets["packet_id"]), ["W_OK"])
        self.assertEqual(s18.weather_excluded_future_count, 1)
        # At T=22, delayed packet becomes visible while keeping event_step=10
        s22 = proc.get_snapshot("CAL01", 22)
        self.assertEqual(set(s22.thermal_packets["packet_id"]), {"P_OK", "P_LATE_LEAK"})
        late_row = s22.thermal_packets[s22.thermal_packets["packet_id"] == "P_LATE_LEAK"].iloc[0]
        self.assertEqual(int(late_row["event_step"]), 10)
        self.assertEqual(int(late_row["available_step"]), 22)
        self.assertEqual(int(late_row["obs_age_steps"]), 12)

    def test_3_invalid_timestamps_and_conflicting_duplicate_packet_ids(self) -> None:
        t_df = pd.DataFrame(
            [
                {"scenario_id": "CAL01", "packet_id": "A", "source_id": "DRONE_A", "cell_id": "C0001", "event_step": 5, "available_step": 4, "thermal_value": 0.5, "thermal_unit": "fraction", "quality_hint": 0.8},
                {"scenario_id": "CAL01", "packet_id": "B", "source_id": "DRONE_A", "cell_id": "C0001", "event_step": -1, "available_step": 2, "thermal_value": 0.5, "thermal_unit": "fraction", "quality_hint": 0.8},
                {"scenario_id": "CAL01", "packet_id": "C", "source_id": "DRONE_A", "cell_id": "C0001", "event_step": 1.5, "available_step": 2, "thermal_value": 0.5, "thermal_unit": "fraction", "quality_hint": 0.8},
                {"scenario_id": "CAL01", "packet_id": "D", "source_id": "DRONE_A", "cell_id": "C0001", "event_step": 2, "available_step": 2, "thermal_value": 0.5, "thermal_unit": "fraction", "quality_hint": 0.8},
                {"scenario_id": "CAL01", "packet_id": "D", "source_id": "DRONE_A", "cell_id": "C0001", "event_step": 2, "available_step": 2, "thermal_value": 0.5, "thermal_unit": "fraction", "quality_hint": 0.8},
            ]
        )
        w_empty = pd.DataFrame(columns=list(self.weather_raw.columns))
        proc = TemporalObservationProcessor(t_df, w_empty)
        self.assertEqual(proc.thermal_temporal_stats.counts["invalid_total_rejected"], 3)
        self.assertEqual(proc.thermal_temporal_stats.counts["exact_duplicates_removed"], 1)
        self.assertEqual(len(proc.thermal_df), 1)

        # Conflicting duplicate packet_id MUST raise ValueError
        t_conf = pd.concat(
            [
                t_df.iloc[[3]],
                t_df.iloc[[3]].assign(thermal_value=0.99),
            ],
            ignore_index=True,
        )
        with self.assertRaises(ValueError):
            TemporalObservationProcessor(t_conf, w_empty)

    def test_4_thermal_and_weather_normalization_sentinels_and_angles(self) -> None:
        t_norm, t_stats = normalize_thermal_packets(
            pd.DataFrame(
                [
                    {"scenario_id": "CAL01", "packet_id": "1", "source_id": "DRONE_A", "cell_id": "C0001", "event_step": 0, "available_step": 0, "thermal_value": 75.0, "thermal_unit": "pct", "quality_hint": 0.9},
                    {"scenario_id": "CAL01", "packet_id": "2", "source_id": "DRONE_A", "cell_id": "C0002", "event_step": 0, "available_step": 0, "thermal_value": 0.42, "thermal_unit": "fraction", "quality_hint": 0.9},
                    {"scenario_id": "CAL01", "packet_id": "3", "source_id": "DRONE_A", "cell_id": "C0003", "event_step": 0, "available_step": 0, "thermal_value": -999.0, "thermal_unit": "fraction", "quality_hint": 0.9},
                    {"scenario_id": "CAL01", "packet_id": "4", "source_id": "DRONE_A", "cell_id": "C0004", "event_step": 0, "available_step": 0, "thermal_value": 135.0, "thermal_unit": "pct", "quality_hint": 0.99},
                    {"scenario_id": "CAL01", "packet_id": "5", "source_id": "DRONE_A", "cell_id": "C0005", "event_step": 0, "available_step": 0, "thermal_value": -0.35, "thermal_unit": "fraction", "quality_hint": 0.99},
                    {"scenario_id": "CAL01", "packet_id": "6", "source_id": "DRONE_A", "cell_id": "C0006", "event_step": 0, "available_step": 0, "thermal_value": np.nan, "thermal_unit": "pct", "quality_hint": 0.5},
                ]
            )
        )
        self.assertAlmostEqual(float(t_norm.loc[0, "thermal_norm"]), 0.75)
        self.assertAlmostEqual(float(t_norm.loc[1, "thermal_norm"]), 0.42)
        self.assertEqual(t_norm.loc[2, "thermal_status"], "missing_sentinel")
        self.assertEqual(t_norm.loc[3, "thermal_status"], "out_of_range_high")
        self.assertEqual(t_norm.loc[4, "thermal_status"], "out_of_range_low")
        self.assertEqual(t_norm.loc[5, "thermal_status"], "missing_nan")
        # Raw values & uncalibrated quality_hint safeguard preserved
        self.assertEqual(float(t_norm.loc[3, "thermal_raw_value"]), 135.0)
        self.assertTrue((~t_norm["quality_hint_is_calibrated"]).all())
        self.assertEqual(t_stats.counts["valid"], 2)

        w_norm, _ = normalize_weather_packets(
            pd.DataFrame(
                [
                    {"scenario_id": "CAL01", "packet_id": "w1", "station_id": "S1", "event_step": 0, "available_step": 0, "x_m": 0, "y_m": 0, "wind_speed": 36.0, "speed_unit": "km/h", "wind_from_deg": 270.0, "temp_c": 25.0, "humidity_pct": 40.0},
                    {"scenario_id": "CAL01", "packet_id": "w2", "station_id": "S2", "event_step": 0, "available_step": 0, "x_m": 0, "y_m": 0, "wind_speed": 95.0, "speed_unit": "m/s", "wind_from_deg": 400.0, "temp_c": -999.0, "humidity_pct": 145.0},
                    {"scenario_id": "CAL01", "packet_id": "w3", "station_id": "S3", "event_step": 0, "available_step": 0, "x_m": 0, "y_m": 0, "wind_speed": -999.0, "speed_unit": "km/h", "wind_from_deg": 721.0, "temp_c": 20.0, "humidity_pct": -999.0},
                ]
            )
        )
        # 36 km/h == 10.0 m/s; from 270° (West) blows TOWARD East (+u=+10, +v=0)
        self.assertAlmostEqual(float(w_norm.loc[0, "wind_speed_ms"]), 10.0, places=5)
        self.assertAlmostEqual(float(w_norm.loc[0, "wind_u_east_ms"]), 10.0, places=5)
        self.assertAlmostEqual(float(w_norm.loc[0, "wind_v_north_ms"]), 0.0, places=5)
        # Invalid wind directions (400.0, 721.0) MUST be rejected — NEVER modulo 360!
        self.assertEqual(w_norm.loc[1, "wind_dir_status"], "invalid_direction_range")
        self.assertTrue(np.isnan(w_norm.loc[1, "wind_from_deg_clean"]))
        self.assertEqual(float(w_norm.loc[1, "wind_from_deg_raw"]), 400.0)
        self.assertEqual(w_norm.loc[2, "wind_dir_status"], "invalid_direction_range")
        self.assertTrue(np.isnan(w_norm.loc[2, "wind_from_deg_clean"]))
        self.assertEqual(w_norm.loc[1, "wind_speed_status"], "out_of_range_high")
        self.assertEqual(w_norm.loc[1, "humidity_status"], "out_of_range")
        self.assertEqual(w_norm.loc[1, "temp_status"], "missing_sentinel")
        self.assertEqual(w_norm.loc[2, "wind_speed_status"], "missing_sentinel")
        self.assertEqual(w_norm.loc[2, "humidity_status"], "missing_sentinel")

        # Real archive weather check: zero invalid directions survive (-45.0: 42, 400.0: 50, 721.0: 37 -> 129 total)
        real_w = self.processor.weather_df
        clean_wd = real_w.loc[real_w["is_valid_wind_dir"], "wind_from_deg_clean"]
        self.assertTrue(((clean_wd >= 0.0) & (clean_wd <= 360.0)).all())
        invalid_wd = real_w.loc[real_w["wind_dir_status"] == "invalid_direction_range", "wind_from_deg_raw"]
        self.assertEqual(len(invalid_wd), 129)
        self.assertEqual(set(invalid_wd.unique().tolist()), {-45.0, 400.0, 721.0})

    def test_5_conflict_detection_fusion_and_cal01_only_calibration(self) -> None:
        conflicts = detect_thermal_conflicts(self.processor.thermal_df, conflict_threshold=0.30)
        self.assertGreater(len(conflicts), 0)
        # 417 major conflicts strictly among valid [0, 1] normalized observations
        # (excludes out-of-range artifacts like -0.35, 1.35, 1.9 already rejected above)
        self.assertEqual(int(conflicts["is_major_conflict"].sum()), 417)

        rel_model = calibrate_sources_cal01_only(
            self.processor.thermal_df, self.cal_truth, shrinkage_alpha=0.5
        )
        self.assertFalse(rel_model.quality_hint_used_as_probability)
        self.assertEqual(rel_model.calibration_scenario, "CAL01")
        self.assertEqual(len(rel_model.held_out_evaluation), 5)
        self.assertEqual(set(rel_model.source_weights.keys()), {"DRONE_A", "DRONE_B", "GROUND_A", "SAT_A"})

        # Calibration MUST refuse BLIND01 or BLIND02 truth
        fake_blind = self.cal_truth.head(5).copy()
        fake_blind["scenario_id"] = "BLIND01"
        with self.assertRaises(PermissionError):
            calibrate_sources_cal01_only(self.processor.thermal_df, fake_blind)

        # Robust fusion at CAL01 T=42 returns bounded values + uncertainty + conflict flags
        snap42 = self.processor.get_snapshot("CAL01", 42)
        fused_t = fuse_thermal_observations(snap42.thermal_packets, reliability=rel_model)
        self.assertGreater(len(fused_t), 2500)
        self.assertTrue(((fused_t["fused_thermal"] >= 0.0) & (fused_t["fused_thermal"] <= 1.0)).all())
        self.assertTrue(((fused_t["uncertainty"] >= 0.0) & (fused_t["uncertainty"] <= 1.0)).all())

        fused_w = fuse_weather_observations(snap42.weather_packets)
        self.assertTrue(fused_w["wind_available"])
        self.assertTrue(0.0 <= fused_w["wind_from_deg"] <= 360.0)
        self.assertTrue(0.0 <= fused_w["wind_speed_ms"] <= 40.0)

        # Weather conflict helper handles empty / multi-obs cleanly
        w_conf = detect_weather_conflicts(snap42.weather_packets)
        self.assertIsInstance(w_conf, pd.DataFrame)

    def test_6_terrain_dedup_units_rock_mask_and_imputation_provenance(self) -> None:
        st = self.terrain.audit_stats.counts
        self.assertEqual(st["exact_duplicates_removed"], 90)
        self.assertEqual(st["conflicting_duplicate_rows"], 0)
        self.assertEqual(st["elevation_ft_converted_to_m"], 180)
        self.assertEqual(st["non_burnable_rock_cells"], 206)
        self.assertEqual(st["burnable_cells"], 3890)
        self.assertEqual(st["fuel_density_sentinel_neg999"], 70)
        self.assertEqual(st["fuel_density_imputed_total"], 70)
        self.assertEqual(st["fuel_moisture_missing_or_sentinel"], 130)
        self.assertEqual(st["fuel_moisture_imputed_total"], 130)

        # Exact 1:1 match between rock non_burnable_mask and CAL01 truth burnable==0
        t18 = self.cal_truth[self.cal_truth["cutoff_step"] == 18]
        for rec in t18.to_dict(orient="records"):
            r, c = cell_id_to_row_col(str(rec["cell_id"]))
            self.assertEqual(bool(self.terrain.burnable_mask[r, c]), bool(rec["burnable"] == 1))

        # Raw arrays MUST retain NaN where missing/sentinel; imputed arrays must be finite
        self.assertEqual(int(np.isnan(self.terrain.fuel_density_raw).sum()), 70)
        self.assertEqual(int(np.isnan(self.terrain.fuel_moisture_raw).sum()), 130)
        self.assertTrue(np.all(np.isfinite(self.terrain.fuel_density)))
        self.assertTrue(np.all(np.isfinite(self.terrain.fuel_moisture)))
        self.assertTrue(np.all(np.isfinite(self.terrain.elevation_m)))
        self.assertTrue((self.terrain.elevation_m > 1400.0).all())
        self.assertTrue((self.terrain.elevation_m < 2400.0).all())

        # Provenance table covers every single imputed cell with confidence in (0, 1)
        prov = self.terrain.to_provenance_records()
        self.assertEqual(len(prov), 200)
        self.assertTrue(((prov["confidence"] > 0.0) & (prov["confidence"] < 1.0)).all())
        self.assertTrue((prov["raw_is_missing"]).all())

        # Conflicting terrain duplicate MUST raise ValueError by default
        bad_ter = pd.concat(
            [
                self.terrain_raw.head(2),
                self.terrain_raw.head(1).assign(elevation=9999.0),
            ],
            ignore_index=True,
        )
        with self.assertRaises(ValueError):
            build_cleaned_terrain_grid(bad_ter)


if __name__ == "__main__":
    unittest.main()
