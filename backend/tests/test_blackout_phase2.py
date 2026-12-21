"""Dedicated unit & CAL01-validation tests for BLACKOUT Phase 2 hidden-state reconstruction."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from backend.blackout.reliability import calibrate_sources_cal01_only
from backend.blackout.schemas import (
    BLACKOUT_ARCHIVE_PATH,
    CHECKPOINT_STEPS,
    GRID_COLS,
    GRID_ROWS,
    load_blackout_table,
    load_calibration_truth_only,
    verify_archive_sha256,
)
from backend.blackout.state_reconstructor import HiddenStateReconstructor
from backend.blackout.temporal_processor import TemporalObservationProcessor
from backend.blackout.terrain_adapter import build_cleaned_terrain_grid
from backend.blackout.transition_model import fit_historical_transition_model
from backend.blackout.weather_field import (
    build_causal_weather_field,
    build_wind_cone_ensemble,
)


class TestBlackoutPhase2(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        verify_archive_sha256(BLACKOUT_ARCHIVE_PATH)
        cls.terrain = build_cleaned_terrain_grid(load_blackout_table("core_reference/terrain.csv"))
        cls.processor = TemporalObservationProcessor(
            load_blackout_table("thermal_packets.csv"),
            load_blackout_table("weather_packets.csv"),
        )
        cls.cal_truth = load_calibration_truth_only()
        cls.rel_model = calibrate_sources_cal01_only(
            cls.processor.thermal_df, cls.cal_truth, shrinkage_alpha=0.5
        )
        cls.hist_model = fit_historical_transition_model(
            load_blackout_table("core_reference/historical_transitions.csv")
        )
        cls.reconstructor = HiddenStateReconstructor(cls.processor, cls.terrain)

    def test_1_missing_observations_keep_high_uncertainty_and_unobserved_provenance(self) -> None:
        empty_t = pd.DataFrame(columns=list(self.processor.thermal_df.columns[:9]))
        empty_w = pd.DataFrame(columns=list(self.processor.weather_df.columns[:12]))
        # Provide one dummy row so scenario exists, but available_step=99 (> T=18)
        empty_t.loc[0] = ["CAL01", "P_FUT", "DRONE_A", "C0010", 50, 99, 0.9, "fraction", 1.0]
        proc = TemporalObservationProcessor(empty_t, empty_w)
        recon = HiddenStateReconstructor(proc, self.terrain)
        st = recon.reconstruct_sequence("CAL01", (18,), method="thermal_only")[0]
        st.validate_invariants(self.terrain)
        # Cell C0010 must remain completely unobserved at T=18
        self.assertEqual(int(st.observation_count[0, 10]), 0)
        self.assertTrue(np.isnan(st.latest_observation_age[0, 10]))
        self.assertEqual(st.reconstruction_provenance[0, 10], "unobserved_prior")
        self.assertGreaterEqual(float(st.uncertainty[0, 10]), 0.80)

    def test_2_contradictory_sensors_raise_uncertainty_and_flag_conflict(self) -> None:
        t_df = pd.DataFrame(
            [
                {"scenario_id": "CAL01", "packet_id": "c1", "source_id": "DRONE_A", "cell_id": "C2016", "event_step": 17, "available_step": 18, "thermal_value": 0.95, "thermal_unit": "fraction", "quality_hint": 0.99},
                {"scenario_id": "CAL01", "packet_id": "c2", "source_id": "DRONE_B", "cell_id": "C2016", "event_step": 17, "available_step": 18, "thermal_value": 0.05, "thermal_unit": "fraction", "quality_hint": 0.99},
                {"scenario_id": "CAL01", "packet_id": "c3", "source_id": "GROUND_A", "cell_id": "C2017", "event_step": 17, "available_step": 18, "thermal_value": 0.90, "thermal_unit": "fraction", "quality_hint": 0.90},
                {"scenario_id": "CAL01", "packet_id": "c4", "source_id": "SAT_A", "cell_id": "C2017", "event_step": 17, "available_step": 18, "thermal_value": 0.92, "thermal_unit": "fraction", "quality_hint": 0.90},
            ]
        )
        w_empty = pd.DataFrame(columns=list(self.processor.weather_df.columns[:12]))
        proc = TemporalObservationProcessor(t_df, w_empty)
        recon = HiddenStateReconstructor(proc, self.terrain)
        st = recon.reconstruct_sequence("CAL01", (18,), method="equal_weight_fusion")[0]
        r1, c1 = 2016 // 64, 2016 % 64
        r2, c2 = 2017 // 64, 2017 % 64
        self.assertEqual(st.reconstruction_provenance[r1, c1], "observed_conflict_fused")
        self.assertEqual(st.reconstruction_provenance[r2, c2], "observed_recent")
        self.assertGreater(float(st.uncertainty[r1, c1]), float(st.uncertainty[r2, c2]))

    def test_3_delayed_and_future_packet_exclusion_zero_effect_at_earlier_cutoff(self) -> None:
        # Inject a dramatic future packet arriving at step 25 with event_step=10
        base_t = load_blackout_table("thermal_packets.csv").head(50).copy()
        base_w = load_blackout_table("weather_packets.csv").head(20).copy()
        injected = base_t.iloc[[0]].copy()
        injected["packet_id"] = "INJ_FUTURE"
        injected["scenario_id"] = "CAL01"
        injected["cell_id"] = "C0500"
        injected["event_step"] = 10
        injected["available_step"] = 25
        injected["thermal_value"] = 0.99
        injected["thermal_unit"] = "fraction"

        p_clean = TemporalObservationProcessor(base_t, base_w)
        p_with_future = TemporalObservationProcessor(pd.concat([base_t, injected], ignore_index=True), base_w)
        s_clean = HiddenStateReconstructor(p_clean, self.terrain).reconstruct_sequence("CAL01", (18,), method="physics_informed_simple")[0]
        s_fut = HiddenStateReconstructor(p_with_future, self.terrain).reconstruct_sequence("CAL01", (18,), method="physics_informed_simple")[0]
        np.testing.assert_allclose(s_clean.p_burning, s_fut.p_burning, atol=0.0)
        np.testing.assert_allclose(s_clean.p_affected, s_fut.p_affected, atol=0.0)

    def test_4_all_methods_satisfy_monotonicity_bounds_and_rock_invariants_cal01(self) -> None:
        for method in (
            "thermal_only",
            "equal_weight_fusion",
            "reliability_weighted_fusion",
            "physics_informed_simple",
            "physics_informed_historical",
        ):
            seq = self.reconstructor.reconstruct_sequence(
                "CAL01",
                CHECKPOINT_STEPS,
                method=method,
                reliability=self.rel_model if "reliability" in method or "physics" in method else None,
                historical_model=self.hist_model if "historical" in method else None,
            )
            self.assertEqual(len(seq), 5)
            prev = None
            for st in seq:
                st.validate_invariants(self.terrain, prev_state=prev)
                prev = st

    def test_5_weather_idw_trend_uncertainty_growth_and_wind_cone(self) -> None:
        snap = self.processor.get_snapshot("CAL01", 42)
        f0 = build_causal_weather_field(snap.weather_packets, cutoff_step=42, target_step=42)
        f6 = build_causal_weather_field(snap.weather_packets, cutoff_step=42, target_step=48)
        self.assertEqual(f0.wind_u_east_ms.shape, (GRID_ROWS, GRID_COLS))
        self.assertGreater(f0.local_idw_mask.sum(), 3000)
        # Uncertainty MUST increase with forecast horizon
        self.assertGreater(float(f6.uncertainty.mean()), float(f0.uncertainty.mean()))
        cone = build_wind_cone_ensemble(f6, cone_half_angle_deg=25.0)
        self.assertEqual(len(cone), 3)
        self.assertAlmostEqual(sum(w for _, _, _, w in cone), 1.0)

    def test_6_historical_transition_model_audit_and_cv_quality(self) -> None:
        aud = self.hist_model.audit
        self.assertEqual(aud.exact_duplicates_removed, 120)
        # 303 raw missing moisture rows - 3 inside exact duplicates = 300 after dedup
        self.assertEqual(aud.missing_moisture_dropped, 300)
        self.assertEqual(aud.unique_scenarios, 120)
        self.assertLess(aud.cv_brier_mean, aud.cv_brier_baseline)
        self.assertGreater(aud.cv_roc_auc_mean, 0.60)


if __name__ == "__main__":
    unittest.main()
