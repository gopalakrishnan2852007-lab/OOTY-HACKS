"""Focused unit tests for BLACKOUT Phase 3 probabilistic fire forecasting."""

import unittest

import numpy as np
import pandas as pd

from backend.blackout.forecast_engine import (
    FORECAST_MODELS,
    FORECAST_OUTPUT_COLUMNS,
    ProbabilisticForecastEngine,
)
from backend.blackout.schemas import GRID_COLS, GRID_ROWS, cell_id_to_row_col, row_col_to_cell_id
from backend.blackout.temporal_processor import TemporalObservationProcessor
from backend.blackout.terrain_adapter import build_cleaned_terrain_grid
from backend.blackout.transition_model import fit_historical_transition_model


def _make_synthetic_terrain() -> pd.DataFrame:
    rows = []
    for r in range(GRID_ROWS):
        for c in range(GRID_COLS):
            cid = row_col_to_cell_id(r, c)
            lc = "rock" if (r < 2 and c < 2) else "shrub"
            rows.append(
                {
                    "cell_id": cid,
                    "row": r,
                    "col": c,
                    "x_m": float(c * 100.0),
                    "y_m": float(r * 100.0),
                    "elevation": 100.0 + 2.0 * r + 1.0 * c,
                    "elevation_unit": "m",
                    "slope_deg": 10.0,
                    "aspect_deg": 90.0,
                    "land_cover": lc,
                    "fuel_density": np.nan if lc == "rock" else 0.75,
                    "fuel_moisture": np.nan if lc == "rock" else 0.25,
                }
            )
    return pd.DataFrame(rows)


def _make_synthetic_thermal(
    *,
    hot_cells=None,
    available_step: int = 18,
    event_step: int = 18,
    include_future: bool = False,
) -> pd.DataFrame:
    hot_cells = hot_cells or [("C2015", 0.92), ("C2016", 0.88)]
    recs = []
    for idx, (cid, val) in enumerate(hot_cells):
        recs.append(
            {
                "packet_id": f"TH_{idx}_{available_step}",
                "scenario_id": "CAL01",
                "source_id": "SAT_THERMAL_A",
                "cell_id": cid,
                "event_step": event_step,
                "available_step": available_step,
                "thermal_value": val,
                "thermal_unit": "fraction",
                "quality_hint": 0.9,
            }
        )
    # Add a confident cold observation at (50, 50)
    recs.append(
        {
            "packet_id": f"TH_COLD_{available_step}",
            "scenario_id": "CAL01",
            "source_id": "SAT_THERMAL_A",
            "cell_id": row_col_to_cell_id(50, 50),
            "event_step": event_step,
            "available_step": available_step,
            "thermal_value": 0.05,
            "thermal_unit": "fraction",
            "quality_hint": 0.95,
        }
    )
    if include_future:
        recs.append(
            {
                "packet_id": "TH_FUTURE_LEAK",
                "scenario_id": "CAL01",
                "source_id": "SAT_THERMAL_A",
                "cell_id": row_col_to_cell_id(30, 30),
                "event_step": 19,
                "available_step": 22,
                "thermal_value": 0.99,
                "thermal_unit": "fraction",
                "quality_hint": 0.99,
            }
        )
    return pd.DataFrame(recs)


def _make_synthetic_weather(wind_from_deg: float = 270.0, wind_speed_kmh: float = 36.0) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "packet_id": "WX_1",
                "scenario_id": "CAL01",
                "station_id": "ST_1",
                "x_m": 1500.0,
                "y_m": 2000.0,
                "event_step": 18,
                "available_step": 18,
                "wind_speed": wind_speed_kmh,
                "speed_unit": "km/h",
                "wind_from_deg": wind_from_deg,
                "temp_c": 32.0,
                "humidity_pct": 22.0,
                "quality_hint": 0.9,
            }
        ]
    )


def _make_synthetic_historical() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    n = 150
    return pd.DataFrame(
        {
            "scenario_id": np.arange(n) % 10,
            "fuel_density": rng.uniform(0.2, 0.95, n),
            "moisture": rng.uniform(0.1, 0.6, n),
            "slope_deg": rng.uniform(-15.0, 25.0, n),
            "wind_toward_target_ms": rng.uniform(-10.0, 12.0, n),
            "distance_m": rng.choice([100.0, 141.421356], n),
            "ignited_next_step": rng.integers(0, 2, n),
        }
    )


class TestBlackoutPhase3(unittest.TestCase):
    def setUp(self) -> None:
        self.terrain = build_cleaned_terrain_grid(_make_synthetic_terrain())
        self.hist_model = fit_historical_transition_model(_make_synthetic_historical())

    def _build_engine(self, *, wind_from_deg: float = 270.0, include_future: bool = False, empty_weather: bool = False):
        th = _make_synthetic_thermal(include_future=include_future)
        wx = _make_synthetic_weather(wind_from_deg=wind_from_deg)
        if empty_weather:
            wx = wx.iloc[0:0].copy()
        proc = TemporalObservationProcessor(th, wx)
        return ProbabilisticForecastEngine(proc, self.terrain, historical_model=self.hist_model)

    def test_1_horizon_semantics_60m_ge_30m(self) -> None:
        eng = self._build_engine()
        for model_id in FORECAST_MODELS:
            res = eng.forecast_checkpoint("CAL01", 18, model_id=model_id)
            self.assertTrue(np.all(res.p_new_affected_60m + 1e-12 >= res.p_new_affected_30m))
            self.assertTrue(np.all(res.uncertainty_60m + 1e-12 >= res.uncertainty_30m))
            self.assertGreater(float(res.p_new_affected_60m.sum()), float(res.p_new_affected_30m.sum()))

    def test_2_and_3_future_packet_exclusion_and_zero_leakage(self) -> None:
        eng_clean = self._build_engine(include_future=False)
        eng_future = self._build_engine(include_future=True)
        for model_id in FORECAST_MODELS:
            r_clean = eng_clean.forecast_checkpoint("CAL01", 18, model_id=model_id)
            r_future = eng_future.forecast_checkpoint("CAL01", 18, model_id=model_id)
            np.testing.assert_array_equal(r_clean.p_new_affected_30m, r_future.p_new_affected_30m)
            np.testing.assert_array_equal(r_clean.p_new_affected_60m, r_future.p_new_affected_60m)
            # Cell (30, 30) only had a future packet at available_step=22; must remain unobserved at T=18
            self.assertEqual(int(r_future.reconstructed_state.observation_count[30, 30]), 0)

    def test_4_newly_affected_zero_on_non_burnable_and_already_affected(self) -> None:
        eng = self._build_engine()
        r0, c0 = cell_id_to_row_col("C2015")
        for model_id in FORECAST_MODELS:
            res = eng.forecast_checkpoint("CAL01", 18, model_id=model_id)
            nb = self.terrain.non_burnable_mask
            self.assertTrue(np.all(res.p_burning_now[nb] == 0.0))
            self.assertTrue(np.all(res.p_affected_now[nb] == 0.0))
            self.assertTrue(np.all(res.p_new_affected_30m[nb] == 0.0))
            self.assertTrue(np.all(res.p_new_affected_60m[nb] == 0.0))
            # Force a definitively affected cell and verify new_affected == 0.0
            res.p_affected_now[r0, c0] = 1.0
            from backend.blackout.forecast_engine import _apply_target_masks
            p30_m, p60_m = _apply_target_masks(
                res.p_new_affected_30m, res.p_new_affected_60m, res.p_affected_now, self.terrain
            )
            self.assertEqual(float(p30_m[r0, c0]), 0.0)
            self.assertEqual(float(p60_m[r0, c0]), 0.0)

    def test_5_probability_bounds_and_finite(self) -> None:
        eng = self._build_engine()
        for model_id in FORECAST_MODELS:
            res = eng.forecast_checkpoint("CAL01", 18, model_id=model_id)
            res.validate_invariants(self.terrain)

    def test_6_unobserved_cell_uncertainty_higher_than_observed(self) -> None:
        eng = self._build_engine()
        res = eng.forecast_checkpoint("CAL01", 18, model_id="physics_spread")
        # (50, 50) has a fresh observation at T=18; (40, 40) is unobserved
        self.assertGreater(float(res.uncertainty_30m[40, 40]), float(res.uncertainty_30m[50, 50]))
        self.assertGreater(float(res.uncertainty_60m[40, 40]), float(res.uncertainty_60m[50, 50]))

    def test_7_wind_shift_response(self) -> None:
        # wind_from_deg=270 blows East (col+); wind_from_deg=180 blows North (row-)
        # C2015 is (31, 31)
        r0, c0 = cell_id_to_row_col("C2015")
        eng_east = self._build_engine(wind_from_deg=270.0)
        eng_north = self._build_engine(wind_from_deg=180.0)
        res_east = eng_east.forecast_checkpoint("CAL01", 18, model_id="physics_spread")
        res_north = eng_north.forecast_checkpoint("CAL01", 18, model_id="physics_spread")
        # Downwind East cell (r0, c0 + 3) vs downwind North cell (r0 - 3, c0)
        self.assertGreater(
            float(res_east.p_new_affected_60m[r0, c0 + 3]),
            float(res_north.p_new_affected_60m[r0, c0 + 3]),
        )
        self.assertGreater(
            float(res_north.p_new_affected_60m[r0 - 3, c0]),
            float(res_east.p_new_affected_60m[r0 - 3, c0]),
        )

    def test_8_deterministic_reproducibility(self) -> None:
        eng = self._build_engine()
        for model_id in FORECAST_MODELS:
            r1 = eng.forecast_checkpoint("CAL01", 18, model_id=model_id)
            r2 = eng.forecast_checkpoint("CAL01", 18, model_id=model_id)
            np.testing.assert_array_equal(r1.p_new_affected_30m, r2.p_new_affected_30m)
            np.testing.assert_array_equal(r1.p_new_affected_60m, r2.p_new_affected_60m)
            np.testing.assert_array_equal(r1.uncertainty_30m, r2.uncertainty_30m)

    def test_9_missing_weather_fallback(self) -> None:
        eng = self._build_engine(empty_weather=True)
        for model_id in FORECAST_MODELS:
            res = eng.forecast_checkpoint("CAL01", 18, model_id=model_id)
            res.validate_invariants(self.terrain)
            self.assertEqual(res.weather_field.method, "empty_zero_fallback")

    def test_10_output_contract_schema(self) -> None:
        eng = self._build_engine()
        res = eng.forecast_checkpoint("CAL01", 18, model_id="physics_spread")
        df = res.to_dataframe()
        self.assertEqual(len(df), GRID_ROWS * GRID_COLS)
        self.assertEqual(tuple(df.columns), FORECAST_OUTPUT_COLUMNS)
        self.assertEqual(int(df["burnable"].sum()), int(self.terrain.burnable_mask.sum()))


if __name__ == "__main__":
    unittest.main()
