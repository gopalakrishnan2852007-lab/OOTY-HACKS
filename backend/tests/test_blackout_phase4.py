"""Dedicated unit tests for BLACKOUT Phase 4 uncertainty-aware containment optimizer."""

import unittest

import numpy as np
import pandas as pd

from backend.blackout.containment_optimizer import (
    ALL_CONTAINMENT_STRATEGIES,
    CONTAINMENT_STRATEGIES,
    allocate_units_for_checkpoint,
    load_blackout_units,
    step_units_one_timestep,
)
from backend.blackout.forecast_engine import ForecastResult, ProbabilisticForecastEngine
from backend.blackout.schemas import GRID_COLS, GRID_ROWS, cell_id_to_row_col, row_col_to_cell_id
from backend.blackout.temporal_processor import TemporalObservationProcessor
from backend.blackout.terrain_adapter import build_cleaned_terrain_grid
from backend.simulation.multi_agent import UnitStatus


def _make_terrain() -> pd.DataFrame:
    rows = []
    for r in range(GRID_ROWS):
        for c in range(GRID_COLS):
            cid = row_col_to_cell_id(r, c)
            lc = "rock" if (r < 3 and c < 3) else "shrub"
            rows.append(
                {
                    "cell_id": cid,
                    "row": r,
                    "col": c,
                    "x_m": float(c * 100.0),
                    "y_m": float(r * 100.0),
                    "elevation": 100.0 + r * 0.5,
                    "elevation_unit": "m",
                    "slope_deg": 12.0,
                    "aspect_deg": 90.0,
                    "land_cover": lc,
                    "fuel_density": np.nan if lc == "rock" else 0.8,
                    "fuel_moisture": np.nan if lc == "rock" else 0.2,
                }
            )
    return pd.DataFrame(rows)


def _make_thermal(*, include_future: bool = False) -> pd.DataFrame:
    recs = [
        {
            "packet_id": "TH_1",
            "scenario_id": "CAL01",
            "source_id": "SAT_THERMAL_A",
            "cell_id": "C2015",
            "event_step": 18,
            "available_step": 18,
            "thermal_value": 0.92,
            "thermal_unit": "fraction",
            "quality_hint": 0.9,
        },
        {
            "packet_id": "TH_2",
            "scenario_id": "CAL01",
            "source_id": "SAT_THERMAL_A",
            "cell_id": "C2016",
            "event_step": 18,
            "available_step": 18,
            "thermal_value": 0.88,
            "thermal_unit": "fraction",
            "quality_hint": 0.9,
        },
    ]
    if include_future:
        recs.append(
            {
                "packet_id": "TH_FUTURE",
                "scenario_id": "CAL01",
                "source_id": "SAT_THERMAL_A",
                "cell_id": row_col_to_cell_id(10, 10),
                "event_step": 19,
                "available_step": 24,
                "thermal_value": 0.99,
                "thermal_unit": "fraction",
                "quality_hint": 0.99,
            }
        )
    return pd.DataFrame(recs)


def _make_weather() -> pd.DataFrame:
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
                "wind_speed": 36.0,
                "speed_unit": "km/h",
                "wind_from_deg": 270.0,
                "temp_c": 32.0,
                "humidity_pct": 20.0,
                "quality_hint": 0.9,
            }
        ]
    )


class TestBlackoutPhase4(unittest.TestCase):
    def setUp(self) -> None:
        self.terrain = build_cleaned_terrain_grid(_make_terrain())
        self.units = load_blackout_units()
        proc = TemporalObservationProcessor(_make_thermal(), _make_weather())
        self.engine = ProbabilisticForecastEngine(proc, self.terrain)
        self.forecast = self.engine.forecast_checkpoint("CAL01", 18, model_id="physics_spread")
        self.recon = self.forecast.reconstructed_state
        self.weather = self.forecast.weather_field

    def test_1_and_11_exact_six_units_and_fractional_cooldowns(self) -> None:
        self.assertEqual(len(self.units), 6)
        cd_map = {u.unit_id: u.cooldown_steps for u in self.units}
        self.assertEqual(cd_map["U3"], 5)
        self.assertEqual(cd_map["U4"], 3)
        self.assertEqual(cd_map["U6"], 4)

    def test_2_resource_availability_and_cooldown_enforcement(self) -> None:
        units = [u.copy() for u in self.units]
        units[0].status = UnitStatus.COOLDOWN
        units[0].cooldown_remaining = 3
        units[1].remaining_capacity = 0
        plan = allocate_units_for_checkpoint(
            strategy="uncertainty_aware",
            units=units,
            recon=self.recon,
            forecast=self.forecast,
            terrain=self.terrain,
            weather_now=self.weather,
        )
        d_map = {d.unit_id: d for d in plan.decisions}
        self.assertIsNone(d_map["U1"].target_row)
        self.assertIsNone(d_map["U2"].target_row)
        self.assertEqual(plan.cooldown_violations, 0)

    def test_3_capacity_and_cooldown_transition_on_suppression(self) -> None:
        units = [u.copy() for u in self.units]
        u = units[0]
        u.row, u.col = 31, 31
        u.remaining_capacity = 1
        suppressed = np.zeros((GRID_ROWS, GRID_COLS), dtype=bool)
        plan = allocate_units_for_checkpoint(
            strategy="probability_greedy",
            units=units,
            recon=self.recon,
            forecast=self.forecast,
            terrain=self.terrain,
            weather_now=self.weather,
        )
        _, cd_viol = step_units_one_timestep(units, plan.decisions, self.terrain, suppressed)
        self.assertEqual(cd_viol, 0)
        self.assertEqual(u.remaining_capacity, 0)
        self.assertEqual(u.status, UnitStatus.COOLDOWN)
        self.assertEqual(u.cooldown_remaining, u.cooldown_steps)

    def test_4_movement_constraints_and_grid_bounds(self) -> None:
        units = [u.copy() for u in self.units]
        suppressed = np.zeros((GRID_ROWS, GRID_COLS), dtype=bool)
        plan = allocate_units_for_checkpoint(
            strategy="uncertainty_aware",
            units=units,
            recon=self.recon,
            forecast=self.forecast,
            terrain=self.terrain,
            weather_now=self.weather,
        )
        for u_before, u in zip(self.units, units):
            step_units_one_timestep([u], plan.decisions, self.terrain, suppressed)
            step_d = float(np.hypot(u.row - u_before.row, u.col - u_before.col))
            # Allow rounding tolerance of +1 cell on diagonal discrete grid snap
            self.assertLessEqual(step_d, u.speed_cells_per_step + 1.0)
            self.assertTrue(0 <= u.row < GRID_ROWS and 0 <= u.col < GRID_COLS)

    def test_5_no_duplicate_allocations(self) -> None:
        for strat in CONTAINMENT_STRATEGIES:
            plan = allocate_units_for_checkpoint(
                strategy=strat,
                units=[u.copy() for u in self.units],
                recon=self.recon,
                forecast=self.forecast,
                terrain=self.terrain,
                weather_now=self.weather,
            )
            self.assertEqual(plan.allocation_conflicts, 0)
            targets = [
                (d.target_row, d.target_col)
                for d in plan.decisions
                if d.target_row is not None
            ]
            self.assertEqual(len(targets), len(set(targets)))

    def test_6_uncertainty_changes_and_zero_risk_high_uncertainty_rejected(self) -> None:
        # Zero out all fire risk everywhere; set high uncertainty on (40, 40)
        f_zero = ForecastResult(
            scenario_id="CAL01",
            checkpoint_step=18,
            model_id="physics_spread",
            p_burning_now=np.zeros((GRID_ROWS, GRID_COLS)),
            p_affected_now=np.zeros((GRID_ROWS, GRID_COLS)),
            p_new_affected_30m=np.zeros((GRID_ROWS, GRID_COLS)),
            p_new_affected_60m=np.zeros((GRID_ROWS, GRID_COLS)),
            uncertainty_30m=np.full((GRID_ROWS, GRID_COLS), 0.95),
            uncertainty_60m=np.full((GRID_ROWS, GRID_COLS), 0.98),
            burnable=self.terrain.burnable_mask,
            provenance=self.forecast.provenance,
        )
        r_zero = self.recon
        r_zero_p = r_zero.p_burning.copy()
        r_zero.p_burning = np.zeros((GRID_ROWS, GRID_COLS))
        try:
            plan = allocate_units_for_checkpoint(
                strategy="uncertainty_aware",
                units=[u.copy() for u in self.units],
                recon=r_zero,
                forecast=f_zero,
                terrain=self.terrain,
                weather_now=self.weather,
            )
            for d in plan.decisions:
                self.assertIsNone(d.target_row)
        finally:
            r_zero.p_burning = r_zero_p

    def test_7_conflicting_forecast_ensemble_penalty(self) -> None:
        # Two cells with identical mean benefit, but cell A has high ensemble variance
        m1 = np.zeros((GRID_ROWS, GRID_COLS))
        m2 = np.zeros((GRID_ROWS, GRID_COLS))
        m1[20, 20], m2[20, 20] = 0.8, 0.8  # mean=0.8, std=0.0
        m1[20, 21], m2[20, 21] = 1.6, 0.0  # mean=0.8, std=0.8
        ens_mean = 0.5 * (m1 + m2)
        ens_std = np.std(np.stack([m1, m2], axis=0), axis=0)
        u = self.units[0].copy()
        u.row, u.col = 20, 20
        plan = allocate_units_for_checkpoint(
            strategy="robust_ensemble",
            units=[u],
            recon=self.recon,
            forecast=self.forecast,
            terrain=self.terrain,
            weather_now=self.weather,
            ensemble_mean_std=(ens_mean, ens_std, [m1, m2]),
        )
        self.assertEqual((plan.decisions[0].target_row, plan.decisions[0].target_col), (20, 20))

    def test_8_determinism(self) -> None:
        for strat in CONTAINMENT_STRATEGIES:
            p1 = allocate_units_for_checkpoint(
                strategy=strat,
                units=[u.copy() for u in self.units],
                recon=self.recon,
                forecast=self.forecast,
                terrain=self.terrain,
                weather_now=self.weather,
            )
            p2 = allocate_units_for_checkpoint(
                strategy=strat,
                units=[u.copy() for u in self.units],
                recon=self.recon,
                forecast=self.forecast,
                terrain=self.terrain,
                weather_now=self.weather,
            )
            self.assertEqual(
                [(d.target_row, d.target_col, d.utility) for d in p1.decisions],
                [(d.target_row, d.target_col, d.utility) for d in p2.decisions],
            )

    def test_9_no_future_data_leakage(self) -> None:
        proc_fut = TemporalObservationProcessor(_make_thermal(include_future=True), _make_weather())
        eng_fut = ProbabilisticForecastEngine(proc_fut, self.terrain)
        f_fut = eng_fut.forecast_checkpoint("CAL01", 18, model_id="physics_spread")
        p_clean = allocate_units_for_checkpoint(
            strategy="uncertainty_aware",
            units=[u.copy() for u in self.units],
            recon=self.recon,
            forecast=self.forecast,
            terrain=self.terrain,
            weather_now=self.weather,
        )
        p_fut = allocate_units_for_checkpoint(
            strategy="uncertainty_aware",
            units=[u.copy() for u in self.units],
            recon=f_fut.reconstructed_state,
            forecast=f_fut,
            terrain=self.terrain,
            weather_now=f_fut.weather_field,
        )
        self.assertEqual(
            [(d.target_row, d.target_col) for d in p_clean.decisions],
            [(d.target_row, d.target_col) for d in p_fut.decisions],
        )

    def test_10_no_non_burnable_containment_targets(self) -> None:
        for strat in ALL_CONTAINMENT_STRATEGIES:
            plan = allocate_units_for_checkpoint(
                strategy=strat,
                units=[u.copy() for u in self.units],
                recon=self.recon,
                forecast=self.forecast,
                terrain=self.terrain,
                weather_now=self.weather,
            )
            for d in plan.decisions:
                if d.target_row is not None:
                    self.assertTrue(self.terrain.burnable_mask[d.target_row, d.target_col])

    def test_12_joint_assignment_beats_greedy_on_swap_scenario(self) -> None:
        u1 = self.units[0].copy()
        u2 = self.units[1].copy()
        u1.row, u1.col, u1.speed_cells_per_step, u1.operating_range_cells = 20, 15, 1.0, 0.0
        u2.row, u2.col, u2.speed_cells_per_step, u2.operating_range_cells = 20, 17, 1.0, 0.0

        p30 = np.zeros((GRID_ROWS, GRID_COLS), dtype=float)
        p60 = np.zeros((GRID_ROWS, GRID_COLS), dtype=float)
        # Cell A=(20,16): dist 1 from both U1 and U2; Cell B=(20,14): dist 1 from U1, dist 3 from U2
        p30[20, 16], p60[20, 16] = 1.0, 1.0
        p30[20, 14], p60[20, 14] = 0.90, 0.90

        f_swap = ForecastResult(
            scenario_id="CAL01",
            checkpoint_step=18,
            model_id="physics_spread",
            p_burning_now=np.zeros((GRID_ROWS, GRID_COLS), dtype=float),
            p_affected_now=np.zeros((GRID_ROWS, GRID_COLS), dtype=float),
            p_new_affected_30m=p30,
            p_new_affected_60m=p60,
            uncertainty_30m=np.zeros((GRID_ROWS, GRID_COLS), dtype=float),
            uncertainty_60m=np.zeros((GRID_ROWS, GRID_COLS), dtype=float),
            burnable=self.terrain.burnable_mask,
            provenance=self.forecast.provenance,
        )

        greedy_plan = allocate_units_for_checkpoint(
            strategy="uncertainty_aware",
            units=[u1.copy(), u2.copy()],
            recon=self.recon,
            forecast=f_swap,
            terrain=self.terrain,
            weather_now=self.weather,
        )
        joint_plan = allocate_units_for_checkpoint(
            strategy="joint_assignment",
            units=[u1.copy(), u2.copy()],
            recon=self.recon,
            forecast=f_swap,
            terrain=self.terrain,
            weather_now=self.weather,
        )

        g_map = {d.unit_id: d for d in greedy_plan.decisions}
        j_map = {d.unit_id: d for d in joint_plan.decisions}
        self.assertEqual((g_map[u1.unit_id].target_row, g_map[u1.unit_id].target_col), (20, 16))
        self.assertEqual((g_map[u2.unit_id].target_row, g_map[u2.unit_id].target_col), (20, 14))
        self.assertEqual((j_map[u1.unit_id].target_row, j_map[u1.unit_id].target_col), (20, 14))
        self.assertEqual((j_map[u2.unit_id].target_row, j_map[u2.unit_id].target_col), (20, 16))

        greedy_total_util = sum(d.utility for d in greedy_plan.decisions)
        joint_total_util = sum(d.utility for d in joint_plan.decisions)
        self.assertGreater(joint_total_util, greedy_total_util)

    def test_13_joint_assignment_constraints_idle_and_determinism(self) -> None:
        self.assertEqual(len(CONTAINMENT_STRATEGIES), 5)
        self.assertIn("joint_assignment", ALL_CONTAINMENT_STRATEGIES)

        units = [u.copy() for u in self.units]
        units[0].status = UnitStatus.COOLDOWN
        units[0].cooldown_remaining = 2
        units[1].remaining_capacity = 0

        p1 = allocate_units_for_checkpoint(
            strategy="joint_assignment",
            units=[u.copy() for u in units],
            recon=self.recon,
            forecast=self.forecast,
            terrain=self.terrain,
            weather_now=self.weather,
        )
        p2 = allocate_units_for_checkpoint(
            strategy="joint_assignment",
            units=[u.copy() for u in units],
            recon=self.recon,
            forecast=self.forecast,
            terrain=self.terrain,
            weather_now=self.weather,
        )
        self.assertEqual(p1.allocation_conflicts, 0)
        self.assertEqual(p1.cooldown_violations, 0)
        d_map = {d.unit_id: d for d in p1.decisions}
        self.assertIsNone(d_map["U1"].target_row)
        self.assertIsNone(d_map["U2"].target_row)
        targets = [(d.target_row, d.target_col) for d in p1.decisions if d.target_row is not None]
        self.assertEqual(len(targets), len(set(targets)))
        self.assertEqual(
            [(d.target_row, d.target_col, d.utility) for d in p1.decisions],
            [(d.target_row, d.target_col, d.utility) for d in p2.decisions],
        )

        # Zero-risk high-uncertainty grid -> all units must choose dummy idle assignment
        f_zero = ForecastResult(
            scenario_id="CAL01",
            checkpoint_step=18,
            model_id="physics_spread",
            p_burning_now=np.zeros((GRID_ROWS, GRID_COLS)),
            p_affected_now=np.zeros((GRID_ROWS, GRID_COLS)),
            p_new_affected_30m=np.zeros((GRID_ROWS, GRID_COLS)),
            p_new_affected_60m=np.zeros((GRID_ROWS, GRID_COLS)),
            uncertainty_30m=np.full((GRID_ROWS, GRID_COLS), 0.95),
            uncertainty_60m=np.full((GRID_ROWS, GRID_COLS), 0.98),
            burnable=self.terrain.burnable_mask,
            provenance=self.forecast.provenance,
        )
        r_zero_p = self.recon.p_burning.copy()
        self.recon.p_burning = np.zeros((GRID_ROWS, GRID_COLS))
        try:
            p_idle = allocate_units_for_checkpoint(
                strategy="joint_assignment",
                units=[u.copy() for u in self.units],
                recon=self.recon,
                forecast=f_zero,
                terrain=self.terrain,
                weather_now=self.weather,
            )
            for d in p_idle.decisions:
                self.assertIsNone(d.target_row)
        finally:
            self.recon.p_burning = r_zero_p


if __name__ == "__main__":
    unittest.main()
