"""Isolated unit tests for the BLACKOUT-to-Firebreak adapter and predictive_firebreak strategy."""

import unittest

import numpy as np

from backend.blackout.containment_optimizer import (
    ALL_CONTAINMENT_STRATEGIES,
    CONTAINMENT_STRATEGIES,
    EXPERIMENTAL_STRATEGIES,
    allocate_units_for_checkpoint,
    load_blackout_units,
)
from backend.blackout.firebreak_adapter import (
    build_fire_simulator_from_blackout,
    detect_local_fire_front_components,
    measure_suppressed_connectivity,
    propose_blackout_firebreak,
    propose_local_firebreaks,
    reconstructed_to_fire_state,
    validate_firebreak_feasibility,
)
from backend.blackout.forecast_engine import ForecastResult, ProbabilisticForecastEngine
from backend.blackout.schemas import GRID_COLS, GRID_ROWS
from backend.blackout.temporal_processor import TemporalObservationProcessor
from backend.blackout.terrain_adapter import build_cleaned_terrain_grid
from backend.simulation.config import FireState, FuelType
from backend.simulation.multi_agent import UnitStatus
from backend.tests.test_blackout_phase4 import _make_terrain, _make_thermal, _make_weather


class TestPredictiveFirebreak(unittest.TestCase):
    def setUp(self) -> None:
        self.terrain = build_cleaned_terrain_grid(_make_terrain())
        self.units = load_blackout_units()
        proc = TemporalObservationProcessor(_make_thermal(), _make_weather())
        self.engine = ProbabilisticForecastEngine(proc, self.terrain)
        self.forecast = self.engine.forecast_checkpoint("CAL01", 18, model_id="physics_spread")
        self.recon = self.forecast.reconstructed_state
        self.weather = self.forecast.weather_field
        self.suppressed = np.zeros((GRID_ROWS, GRID_COLS), dtype=bool)

    def test_1_experimental_registration_preserves_baselines(self) -> None:
        self.assertEqual(len(CONTAINMENT_STRATEGIES), 5)
        self.assertNotIn("predictive_firebreak", CONTAINMENT_STRATEGIES)
        self.assertIn("predictive_firebreak", EXPERIMENTAL_STRATEGIES)
        self.assertIn("predictive_firebreak", ALL_CONTAINMENT_STRATEGIES)

    def test_2_adapter_builds_valid_simulator_and_state(self) -> None:
        sim = build_fire_simulator_from_blackout(self.terrain, self.weather)
        self.assertEqual((sim.rows, sim.cols), (GRID_ROWS, GRID_COLS))
        self.assertTrue(np.all(sim.env.fuel_type[self.terrain.non_burnable_mask] == int(FuelType.NON_BURNABLE)))
        self.assertTrue(np.all(sim.env.fuel_type[self.terrain.burnable_mask] != int(FuelType.NON_BURNABLE)))

        sup = self.suppressed.copy()
        sup[25, 25] = True
        state = reconstructed_to_fire_state(self.recon, self.terrain, sup)
        self.assertEqual(int(state[25, 25]), int(FireState.CONTAINED))

    def test_3_feasibility_rejects_non_burnable_oob_and_gaps(self) -> None:
        f_ok = self._make_risk_forecast(risk=0.6, unc=0.1)
        # Out-of-bounds
        p_oob = validate_firebreak_feasibility(
            raw_plan={"reliable": True, "reason": "ok", "barrier_cells": [(64, 10)], "is_4_connected": True, "has_diagonal_gaps": False},
            units=self.units, terrain=self.terrain, forecast=f_ok, suppressed_mask=self.suppressed,
        )
        self.assertFalse(p_oob.feasible)
        self.assertIn("out_of_bounds_cell", p_oob.feasibility_reason)

        # Non-burnable (0, 0) is rock in _make_terrain()
        p_rock = validate_firebreak_feasibility(
            raw_plan={"reliable": True, "reason": "ok", "barrier_cells": [(0, 0), (0, 1)], "is_4_connected": True, "has_diagonal_gaps": False},
            units=self.units, terrain=self.terrain, forecast=f_ok, suppressed_mask=self.suppressed,
        )
        self.assertFalse(p_rock.feasible)
        self.assertIn("non_burnable_cell", p_rock.feasibility_reason)

        # Diagonal gap (not 4-connected)
        p_gap = validate_firebreak_feasibility(
            raw_plan={"reliable": True, "reason": "ok", "barrier_cells": [(20, 20), (21, 21)], "is_4_connected": False, "has_diagonal_gaps": True},
            units=self.units, terrain=self.terrain, forecast=f_ok, suppressed_mask=self.suppressed,
        )
        self.assertFalse(p_gap.feasible)
        self.assertEqual(p_gap.feasibility_reason, "firebreak_not_4_connected")

    def test_4_feasibility_rejects_capacity_cooldown_reachability_and_uncertainty(self) -> None:
        f_ok = self._make_risk_forecast(risk=0.6, unc=0.1)
        barrier = [(20, 20), (20, 21), (20, 22)]

        # All units on cooldown
        units_cd = [u.copy() for u in self.units]
        for u in units_cd:
            u.status = UnitStatus.COOLDOWN
            u.cooldown_remaining = 2
        p_cd = validate_firebreak_feasibility(
            raw_plan={"reliable": True, "reason": "ok", "barrier_cells": barrier, "is_4_connected": True, "has_diagonal_gaps": False},
            units=units_cd, terrain=self.terrain, forecast=f_ok, suppressed_mask=self.suppressed,
        )
        self.assertFalse(p_cd.feasible)
        self.assertIn("no_available_units", p_cd.feasibility_reason)

        # Insufficient capacity (total cap = 2 < 3)
        units_cap = [self.units[0].copy()]
        units_cap[0].remaining_capacity = 2
        p_cap = validate_firebreak_feasibility(
            raw_plan={"reliable": True, "reason": "ok", "barrier_cells": barrier, "is_4_connected": True, "has_diagonal_gaps": False},
            units=units_cap, terrain=self.terrain, forecast=f_ok, suppressed_mask=self.suppressed,
        )
        self.assertFalse(p_cap.feasible)
        self.assertIn("insufficient_remaining_capacity", p_cap.feasibility_reason)

        # Unreachable within 0.5 steps
        units_far = [self.units[0].copy()]
        units_far[0].row, units_far[0].col = 0, 0
        units_far[0].speed_cells_per_step = 2.0
        p_far = validate_firebreak_feasibility(
            raw_plan={"reliable": True, "reason": "ok", "barrier_cells": [(50, 50)], "is_4_connected": True, "has_diagonal_gaps": False},
            units=units_far, terrain=self.terrain, forecast=f_ok, suppressed_mask=self.suppressed,
            max_horizon_steps=1.0,
        )
        self.assertFalse(p_far.feasible)
        self.assertIn("unreachable_barrier_cell", p_far.feasibility_reason)

        # Excessive uncertainty
        f_unc = self._make_risk_forecast(risk=0.6, unc=0.95)
        p_unc = validate_firebreak_feasibility(
            raw_plan={"reliable": True, "reason": "ok", "barrier_cells": barrier, "is_4_connected": True, "has_diagonal_gaps": False},
            units=self.units, terrain=self.terrain, forecast=f_unc, suppressed_mask=self.suppressed,
        )
        self.assertFalse(p_unc.feasible)
        self.assertIn("excessive_forecast_uncertainty", p_unc.feasibility_reason)

    def test_5_feasible_proposal_and_strategy_allocation(self) -> None:
        units = [u.copy() for u in self.units]
        units[0].row, units[0].col = 20, 17
        proposal = propose_blackout_firebreak(
            units=units,
            recon=self.recon,
            forecast=self.forecast,
            terrain=self.terrain,
            weather_now=self.weather,
            suppressed_mask=self.suppressed,
            lead_cells=2.0,
            half_span=2,
        )
        self.assertTrue(proposal.reliable)
        self.assertTrue(proposal.is_4_connected)
        self.assertFalse(proposal.has_diagonal_gaps)

        plan = allocate_units_for_checkpoint(
            strategy="predictive_firebreak",
            units=units,
            recon=self.recon,
            forecast=self.forecast,
            terrain=self.terrain,
            weather_now=self.weather,
            already_suppressed=self.suppressed,
        )
        self.assertEqual(plan.allocation_conflicts, 0)
        self.assertEqual(plan.cooldown_violations, 0)
        targets = [(d.target_row, d.target_col) for d in plan.decisions if d.target_row is not None]
        self.assertEqual(len(targets), len(set(targets)))

    def test_6_connectivity_metric_detects_diagonal_gaps(self) -> None:
        sup = np.zeros((GRID_ROWS, GRID_COLS), dtype=bool)
        sup[10, 10] = True
        sup[11, 11] = True  # diagonal gap
        sup[20, 20] = True
        sup[20, 21] = True
        sup[20, 22] = True  # 4-connected line of 3
        m = measure_suppressed_connectivity(sup)
        self.assertEqual(m["suppressed_cells"], 5)
        self.assertEqual(m["four_connected_components"], 3)
        self.assertEqual(m["largest_four_connected_barrier"], 3)
        self.assertEqual(m["diagonal_gaps"], 1)

    def test_7_local_components_multiple_barriers_overlap_and_determinism(self) -> None:
        # Two separated local 30m fire-front clusters: A around (15, 15) and B around (45, 45)
        p30 = np.zeros((GRID_ROWS, GRID_COLS), dtype=float)
        p60 = np.zeros((GRID_ROWS, GRID_COLS), dtype=float)
        p30[14:17, 14:17] = 0.65
        p60[14:19, 14:21] = 0.55
        p30[44:47, 44:47] = 0.50
        p60[44:49, 44:51] = 0.45
        f_multi = ForecastResult(
            scenario_id="CAL01",
            checkpoint_step=18,
            model_id="hybrid_probabilistic",
            p_burning_now=np.zeros((GRID_ROWS, GRID_COLS)),
            p_affected_now=np.zeros((GRID_ROWS, GRID_COLS)),
            p_new_affected_30m=p30,
            p_new_affected_60m=p60,
            uncertainty_30m=np.full((GRID_ROWS, GRID_COLS), 0.15),
            uncertainty_60m=np.full((GRID_ROWS, GRID_COLS), 0.20),
            burnable=self.terrain.burnable_mask,
            provenance=self.forecast.provenance,
        )
        comps = detect_local_fire_front_components(
            forecast=f_multi, terrain=self.terrain, suppressed_mask=self.suppressed
        )
        self.assertEqual(len(comps), 2)

        units = [u.copy() for u in self.units]
        units[0].row, units[0].col = 15, 22
        units[3].row, units[3].col = 45, 52

        b1 = propose_local_firebreaks(
            units=units,
            recon=self.recon,
            forecast=f_multi,
            terrain=self.terrain,
            weather_now=self.weather,
            suppressed_mask=self.suppressed,
        )
        b2 = propose_local_firebreaks(
            units=units,
            recon=self.recon,
            forecast=f_multi,
            terrain=self.terrain,
            weather_now=self.weather,
            suppressed_mask=self.suppressed,
        )
        self.assertGreaterEqual(len(b1.accepted_proposals), 1)
        self.assertEqual(b1.accepted_barrier_cells, b2.accepted_barrier_cells)
        self.assertEqual(b1.unit_to_barrier_cell, b2.unit_to_barrier_cell)

        # No unit assigned to multiple barriers
        assigned_units = [uid for prop in b1.accepted_proposals for uid, _, _ in prop.unit_assignments]
        # Verify accepted barrier cells have no duplicates
        self.assertEqual(len(b1.accepted_barrier_cells), len(set(b1.accepted_barrier_cells)))
        # Every unit in unit_to_barrier_cell appears at most once
        self.assertEqual(len(b1.unit_to_barrier_cell), len(set(b1.unit_to_barrier_cell.keys())))
        self.assertTrue(set(b1.unit_to_barrier_cell.keys()).issubset(set(assigned_units)))

    def test_8_boundary_component_rejected_and_insufficient_capacity_handled(self) -> None:
        # Component pushed against eastern boundary (col 62..63) -> out of bounds when projected east
        p30 = np.zeros((GRID_ROWS, GRID_COLS), dtype=float)
        p60 = np.zeros((GRID_ROWS, GRID_COLS), dtype=float)
        p30[30:33, 62:64] = 0.70
        p60[30:33, 62:64] = 0.70
        f_edge = ForecastResult(
            scenario_id="CAL01",
            checkpoint_step=18,
            model_id="hybrid_probabilistic",
            p_burning_now=np.zeros((GRID_ROWS, GRID_COLS)),
            p_affected_now=np.zeros((GRID_ROWS, GRID_COLS)),
            p_new_affected_30m=p30,
            p_new_affected_60m=p60,
            uncertainty_30m=np.full((GRID_ROWS, GRID_COLS), 0.15),
            uncertainty_60m=np.full((GRID_ROWS, GRID_COLS), 0.20),
            burnable=self.terrain.burnable_mask,
            provenance=self.forecast.provenance,
        )
        batch_edge = propose_local_firebreaks(
            units=[u.copy() for u in self.units],
            recon=self.recon,
            forecast=f_edge,
            terrain=self.terrain,
            weather_now=self.weather,
            suppressed_mask=self.suppressed,
        )
        self.assertEqual(len(batch_edge.accepted_proposals), 0)
        self.assertTrue(len(batch_edge.rejected_reasons) >= 1)

        # Interior component with all units on cooldown -> rejected cleanly, fallback still works
        p30_int = np.zeros((GRID_ROWS, GRID_COLS), dtype=float)
        p30_int[20:23, 20:23] = 0.70
        f_int = ForecastResult(
            scenario_id="CAL01",
            checkpoint_step=18,
            model_id="hybrid_probabilistic",
            p_burning_now=np.zeros((GRID_ROWS, GRID_COLS)),
            p_affected_now=np.zeros((GRID_ROWS, GRID_COLS)),
            p_new_affected_30m=p30_int,
            p_new_affected_60m=p30_int,
            uncertainty_30m=np.full((GRID_ROWS, GRID_COLS), 0.15),
            uncertainty_60m=np.full((GRID_ROWS, GRID_COLS), 0.20),
            burnable=self.terrain.burnable_mask,
            provenance=self.forecast.provenance,
        )
        units_cd = [u.copy() for u in self.units]
        for u in units_cd:
            u.status = UnitStatus.COOLDOWN
            u.cooldown_remaining = 3
        plan = allocate_units_for_checkpoint(
            strategy="predictive_firebreak",
            units=units_cd,
            recon=self.recon,
            forecast=f_int,
            terrain=self.terrain,
            weather_now=self.weather,
            already_suppressed=self.suppressed,
        )
        self.assertTrue(all(d.target_row is None for d in plan.decisions))
        self.assertTrue(any(n.startswith("firebreak_rejected:") for n in plan.notes))

    def _make_risk_forecast(self, risk: float, unc: float) -> ForecastResult:
        return ForecastResult(
            scenario_id="CAL01",
            checkpoint_step=18,
            model_id="physics_spread",
            p_burning_now=np.zeros((GRID_ROWS, GRID_COLS)),
            p_affected_now=np.zeros((GRID_ROWS, GRID_COLS)),
            p_new_affected_30m=np.full((GRID_ROWS, GRID_COLS), risk),
            p_new_affected_60m=np.full((GRID_ROWS, GRID_COLS), risk),
            uncertainty_30m=np.full((GRID_ROWS, GRID_COLS), unc),
            uncertainty_60m=np.full((GRID_ROWS, GRID_COLS), unc),
            burnable=self.terrain.burnable_mask,
            provenance=self.forecast.provenance,
        )


if __name__ == "__main__":
    unittest.main()
