"""Comprehensive tests for the FIRELINE AI multi-agent firefighting engine.

Covers:
    - Unit initialisation and parameter validation
    - Valid and invalid status transitions
    - Grid boundary movement and no-teleportation invariant
    - Actual Euclidean travel distance calculations (cells and metres)
    - Connected fire incident clustering & target identification
    - Nearest-fire conventional assignment
    - Prevention of duplicate target assignments across units
    - Suppression capacity, operating range, and FireSimulator state updates
    - Cooldown and base-return refill behaviour
    - Predictive interception strategy & explicit fallback when prediction unavailable
    - Deterministic seed reproducibility & strategy comparison
"""

from __future__ import annotations

import pathlib
import unittest

import numpy as np

from backend.data.adapter import StandardizedEnvironment
from backend.data.synthetic_generator import SyntheticEnvironmentGenerator
from backend.simulation.config import FireState, SpreadModelConfig
from backend.simulation.fire_simulator import FireSimulator
from backend.simulation.multi_agent import (
    FirefightingUnit,
    IncidentBarrierPlan,
    MultiAgentCoordinator,
    PredictiveV2Config,
    PredictiveV2_1Config,
    PredictiveV2_2Config,
    PredictiveV2_3Config,
    PredictiveV2_4Config,
    UnitStatus,
    evaluate_direct_attack_gate,
    evaluate_per_incident_gates,
    _barrier_nose_priority,
    _check_4_connected,
    compare_strategies,
    detect_barrier_penetration,
    identify_fire_targets,
    move_unit_toward,
    plan_contiguous_firebreak,
    update_incident_barrier_plans,
)


def _make_uniform_sim(
    rows: int = 16,
    cols: int = 16,
    wind_speed_ms: float = 8.0,
    wind_direction_deg: float = 270.0,
    fuel_moisture: float = 0.15,
) -> FireSimulator:
    gen = SyntheticEnvironmentGenerator(seed=42)
    full = gen.generate(base_wind_speed_ms=wind_speed_ms, base_wind_direction_deg=wind_direction_deg)
    env = StandardizedEnvironment(
        elevation_m=np.full((rows, cols), 1000.0),
        slope_deg=np.zeros((rows, cols)),
        vegetation_density=np.full((rows, cols), 0.75),
        fuel_type=np.full((rows, cols), 2, dtype=np.int32),
        fuel_moisture=np.full((rows, cols), fuel_moisture),
        temperature_c=np.full((rows, cols), 28.0),
        humidity_pct=np.full((rows, cols), 30.0),
        wind_speed_ms=np.full((rows, cols), wind_speed_ms),
        wind_direction_deg=np.full((rows, cols), wind_direction_deg),
        source_name="test_uniform",
        is_synthetic=True,
        grid_rows=rows,
        grid_cols=cols,
        cell_size_m=100.0,
        timestep_minutes=10,
    )
    del full
    return FireSimulator(env, SpreadModelConfig())


class TestMultiAgentEngine(unittest.TestCase):
    def test_1_unit_initialisation_and_validation(self):
        u = FirefightingUnit(unit_id="U1", row=2, col=3, speed_cells_per_step=2.5, suppression_capacity=5)
        self.assertEqual(u.status, UnitStatus.AVAILABLE)
        self.assertEqual(u.remaining_capacity, 5)
        self.assertEqual(u.base_position, (2, 3))
        self.assertEqual(u.travel_distance_cells, 0.0)
        self.assertEqual(u.cooldown_remaining, 0)

        with self.assertRaises(ValueError):
            FirefightingUnit(unit_id="", row=0, col=0)
        with self.assertRaises(ValueError):
            FirefightingUnit(unit_id="bad_speed", row=0, col=0, speed_cells_per_step=0.0)
        with self.assertRaises(ValueError):
            FirefightingUnit(unit_id="bad_cap", row=0, col=0, suppression_capacity=0)
        with self.assertRaises(ValueError):
            FirefightingUnit(unit_id="bad_rem", row=0, col=0, suppression_capacity=3, remaining_capacity=5)
        with self.assertRaises(ValueError):
            FirefightingUnit(unit_id="bad_cd", row=0, col=0, cooldown_steps=-1)

        # Duplicate unit IDs rejected by coordinator
        sim = _make_uniform_sim()
        coord = MultiAgentCoordinator(sim)
        s0 = sim.create_initial_state(((8, 8),))
        with self.assertRaisesRegex(ValueError, "Duplicate unit_id"):
            coord.run(s0, [FirefightingUnit("DUP", 1, 1), FirefightingUnit("DUP", 2, 2)], num_steps=2)

    def test_2_valid_and_invalid_status_transitions(self):
        u = FirefightingUnit("U1", 0, 0)
        u.transition_to(UnitStatus.MOVING)
        u.transition_to(UnitStatus.FIGHTING)
        u.transition_to(UnitStatus.COOLDOWN)
        u.transition_to(UnitStatus.RETURNING)
        u.transition_to(UnitStatus.AVAILABLE)
        self.assertEqual(u.status, UnitStatus.AVAILABLE)

        # COOLDOWN cannot jump straight to FIGHTING or MOVING
        u.transition_to(UnitStatus.FIGHTING)
        u.transition_to(UnitStatus.COOLDOWN)
        with self.assertRaisesRegex(ValueError, "Invalid status transition"):
            u.transition_to(UnitStatus.FIGHTING)
        with self.assertRaisesRegex(ValueError, "Invalid status transition"):
            u.transition_to(UnitStatus.MOVING)

    def test_3_grid_boundary_no_teleport_and_travel_distance(self):
        u = FirefightingUnit("U1", 0, 0, speed_cells_per_step=2.0)
        # Invalid out-of-bounds target must raise ValueError
        with self.assertRaisesRegex(ValueError, "outside grid"):
            move_unit_toward(u, (20, 0), rows=16, cols=16, cell_size_m=100.0)
        with self.assertRaisesRegex(ValueError, "outside grid"):
            move_unit_toward(u, (-1, 0), rows=16, cols=16, cell_size_m=100.0)

        # Move diagonally toward (15, 15) — speed cap is 2.0 cells/step (no teleport!)
        d_cells, d_m = move_unit_toward(u, (15, 15), rows=16, cols=16, cell_size_m=100.0)
        self.assertLessEqual(d_cells, 2.0 + 1e-9)
        self.assertGreater(d_cells, 0.0)
        self.assertAlmostEqual(d_m, d_cells * 100.0, places=6)
        self.assertTrue(0 <= u.row < 16 and 0 <= u.col < 16)
        self.assertAlmostEqual(u.travel_distance_cells, d_cells, places=6)
        self.assertAlmostEqual(u.travel_distance_m, d_m, places=6)

        # Verify unit reaches (15, 15) in finite bounded steps without ever exceeding speed
        for _ in range(20):
            sc, sm = move_unit_toward(u, (15, 15), rows=16, cols=16, cell_size_m=100.0)
            self.assertLessEqual(sc, 2.0 + 1e-9)
            self.assertAlmostEqual(sm, sc * 100.0, places=6)
            if (u.row, u.col) == (15, 15):
                break
        self.assertEqual((u.row, u.col), (15, 15))

    def test_4_nearest_fire_assignment_and_no_duplicate_targets(self):
        sim = _make_uniform_sim()
        # Two burning cells -> two incidents
        state = sim.create_initial_state(((2, 2), (2, 3), (12, 12)))
        targets = identify_fire_targets(sim, state)
        # (2,2) & (2,3) cluster into 1 incident; (12,12) is incident 2
        self.assertEqual(targets["incident_count"], 2)

        units = [
            FirefightingUnit("U_north", 1, 2, speed_cells_per_step=1.0),
            FirefightingUnit("U_north_2", 1, 3, speed_cells_per_step=1.0),
            FirefightingUnit("U_south", 13, 12, speed_cells_per_step=1.0),
        ]
        coord = MultiAgentCoordinator(sim)
        res = coord.run(state, units, num_steps=1, strategy="conventional_nearest", seed=7)
        assigned = [tuple(u["assigned_target"]) for u in res.step_logs[0]["units"] if u["assigned_target"] is not None]
        # No duplicate assignments among units
        self.assertEqual(len(assigned), len(set(assigned)))

        # Check nearest matching before suppression
        u_map = {u.unit_id: u for u in coord._validate_units(units)}
        reserved = set()
        coord._assign_conventional(list(u_map.values()), targets, reserved)
        self.assertEqual(u_map["U_south"].assigned_target, (12, 12))
        self.assertIn(u_map["U_north"].assigned_target, {(2, 2), (2, 3)})
        self.assertNotEqual(u_map["U_north"].assigned_target, u_map["U_north_2"].assigned_target)

    def test_5_suppression_capacity_range_cooldown_and_base_return(self):
        sim = _make_uniform_sim(wind_speed_ms=0.0, fuel_moisture=0.45)
        state = sim.create_initial_state(((5, 5),))
        # Unit starts at (5, 0) (distance 5 from fire) with speed 2.0, range 1.0, capacity 1, cooldown 2
        # so MOVING, COOLDOWN, RETURNING (multi-step), and AVAILABLE refill are all logged.
        unit = FirefightingUnit(
            "U1",
            row=5,
            col=0,
            speed_cells_per_step=2.0,
            suppression_capacity=1,
            operating_range_cells=1.0,
            cooldown_steps=2,
        )
        coord = MultiAgentCoordinator(sim)
        res = coord.run(state, [unit], num_steps=8, strategy="conventional_nearest", seed=12)

        statuses = [log["units"][0]["status"] for log in res.step_logs]
        self.assertIn("MOVING", statuses)
        self.assertIn("COOLDOWN", statuses)
        self.assertIn("RETURNING", statuses)
        self.assertEqual(statuses[-1], "AVAILABLE")
        self.assertEqual(res.final_units[0].remaining_capacity, 1)
        self.assertEqual((res.final_units[0].row, res.final_units[0].col), (5, 0))
        total_suppressed = res.summary["total_cells_suppressed"]
        self.assertGreaterEqual(total_suppressed, 1)
        # Actual FireSimulator state contains FireState.CONTAINED (3)
        self.assertGreaterEqual(int(np.sum(res.states[-1] == int(FireState.CONTAINED))), 1)

        # Verify suppression actions logged affected cell & state transition
        all_actions = [a for log in res.step_logs for a in log["suppression_actions"]]
        self.assertGreaterEqual(len(all_actions), 1)
        self.assertEqual(all_actions[0]["new_state"], int(FireState.CONTAINED))
        self.assertEqual(all_actions[0]["unit_id"], "U1")

    def test_6_predictive_interception_and_honest_fallback(self):
        # Case A: Active spread with strong West wind -> predictive assigns interception without fallback
        sim_windy = _make_uniform_sim(wind_speed_ms=10.0, wind_direction_deg=270.0)
        s0 = sim_windy.create_initial_state(((8, 4),))
        units = [
            FirefightingUnit("A", 6, 8, speed_cells_per_step=2.0, suppression_capacity=3),
            FirefightingUnit("B", 10, 8, speed_cells_per_step=2.0, suppression_capacity=3),
        ]
        coord = MultiAgentCoordinator(sim_windy)
        res_pred = coord.run(s0, units, num_steps=4, strategy="predictive_interception", seed=42)
        self.assertEqual(res_pred.step_logs[0]["strategy_executed"], "predictive_interception")
        self.assertFalse(res_pred.step_logs[0]["fallback_used"])

        # Case B: No active burning cells -> explicit fallback to conventional with recorded reason
        s_empty = np.full((16, 16), int(FireState.UNBURNED), dtype=np.int8)
        res_fb = coord.run(s_empty, units, num_steps=2, strategy="predictive_interception", seed=42)
        self.assertTrue(res_fb.step_logs[0]["fallback_used"])
        self.assertEqual(res_fb.step_logs[0]["strategy_executed"], "conventional_nearest")
        self.assertIn("no_active_burning_cells", res_fb.step_logs[0]["fallback_reason"])

    def test_7_reproducibility_and_existing_64x64_environment(self):
        env_csv = pathlib.Path("data/synthetic/environment.csv")
        self.assertTrue(env_csv.exists())
        env = StandardizedEnvironment.load_csv(env_csv, source_name="synthetic_env", is_synthetic=True)
        sim = FireSimulator(env, SpreadModelConfig())
        s0 = sim.create_initial_state(((32, 32),))
        units = [
            FirefightingUnit("ENG-1", 30, 36, speed_cells_per_step=2.0, suppression_capacity=4),
            FirefightingUnit("ENG-2", 34, 36, speed_cells_per_step=2.0, suppression_capacity=4),
            FirefightingUnit("ENG-3", 28, 30, speed_cells_per_step=2.5, suppression_capacity=4),
        ]
        coord = MultiAgentCoordinator(sim)
        r1 = coord.run(s0, units, num_steps=10, strategy="predictive_interception", seed=123)
        r2 = coord.run(s0, units, num_steps=10, strategy="predictive_interception", seed=123)
        self.assertTrue(np.array_equal(r1.states, r2.states))

    def test_36_v2_4_normalized_front_threat_ignores_large_low_prob_front(self):
        # Large front (>= 10 cells) with genuinely low spread probability (wet fuel, cool, humid)
        sim_mild = _make_uniform_sim(rows=24, cols=24, wind_speed_ms=4.0, wind_direction_deg=270.0)
        sim_mild.env.fuel_moisture[:] = 0.65
        sim_mild.env.humidity_pct[:] = 85.0
        sim_mild.env.temperature_c[:] = 12.0
        sim_mild.env.vegetation_density[:] = 0.15
        sim_mild._precompute_target_factors()
        s0 = sim_mild.create_initial_state(((12, 10), (12, 11), (12, 12), (13, 10), (13, 11)))
        ti = identify_fire_targets(sim_mild, s0)
        self.assertGreaterEqual(len(ti["fire_front_cells"]), 10)
        p_grid = sim_mild.compute_ignition_probabilities(s0)
        cfg = PredictiveV2_4Config()
        plans, _, _ = update_incident_barrier_plans(
            sim_mild, s0, ti["incidents"], [], step_idx=1, next_plan_id=1, cfg=cfg, enable_penetration_check=True
        )
        g = evaluate_per_incident_gates(
            sim_mild, s0, ti, p_grid, plans, eligible_count=3, cfg=cfg
        )
        ig = g["incident_gates"][0]
        self.assertLess(ig["normalized_front_threat"], cfg.normalized_front_threat_high)
        self.assertEqual(ig["incident_mode"], "predictive_eligible")
        self.assertTrue(ig["predictive_allowed"])

    def test_37_v2_4_continuous_wind_threat_direction_agnostic(self):
        cfg = PredictiveV2_4Config()
        results = []
        for wdir in (0.0, 90.0, 180.0, 270.0, 135.0):
            sim = _make_uniform_sim(rows=24, cols=24, wind_speed_ms=11.5, wind_direction_deg=wdir)
            sim.env.fuel_moisture[:] = 0.06
            sim.env.humidity_pct[:] = 18.0
            sim._precompute_target_factors()
            # Symmetric single-cell ignition so cardinal directions are strictly comparable
            s0 = sim.create_initial_state(((12, 12),))
            ti = identify_fire_targets(sim, s0)
            p_grid = sim.compute_ignition_probabilities(s0)
            plans, _, _ = update_incident_barrier_plans(
                sim, s0, ti["incidents"], [], step_idx=1, next_plan_id=1, cfg=cfg, enable_penetration_check=True
            )
            g = evaluate_per_incident_gates(sim, s0, ti, p_grid, plans, eligible_count=3, cfg=cfg)
            results.append(g["incident_gates"][0]["continuous_wind_threat"])
        # High wind + high spread probability triggers elevated continuous threat regardless of direction
        self.assertTrue(all(val >= cfg.continuous_wind_threat_high for val in results))
        # Cardinal directions are symmetric on uniform flat grid
        self.assertAlmostEqual(results[0], results[1], places=2)
        self.assertAlmostEqual(results[1], results[2], places=2)
        self.assertAlmostEqual(results[2], results[3], places=2)

    def test_38_v2_4_utility_safe_override_blocks_inferior_direct_switch(self):
        sim = _make_uniform_sim(rows=28, cols=28, wind_speed_ms=9.0, wind_direction_deg=270.0)
        sim.env.fuel_moisture[:] = 0.10
        sim.env.humidity_pct[:] = 25.0
        s0 = sim.create_initial_state(((14, 10), (14, 11), (15, 10)))
        ti = identify_fire_targets(sim, s0)
        cfg = PredictiveV2_4Config(
            override_min_utility_ratio=1.5,
            override_protect_barrier_distance_cells=4.0,
            override_close_barrier_ratio=2.0,
        )
        plans, _, _ = update_incident_barrier_plans(
            sim, s0, ti["incidents"], [], step_idx=1, next_plan_id=1, cfg=cfg, enable_penetration_check=True
        )
        ar, ac = plans[0].anchor_cell
        # U1 already committed close to valid barrier anchor; U2 far from burning cells
        u_pred = FirefightingUnit("U1", ar, min(27, ac + 2), speed_cells_per_step=2.0, suppression_capacity=4, cooldown_steps=2)
        u_pred.assigned_target = (ar, ac)
        u_pred.assigned_role = "predictive_containment"
        u_dir = FirefightingUnit("U2", 14, 6, speed_cells_per_step=2.0, suppression_capacity=4, cooldown_steps=2)
        coord = MultiAgentCoordinator(sim)
        reserved = {(ar, ac)}
        _, _, _, _, gate = coord._assign_predictive_v2_4(
            [u_pred, u_dir], s0, ti, reserved, cfg, plans
        )
        # U1 must NOT be pulled away from its close, valid barrier when direct utility is inferior
        if gate["override_decisions"]:
            u1_decs = [d for d in gate["override_decisions"] if d["unit_id"] == "U1"]
            if u1_decs:
                self.assertEqual(u1_decs[0]["decision"], "BLOCKED")
                self.assertEqual(u_pred.assigned_role, "predictive_containment")
                self.assertEqual(u_pred.assigned_target, (ar, ac))
        else:
            self.assertEqual(u_pred.assigned_role, "predictive_containment")

    def test_39_v2_4_stronger_hysteresis_and_urgent_unreachable_switch(self):
        sim = _make_uniform_sim(rows=36, cols=36, wind_speed_ms=7.0, wind_direction_deg=270.0)
        s0 = sim.create_initial_state(((18, 8), (18, 28)))
        ti = identify_fire_targets(sim, s0)
        cfg = PredictiveV2_4Config(
            direct_reassignment_margin=0.70,
            urgent_unreachable_distance_cells=15.0,
        )
        plans, _, _ = update_incident_barrier_plans(
            sim, s0, ti["incidents"], [], step_idx=1, next_plan_id=1, cfg=cfg, enable_penetration_check=True
        )
        # Far target (dist=24 > 15) must trigger urgent_unreachable_target switch to closer fire (18,8)
        u = FirefightingUnit("U1", 18, 4, speed_cells_per_step=2.0, suppression_capacity=4, cooldown_steps=2)
        u.assigned_target = (18, 28)
        u.assigned_role = "direct_attack"
        coord = MultiAgentCoordinator(sim)
        _, _, _, notes, _ = coord._assign_predictive_v2_4(
            [u], s0, ti, {(18, 28)}, cfg, plans
        )
        self.assertEqual(u.assigned_target, (18, 8))
        self.assertIn("urgent_unreachable_target", notes[("U1", (18, 8))])

    def test_40_v2_4_per_incident_gating_independent_modes(self):
        sim = _make_uniform_sim(rows=40, cols=40, wind_speed_ms=4.0, wind_direction_deg=270.0)
        # Region around incident 0 (top-left): extreme wind + hot dry fuel
        sim.env.wind_speed_ms[:16, :16] = 14.0
        sim.env.fuel_moisture[:16, :16] = 0.03
        sim.env.humidity_pct[:16, :16] = 10.0
        sim.env.temperature_c[:16, :16] = 40.0
        sim.env.vegetation_density[:16, :16] = 0.95
        # Region around incident 1 (bottom-right): calm + cool wet fuel
        sim.env.wind_speed_ms[20:, 20:] = 2.0
        sim.env.fuel_moisture[20:, 20:] = 0.65
        sim.env.humidity_pct[20:, 20:] = 85.0
        sim.env.temperature_c[20:, 20:] = 12.0
        sim.env.vegetation_density[20:, 20:] = 0.15
        sim._precompute_target_factors()
        s0 = sim.create_initial_state(
            ((6, 6), (6, 7), (7, 6), (7, 7), (30, 30), (30, 31), (31, 30), (31, 31), (32, 30))
        )
        ti = identify_fire_targets(sim, s0)
        p_grid = sim.compute_ignition_probabilities(s0)
        cfg = PredictiveV2_4Config()
        plans, _, _ = update_incident_barrier_plans(
            sim, s0, ti["incidents"], [], step_idx=1, next_plan_id=1, cfg=cfg, enable_penetration_check=True
        )
        # 4 eligible units (> 2 incidents) so fleet is NOT saturated
        g = evaluate_per_incident_gates(sim, s0, ti, p_grid, plans, eligible_count=4, cfg=cfg)
        self.assertEqual(g["incident_count"], 2)
        modes = {ig["incident_mode"] for ig in g["incident_gates"]}
        # High-threat incident is direct_only; calm incident stays predictive_eligible
        self.assertIn("direct_only", modes)
        self.assertIn("predictive_eligible", modes)
        self.assertTrue(g["predictive_allowed"])

    def test_41_v2_4_reproducibility_and_config_validation(self):
        with self.assertRaises(ValueError):
            PredictiveV2_4Config(continuous_wind_threat_high=0.8, continuous_wind_threat_extreme=0.4)
        with self.assertRaises(ValueError):
            PredictiveV2_4Config(wind_reference_ms=0.0)
        with self.assertRaises(ValueError):
            PredictiveV2_4Config(override_min_utility_ratio=2.0, override_close_barrier_ratio=1.2)
        with self.assertRaises(ValueError):
            PredictiveV2_4Config(direct_reassignment_margin=-0.1)

        env = StandardizedEnvironment.load_csv(
            pathlib.Path("data/synthetic/environment.csv"),
            source_name="synthetic_env",
            is_synthetic=True,
        )
        sim = FireSimulator(env, SpreadModelConfig())
        s0 = sim.create_initial_state(((32, 32),))
        units = [
            FirefightingUnit("ENG-1", 26, 36, speed_cells_per_step=2.0, suppression_capacity=4, cooldown_steps=2),
            FirefightingUnit("ENG-2", 32, 40, speed_cells_per_step=2.0, suppression_capacity=4, cooldown_steps=2),
            FirefightingUnit("ENG-3", 38, 34, speed_cells_per_step=2.5, suppression_capacity=4, cooldown_steps=2),
        ]
        coord = MultiAgentCoordinator(sim)
        r1 = coord.run(s0, units, num_steps=10, strategy="predictive_interception_v2_4", seed=42)
        r2 = coord.run(s0, units, num_steps=10, strategy="predictive_interception_v2_4", seed=42)
        self.assertEqual(r1.summary, r2.summary)
        self.assertTrue(np.array_equal(r1.states, r2.states))

    def test_8_v2_direct_suppression_when_reachable(self):
        sim = _make_uniform_sim(wind_speed_ms=8.0, wind_direction_deg=270.0)
        s0 = sim.create_initial_state(((8, 8),))
        unit = FirefightingUnit("U1", 8, 6, speed_cells_per_step=2.0, suppression_capacity=3)
        res = MultiAgentCoordinator(sim).run(
            s0, [unit], num_steps=2, strategy="predictive_interception_v2", seed=42
        )
        all_actions = [a for log in res.step_logs for a in log["suppression_actions"]]
        self.assertTrue(any(a["action_type"] == "direct_suppression" for a in all_actions))
        self.assertEqual(res.step_logs[0]["units"][0]["assigned_reason"], "task_completed")

    def test_9_v2_mixed_roles_across_multiple_units(self):
        sim = _make_uniform_sim(wind_speed_ms=9.0, wind_direction_deg=225.0)
        # Larger burning patch (> threshold=4) triggers hybrid split across roles
        burning = [(7, 7), (7, 8), (8, 7), (8, 8), (7, 9), (6, 8)]
        s0 = sim.create_initial_state(burning)
        units = [
            FirefightingUnit("U1", 1, 1, speed_cells_per_step=1.0, suppression_capacity=4),
            FirefightingUnit("U2", 1, 14, speed_cells_per_step=1.0, suppression_capacity=4),
            FirefightingUnit("U3", 14, 14, speed_cells_per_step=1.0, suppression_capacity=4),
        ]
        res = MultiAgentCoordinator(sim).run(
            s0,
            units,
            num_steps=3,
            strategy="predictive_interception_v2",
            seed=42,
            v2_config=PredictiveV2Config(direct_attack_burning_threshold=4, min_direct_attack_units=1),
        )
        roles_step1 = {u["assigned_role"] for u in res.step_logs[0]["units"] if u["assigned_role"]}
        self.assertIn("direct_attack", roles_step1)
        self.assertIn("predictive_containment", roles_step1)
        for u in res.step_logs[0]["units"]:
            self.assertIsNotNone(u["assigned_reason"])

    def test_10_v2_target_commitment_and_hysteresis(self):
        sim = _make_uniform_sim(wind_speed_ms=8.0, wind_direction_deg=270.0)
        s0 = sim.create_initial_state(((8, 4), (8, 12)))
        coord = MultiAgentCoordinator(sim)

        # High reassignment margin blocks marginal target switching
        u_high = FirefightingUnit("U1", 2, 4, speed_cells_per_step=1.0, suppression_capacity=4)
        res_locked = coord.run(
            s0,
            [u_high],
            num_steps=3,
            strategy="predictive_interception_v2",
            seed=42,
            v2_config=PredictiveV2Config(reassignment_margin=5.0),
        )
        # Unit stays committed to (8, 4) for all 3 steps while moving toward it
        tgts = [tuple(log["units"][0]["assigned_target"]) for log in res_locked.step_logs]
        self.assertEqual(len(set(tgts)), 1)
        self.assertEqual(res_locked.summary["target_reassignments"], 0)

        # Stale target (already CONTAINED) MUST be released with logged reason
        s_stale = sim.create_initial_state(((8, 8),), initial_contained=((8, 4),))
        u_stale = FirefightingUnit(
            "U2",
            row=2,
            col=4,
            speed_cells_per_step=1.0,
            assigned_target=(8, 4),
            assigned_role="direct_attack",
            assigned_utility=0.5,
        )
        res_stale = coord.run(s_stale, [u_stale], num_steps=1, strategy="predictive_interception_v2", seed=42)
        stale_reasons = [r["reason"] for r in res_stale.step_logs[0]["reassignments"]]
        self.assertIn("target_already_contained", stale_reasons)

    def test_11_v2_monotonic_approach_no_direction_reversal(self):
        sim = _make_uniform_sim(wind_speed_ms=6.0, wind_direction_deg=225.0)
        s0 = sim.create_initial_state(((12, 4),))
        unit = FirefightingUnit("U1", 2, 12, speed_cells_per_step=1.5, suppression_capacity=4)
        res = MultiAgentCoordinator(sim).run(
            s0,
            [unit],
            num_steps=4,
            strategy="predictive_interception_v2",
            seed=42,
            v2_config=PredictiveV2Config(reassignment_margin=0.50),
        )
        dists = []
        for log in res.step_logs:
            u = log["units"][0]
            if u["assigned_target"] is not None:
                tr, tc = u["assigned_target"]
                dists.append(float(np.hypot(tr - u["row"], tc - u["col"])))
        # Distance to committed target must strictly decrease (no zig-zag reversal)
        for d_prev, d_next in zip(dists, dists[1:]):
            self.assertLessEqual(d_next, d_prev + 1e-6)

    def test_12_v2_connected_barrier_no_diagonal_gaps(self):
        # SW wind blowing NE (45 deg diagonal propagation corridor!)
        sim = _make_uniform_sim(rows=24, cols=24, wind_speed_ms=10.0, wind_direction_deg=225.0)
        s0 = sim.create_initial_state(((12, 10), (12, 11), (11, 11)))
        ti = identify_fire_targets(sim, s0, lookahead_steps=2)
        plan = plan_contiguous_firebreak(sim, s0, ti, lead_cells=2.5, half_span=4)
        self.assertTrue(plan["reliable"])
        self.assertGreaterEqual(len(plan["barrier_cells"]), 5)
        self.assertTrue(plan["is_4_connected"])
        self.assertFalse(plan["has_diagonal_gaps"])
        self.assertTrue(_check_4_connected(plan["barrier_cells"]))
        # Every barrier cell must be unburned & burnable
        for r, c in plan["barrier_cells"]:
            self.assertEqual(int(s0[r, c]), int(FireState.UNBURNED))
            self.assertNotEqual(int(sim.env.fuel_type[r, c]), 0)

    def test_13_v2_barrier_boundary_clipping(self):
        # Fire near NE corner blowing NE -> barrier MUST report boundary clipping
        sim = _make_uniform_sim(rows=16, cols=16, wind_speed_ms=10.0, wind_direction_deg=225.0)
        s0 = sim.create_initial_state(((1, 14),))
        ti = identify_fire_targets(sim, s0, lookahead_steps=2)
        plan = plan_contiguous_firebreak(sim, s0, ti, lead_cells=2.5, half_span=4)
        self.assertTrue(plan["clipped_by_boundary"])
        self.assertGreater(plan["clipped_cells_count"], 0)

    def test_14_v2_capacity_cooldown_and_reproducibility(self):
        env = StandardizedEnvironment.load_csv(
            pathlib.Path("data/synthetic/environment.csv"),
            source_name="synthetic_env",
            is_synthetic=True,
        )
        sim = FireSimulator(env, SpreadModelConfig())
        s0 = sim.create_initial_state(((32, 32),))
        units = [
            FirefightingUnit("ENG-1", 26, 36, speed_cells_per_step=2.0, suppression_capacity=4, cooldown_steps=2),
            FirefightingUnit("ENG-2", 32, 40, speed_cells_per_step=2.0, suppression_capacity=4, cooldown_steps=2),
            FirefightingUnit("ENG-3", 38, 34, speed_cells_per_step=2.5, suppression_capacity=4, cooldown_steps=2),
        ]
        coord = MultiAgentCoordinator(sim)
        r1 = coord.run(s0, units, num_steps=18, strategy="predictive_interception_v2", seed=42)
        r2 = coord.run(s0, units, num_steps=18, strategy="predictive_interception_v2", seed=42)
        self.assertTrue(np.array_equal(r1.states, r2.states))

    def test_36_v2_4_normalized_front_threat_ignores_large_low_prob_front(self):
        # Large front (>= 10 cells) with genuinely low spread probability (wet fuel, cool, humid)
        sim_mild = _make_uniform_sim(rows=24, cols=24, wind_speed_ms=4.0, wind_direction_deg=270.0)
        sim_mild.env.fuel_moisture[:] = 0.65
        sim_mild.env.humidity_pct[:] = 85.0
        sim_mild.env.temperature_c[:] = 12.0
        sim_mild.env.vegetation_density[:] = 0.15
        sim_mild._precompute_target_factors()
        s0 = sim_mild.create_initial_state(((12, 10), (12, 11), (12, 12), (13, 10), (13, 11)))
        ti = identify_fire_targets(sim_mild, s0)
        self.assertGreaterEqual(len(ti["fire_front_cells"]), 10)
        p_grid = sim_mild.compute_ignition_probabilities(s0)
        cfg = PredictiveV2_4Config()
        plans, _, _ = update_incident_barrier_plans(
            sim_mild, s0, ti["incidents"], [], step_idx=1, next_plan_id=1, cfg=cfg, enable_penetration_check=True
        )
        g = evaluate_per_incident_gates(
            sim_mild, s0, ti, p_grid, plans, eligible_count=3, cfg=cfg
        )
        ig = g["incident_gates"][0]
        self.assertLess(ig["normalized_front_threat"], cfg.normalized_front_threat_high)
        self.assertEqual(ig["incident_mode"], "predictive_eligible")
        self.assertTrue(ig["predictive_allowed"])

    def test_37_v2_4_continuous_wind_threat_direction_agnostic(self):
        cfg = PredictiveV2_4Config()
        results = []
        for wdir in (0.0, 90.0, 180.0, 270.0, 135.0):
            sim = _make_uniform_sim(rows=24, cols=24, wind_speed_ms=11.5, wind_direction_deg=wdir)
            sim.env.fuel_moisture[:] = 0.06
            sim.env.humidity_pct[:] = 18.0
            sim._precompute_target_factors()
            # Symmetric single-cell ignition so cardinal directions are strictly comparable
            s0 = sim.create_initial_state(((12, 12),))
            ti = identify_fire_targets(sim, s0)
            p_grid = sim.compute_ignition_probabilities(s0)
            plans, _, _ = update_incident_barrier_plans(
                sim, s0, ti["incidents"], [], step_idx=1, next_plan_id=1, cfg=cfg, enable_penetration_check=True
            )
            g = evaluate_per_incident_gates(sim, s0, ti, p_grid, plans, eligible_count=3, cfg=cfg)
            results.append(g["incident_gates"][0]["continuous_wind_threat"])
        # High wind + high spread probability triggers elevated continuous threat regardless of direction
        self.assertTrue(all(val >= cfg.continuous_wind_threat_high for val in results))
        # Cardinal directions are symmetric on uniform flat grid
        self.assertAlmostEqual(results[0], results[1], places=2)
        self.assertAlmostEqual(results[1], results[2], places=2)
        self.assertAlmostEqual(results[2], results[3], places=2)

    def test_38_v2_4_utility_safe_override_blocks_inferior_direct_switch(self):
        sim = _make_uniform_sim(rows=28, cols=28, wind_speed_ms=9.0, wind_direction_deg=270.0)
        sim.env.fuel_moisture[:] = 0.10
        sim.env.humidity_pct[:] = 25.0
        s0 = sim.create_initial_state(((14, 10), (14, 11), (15, 10)))
        ti = identify_fire_targets(sim, s0)
        cfg = PredictiveV2_4Config(
            override_min_utility_ratio=1.5,
            override_protect_barrier_distance_cells=4.0,
            override_close_barrier_ratio=2.0,
        )
        plans, _, _ = update_incident_barrier_plans(
            sim, s0, ti["incidents"], [], step_idx=1, next_plan_id=1, cfg=cfg, enable_penetration_check=True
        )
        ar, ac = plans[0].anchor_cell
        # U1 already committed close to valid barrier anchor; U2 far from burning cells
        u_pred = FirefightingUnit("U1", ar, min(27, ac + 2), speed_cells_per_step=2.0, suppression_capacity=4, cooldown_steps=2)
        u_pred.assigned_target = (ar, ac)
        u_pred.assigned_role = "predictive_containment"
        u_dir = FirefightingUnit("U2", 14, 6, speed_cells_per_step=2.0, suppression_capacity=4, cooldown_steps=2)
        coord = MultiAgentCoordinator(sim)
        reserved = {(ar, ac)}
        _, _, _, _, gate = coord._assign_predictive_v2_4(
            [u_pred, u_dir], s0, ti, reserved, cfg, plans
        )
        # U1 must NOT be pulled away from its close, valid barrier when direct utility is inferior
        if gate["override_decisions"]:
            u1_decs = [d for d in gate["override_decisions"] if d["unit_id"] == "U1"]
            if u1_decs:
                self.assertEqual(u1_decs[0]["decision"], "BLOCKED")
                self.assertEqual(u_pred.assigned_role, "predictive_containment")
                self.assertEqual(u_pred.assigned_target, (ar, ac))
        else:
            self.assertEqual(u_pred.assigned_role, "predictive_containment")

    def test_39_v2_4_stronger_hysteresis_and_urgent_unreachable_switch(self):
        sim = _make_uniform_sim(rows=36, cols=36, wind_speed_ms=7.0, wind_direction_deg=270.0)
        s0 = sim.create_initial_state(((18, 8), (18, 28)))
        ti = identify_fire_targets(sim, s0)
        cfg = PredictiveV2_4Config(
            direct_reassignment_margin=0.70,
            urgent_unreachable_distance_cells=15.0,
        )
        plans, _, _ = update_incident_barrier_plans(
            sim, s0, ti["incidents"], [], step_idx=1, next_plan_id=1, cfg=cfg, enable_penetration_check=True
        )
        # Far target (dist=24 > 15) must trigger urgent_unreachable_target switch to closer fire (18,8)
        u = FirefightingUnit("U1", 18, 4, speed_cells_per_step=2.0, suppression_capacity=4, cooldown_steps=2)
        u.assigned_target = (18, 28)
        u.assigned_role = "direct_attack"
        coord = MultiAgentCoordinator(sim)
        _, _, _, notes, _ = coord._assign_predictive_v2_4(
            [u], s0, ti, {(18, 28)}, cfg, plans
        )
        self.assertEqual(u.assigned_target, (18, 8))
        self.assertIn("urgent_unreachable_target", notes[("U1", (18, 8))])

    def test_40_v2_4_per_incident_gating_independent_modes(self):
        sim = _make_uniform_sim(rows=40, cols=40, wind_speed_ms=4.0, wind_direction_deg=270.0)
        # Region around incident 0 (top-left): extreme wind + hot dry fuel
        sim.env.wind_speed_ms[:16, :16] = 14.0
        sim.env.fuel_moisture[:16, :16] = 0.03
        sim.env.humidity_pct[:16, :16] = 10.0
        sim.env.temperature_c[:16, :16] = 40.0
        sim.env.vegetation_density[:16, :16] = 0.95
        # Region around incident 1 (bottom-right): calm + cool wet fuel
        sim.env.wind_speed_ms[20:, 20:] = 2.0
        sim.env.fuel_moisture[20:, 20:] = 0.65
        sim.env.humidity_pct[20:, 20:] = 85.0
        sim.env.temperature_c[20:, 20:] = 12.0
        sim.env.vegetation_density[20:, 20:] = 0.15
        sim._precompute_target_factors()
        s0 = sim.create_initial_state(
            ((6, 6), (6, 7), (7, 6), (7, 7), (30, 30), (30, 31), (31, 30), (31, 31), (32, 30))
        )
        ti = identify_fire_targets(sim, s0)
        p_grid = sim.compute_ignition_probabilities(s0)
        cfg = PredictiveV2_4Config()
        plans, _, _ = update_incident_barrier_plans(
            sim, s0, ti["incidents"], [], step_idx=1, next_plan_id=1, cfg=cfg, enable_penetration_check=True
        )
        # 4 eligible units (> 2 incidents) so fleet is NOT saturated
        g = evaluate_per_incident_gates(sim, s0, ti, p_grid, plans, eligible_count=4, cfg=cfg)
        self.assertEqual(g["incident_count"], 2)
        modes = {ig["incident_mode"] for ig in g["incident_gates"]}
        # High-threat incident is direct_only; calm incident stays predictive_eligible
        self.assertIn("direct_only", modes)
        self.assertIn("predictive_eligible", modes)
        self.assertTrue(g["predictive_allowed"])

    def test_41_v2_4_reproducibility_and_config_validation(self):
        with self.assertRaises(ValueError):
            PredictiveV2_4Config(continuous_wind_threat_high=0.8, continuous_wind_threat_extreme=0.4)
        with self.assertRaises(ValueError):
            PredictiveV2_4Config(wind_reference_ms=0.0)
        with self.assertRaises(ValueError):
            PredictiveV2_4Config(override_min_utility_ratio=2.0, override_close_barrier_ratio=1.2)
        with self.assertRaises(ValueError):
            PredictiveV2_4Config(direct_reassignment_margin=-0.1)

        env = StandardizedEnvironment.load_csv(
            pathlib.Path("data/synthetic/environment.csv"),
            source_name="synthetic_env",
            is_synthetic=True,
        )
        sim = FireSimulator(env, SpreadModelConfig())
        s0 = sim.create_initial_state(((32, 32),))
        units = [
            FirefightingUnit("ENG-1", 26, 36, speed_cells_per_step=2.0, suppression_capacity=4, cooldown_steps=2),
            FirefightingUnit("ENG-2", 32, 40, speed_cells_per_step=2.0, suppression_capacity=4, cooldown_steps=2),
            FirefightingUnit("ENG-3", 38, 34, speed_cells_per_step=2.5, suppression_capacity=4, cooldown_steps=2),
        ]
        coord = MultiAgentCoordinator(sim)
        r1 = coord.run(s0, units, num_steps=10, strategy="predictive_interception_v2_4", seed=42)
        r2 = coord.run(s0, units, num_steps=10, strategy="predictive_interception_v2_4", seed=42)
        self.assertEqual(r1.summary, r2.summary)
        self.assertTrue(np.array_equal(r1.states, r2.states))

    def test_15_v2_1_separate_barrier_plans_for_disconnected_incidents(self):
        sim = _make_uniform_sim(rows=32, cols=32, wind_speed_ms=9.0, wind_direction_deg=270.0)
        # Two widely separated incidents (row 6 vs row 24)
        s0 = sim.create_initial_state(((6, 8), (24, 8)))
        ti = identify_fire_targets(sim, s0)
        self.assertEqual(ti["incident_count"], 2)
        plans, next_id, events = update_incident_barrier_plans(
            sim, s0, ti["incidents"], [], step_idx=1, next_plan_id=1, cfg=PredictiveV2_1Config()
        )
        self.assertEqual(len(plans), 2)
        self.assertEqual(next_id, 3)
        self.assertEqual(sum(1 for e in events if e["event"] == "CREATED"), 2)
        # Each plan anchor must be near its OWN incident (not averaged around row 15!)
        anchors_r = sorted(p.anchor_cell[0] for p in plans)
        self.assertLess(anchors_r[0], 11)
        self.assertGreater(anchors_r[1], 19)
        for p in plans:
            self.assertTrue(p.is_4_connected)
            self.assertFalse(p.has_diagonal_gaps)

    def test_16_v2_1_persistent_plans_across_timesteps(self):
        sim = _make_uniform_sim(rows=24, cols=24, wind_speed_ms=8.0, wind_direction_deg=270.0)
        s0 = sim.create_initial_state(((12, 8),))
        ti0 = identify_fire_targets(sim, s0)
        cfg = PredictiveV2_1Config()
        plans1, next_id, ev1 = update_incident_barrier_plans(
            sim, s0, ti0["incidents"], [], step_idx=1, next_plan_id=1, cfg=cfg
        )
        self.assertEqual(len(plans1), 1)
        pid_orig = plans1[0].plan_id
        anchor_orig = plans1[0].anchor_cell

        # Run step 2 on same state -> existing valid plan MUST persist without rebuilding!
        plans2, next_id2, ev2 = update_incident_barrier_plans(
            sim, s0, ti0["incidents"], plans1, step_idx=2, next_plan_id=next_id, cfg=cfg
        )
        self.assertEqual(len(plans2), 1)
        self.assertEqual(plans2[0].plan_id, pid_orig)
        self.assertEqual(plans2[0].anchor_cell, anchor_orig)
        self.assertEqual(next_id2, next_id)
        self.assertEqual(ev2, [])

    def test_17_v2_1_plan_invalidation_and_replacement(self):
        sim = _make_uniform_sim(rows=24, cols=24, wind_speed_ms=8.0, wind_direction_deg=270.0)
        s0 = sim.create_initial_state(((12, 8),))
        ti0 = identify_fire_targets(sim, s0)
        cfg = PredictiveV2_1Config(plan_breach_fraction=0.50)
        plans1, next_id, _ = update_incident_barrier_plans(
            sim, s0, ti0["incidents"], [], step_idx=1, next_plan_id=1, cfg=cfg
        )
        old_id = plans1[0].plan_id

        # Breach >= 50% of barrier cells -> old plan INVALIDATED, new replacement plan CREATED!
        s_breached = s0.copy()
        for pt in plans1[0].barrier_cells:
            s_breached[pt[0], pt[1]] = int(FireState.BURNING)
        ti_b = identify_fire_targets(sim, s_breached)
        plans2, next_id2, ev2 = update_incident_barrier_plans(
            sim, s_breached, ti_b["incidents"], plans1, step_idx=2, next_plan_id=next_id, cfg=cfg
        )
        ev_types = [e["event"] for e in ev2]
        self.assertIn("INVALIDATED", ev_types)
        self.assertIn("CREATED", ev_types)
        self.assertTrue(any(p.plan_id != old_id for p in plans2))
        self.assertGreater(next_id2, next_id)

    def test_18_v2_1_no_artificial_utility_cliff_or_unnecessary_reassignment(self):
        sim = _make_uniform_sim(rows=24, cols=24, wind_speed_ms=8.0, wind_direction_deg=270.0)
        s0 = sim.create_initial_state(((12, 6),))
        coord = MultiAgentCoordinator(sim)
        # Unit at (12, 12) committed to valid unburned (12, 10) [dist=2.0] while new plan is at (12, 8) [dist=4.0].
        # Under V2's cliff (0.45 -> 0.15), the unit would falsely jump to farther (12, 8) (0.45/2.4=0.188 vs 0.15/1.7=0.088).
        # Under V2.1 (no cliff), committed (12, 10) keeps its baseline and MUST NOT be abandoned!
        u_dir = FirefightingUnit("U_dir", row=12, col=6, speed_cells_per_step=1.0, assigned_target=(12, 6), assigned_role="direct_attack")
        u = FirefightingUnit(
            "U1",
            row=12,
            col=12,
            speed_cells_per_step=1.0,
            assigned_target=(12, 10),
            assigned_role="predictive_containment",
            assigned_utility=0.26,
        )
        ti = identify_fire_targets(sim, s0)
        plans, _, _ = update_incident_barrier_plans(
            sim, s0, ti["incidents"], [], step_idx=1, next_plan_id=1, cfg=PredictiveV2_1Config()
        )
        reserved = {(12, 6), (12, 10)}
        coord._assign_predictive_v2_1(
            [u_dir, u], s0, ti, reserved, PredictiveV2_1Config(reassignment_margin=0.35), plans
        )
        self.assertEqual(u.assigned_target, (12, 10))

    def test_19_v2_1_direct_attack_backfill_after_cooldown_and_returning(self):
        sim = _make_uniform_sim(rows=24, cols=24, wind_speed_ms=8.0, wind_direction_deg=270.0)
        s0 = sim.create_initial_state(((12, 10),))
        # U_direct enters COOLDOWN; U_contain is committed to distant barrier and should backfill direct attack
        u_direct = FirefightingUnit(
            "U_dir", row=12, col=9, status=UnitStatus.COOLDOWN, remaining_capacity=0, cooldown_remaining=2
        )
        u_contain = FirefightingUnit(
            "U_con",
            row=12,
            col=8,
            speed_cells_per_step=2.0,
            assigned_target=(12, 16),
            assigned_role="predictive_containment",
            assigned_utility=0.20,
        )
        coord = MultiAgentCoordinator(sim)
        ti = identify_fire_targets(sim, s0)
        plans, _, _ = update_incident_barrier_plans(
            sim, s0, ti["incidents"], [], step_idx=1, next_plan_id=1, cfg=PredictiveV2_1Config()
        )
        _, _, _, notes = coord._assign_predictive_v2_1(
            [u_direct, u_contain], s0, ti, {(12, 16)}, PredictiveV2_1Config(min_direct_attack_units=1), plans
        )
        self.assertEqual(u_contain.assigned_role, "direct_attack")
        self.assertEqual(u_contain.assigned_reason, "direct_attack_backfill")
        self.assertEqual(u_contain.assigned_target, (12, 10))
        self.assertIn((u_contain.unit_id, (12, 10)), notes)

        # Also test backfill when direct unit is RETURNING
        u_ret = FirefightingUnit(
            "U_ret", row=12, col=9, status=UnitStatus.RETURNING, remaining_capacity=0
        )
        u_con2 = FirefightingUnit(
            "U_con2",
            row=12,
            col=8,
            speed_cells_per_step=2.0,
            assigned_target=(12, 16),
            assigned_role="predictive_containment",
            assigned_utility=0.20,
        )
        coord._assign_predictive_v2_1(
            [u_ret, u_con2], s0, ti, {(12, 16)}, PredictiveV2_1Config(min_direct_attack_units=1), plans
        )
        self.assertEqual(u_con2.assigned_role, "direct_attack")
        self.assertEqual(u_con2.assigned_reason, "direct_attack_backfill")

    def test_20_v2_1_valid_interception_commitment_in_range_not_abandoned(self):
        sim = _make_uniform_sim(rows=24, cols=24, wind_speed_ms=8.0, wind_direction_deg=270.0)
        s0 = sim.create_initial_state(((12, 10),))
        # U_con is ALREADY within operating range (1.0 <= 1.5) of its barrier cell (12, 14)
        u_con = FirefightingUnit(
            "U_con",
            row=12,
            col=13,
            speed_cells_per_step=2.0,
            operating_range_cells=1.5,
            assigned_target=(12, 14),
            assigned_role="predictive_containment",
            assigned_utility=0.40,
        )
        u_con2 = FirefightingUnit(
            "U_con2",
            row=10,
            col=10,
            speed_cells_per_step=2.0,
            assigned_target=(12, 15),
            assigned_role="predictive_containment",
            assigned_utility=0.20,
        )
        coord = MultiAgentCoordinator(sim)
        ti = identify_fire_targets(sim, s0)
        plans, _, _ = update_incident_barrier_plans(
            sim, s0, ti["incidents"], [], step_idx=1, next_plan_id=1, cfg=PredictiveV2_1Config()
        )
        coord._assign_predictive_v2_1(
            [u_con, u_con2], s0, ti, {(12, 14), (12, 15)}, PredictiveV2_1Config(min_direct_attack_units=1), plans
        )
        # Unit ALREADY in range of its barrier stays on barrier; farther unit backfills direct attack!
        self.assertEqual(u_con.assigned_target, (12, 14))
        self.assertEqual(u_con.assigned_role, "predictive_containment")
        self.assertEqual(u_con2.assigned_role, "direct_attack")

    def test_21_v2_1_consistent_reassignment_accounting_across_strategies(self):
        # Verify conventional_nearest, V1, V2, and V2.1 ALL report unified switch events with required fields!
        sim = _make_uniform_sim(rows=32, cols=32, wind_speed_ms=9.0, wind_direction_deg=0.0)
        s0 = sim.create_initial_state(((10, 10), (10, 20)))
        units = [
            FirefightingUnit("ENG-1", 16, 6, speed_cells_per_step=2.0, suppression_capacity=4),
            FirefightingUnit("ENG-2", 18, 15, speed_cells_per_step=2.0, suppression_capacity=4),
            FirefightingUnit("ENG-3", 16, 24, speed_cells_per_step=2.5, suppression_capacity=4),
        ]
        coord = MultiAgentCoordinator(sim)
        required_keys = {"timestep", "unit_id", "old_target", "new_target", "reason", "old_target_still_valid"}
        for strat in (
            "conventional_nearest",
            "predictive_interception",
            "predictive_interception_v2",
            "predictive_interception_v2_1",
        ):
            res = coord.run(s0, units, num_steps=10, strategy=strat, seed=103)
            counted = 0
            for log in res.step_logs:
                for ev in log["reassignments"]:
                    self.assertTrue(required_keys.issubset(ev.keys()))
                    if ev["new_target"] is not None:
                        counted += 1
            self.assertEqual(counted, res.summary["target_reassignments"])

    def test_22_v2_1_multi_incident_reproducibility(self):
        sim = _make_uniform_sim(rows=32, cols=32, wind_speed_ms=8.5, wind_direction_deg=45.0)
        s0 = sim.create_initial_state(((10, 22), (22, 10)))
        units = [
            FirefightingUnit("ENG-1", 16, 16, speed_cells_per_step=2.0, suppression_capacity=4, cooldown_steps=2),
            FirefightingUnit("ENG-2", 20, 20, speed_cells_per_step=2.0, suppression_capacity=4, cooldown_steps=2),
            FirefightingUnit("ENG-3", 12, 14, speed_cells_per_step=2.5, suppression_capacity=4, cooldown_steps=2),
        ]
        coord = MultiAgentCoordinator(sim)
        r1 = coord.run(s0, units, num_steps=12, strategy="predictive_interception_v2_1", seed=109)
        r2 = coord.run(s0, units, num_steps=12, strategy="predictive_interception_v2_1", seed=109)
        self.assertTrue(np.array_equal(r1.states, r2.states))

    def test_36_v2_4_normalized_front_threat_ignores_large_low_prob_front(self):
        # Large front (>= 10 cells) with genuinely low spread probability (wet fuel, cool, humid)
        sim_mild = _make_uniform_sim(rows=24, cols=24, wind_speed_ms=4.0, wind_direction_deg=270.0)
        sim_mild.env.fuel_moisture[:] = 0.65
        sim_mild.env.humidity_pct[:] = 85.0
        sim_mild.env.temperature_c[:] = 12.0
        sim_mild.env.vegetation_density[:] = 0.15
        sim_mild._precompute_target_factors()
        s0 = sim_mild.create_initial_state(((12, 10), (12, 11), (12, 12), (13, 10), (13, 11)))
        ti = identify_fire_targets(sim_mild, s0)
        self.assertGreaterEqual(len(ti["fire_front_cells"]), 10)
        p_grid = sim_mild.compute_ignition_probabilities(s0)
        cfg = PredictiveV2_4Config()
        plans, _, _ = update_incident_barrier_plans(
            sim_mild, s0, ti["incidents"], [], step_idx=1, next_plan_id=1, cfg=cfg, enable_penetration_check=True
        )
        g = evaluate_per_incident_gates(
            sim_mild, s0, ti, p_grid, plans, eligible_count=3, cfg=cfg
        )
        ig = g["incident_gates"][0]
        self.assertLess(ig["normalized_front_threat"], cfg.normalized_front_threat_high)
        self.assertEqual(ig["incident_mode"], "predictive_eligible")
        self.assertTrue(ig["predictive_allowed"])

    def test_37_v2_4_continuous_wind_threat_direction_agnostic(self):
        cfg = PredictiveV2_4Config()
        results = []
        for wdir in (0.0, 90.0, 180.0, 270.0, 135.0):
            sim = _make_uniform_sim(rows=24, cols=24, wind_speed_ms=11.5, wind_direction_deg=wdir)
            sim.env.fuel_moisture[:] = 0.06
            sim.env.humidity_pct[:] = 18.0
            sim._precompute_target_factors()
            # Symmetric single-cell ignition so cardinal directions are strictly comparable
            s0 = sim.create_initial_state(((12, 12),))
            ti = identify_fire_targets(sim, s0)
            p_grid = sim.compute_ignition_probabilities(s0)
            plans, _, _ = update_incident_barrier_plans(
                sim, s0, ti["incidents"], [], step_idx=1, next_plan_id=1, cfg=cfg, enable_penetration_check=True
            )
            g = evaluate_per_incident_gates(sim, s0, ti, p_grid, plans, eligible_count=3, cfg=cfg)
            results.append(g["incident_gates"][0]["continuous_wind_threat"])
        # High wind + high spread probability triggers elevated continuous threat regardless of direction
        self.assertTrue(all(val >= cfg.continuous_wind_threat_high for val in results))
        # Cardinal directions are symmetric on uniform flat grid
        self.assertAlmostEqual(results[0], results[1], places=2)
        self.assertAlmostEqual(results[1], results[2], places=2)
        self.assertAlmostEqual(results[2], results[3], places=2)

    def test_38_v2_4_utility_safe_override_blocks_inferior_direct_switch(self):
        sim = _make_uniform_sim(rows=28, cols=28, wind_speed_ms=9.0, wind_direction_deg=270.0)
        sim.env.fuel_moisture[:] = 0.10
        sim.env.humidity_pct[:] = 25.0
        s0 = sim.create_initial_state(((14, 10), (14, 11), (15, 10)))
        ti = identify_fire_targets(sim, s0)
        cfg = PredictiveV2_4Config(
            override_min_utility_ratio=1.5,
            override_protect_barrier_distance_cells=4.0,
            override_close_barrier_ratio=2.0,
        )
        plans, _, _ = update_incident_barrier_plans(
            sim, s0, ti["incidents"], [], step_idx=1, next_plan_id=1, cfg=cfg, enable_penetration_check=True
        )
        ar, ac = plans[0].anchor_cell
        # U1 already committed close to valid barrier anchor; U2 far from burning cells
        u_pred = FirefightingUnit("U1", ar, min(27, ac + 2), speed_cells_per_step=2.0, suppression_capacity=4, cooldown_steps=2)
        u_pred.assigned_target = (ar, ac)
        u_pred.assigned_role = "predictive_containment"
        u_dir = FirefightingUnit("U2", 14, 6, speed_cells_per_step=2.0, suppression_capacity=4, cooldown_steps=2)
        coord = MultiAgentCoordinator(sim)
        reserved = {(ar, ac)}
        _, _, _, _, gate = coord._assign_predictive_v2_4(
            [u_pred, u_dir], s0, ti, reserved, cfg, plans
        )
        # U1 must NOT be pulled away from its close, valid barrier when direct utility is inferior
        if gate["override_decisions"]:
            u1_decs = [d for d in gate["override_decisions"] if d["unit_id"] == "U1"]
            if u1_decs:
                self.assertEqual(u1_decs[0]["decision"], "BLOCKED")
                self.assertEqual(u_pred.assigned_role, "predictive_containment")
                self.assertEqual(u_pred.assigned_target, (ar, ac))
        else:
            self.assertEqual(u_pred.assigned_role, "predictive_containment")

    def test_39_v2_4_stronger_hysteresis_and_urgent_unreachable_switch(self):
        sim = _make_uniform_sim(rows=36, cols=36, wind_speed_ms=7.0, wind_direction_deg=270.0)
        s0 = sim.create_initial_state(((18, 8), (18, 28)))
        ti = identify_fire_targets(sim, s0)
        cfg = PredictiveV2_4Config(
            direct_reassignment_margin=0.70,
            urgent_unreachable_distance_cells=15.0,
        )
        plans, _, _ = update_incident_barrier_plans(
            sim, s0, ti["incidents"], [], step_idx=1, next_plan_id=1, cfg=cfg, enable_penetration_check=True
        )
        # Far target (dist=24 > 15) must trigger urgent_unreachable_target switch to closer fire (18,8)
        u = FirefightingUnit("U1", 18, 4, speed_cells_per_step=2.0, suppression_capacity=4, cooldown_steps=2)
        u.assigned_target = (18, 28)
        u.assigned_role = "direct_attack"
        coord = MultiAgentCoordinator(sim)
        _, _, _, notes, _ = coord._assign_predictive_v2_4(
            [u], s0, ti, {(18, 28)}, cfg, plans
        )
        self.assertEqual(u.assigned_target, (18, 8))
        self.assertIn("urgent_unreachable_target", notes[("U1", (18, 8))])

    def test_40_v2_4_per_incident_gating_independent_modes(self):
        sim = _make_uniform_sim(rows=40, cols=40, wind_speed_ms=4.0, wind_direction_deg=270.0)
        # Region around incident 0 (top-left): extreme wind + hot dry fuel
        sim.env.wind_speed_ms[:16, :16] = 14.0
        sim.env.fuel_moisture[:16, :16] = 0.03
        sim.env.humidity_pct[:16, :16] = 10.0
        sim.env.temperature_c[:16, :16] = 40.0
        sim.env.vegetation_density[:16, :16] = 0.95
        # Region around incident 1 (bottom-right): calm + cool wet fuel
        sim.env.wind_speed_ms[20:, 20:] = 2.0
        sim.env.fuel_moisture[20:, 20:] = 0.65
        sim.env.humidity_pct[20:, 20:] = 85.0
        sim.env.temperature_c[20:, 20:] = 12.0
        sim.env.vegetation_density[20:, 20:] = 0.15
        sim._precompute_target_factors()
        s0 = sim.create_initial_state(
            ((6, 6), (6, 7), (7, 6), (7, 7), (30, 30), (30, 31), (31, 30), (31, 31), (32, 30))
        )
        ti = identify_fire_targets(sim, s0)
        p_grid = sim.compute_ignition_probabilities(s0)
        cfg = PredictiveV2_4Config()
        plans, _, _ = update_incident_barrier_plans(
            sim, s0, ti["incidents"], [], step_idx=1, next_plan_id=1, cfg=cfg, enable_penetration_check=True
        )
        # 4 eligible units (> 2 incidents) so fleet is NOT saturated
        g = evaluate_per_incident_gates(sim, s0, ti, p_grid, plans, eligible_count=4, cfg=cfg)
        self.assertEqual(g["incident_count"], 2)
        modes = {ig["incident_mode"] for ig in g["incident_gates"]}
        # High-threat incident is direct_only; calm incident stays predictive_eligible
        self.assertIn("direct_only", modes)
        self.assertIn("predictive_eligible", modes)
        self.assertTrue(g["predictive_allowed"])

    def test_41_v2_4_reproducibility_and_config_validation(self):
        with self.assertRaises(ValueError):
            PredictiveV2_4Config(continuous_wind_threat_high=0.8, continuous_wind_threat_extreme=0.4)
        with self.assertRaises(ValueError):
            PredictiveV2_4Config(wind_reference_ms=0.0)
        with self.assertRaises(ValueError):
            PredictiveV2_4Config(override_min_utility_ratio=2.0, override_close_barrier_ratio=1.2)
        with self.assertRaises(ValueError):
            PredictiveV2_4Config(direct_reassignment_margin=-0.1)

        env = StandardizedEnvironment.load_csv(
            pathlib.Path("data/synthetic/environment.csv"),
            source_name="synthetic_env",
            is_synthetic=True,
        )
        sim = FireSimulator(env, SpreadModelConfig())
        s0 = sim.create_initial_state(((32, 32),))
        units = [
            FirefightingUnit("ENG-1", 26, 36, speed_cells_per_step=2.0, suppression_capacity=4, cooldown_steps=2),
            FirefightingUnit("ENG-2", 32, 40, speed_cells_per_step=2.0, suppression_capacity=4, cooldown_steps=2),
            FirefightingUnit("ENG-3", 38, 34, speed_cells_per_step=2.5, suppression_capacity=4, cooldown_steps=2),
        ]
        coord = MultiAgentCoordinator(sim)
        r1 = coord.run(s0, units, num_steps=10, strategy="predictive_interception_v2_4", seed=42)
        r2 = coord.run(s0, units, num_steps=10, strategy="predictive_interception_v2_4", seed=42)
        self.assertEqual(r1.summary, r2.summary)
        self.assertTrue(np.array_equal(r1.states, r2.states))

    def test_23_v2_2_downwind_center_prioritisation(self):
        sim = _make_uniform_sim(rows=24, cols=24, wind_speed_ms=10.0, wind_direction_deg=270.0)
        s0 = sim.create_initial_state(((12, 8),))
        ti = identify_fire_targets(sim, s0)
        cfg = PredictiveV2_2Config()
        plans, _, _ = update_incident_barrier_plans(
            sim, s0, ti["incidents"], [], step_idx=1, next_plan_id=1, cfg=cfg, enable_penetration_check=True
        )
        plan = plans[0]
        p_grid = sim.compute_ignition_probabilities(s0)
        scores = [(pt, _barrier_nose_priority(plan, pt, p_grid, cfg)) for pt in plan.barrier_cells]
        scores.sort(key=lambda x: -x[1])
        top_pt = scores[0][0]
        worst_pt = scores[-1][0]
        # Top-priority cell must be strictly closer laterally to anchor_cell than outer flank cell
        ar, ac = plan.anchor_cell
        self.assertLess(abs(top_pt[0] - ar), abs(worst_pt[0] - ar))

        # Unit equidistant to center vs outer flank MUST pick the central downwind nose cell
        u_dir = FirefightingUnit("U_dir", 12, 7, assigned_target=(12, 8), assigned_role="direct_attack")
        u_con = FirefightingUnit("U_con", 12, 16, speed_cells_per_step=2.0)
        coord = MultiAgentCoordinator(sim)
        coord._assign_predictive_v2_2([u_dir, u_con], s0, ti, {(12, 8)}, cfg, plans)
        self.assertEqual(u_con.assigned_reason, "downwind_nose_first_barrier")
        self.assertEqual(u_con.assigned_target, top_pt)

    def test_24_v2_2_different_wind_directions(self):
        # Verify nose-first propagation direction follows wind across all 4 cardinal & 2 diagonal winds
        cfg = PredictiveV2_2Config()
        cases = [
            (0.0, (1, 0)),    # From N -> blows S (+r)
            (90.0, (0, -1)),  # From E -> blows W (-c)
            (180.0, (-1, 0)), # From S -> blows N (-r)
            (270.0, (0, 1)),  # From W -> blows E (+c)
            (225.0, (-1, 1)), # From SW -> blows NE (-r, +c)
            (315.0, (1, 1)),  # From NW -> blows SE (+r, +c)
        ]
        for wdir, (exp_dr, exp_dc) in cases:
            sim = _make_uniform_sim(rows=24, cols=24, wind_speed_ms=10.0, wind_direction_deg=wdir)
            s0 = sim.create_initial_state(((12, 12),))
            ti = identify_fire_targets(sim, s0)
            plans, _, _ = update_incident_barrier_plans(
                sim, s0, ti["incidents"], [], step_idx=1, next_plan_id=1, cfg=cfg, enable_penetration_check=True
            )
            self.assertEqual(len(plans), 1)
            dr, dc = plans[0].propagation_unit_dr_dc
            dot = dr * exp_dr + dc * exp_dc
            self.assertGreater(dot, 0.5, f"Wind from {wdir} deg gave misaligned vector ({dr:.2f}, {dc:.2f})")

    def test_25_v2_2_four_connected_barrier_construction(self):
        sim = _make_uniform_sim(rows=24, cols=24, wind_speed_ms=10.0, wind_direction_deg=225.0)
        s0 = sim.create_initial_state(((12, 10), (12, 11), (11, 11)))
        ti = identify_fire_targets(sim, s0)
        cfg = PredictiveV2_2Config(barrier_half_span=4)
        plans, _, _ = update_incident_barrier_plans(
            sim, s0, ti["incidents"], [], step_idx=1, next_plan_id=1, cfg=cfg, enable_penetration_check=True
        )
        self.assertTrue(plans[0].is_4_connected)
        self.assertFalse(plans[0].has_diagonal_gaps)
        self.assertTrue(_check_4_connected(plans[0].barrier_cells))

    def test_26_v2_2_genuine_breach_penetration_detected(self):
        sim = _make_uniform_sim(rows=24, cols=24, wind_speed_ms=10.0, wind_direction_deg=270.0)
        s0 = sim.create_initial_state(((12, 8),))
        ti = identify_fire_targets(sim, s0)
        cfg = PredictiveV2_2Config(plan_breach_fraction=0.50)
        plans, _, _ = update_incident_barrier_plans(
            sim, s0, ti["incidents"], [], step_idx=1, next_plan_id=1, cfg=cfg, enable_penetration_check=True
        )
        plan = plans[0]
        # Ignite 1 center barrier cell AND 1 cell strictly downwind of it (West wind -> East = +col)
        s_pen = s0.copy()
        ar, ac = plan.anchor_cell
        s_pen[ar, ac] = int(FireState.BURNING)
        s_pen[ar, ac + 1] = int(FireState.BURNING)
        pen = detect_barrier_penetration(plan, s_pen)
        self.assertIsNotNone(pen)
        self.assertEqual(pen["breached_cell"], [ar, ac])
        self.assertEqual(pen["downwind_burning_cell"], [ar, ac + 1])

    def test_27_v2_2_no_false_invalidation_without_penetration(self):
        sim = _make_uniform_sim(rows=24, cols=24, wind_speed_ms=10.0, wind_direction_deg=270.0)
        s0 = sim.create_initial_state(((12, 8),))
        ti = identify_fire_targets(sim, s0)
        cfg = PredictiveV2_2Config(plan_breach_fraction=0.50)
        plans, next_id, _ = update_incident_barrier_plans(
            sim, s0, ti["incidents"], [], step_idx=1, next_plan_id=1, cfg=cfg, enable_penetration_check=True
        )
        plan = plans[0]
        pid = plan.plan_id
        # Ignite ONLY 1 barrier cell (<50% breach) with NO burning cell on its downwind side
        s_touch = s0.copy()
        ar, ac = plan.anchor_cell
        s_touch[ar, ac] = int(FireState.BURNING)
        self.assertIsNone(detect_barrier_penetration(plan, s_touch))

        ti_t = identify_fire_targets(sim, s_touch)
        plans2, _, events2 = update_incident_barrier_plans(
            sim,
            s_touch,
            ti_t["incidents"],
            plans,
            step_idx=2,
            next_plan_id=next_id,
            cfg=cfg,
            enable_penetration_check=True,
        )
        # Plan MUST remain active and NOT be invalidated!
        self.assertFalse(any(e["event"] == "INVALIDATED" for e in events2))
        self.assertTrue(any(p.plan_id == pid and p.status == "ACTIVE" for p in plans2))

    def test_28_v2_2_correct_plan_replacement_after_invalidation(self):
        sim = _make_uniform_sim(rows=24, cols=24, wind_speed_ms=10.0, wind_direction_deg=270.0)
        s0 = sim.create_initial_state(((12, 8),))
        ti = identify_fire_targets(sim, s0)
        cfg = PredictiveV2_2Config(plan_breach_fraction=0.50)
        plans, next_id, _ = update_incident_barrier_plans(
            sim, s0, ti["incidents"], [], step_idx=1, next_plan_id=1, cfg=cfg, enable_penetration_check=True
        )
        old_id = plans[0].plan_id
        ar, ac = plans[0].anchor_cell
        # Trigger single-cell breach WITH downwind penetration (<50% breached!)
        s_pen = s0.copy()
        s_pen[ar, ac] = int(FireState.BURNING)
        s_pen[ar, ac + 1] = int(FireState.BURNING)
        ti_p = identify_fire_targets(sim, s_pen)
        plans2, next_id2, events2 = update_incident_barrier_plans(
            sim,
            s_pen,
            ti_p["incidents"],
            plans,
            step_idx=4,
            next_plan_id=next_id,
            cfg=cfg,
            enable_penetration_check=True,
        )
        inv_events = [e for e in events2 if e["event"] == "INVALIDATED"]
        self.assertEqual(len(inv_events), 1)
        self.assertEqual(inv_events[0]["timestep"], 4)
        self.assertIn("barrier_penetration_detected", inv_events[0]["reason"])
        self.assertTrue(any(p.plan_id != old_id and p.status == "ACTIVE" for p in plans2))
        self.assertGreater(next_id2, next_id)

    def test_29_v2_3_small_fire_direct_attack_priority(self):
        sim = _make_uniform_sim(rows=24, cols=24, wind_speed_ms=7.0, wind_direction_deg=270.0)
        s0 = sim.create_initial_state(((12, 10), (12, 11), (13, 10)))
        units = [
            FirefightingUnit("U1", 8, 10, speed_cells_per_step=2.0, suppression_capacity=4, cooldown_steps=2),
            FirefightingUnit("U2", 12, 15, speed_cells_per_step=2.0, suppression_capacity=4, cooldown_steps=2),
            FirefightingUnit("U3", 16, 10, speed_cells_per_step=2.0, suppression_capacity=4, cooldown_steps=2),
        ]
        coord = MultiAgentCoordinator(sim)
        res = coord.run(
            s0, units, num_steps=1, strategy="predictive_interception_v2_3", seed=42
        )
        gating = res.step_logs[0]["barrier_plan"]["gating"]
        self.assertTrue(gating["gate_active"])
        self.assertFalse(gating["predictive_allowed"])
        self.assertEqual(gating["desired_direct_units"], 3)
        self.assertEqual(gating["assigned_direct_units"], 3)
        self.assertEqual(gating["assigned_predictive_units"], 0)
        self.assertTrue(any("incipient_fire_core" in r for r in gating["gate_reasons"]))
        for u in res.step_logs[0]["units"]:
            # Units that already reached and extinguished on step 1 log task_completed + direct_suppression action
            if u["assigned_role"] is None:
                self.assertEqual(u["assigned_reason"], "task_completed")
            else:
                self.assertEqual(u["assigned_role"], "direct_attack")
                self.assertIn("incipient_fire_core", u["assigned_reason"])
        self.assertTrue(
            all(a["action_type"] == "direct_suppression" for a in res.step_logs[0]["suppression_actions"])
        )

    def test_30_v2_3_high_wind_gating(self):
        # Moderate-high wind (between high_wind_direct_ms and extreme_wind_full_direct_ms)
        sim_hi = _make_uniform_sim(rows=24, cols=24, wind_speed_ms=11.0, wind_direction_deg=90.0)
        s0 = sim_hi.create_initial_state(((12, 12), (12, 13), (13, 12), (13, 13), (11, 12)))
        ti = identify_fire_targets(sim_hi, s0)
        p_grid = sim_hi.compute_ignition_probabilities(s0)
        cfg = PredictiveV2_3Config(
            small_fire_direct_threshold=3,
            high_wind_direct_ms=10.5,
            extreme_wind_full_direct_ms=12.0,
            high_spread_prob_threshold=0.20,
            max_predictive_units_high_threat=1,
        )
        gate_hi = evaluate_direct_attack_gate(
            sim_hi, s0, ti, p_grid, eligible_count=3, has_reliable_barriers=True, cfg=cfg
        )
        self.assertTrue(gate_hi["gate_active"])
        self.assertEqual(gate_hi["desired_direct_units"], 2)
        self.assertTrue(gate_hi["predictive_allowed"])
        self.assertTrue(any("high_wind" in r for r in gate_hi["gate_reasons"]))

        # Extreme wind (>= extreme_wind_full_direct_ms) with high spread probability -> full direct reserve
        sim_ext = _make_uniform_sim(rows=24, cols=24, wind_speed_ms=13.0, wind_direction_deg=90.0)
        ti_e = identify_fire_targets(sim_ext, s0)
        p_grid_e = sim_ext.compute_ignition_probabilities(s0)
        gate_ext = evaluate_direct_attack_gate(
            sim_ext, s0, ti_e, p_grid_e, eligible_count=3, has_reliable_barriers=True, cfg=cfg
        )
        self.assertTrue(gate_ext["gate_active"])
        self.assertEqual(gate_ext["desired_direct_units"], 3)
        self.assertFalse(gate_ext["predictive_allowed"])
        self.assertTrue(any("extreme_wind_overrun_risk" in r for r in gate_ext["gate_reasons"]))

    def test_31_v2_3_multi_incident_threat_allocation(self):
        sim = _make_uniform_sim(rows=30, cols=30, wind_speed_ms=6.0, wind_direction_deg=180.0)
        # Small 1-cell incident near top-left; large 4-cell incident near bottom-right
        s0 = sim.create_initial_state(((6, 6), (20, 20), (20, 21), (21, 20), (21, 21)))
        units = [
            FirefightingUnit("U1", 14, 14, speed_cells_per_step=2.0, suppression_capacity=4, cooldown_steps=2),
            FirefightingUnit("U2", 14, 15, speed_cells_per_step=2.0, suppression_capacity=4, cooldown_steps=2),
        ]
        coord = MultiAgentCoordinator(sim)
        res = coord.run(s0, units, num_steps=1, strategy="predictive_interception_v2_3", seed=7)
        gating = res.step_logs[0]["barrier_plan"]["gating"]
        self.assertEqual(gating["incident_count"], 2)
        self.assertEqual(gating["desired_direct_units"], 2)
        self.assertFalse(gating["predictive_allowed"])
        # Both disconnected incidents must be covered (no starvation)
        self.assertEqual(len(gating["covered_incident_ids"]), 2)
        # Highest threat incident must be the 4-cell cluster
        self.assertEqual(gating["incident_threats"][0]["burning_cells"], 4)

    def test_32_v2_3_predictive_activation_when_direct_covered(self):
        sim = _make_uniform_sim(rows=24, cols=24, wind_speed_ms=6.0, wind_direction_deg=270.0)
        # Single burning cell with 3 units -> 1 direct covers core, remaining 2 may intercept predictively
        s0 = sim.create_initial_state(((12, 8),))
        units = [
            FirefightingUnit("U1", 12, 1, speed_cells_per_step=2.0, suppression_capacity=4, cooldown_steps=2),
            FirefightingUnit("U2", 4, 15, speed_cells_per_step=2.0, suppression_capacity=4, cooldown_steps=2),
            FirefightingUnit("U3", 20, 15, speed_cells_per_step=2.0, suppression_capacity=4, cooldown_steps=2),
        ]
        coord = MultiAgentCoordinator(sim)
        res = coord.run(
            s0,
            units,
            num_steps=1,
            strategy="predictive_interception_v2_3",
            seed=42,
            v2_3_config=PredictiveV2_3Config(high_spread_prob_threshold=0.99),
        )
        gating = res.step_logs[0]["barrier_plan"]["gating"]
        self.assertTrue(gating["predictive_allowed"])
        self.assertGreaterEqual(gating["assigned_direct_units"], 1)
        self.assertGreaterEqual(gating["assigned_predictive_units"], 1)
        roles = {u["assigned_role"] for u in res.step_logs[0]["units"]}
        self.assertEqual(roles, {"direct_attack", "predictive_containment"})
        pred_reasons = [
            u["assigned_reason"] for u in res.step_logs[0]["units"] if u["assigned_role"] == "predictive_containment"
        ]
        self.assertTrue(all("predictive_allowed_direct_covered" in r for r in pred_reasons))

    def test_33_v2_3_resource_availability_and_cooldown(self):
        sim = _make_uniform_sim(rows=24, cols=24, wind_speed_ms=7.0, wind_direction_deg=270.0)
        s0 = sim.create_initial_state(((12, 10), (12, 11)))
        u_cd = FirefightingUnit("U1", 12, 12, speed_cells_per_step=2.0, suppression_capacity=4, cooldown_steps=2)
        u_cd.remaining_capacity = 0
        u_cd.cooldown_remaining = 2
        u_cd.transition_to(UnitStatus.FIGHTING)
        u_cd.transition_to(UnitStatus.COOLDOWN)
        u_ok = FirefightingUnit("U2", 12, 17, speed_cells_per_step=2.0, suppression_capacity=4, cooldown_steps=2)
        coord = MultiAgentCoordinator(sim)
        res = coord.run(s0, [u_cd, u_ok], num_steps=1, strategy="predictive_interception_v2_3", seed=9)
        gating = res.step_logs[0]["barrier_plan"]["gating"]
        # Only 1 eligible unit -> gate must assign it to direct_attack, never predictive
        self.assertEqual(gating["eligible_units"], 1)
        self.assertEqual(gating["desired_direct_units"], 1)
        self.assertFalse(gating["predictive_allowed"])
        self.assertIn("single_eligible_unit", gating["gate_reasons"])
        snap = {u["unit_id"]: u for u in res.step_logs[0]["units"]}
        self.assertEqual(snap["U1"]["status"], "COOLDOWN")
        self.assertEqual(snap["U2"]["assigned_role"], "direct_attack")

    def test_34_v2_3_no_starvation_of_active_fire_fronts(self):
        sim = _make_uniform_sim(rows=30, cols=30, wind_speed_ms=7.5, wind_direction_deg=130.0)
        # 3 simultaneous disconnected incidents with 3 eligible units -> zero detached barrier diversion
        s0 = sim.create_initial_state(((8, 8), (15, 22), (24, 12)))
        units = [
            FirefightingUnit("U1", 10, 10, speed_cells_per_step=2.0, suppression_capacity=4, cooldown_steps=2),
            FirefightingUnit("U2", 15, 19, speed_cells_per_step=2.0, suppression_capacity=4, cooldown_steps=2),
            FirefightingUnit("U3", 22, 14, speed_cells_per_step=2.0, suppression_capacity=4, cooldown_steps=2),
        ]
        coord = MultiAgentCoordinator(sim)
        res = coord.run(s0, units, num_steps=1, strategy="predictive_interception_v2_3", seed=11)
        gating = res.step_logs[0]["barrier_plan"]["gating"]
        self.assertEqual(gating["desired_direct_units"], 3)
        self.assertEqual(gating["assigned_direct_units"], 3)
        self.assertEqual(gating["assigned_predictive_units"], 0)
        self.assertEqual(len(gating["covered_incident_ids"]), 3)

    def test_35_v2_3_reproducibility_and_config_validation(self):
        with self.assertRaises(ValueError):
            PredictiveV2_3Config(high_wind_direct_ms=12.0, extreme_wind_full_direct_ms=10.0)
        with self.assertRaises(ValueError):
            PredictiveV2_3Config(high_spread_prob_threshold=1.5)
        with self.assertRaises(ValueError):
            PredictiveV2_3Config(small_fire_direct_threshold=-1)

        env = StandardizedEnvironment.load_csv(
            pathlib.Path("data/synthetic/environment.csv"),
            source_name="synthetic_env",
            is_synthetic=True,
        )
        sim = FireSimulator(env, SpreadModelConfig())
        s0 = sim.create_initial_state(((32, 32),))
        units = [
            FirefightingUnit("ENG-1", 26, 36, speed_cells_per_step=2.0, suppression_capacity=4, cooldown_steps=2),
            FirefightingUnit("ENG-2", 32, 40, speed_cells_per_step=2.0, suppression_capacity=4, cooldown_steps=2),
            FirefightingUnit("ENG-3", 38, 34, speed_cells_per_step=2.5, suppression_capacity=4, cooldown_steps=2),
        ]
        coord = MultiAgentCoordinator(sim)
        r1 = coord.run(s0, units, num_steps=10, strategy="predictive_interception_v2_3", seed=42)
        r2 = coord.run(s0, units, num_steps=10, strategy="predictive_interception_v2_3", seed=42)
        self.assertEqual(r1.summary, r2.summary)
        self.assertTrue(np.array_equal(r1.states, r2.states))

    def test_36_v2_4_normalized_front_threat_ignores_large_low_prob_front(self):
        # Large front (>= 10 cells) with genuinely low spread probability (wet fuel, cool, humid)
        sim_mild = _make_uniform_sim(rows=24, cols=24, wind_speed_ms=4.0, wind_direction_deg=270.0)
        sim_mild.env.fuel_moisture[:] = 0.65
        sim_mild.env.humidity_pct[:] = 85.0
        sim_mild.env.temperature_c[:] = 12.0
        sim_mild.env.vegetation_density[:] = 0.15
        sim_mild._precompute_target_factors()
        s0 = sim_mild.create_initial_state(((12, 10), (12, 11), (12, 12), (13, 10), (13, 11)))
        ti = identify_fire_targets(sim_mild, s0)
        self.assertGreaterEqual(len(ti["fire_front_cells"]), 10)
        p_grid = sim_mild.compute_ignition_probabilities(s0)
        cfg = PredictiveV2_4Config()
        plans, _, _ = update_incident_barrier_plans(
            sim_mild, s0, ti["incidents"], [], step_idx=1, next_plan_id=1, cfg=cfg, enable_penetration_check=True
        )
        g = evaluate_per_incident_gates(
            sim_mild, s0, ti, p_grid, plans, eligible_count=3, cfg=cfg
        )
        ig = g["incident_gates"][0]
        self.assertLess(ig["normalized_front_threat"], cfg.normalized_front_threat_high)
        self.assertEqual(ig["incident_mode"], "predictive_eligible")
        self.assertTrue(ig["predictive_allowed"])

    def test_37_v2_4_continuous_wind_threat_direction_agnostic(self):
        cfg = PredictiveV2_4Config()
        results = []
        for wdir in (0.0, 90.0, 180.0, 270.0, 135.0):
            sim = _make_uniform_sim(rows=24, cols=24, wind_speed_ms=11.5, wind_direction_deg=wdir)
            sim.env.fuel_moisture[:] = 0.06
            sim.env.humidity_pct[:] = 18.0
            sim._precompute_target_factors()
            # Symmetric single-cell ignition so cardinal directions are strictly comparable
            s0 = sim.create_initial_state(((12, 12),))
            ti = identify_fire_targets(sim, s0)
            p_grid = sim.compute_ignition_probabilities(s0)
            plans, _, _ = update_incident_barrier_plans(
                sim, s0, ti["incidents"], [], step_idx=1, next_plan_id=1, cfg=cfg, enable_penetration_check=True
            )
            g = evaluate_per_incident_gates(sim, s0, ti, p_grid, plans, eligible_count=3, cfg=cfg)
            results.append(g["incident_gates"][0]["continuous_wind_threat"])
        # High wind + high spread probability triggers elevated continuous threat regardless of direction
        self.assertTrue(all(val >= cfg.continuous_wind_threat_high for val in results))
        # Cardinal directions are symmetric on uniform flat grid
        self.assertAlmostEqual(results[0], results[1], places=2)
        self.assertAlmostEqual(results[1], results[2], places=2)
        self.assertAlmostEqual(results[2], results[3], places=2)

    def test_38_v2_4_utility_safe_override_blocks_inferior_direct_switch(self):
        sim = _make_uniform_sim(rows=28, cols=28, wind_speed_ms=9.0, wind_direction_deg=270.0)
        sim.env.fuel_moisture[:] = 0.10
        sim.env.humidity_pct[:] = 25.0
        s0 = sim.create_initial_state(((14, 10), (14, 11), (15, 10)))
        ti = identify_fire_targets(sim, s0)
        cfg = PredictiveV2_4Config(
            override_min_utility_ratio=1.5,
            override_protect_barrier_distance_cells=4.0,
            override_close_barrier_ratio=2.0,
        )
        plans, _, _ = update_incident_barrier_plans(
            sim, s0, ti["incidents"], [], step_idx=1, next_plan_id=1, cfg=cfg, enable_penetration_check=True
        )
        ar, ac = plans[0].anchor_cell
        # U1 already committed close to valid barrier anchor; U2 far from burning cells
        u_pred = FirefightingUnit("U1", ar, min(27, ac + 2), speed_cells_per_step=2.0, suppression_capacity=4, cooldown_steps=2)
        u_pred.assigned_target = (ar, ac)
        u_pred.assigned_role = "predictive_containment"
        u_dir = FirefightingUnit("U2", 14, 6, speed_cells_per_step=2.0, suppression_capacity=4, cooldown_steps=2)
        coord = MultiAgentCoordinator(sim)
        reserved = {(ar, ac)}
        _, _, _, _, gate = coord._assign_predictive_v2_4(
            [u_pred, u_dir], s0, ti, reserved, cfg, plans
        )
        # U1 must NOT be pulled away from its close, valid barrier when direct utility is inferior
        if gate["override_decisions"]:
            u1_decs = [d for d in gate["override_decisions"] if d["unit_id"] == "U1"]
            if u1_decs:
                self.assertEqual(u1_decs[0]["decision"], "BLOCKED")
                self.assertEqual(u_pred.assigned_role, "predictive_containment")
                self.assertEqual(u_pred.assigned_target, (ar, ac))
        else:
            self.assertEqual(u_pred.assigned_role, "predictive_containment")

    def test_39_v2_4_stronger_hysteresis_and_urgent_unreachable_switch(self):
        sim = _make_uniform_sim(rows=36, cols=36, wind_speed_ms=7.0, wind_direction_deg=270.0)
        s0 = sim.create_initial_state(((18, 8), (18, 28)))
        ti = identify_fire_targets(sim, s0)
        cfg = PredictiveV2_4Config(
            direct_reassignment_margin=0.70,
            urgent_unreachable_distance_cells=15.0,
        )
        plans, _, _ = update_incident_barrier_plans(
            sim, s0, ti["incidents"], [], step_idx=1, next_plan_id=1, cfg=cfg, enable_penetration_check=True
        )
        # Far target (dist=24 > 15) must trigger urgent_unreachable_target switch to closer fire (18,8)
        u = FirefightingUnit("U1", 18, 4, speed_cells_per_step=2.0, suppression_capacity=4, cooldown_steps=2)
        u.assigned_target = (18, 28)
        u.assigned_role = "direct_attack"
        coord = MultiAgentCoordinator(sim)
        _, _, _, notes, _ = coord._assign_predictive_v2_4(
            [u], s0, ti, {(18, 28)}, cfg, plans
        )
        self.assertEqual(u.assigned_target, (18, 8))
        self.assertIn("urgent_unreachable_target", notes[("U1", (18, 8))])

    def test_40_v2_4_per_incident_gating_independent_modes(self):
        sim = _make_uniform_sim(rows=40, cols=40, wind_speed_ms=4.0, wind_direction_deg=270.0)
        # Region around incident 0 (top-left): extreme wind + hot dry fuel
        sim.env.wind_speed_ms[:16, :16] = 14.0
        sim.env.fuel_moisture[:16, :16] = 0.03
        sim.env.humidity_pct[:16, :16] = 10.0
        sim.env.temperature_c[:16, :16] = 40.0
        sim.env.vegetation_density[:16, :16] = 0.95
        # Region around incident 1 (bottom-right): calm + cool wet fuel
        sim.env.wind_speed_ms[20:, 20:] = 2.0
        sim.env.fuel_moisture[20:, 20:] = 0.65
        sim.env.humidity_pct[20:, 20:] = 85.0
        sim.env.temperature_c[20:, 20:] = 12.0
        sim.env.vegetation_density[20:, 20:] = 0.15
        sim._precompute_target_factors()
        s0 = sim.create_initial_state(
            ((6, 6), (6, 7), (7, 6), (7, 7), (30, 30), (30, 31), (31, 30), (31, 31), (32, 30))
        )
        ti = identify_fire_targets(sim, s0)
        p_grid = sim.compute_ignition_probabilities(s0)
        cfg = PredictiveV2_4Config()
        plans, _, _ = update_incident_barrier_plans(
            sim, s0, ti["incidents"], [], step_idx=1, next_plan_id=1, cfg=cfg, enable_penetration_check=True
        )
        # 4 eligible units (> 2 incidents) so fleet is NOT saturated
        g = evaluate_per_incident_gates(sim, s0, ti, p_grid, plans, eligible_count=4, cfg=cfg)
        self.assertEqual(g["incident_count"], 2)
        modes = {ig["incident_mode"] for ig in g["incident_gates"]}
        # High-threat incident is direct_only; calm incident stays predictive_eligible
        self.assertIn("direct_only", modes)
        self.assertIn("predictive_eligible", modes)
        self.assertTrue(g["predictive_allowed"])

    def test_41_v2_4_reproducibility_and_config_validation(self):
        with self.assertRaises(ValueError):
            PredictiveV2_4Config(continuous_wind_threat_high=0.8, continuous_wind_threat_extreme=0.4)
        with self.assertRaises(ValueError):
            PredictiveV2_4Config(wind_reference_ms=0.0)
        with self.assertRaises(ValueError):
            PredictiveV2_4Config(override_min_utility_ratio=2.0, override_close_barrier_ratio=1.2)
        with self.assertRaises(ValueError):
            PredictiveV2_4Config(direct_reassignment_margin=-0.1)

        env = StandardizedEnvironment.load_csv(
            pathlib.Path("data/synthetic/environment.csv"),
            source_name="synthetic_env",
            is_synthetic=True,
        )
        sim = FireSimulator(env, SpreadModelConfig())
        s0 = sim.create_initial_state(((32, 32),))
        units = [
            FirefightingUnit("ENG-1", 26, 36, speed_cells_per_step=2.0, suppression_capacity=4, cooldown_steps=2),
            FirefightingUnit("ENG-2", 32, 40, speed_cells_per_step=2.0, suppression_capacity=4, cooldown_steps=2),
            FirefightingUnit("ENG-3", 38, 34, speed_cells_per_step=2.5, suppression_capacity=4, cooldown_steps=2),
        ]
        coord = MultiAgentCoordinator(sim)
        r1 = coord.run(s0, units, num_steps=10, strategy="predictive_interception_v2_4", seed=42)
        r2 = coord.run(s0, units, num_steps=10, strategy="predictive_interception_v2_4", seed=42)
        self.assertEqual(r1.summary, r2.summary)
        self.assertTrue(np.array_equal(r1.states, r2.states))


if __name__ == "__main__":
    unittest.main(verbosity=2)
