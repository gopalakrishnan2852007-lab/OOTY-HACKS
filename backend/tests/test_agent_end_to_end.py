"""Phase 4 External AI Agent Compatibility & End-to-End Test Suite.

Exercises FIRELINE AI strictly through its HTTP + WebSocket API using
`AgentCompatibilityClient` (no direct calls into FireSimulator or
MultiAgentCoordinator internals during workflow assertions).
"""

from __future__ import annotations

import asyncio
import json
import shutil
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from backend.api.app import create_app
from backend.api.simulation_manager import SimulationManager
from backend.data.synthetic_generator import SyntheticEnvironmentGenerator
from backend.tests.agent_compatibility_client import AgentCompatibilityClient


def _find_burnable(csv_path: Path, target_r: int, target_c: int) -> List[int]:
    df = pd.read_csv(csv_path)
    burnable = df[df["fuel_type"] != 0]
    dists = (burnable["row"] - target_r) ** 2 + (burnable["col"] - target_c) ** 2
    row = burnable.loc[dists.idxmin()]
    return [int(row["row"]), int(row["col"])]


def _default_units() -> List[Dict[str, Any]]:
    return [
        {"unit_id": "ENG-1", "row": 26, "col": 36, "speed_cells_per_step": 2.0, "suppression_capacity": 4, "cooldown_steps": 2},
        {"unit_id": "ENG-2", "row": 32, "col": 40, "speed_cells_per_step": 2.0, "suppression_capacity": 4, "cooldown_steps": 2},
        {"unit_id": "ENG-3", "row": 38, "col": 34, "speed_cells_per_step": 2.5, "suppression_capacity": 4, "cooldown_steps": 2},
    ]


class TestAgentEndToEnd(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp_root = tempfile.TemporaryDirectory()
        self.data_root = Path(self._tmp_root.name) / "data"
        self.synth_dir = self.data_root / "synthetic"
        self.synth_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(Path("data/synthetic/environment.csv"), self.synth_dir / "environment.csv")

        # Create isolated custom scenario grids inside TemporaryDirectory (data/synthetic untouched)
        high_wind_env = SyntheticEnvironmentGenerator(seed=201).generate(
            base_wind_speed_ms=12.5,
            base_wind_direction_deg=270.0,
            weather_seed=7201,
        )
        high_wind_env.save_csv(self.synth_dir / "high_wind_env.csv")

        low_moist_env = SyntheticEnvironmentGenerator(seed=202).generate(
            base_wind_speed_ms=7.0,
            base_wind_direction_deg=225.0,
            temperature_offset_c=8.0,
            humidity_offset_pct=-20.0,
            moisture_offset=-0.10,
            weather_seed=7202,
        )
        low_moist_env.save_csv(self.synth_dir / "low_moisture_env.csv")

        self.models_dir = Path(self._tmp_root.name) / "models_empty"
        self.models_dir.mkdir(parents=True, exist_ok=True)

        self.app = create_app(data_root=self.data_root, models_dir=self.models_dir)
        self.client = AgentCompatibilityClient(self.app)

    def tearDown(self) -> None:
        self._tmp_root.cleanup()

    def _validate_result_invariants(
        self,
        res: Dict[str, Any],
        ws_events: List[Dict[str, Any]],
        *,
        expected_steps: int,
        expected_units: int,
        env_csv_path: Path,
    ) -> None:
        # 1. Grid dimensions & valid cell states
        grid = np.asarray(res["final_grid_state"], dtype=np.int8)
        self.assertEqual(grid.shape, (64, 64))
        self.assertTrue(set(np.unique(grid).tolist()).issubset({0, 1, 2, 3}))

        # 2. Affected area matches actual final grid state (100 m cell = 1.0 ha)
        burning = int(np.sum(grid == 1))
        burned = int(np.sum(grid == 2))
        contained = int(np.sum(grid == 3))
        unburned = int(np.sum(grid == 0))
        self.assertEqual(burning + burned + contained + unburned, 4096)
        metrics = res["simulation_metrics"]
        self.assertEqual(metrics["final_burning_cells"], burning)
        self.assertEqual(metrics["final_burned_cells"], burned)
        self.assertEqual(metrics["final_contained_cells"], contained)
        self.assertEqual(metrics["final_unburned_cells"], unburned)
        self.assertAlmostEqual(res["affected_area_ha"], float(burning + burned), places=2)
        self.assertAlmostEqual(metrics["final_affected_area_ha"], float(burning + burned), places=2)

        # 3. Non-burnable cells must NEVER burn
        env_df = pd.read_csv(env_csv_path)
        nb_df = env_df[env_df["fuel_type"] == 0]
        for row in nb_df.itertuples(index=False):
            self.assertNotIn(int(grid[int(row.row), int(row.col)]), (1, 2))

        # 4. Unit statistics internal consistency
        ustats = res["unit_statistics"]
        self.assertEqual(len(ustats), expected_units)
        seen_ids = set()
        valid_statuses = {"AVAILABLE", "MOVING", "FIGHTING", "COOLDOWN", "RETURNING"}
        total_suppressed = 0
        total_travel = 0.0
        for u in ustats:
            self.assertNotIn(u["unit_id"], seen_ids)
            seen_ids.add(u["unit_id"])
            self.assertIn(u["status"], valid_statuses)
            self.assertTrue(0 <= u["final_row"] < 64 and 0 <= u["final_col"] < 64)
            self.assertTrue(0 <= u["remaining_capacity"] <= u["suppression_capacity"])
            self.assertAlmostEqual(u["travel_distance_m"], u["travel_distance_cells"] * 100.0, delta=0.2)
            total_suppressed += u["cells_suppressed"]
            total_travel += u["travel_distance_cells"]
        self.assertEqual(res["containment_info"]["total_cells_suppressed"], total_suppressed)
        self.assertAlmostEqual(metrics["total_travel_distance_cells"], total_travel, delta=0.05)

        # 5. Monotonic WebSocket sequence numbers & exact state reconstruction
        seqs = [e["seq"] for e in ws_events]
        self.assertEqual(seqs, sorted(seqs))
        self.assertEqual(len(seqs), len(set(seqs)))
        self.assertEqual(ws_events[0]["type"], "initial_state")
        self.assertEqual(ws_events[-1]["type"], "simulation_completed")

        reconstructed = np.zeros((64, 64), dtype=np.int8)
        for r, c in ws_events[0]["payload"]["burning_cells"]:
            reconstructed[r, c] = 1
        for r, c in ws_events[0]["payload"]["contained_cells"]:
            reconstructed[r, c] = 3
        deltas = [e for e in ws_events if e["type"] == "grid_delta"]
        self.assertEqual(len(deltas), expected_steps)
        for d in deltas:
            for r, c, pv, nv in d["payload"]["changes"]:
                self.assertEqual(int(reconstructed[r, c]), pv)
                reconstructed[r, c] = nv
        self.assertTrue(np.array_equal(reconstructed, grid))

        # 6. No ML predictions claimed when ML is unavailable
        self.assertFalse(res["metadata"]["ml_model_used"])
        self.assertFalse(res["metadata"]["validated_on_real_wildfires"])
        for fm in ws_events:
            if fm["type"] == "front_prediction":
                self.assertEqual(fm["payload"]["probability_mode"], "physics_only")
                self.assertIsNone(fm["payload"]["model_id"])
                for cell in fm["payload"]["cells"]:
                    self.assertIsNone(cell["p_ml"])
                    self.assertIsNone(cell["p_combined"])

    def test_1_capability_discovery_matches_openapi_implementation(self) -> None:
        st_h, health = self.client.get_health()
        self.assertEqual(st_h, 200)
        self.assertEqual(health["status"], "ok")
        self.assertTrue(health["simulator"]["available"])
        self.assertFalse(health["ml_model"]["available"])

        st_c, caps = self.client.get_capabilities()
        self.assertEqual(st_c, 200)
        st_o, openapi = self.client.get_openapi()
        self.assertEqual(st_o, 200)

        openapi_paths = set(openapi.get("paths", {}).keys())
        for ep in caps["implemented_endpoints"]:
            method = ep["method"].upper()
            path = ep["path"]
            if method == "WS":
                # OpenAPI 3.1 omits WS routes; verify WS responds cleanly to unknown ID
                ws_res = self.client.stream_websocket("sim_discovery_probe")
                self.assertTrue(ws_res["accepted"])
                self.assertEqual(ws_res["close_code"], 4404)
            else:
                # Normalize {id} vs {simulation_id}
                matched = any(
                    p.replace("{simulation_id}", "{id}") == path
                    for p in openapi_paths
                )
                self.assertTrue(matched, f"Advertised {method} {path} missing from OpenAPI paths {openapi_paths}")

        for ep in caps["planned_endpoints"]:
            self.assertNotIn(ep["path"], openapi_paths)

    def test_2_full_10_step_external_agent_workflow(self) -> None:
        # 1. Discover capabilities
        st_c, caps = self.client.get_capabilities()
        self.assertEqual(st_c, 200)
        self.assertIn("predictive_interception_v2_3", caps["available_simulation_strategies"])

        # 2. Check health
        st_h, health = self.client.get_health()
        self.assertEqual(st_h, 200)
        self.assertFalse(health["ml_model"]["available"])

        # 3. Submit valid wildfire analysis request
        st_a, analysis = self.client.analyze(
            {
                "dataset_ref": "synthetic/environment.csv",
                "data_source": "synthetic",
                "available_teams": 3,
            }
        )
        self.assertEqual(st_a, 200)
        self.assertEqual(analysis["record_count"], 4096)
        self.assertFalse(analysis["ml_training_executed"])

        # 4 & 5. Submit simulation request & receive simulation ID
        st_s, accepted = self.client.submit_simulation(
            {
                "environment_ref": "synthetic/environment.csv",
                "data_source": "synthetic",
                "ignition_points": [[32, 32]],
                "units": _default_units(),
                "strategy": "predictive_interception_v2_3",
                "num_steps": 12,
                "seed": 42,
            }
        )
        self.assertEqual(st_s, 202)
        sim_id = accepted["simulation_id"]

        # 6. Poll simulation status
        done = self.client.poll_until_terminal(sim_id)
        self.assertEqual(done["status"], "completed")
        self.assertEqual(done["progress_pct"], 100.0)

        # 7 & 8. Connect to WebSocket & receive initial grid + subsequent events
        ws = self.client.stream_websocket(sim_id)
        self.assertTrue(ws["accepted"])
        self.assertEqual(ws["close_code"], 1000)

        # 9 & 10. Retrieve final results & validate actual computed values
        st_r, res = self.client.get_simulation_result(sim_id)
        self.assertEqual(st_r, 200)
        self._validate_result_invariants(
            res,
            ws["events"],
            expected_steps=12,
            expected_units=3,
            env_csv_path=self.synth_dir / "environment.csv",
        )

    def test_3_challenge_scenarios_suite(self) -> None:
        scenarios = [
            ("small_fire_v2_3", "environment.csv", [[32, 32]], _default_units(), "predictive_interception_v2_3", 10, 42),
            (
                "multi_ignition",
                "environment.csv",
                [_find_burnable(self.synth_dir / "environment.csv", 24, 24), _find_burnable(self.synth_dir / "environment.csv", 42, 42)],
                _default_units(),
                "predictive_interception_v2_3",
                10,
                43,
            ),
            (
                "high_wind",
                "high_wind_env.csv",
                [_find_burnable(self.synth_dir / "high_wind_env.csv", 30, 22)],
                _default_units(),
                "predictive_interception_v2_3",
                10,
                44,
            ),
            (
                "low_moisture",
                "low_moisture_env.csv",
                [_find_burnable(self.synth_dir / "low_moisture_env.csv", 32, 32)],
                _default_units(),
                "predictive_interception_v2_3",
                10,
                45,
            ),
            ("no_intervention", "environment.csv", [[32, 32]], [], "no_intervention", 10, 42),
        ]

        results_by_name: Dict[str, Dict[str, Any]] = {}
        for label, env_file, igns, units, strat, steps, seed in scenarios:
            st, acc = self.client.submit_simulation(
                {
                    "environment_ref": f"synthetic/{env_file}",
                    "data_source": "synthetic",
                    "ignition_points": igns,
                    "units": units,
                    "strategy": strat,
                    "num_steps": steps,
                    "seed": seed,
                }
            )
            self.assertEqual(st, 202, f"Scenario {label} failed to submit: {acc}")
            sim_id = acc["simulation_id"]
            done = self.client.poll_until_terminal(sim_id)
            self.assertEqual(done["status"], "completed", f"Scenario {label} ended {done}")
            ws = self.client.stream_websocket(sim_id)
            st_r, res = self.client.get_simulation_result(sim_id)
            self.assertEqual(st_r, 200)
            self._validate_result_invariants(
                res,
                ws["events"],
                expected_steps=steps,
                expected_units=len(units),
                env_csv_path=self.synth_dir / env_file,
            )
            results_by_name[label] = res

        # Under identical seed 42, V2.3 must outperform no_intervention baseline
        self.assertLess(
            results_by_name["small_fire_v2_3"]["affected_area_ha"],
            results_by_name["no_intervention"]["affected_area_ha"],
        )
        # Non-burnable ignition must fail honestly
        env_df = pd.read_csv(self.synth_dir / "environment.csv")
        nb = env_df[env_df["fuel_type"] == 0].iloc[0]
        st_nb, acc_nb = self.client.submit_simulation(
            {
                "environment_ref": "synthetic/environment.csv",
                "ignition_points": [[int(nb["row"]), int(nb["col"])]],
                "strategy": "no_intervention",
                "num_steps": 5,
            }
        )
        self.assertEqual(st_nb, 202)
        done_nb = self.client.poll_until_terminal(acc_nb["simulation_id"])
        self.assertEqual(done_nb["status"], "failed")
        self.assertEqual(done_nb["error"]["error_code"], "SIMULATION_INPUT_ERROR")

    def test_4_reliability_errors_concurrency_and_timeout(self) -> None:
        # Malformed JSON -> 422
        st_bad, body_bad, _ = self.client.request_raw("POST", "/simulate", body=b"{not valid json")
        self.assertEqual(st_bad, 422)
        self.assertEqual(body_bad["error_code"], "VALIDATION_ERROR")

        # Missing required fields -> 422
        st_miss, _ = self.client.request_json("POST", "/simulate", {})
        self.assertEqual(st_miss, 422)

        # Unknown dataset -> 404
        st_ds, body_ds = self.client.analyze({"dataset_ref": "synthetic/nope.csv"})
        self.assertEqual(st_ds, 404)
        self.assertEqual(body_ds["error_code"], "DATASET_NOT_FOUND")

        # Unknown simulation ID -> 404 HTTP + 4404 WS
        st_u, _ = self.client.get_simulation_status("sim_unknown")
        self.assertEqual(st_u, 404)
        ws_u = self.client.stream_websocket("sim_unknown")
        self.assertEqual(ws_u["close_code"], 4404)

        # Concurrent simulation requests + multiple WS observers
        st1, a1 = self.client.submit_simulation(
            {"environment_ref": "synthetic/environment.csv", "ignition_points": [[32, 32]], "strategy": "no_intervention", "num_steps": 6, "seed": 1}
        )
        st2, a2 = self.client.submit_simulation(
            {"environment_ref": "synthetic/environment.csv", "ignition_points": [[32, 32]], "units": _default_units(), "strategy": "conventional_nearest", "num_steps": 6, "seed": 2}
        )
        self.assertEqual(st1, 202)
        self.assertEqual(st2, 202)
        self.assertNotEqual(a1["simulation_id"], a2["simulation_id"])

        async def _dual_ws(sid: str) -> Any:
            return await asyncio.gather(
                self.client.stream_websocket_async(sid),
                self.client.stream_websocket_async(sid),
            )

        w1, w2 = asyncio.run(_dual_ws(a2["simulation_id"]))
        self.assertEqual(len(w1["events"]), len(w2["events"]))
        self.assertEqual([e["seq"] for e in w1["events"]], [e["seq"] for e in w2["events"]])
        self.assertEqual(self.client.poll_until_terminal(a1["simulation_id"])["status"], "completed")

        # Timeout test using isolated slow manager
        def _slow(job: Any, spec: Dict[str, Any]) -> Dict[str, Any]:
            time.sleep(0.30)
            return {"metadata": {}, "status": "completed"}

        mgr = SimulationManager(data_root=self.data_root, runner_override=_slow)
        app_t = create_app(data_root=self.data_root, models_dir=self.models_dir, simulation_manager=mgr)
        c_t = AgentCompatibilityClient(app_t)
        try:
            _, acc_t = c_t.submit_simulation(
                {"environment_ref": "synthetic/environment.csv", "ignition_points": [[32, 32]], "strategy": "no_intervention", "num_steps": 5, "timeout_seconds": 0.1}
            )
            time.sleep(0.18)
            st_to, body_to = c_t.get_simulation_status(acc_t["simulation_id"])
            self.assertEqual(st_to, 200)
            self.assertEqual(body_to["status"], "timed_out")
            st_res, _ = c_t.get_simulation_result(acc_t["simulation_id"])
            self.assertEqual(st_res, 409)
        finally:
            mgr.shutdown()

    def test_5_measure_replay_vs_live_streaming_behavior(self) -> None:
        # Submit a 15-step multi-agent simulation and immediately attach WS observer
        st_s, acc = self.client.submit_simulation(
            {
                "environment_ref": "synthetic/environment.csv",
                "data_source": "synthetic",
                "ignition_points": [[32, 32]],
                "units": _default_units(),
                "strategy": "predictive_interception_v2_3",
                "num_steps": 15,
                "seed": 42,
            }
        )
        self.assertEqual(st_s, 202)
        ws = self.client.stream_websocket(acc["simulation_id"], record_status_on_receive=True)
        statuses = ws["event_job_statuses"]
        during_running = sum(1 for s in statuses if s == "running")
        after_completed = sum(1 for s in statuses if s == "completed")
        delta_count = len([e for e in ws["events"] if e["type"] == "grid_delta"])
        # Document measured reality: grid_delta events arrive strictly after completion (post-run replay)
        print(
            f"\n[STREAMING_MEASUREMENT] total_events={len(ws['events'])} deltas={delta_count} "
            f"arrived_while_running={during_running} arrived_after_completed={after_completed} "
            f"span_ms={ws['arrival_offsets_ms'][-1] - ws['arrival_offsets_ms'][0]:.2f}"
        )
        self.assertEqual(delta_count, 15)
        # Honest assertion: post-run replay delivers all deltas with status=='completed'
        delta_statuses = [
            s for e, s in zip(ws["events"], statuses) if e["type"] == "grid_delta"
        ]
        self.assertEqual(sum(1 for s in delta_statuses if s == "running"), 0)
        self.assertEqual(sum(1 for s in delta_statuses if s == "completed"), 15)


if __name__ == "__main__":
    unittest.main(verbosity=2)
