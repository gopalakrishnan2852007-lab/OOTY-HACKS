"""Automated endpoint tests for FIRELINE AI Backend API Phase 2 (Simulation Execution)."""

from __future__ import annotations

import json
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any, Dict

import pandas as pd

from backend.api.app import create_app
from backend.api.simulation_manager import SimulationManager
from backend.tests.test_api_phase1 import _asgi_request


def _poll_until_done(app: Any, sim_id: str, timeout_s: float = 15.0) -> Dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        st, body = _asgi_request(app, "GET", f"/simulation/{sim_id}/status")
        assert st == 200, f"Unexpected status code {st}: {body}"
        if body["status"] in ("completed", "failed", "timed_out"):
            return body
        time.sleep(0.05)
    raise AssertionError(f"Simulation '{sim_id}' did not finish within {timeout_s}s")


def _default_units() -> list[Dict[str, Any]]:
    return [
        {"unit_id": "ENG-1", "row": 26, "col": 36, "speed_cells_per_step": 2.0, "suppression_capacity": 4, "cooldown_steps": 2},
        {"unit_id": "ENG-2", "row": 32, "col": 40, "speed_cells_per_step": 2.0, "suppression_capacity": 4, "cooldown_steps": 2},
        {"unit_id": "ENG-3", "row": 38, "col": 34, "speed_cells_per_step": 2.5, "suppression_capacity": 4, "cooldown_steps": 2},
    ]


class TestAPIPhase2(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp_models = tempfile.TemporaryDirectory()
        self.app = create_app(models_dir=Path(self._tmp_models.name))

    def tearDown(self) -> None:
        self._tmp_models.cleanup()

    def test_1_successful_multi_agent_simulation_and_result(self) -> None:
        st_acc, acc = _asgi_request(
            self.app,
            "POST",
            "/simulate",
            {
                "environment_ref": "synthetic/environment.csv",
                "data_source": "synthetic",
                "ignition_points": [[32, 32]],
                "units": _default_units(),
                "strategy": "predictive_interception_v2_3",
                "num_steps": 10,
                "seed": 42,
            },
        )
        self.assertEqual(st_acc, 202)
        sim_id = acc["simulation_id"]
        self.assertTrue(sim_id.startswith("sim_"))
        self.assertIn(acc["status"], ("queued", "running", "completed"))
        self.assertEqual(acc["status_url"], f"/simulation/{sim_id}/status")
        self.assertEqual(acc["result_url"], f"/simulation/{sim_id}/result")

        done = _poll_until_done(self.app, sim_id)
        self.assertEqual(done["status"], "completed")
        self.assertEqual(done["current_step"], 10)
        self.assertEqual(done["total_steps"], 10)
        self.assertEqual(done["progress_pct"], 100.0)

        st_res, res = _asgi_request(self.app, "GET", f"/simulation/{sim_id}/result")
        self.assertEqual(st_res, 200)
        self.assertEqual(res["simulation_id"], sim_id)
        self.assertEqual(len(res["final_grid_state"]), 64)
        self.assertEqual(len(res["final_grid_state"][0]), 64)
        self.assertEqual(res["metadata"]["strategy_requested"], "predictive_interception_v2_3")
        self.assertEqual(res["metadata"]["seed"], 42)
        self.assertFalse(res["metadata"]["ml_model_used"])
        self.assertFalse(res["metadata"]["validated_on_real_wildfires"])
        self.assertEqual(len(res["unit_statistics"]), 3)
        self.assertIn("total_cells_suppressed", res["containment_info"])
        self.assertIn("final_affected_area_ha", res["simulation_metrics"])
        self.assertEqual(res["affected_area_ha"], res["simulation_metrics"]["final_affected_area_ha"])
        self.assertNotIn("C:\\", json.dumps(res))
        self.assertNotIn("OneDrive", json.dumps(res))

    def test_2_successful_no_intervention_simulation(self) -> None:
        st_acc, acc = _asgi_request(
            self.app,
            "POST",
            "/simulate",
            {
                "environment_ref": "synthetic/environment.csv",
                "ignition_points": [[32, 32]],
                "strategy": "no_intervention",
                "num_steps": 8,
                "seed": 42,
            },
        )
        self.assertEqual(st_acc, 202)
        sim_id = acc["simulation_id"]
        done = _poll_until_done(self.app, sim_id)
        self.assertEqual(done["status"], "completed")

        st_res, res = _asgi_request(self.app, "GET", f"/simulation/{sim_id}/result")
        self.assertEqual(st_res, 200)
        self.assertEqual(res["unit_statistics"], [])
        self.assertEqual(res["containment_info"]["total_cells_suppressed"], 0)
        self.assertGreater(res["affected_area_ha"], 0.0)

    def test_3_invalid_requests_rejected(self) -> None:
        # Out-of-bounds ignition coordinate
        st1, _ = _asgi_request(
            self.app,
            "POST",
            "/simulate",
            {"ignition_points": [[64, 10]], "strategy": "no_intervention", "num_steps": 5},
        )
        self.assertEqual(st1, 422)

        # Unknown strategy
        st2, _ = _asgi_request(
            self.app,
            "POST",
            "/simulate",
            {"ignition_points": [[32, 32]], "strategy": "unknown_strat", "num_steps": 5},
        )
        self.assertEqual(st2, 422)

        # Multi-agent strategy with empty units
        st3, _ = _asgi_request(
            self.app,
            "POST",
            "/simulate",
            {"ignition_points": [[32, 32]], "strategy": "conventional_nearest", "units": [], "num_steps": 5},
        )
        self.assertEqual(st3, 422)

        # Duplicate unit_id
        st4, _ = _asgi_request(
            self.app,
            "POST",
            "/simulate",
            {
                "ignition_points": [[32, 32]],
                "strategy": "conventional_nearest",
                "units": [
                    {"unit_id": "U1", "row": 10, "col": 10},
                    {"unit_id": "U1", "row": 12, "col": 12},
                ],
                "num_steps": 5,
            },
        )
        self.assertEqual(st4, 422)

        # Path traversal in environment_ref
        st5, _ = _asgi_request(
            self.app,
            "POST",
            "/simulate",
            {"environment_ref": "../backend/README.md", "ignition_points": [[32, 32]], "strategy": "no_intervention"},
        )
        self.assertEqual(st5, 422)

        # Invalid num_steps
        st6, _ = _asgi_request(
            self.app,
            "POST",
            "/simulate",
            {"ignition_points": [[32, 32]], "strategy": "no_intervention", "num_steps": 0},
        )
        self.assertEqual(st6, 422)

        # Missing environment file -> 404
        st7, body7 = _asgi_request(
            self.app,
            "POST",
            "/simulate",
            {
                "environment_ref": "synthetic/missing_grid.csv",
                "ignition_points": [[32, 32]],
                "strategy": "no_intervention",
            },
        )
        self.assertEqual(st7, 404)
        self.assertEqual(body7["error_code"], "DATASET_NOT_FOUND")

    def test_4_unknown_simulation_id_returns_404(self) -> None:
        st_s, body_s = _asgi_request(self.app, "GET", "/simulation/sim_doesnotexist/status")
        self.assertEqual(st_s, 404)
        self.assertEqual(body_s["error_code"], "SIMULATION_NOT_FOUND")

        st_r, body_r = _asgi_request(self.app, "GET", "/simulation/sim_doesnotexist/result")
        self.assertEqual(st_r, 404)
        self.assertEqual(body_r["error_code"], "SIMULATION_NOT_FOUND")

    def test_5_simulation_failure_on_non_burnable_ignition(self) -> None:
        env_df = pd.read_csv(Path("data/synthetic/environment.csv"))
        nb_row = env_df[env_df["fuel_type"] == 0].iloc[0]
        r, c = int(nb_row["row"]), int(nb_row["col"])

        st_acc, acc = _asgi_request(
            self.app,
            "POST",
            "/simulate",
            {
                "environment_ref": "synthetic/environment.csv",
                "ignition_points": [[r, c]],
                "strategy": "no_intervention",
                "num_steps": 5,
            },
        )
        self.assertEqual(st_acc, 202)
        sim_id = acc["simulation_id"]
        done = _poll_until_done(self.app, sim_id)
        self.assertEqual(done["status"], "failed")
        self.assertEqual(done["error"]["error_code"], "SIMULATION_INPUT_ERROR")
        self.assertIn("non-burnable", done["error"]["message"])

        st_res, body_res = _asgi_request(self.app, "GET", f"/simulation/{sim_id}/result")
        self.assertEqual(st_res, 409)
        self.assertEqual(body_res["error_code"], "SIMULATION_INPUT_ERROR")

    def test_6_multiple_independent_concurrent_simulations(self) -> None:
        _, a1 = _asgi_request(
            self.app,
            "POST",
            "/simulate",
            {
                "environment_ref": "synthetic/environment.csv",
                "ignition_points": [[32, 32]],
                "strategy": "no_intervention",
                "num_steps": 10,
                "seed": 42,
            },
        )
        _, a2 = _asgi_request(
            self.app,
            "POST",
            "/simulate",
            {
                "environment_ref": "synthetic/environment.csv",
                "ignition_points": [[32, 32]],
                "units": _default_units(),
                "strategy": "conventional_nearest",
                "num_steps": 10,
                "seed": 42,
            },
        )
        id1, id2 = a1["simulation_id"], a2["simulation_id"]
        self.assertNotEqual(id1, id2)

        d1 = _poll_until_done(self.app, id1)
        d2 = _poll_until_done(self.app, id2)
        self.assertEqual(d1["status"], "completed")
        self.assertEqual(d2["status"], "completed")

        _, r1 = _asgi_request(self.app, "GET", f"/simulation/{id1}/result")
        _, r2 = _asgi_request(self.app, "GET", f"/simulation/{id2}/result")
        self.assertEqual(r1["metadata"]["strategy_requested"], "no_intervention")
        self.assertEqual(r2["metadata"]["strategy_requested"], "conventional_nearest")
        # Multi-agent suppression must produce strictly lower affected area than no_intervention
        self.assertLess(r2["affected_area_ha"], r1["affected_area_ha"])

    def test_7_timeout_handling_marks_job_timed_out(self) -> None:
        def _slow_runner(job: Any, spec: Dict[str, Any]) -> Dict[str, Any]:
            time.sleep(0.35)
            return {"metadata": {}, "status": "completed"}

        mgr = SimulationManager(runner_override=_slow_runner)
        app_t = create_app(models_dir=Path(self._tmp_models.name), simulation_manager=mgr)
        try:
            st_acc, acc = _asgi_request(
                app_t,
                "POST",
                "/simulate",
                {
                    "environment_ref": "synthetic/environment.csv",
                    "ignition_points": [[32, 32]],
                    "strategy": "no_intervention",
                    "num_steps": 5,
                    "timeout_seconds": 0.1,
                },
            )
            self.assertEqual(st_acc, 202)
            sid = acc["simulation_id"]
            # While running past timeout -> 409 SIMULATION_TIMED_OUT and status timed_out
            time.sleep(0.18)
            st_s, body_s = _asgi_request(app_t, "GET", f"/simulation/{sid}/status")
            self.assertEqual(st_s, 200)
            self.assertEqual(body_s["status"], "timed_out")
            st_r, body_r = _asgi_request(app_t, "GET", f"/simulation/{sid}/result")
            self.assertEqual(st_r, 409)
            self.assertEqual(body_r["error_code"], "SIMULATION_TIMED_OUT")
        finally:
            mgr.shutdown()


if __name__ == "__main__":
    unittest.main(verbosity=2)
