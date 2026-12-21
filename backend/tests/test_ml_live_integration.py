"""Controlled integration test verifying live ML inference on an active fire frontier."""

import math
import time
import unittest

from backend.api.app import create_app
from backend.api.services import APPROVED_DATA_ROOT, DEFAULT_MODELS_DIR
from backend.api.simulation_manager import SimulationManager
from backend.ml.inference import SELECTED_MODEL_ID
from backend.tests.test_api_phase1 import _asgi_request
from backend.tests.test_dataset_upload_workflow import _asgi_ws_collect


class TestMLLiveIntegration(unittest.TestCase):
    def test_active_frontier_scores_real_p_ml_without_fusing_p_combined(self) -> None:
        mgr = SimulationManager(
            data_root=APPROVED_DATA_ROOT,
            models_dir=DEFAULT_MODELS_DIR,
        )
        app = create_app(simulation_manager=mgr)

        st_h, health = _asgi_request(app, "GET", "/health")
        self.assertEqual(st_h, 200)
        self.assertTrue(
            health["ml_model"]["details"]["runtime_loadable"],
            "Expected gb_regularized runtime to be loadable for this integration test",
        )

        # Valid 64x64 environment with active fire frontier over 10 steps
        st_s, job = _asgi_request(
            app,
            "POST",
            "/simulate",
            payload={
                "environment_ref": "synthetic/environment.csv",
                "data_source": "synthetic",
                "ignition_points": [[32, 32]],
                "units": [
                    {"unit_id": "U1", "row": 28, "col": 28},
                    {"unit_id": "U2", "row": 36, "col": 36},
                ],
                "strategy": "conventional_nearest",
                "num_steps": 10,
                "seed": 42,
            },
        )
        self.assertEqual(st_s, 202)
        sim_id = job["simulation_id"]

        for _ in range(50):
            _, st_poll = _asgi_request(app, "GET", f"/simulation/{sim_id}/status")
            if st_poll["status"] in ("completed", "failed", "timed_out"):
                break
            time.sleep(0.1)

        st_r, result = _asgi_request(app, "GET", f"/simulation/{sim_id}/result")
        self.assertEqual(st_r, 200)
        self.assertEqual(result["status"], "completed")
        self.assertTrue(result["metadata"]["ml_model_used"])
        self.assertEqual(result["metadata"]["ml_status"]["model_id"], SELECTED_MODEL_ID)
        self.assertEqual(result["metadata"]["ml_status"]["probability_mode"], "hybrid_compare")

        ws_events = _asgi_ws_collect(app, f"/ws/simulation/{sim_id}")
        front_evs = [ev for ev in ws_events if ev["type"] == "front_prediction"]
        self.assertEqual(len(front_evs), 10)

        last_fp = front_evs[-1]["payload"]
        self.assertTrue(last_fp["ml_available"])
        self.assertEqual(last_fp["model_id"], SELECTED_MODEL_ID)
        self.assertEqual(last_fp["probability_mode"], "hybrid_compare")
        self.assertGreater(last_fp["cells_scored_ml"], 0)
        self.assertGreater(len(last_fp["cells"]), 0)

        for cell in last_fp["cells"]:
            self.assertIsNotNone(cell["p_ml"])
            self.assertTrue(math.isfinite(float(cell["p_ml"])))
            self.assertTrue(0.0 <= float(cell["p_ml"]) <= 1.0)
            self.assertTrue(math.isfinite(float(cell["p_physics"])))
            self.assertIsNone(cell["p_combined"])


if __name__ == "__main__":
    unittest.main()
