"""API tests for BLACKOUT Command Center endpoints."""

import tempfile
import threading
import time
import unittest
from pathlib import Path

from backend.api.app import create_app
from backend.api.blackout_service import BlackoutService
from backend.blackout.schemas import CHECKPOINT_STEPS, SCENARIO_IDS
from backend.tests.test_api_phase1 import _asgi_request


class TestAPIBlackout(unittest.TestCase):
    def setUp(self) -> None:
        self.app = create_app()

    def test_1_summary_endpoint_returns_real_artifacts(self) -> None:
        status, body = _asgi_request(self.app, "GET", "/blackout/summary")
        self.assertEqual(status, 200)
        self.assertTrue(body["available"])
        self.assertEqual(body["scenarios"], list(SCENARIO_IDS))
        self.assertEqual(body["checkpoints"], list(CHECKPOINT_STEPS))
        self.assertEqual(body["report"]["status"], "PASSED")
        self.assertIn("archive_sha256", body["manifest"])

    def test_2_all_valid_scenarios_and_checkpoints_return_4096_cells(self) -> None:
        for sc in SCENARIO_IDS:
            for ckpt in CHECKPOINT_STEPS:
                status, data = _asgi_request(
                    self.app, "GET", f"/blackout/scenario/{sc}/checkpoint/{ckpt}"
                )
                self.assertEqual(status, 200, f"Failed for {sc} T={ckpt}")
                self.assertEqual(len(data["cells"]), 4096)
                self.assertEqual(data["containment"]["units_count"], 6)
                if sc != "CAL01":
                    self.assertTrue(data["blind_truth_isolated"])
                    self.assertFalse(data["actual_outcome_available"])

    def test_3_invalid_scenario_or_checkpoint_rejected(self) -> None:
        st_sc, _ = _asgi_request(self.app, "GET", "/blackout/scenario/BAD_SCEN/checkpoint/18")
        self.assertEqual(st_sc, 400)
        st_ck, _ = _asgi_request(self.app, "GET", "/blackout/scenario/BLIND01/checkpoint/99")
        self.assertEqual(st_ck, 400)

    def test_4_missing_artifacts_handled_honestly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            svc = BlackoutService(output_dir=Path(tmp))
            app = create_app(blackout_service=svc)

            st_sum, b_sum = _asgi_request(app, "GET", "/blackout/summary")
            self.assertEqual(st_sum, 200)
            self.assertFalse(b_sum["available"])

            st_ckpt, _ = _asgi_request(app, "GET", "/blackout/scenario/BLIND01/checkpoint/18")
            self.assertEqual(st_ckpt, 404)

    def test_5_job_lifecycle_and_concurrent_job_rejection(self) -> None:
        gate = threading.Event()

        def _fake_runner(**kwargs):
            gate.wait(timeout=5.0)
            return {
                "output_dir": str(kwargs.get("output_dir")),
                "report": {
                    "status": "PASSED",
                    "total_runtime_seconds": 0.1,
                    "peak_traced_memory_mb": 1.0,
                },
            }

        with tempfile.TemporaryDirectory() as tmp:
            svc = BlackoutService(output_dir=Path(tmp), pipeline_runner=_fake_runner)
            app = create_app(blackout_service=svc)

            st1, b1 = _asgi_request(app, "POST", "/blackout/run", {"forecast_model_id": "hybrid_probabilistic"})
            self.assertEqual(st1, 202)
            job_id = b1["job_id"]

            # Second concurrent run must be rejected with 409
            st2, _ = _asgi_request(app, "POST", "/blackout/run", {"forecast_model_id": "hybrid_probabilistic"})
            self.assertEqual(st2, 409)

            gate.set()
            final_status = None
            for _ in range(30):
                st_poll, b_poll = _asgi_request(app, "GET", f"/blackout/run/{job_id}/status")
                self.assertEqual(st_poll, 200)
                final_status = b_poll["status"]
                if final_status == "completed":
                    break
                time.sleep(0.05)
            self.assertEqual(final_status, "completed")

            st_missing, _ = _asgi_request(app, "GET", "/blackout/run/nonexistent_job/status")
            self.assertEqual(st_missing, 404)

    def test_6_direct_sensor_coverage_matches_audit_across_all_15_checkpoints(self) -> None:
        expected_unobserved = {
            "CAL01": {18: 1970, 30: 1538, 42: 1294, 54: 1035, 66: 819},
            "BLIND01": {18: 1932, 30: 1517, 42: 1291, 54: 1027, 66: 843},
            "BLIND02": {18: 1964, 30: 1541, 42: 1322, 54: 1080, 66: 866},
        }
        for sc, ckpt_map in expected_unobserved.items():
            for ckpt, exp_unobs in ckpt_map.items():
                status, data = _asgi_request(
                    self.app, "GET", f"/blackout/scenario/{sc}/checkpoint/{ckpt}"
                )
                self.assertEqual(status, 200)
                si = data["sensor_intelligence"]
                self.assertEqual(si["unobserved_cells"], exp_unobs, f"{sc} T={ckpt}")
                self.assertEqual(si["directly_observed_cells"], 4096 - exp_unobs)

    def test_7_missing_archive_returns_null_coverage_never_zero(self) -> None:
        svc = BlackoutService(archive_path=Path("nonexistent_archive_xyz.zip"))
        app = create_app(blackout_service=svc)
        status, data = _asgi_request(app, "GET", "/blackout/scenario/CAL01/checkpoint/18")
        self.assertEqual(status, 200)
        si = data["sensor_intelligence"]
        self.assertIsNone(si["unobserved_cells"])
        self.assertIsNone(si["directly_observed_cells"])
        self.assertIsNone(si["sensor_provenance_counts"])

    def test_8_summary_includes_four_cal01_baselines_and_sensor_provenance(self) -> None:
        st_sum, body = _asgi_request(self.app, "GET", "/blackout/summary")
        self.assertEqual(st_sum, 200)
        comp = body.get("cal01_baseline_comparison")
        self.assertIsNotNone(comp)
        rolling = comp["rolling_origin_summary"]
        for baseline in ("persistence", "physics_spread", "historical_spread", "hybrid_probabilistic"):
            self.assertIn(baseline, rolling)
            for horizon in ("30m", "60m"):
                self.assertIn("brier_score", rolling[baseline][horizon])
                self.assertIn("pr_auc_average_precision", rolling[baseline][horizon])
                self.assertIn("ece_10bin", rolling[baseline][horizon])

        st_ck, ck = _asgi_request(self.app, "GET", "/blackout/scenario/BLIND01/checkpoint/18")
        self.assertEqual(st_ck, 200)
        sp = ck["sensor_intelligence"]["sensor_provenance_counts"]
        self.assertIsNotNone(sp)
        self.assertEqual(sum(sp.values()), 4096)
        self.assertIn("unobserved_prior", sp)
        for alloc in ck["containment"]["strategies"]["uncertainty_aware"]["allocations"]:
            self.assertIn("uncertainty_penalty", alloc)


if __name__ == "__main__":
    unittest.main()
