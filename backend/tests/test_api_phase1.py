"""Automated endpoint tests for FIRELINE AI Phase 1 FastAPI backend.

Uses a minimal in-process ASGI test helper (no extra httpx dependency required).
"""

from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from backend.api.app import create_app


def _asgi_request(
    app: Any,
    method: str,
    path: str,
    payload: Optional[Dict[str, Any]] = None,
) -> Tuple[int, Dict[str, Any]]:
    """Invoke a FastAPI ASGI app in-process and return (status_code, json_body)."""
    body_bytes = json.dumps(payload).encode("utf-8") if payload is not None else b""
    headers = [(b"host", b"testserver")]
    if payload is not None:
        headers.append((b"content-type", b"application/json"))
        headers.append((b"content-length", str(len(body_bytes)).encode("ascii")))

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method.upper(),
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": b"",
        "headers": headers,
        "server": ("testserver", 80),
        "client": ("127.0.0.1", 12345),
    }

    sent_request = False
    status_code = 500
    response_chunks = []

    async def receive() -> Dict[str, Any]:
        nonlocal sent_request
        if not sent_request:
            sent_request = True
            return {"type": "http.request", "body": body_bytes, "more_body": False}
        return {"type": "http.disconnect"}

    async def send(message: Dict[str, Any]) -> None:
        nonlocal status_code
        if message["type"] == "http.response.start":
            status_code = int(message["status"])
        elif message["type"] == "http.response.body":
            response_chunks.append(message.get("body", b""))

    asyncio.run(app(scope, receive, send))
    raw_body = b"".join(response_chunks).decode("utf-8")
    return status_code, json.loads(raw_body) if raw_body else {}


class TestAPIPhase1(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp_models = tempfile.TemporaryDirectory()
        self.models_dir = Path(self._tmp_models.name)
        self.app = create_app(models_dir=self.models_dir)

    def tearDown(self) -> None:
        self._tmp_models.cleanup()

    def test_1_health_reports_simulator_and_ml_unavailable_without_artifact(self) -> None:
        status, body = _asgi_request(self.app, "GET", "/health")
        self.assertEqual(status, 200)
        self.assertEqual(body["status"], "ok")
        self.assertTrue(body["simulator"]["available"])
        self.assertTrue(body["intelligence"]["available"])
        self.assertFalse(body["ml_model"]["available"])
        self.assertEqual(body["ml_model"]["status"], "not_available")
        self.assertFalse(body["validated_on_real_wildfires"])
        self.assertNotIn("C:\\", json.dumps(body))

    def test_2_health_reports_ml_available_only_when_valid_artifact_exists(self) -> None:
        # Write incomplete/invalid artifact first -> must still report unavailable
        (self.models_dir / "fire_spread_baseline_selected.joblib").write_bytes(b"placeholder")
        status_bad, body_bad = _asgi_request(self.app, "GET", "/health")
        self.assertEqual(status_bad, 200)
        self.assertFalse(body_bad["ml_model"]["available"])

        # Corrupt metadata JSON -> must report invalid_artifact (not available)
        (self.models_dir / "fire_spread_baseline_metadata.json").write_text("{bad json", encoding="utf-8")
        status_inv, body_inv = _asgi_request(self.app, "GET", "/health")
        self.assertEqual(status_inv, 200)
        self.assertFalse(body_inv["ml_model"]["available"])
        self.assertEqual(body_inv["ml_model"]["status"], "invalid_artifact")

        # Valid metadata + non-empty unparseable/blocked artifact -> distinguishes
        # artifact presence from runtime loadability (never reports available=True falsely)
        meta = {
            "model_id": "test_mock_model",
            "family": "LogisticRegression",
            "feature_columns": ["slope_deg"],
            "target_column": "next_step_ignited",
            "is_synthetic": True,
            "validated_on_real_wildfires": False,
        }
        (self.models_dir / "fire_spread_baseline_metadata.json").write_text(
            json.dumps(meta), encoding="utf-8"
        )
        status_ok, body_ok = _asgi_request(self.app, "GET", "/health")
        self.assertEqual(status_ok, 200)
        self.assertFalse(body_ok["ml_model"]["available"])
        self.assertEqual(body_ok["ml_model"]["status"], "artifact_present_runtime_unavailable")
        self.assertTrue(body_ok["ml_model"]["details"]["artifact_present"])
        self.assertFalse(body_ok["ml_model"]["details"]["runtime_loadable"])
        self.assertTrue(body_ok["ml_model"]["details"]["is_synthetic"])

    def test_3_capabilities_distinguishes_implemented_vs_planned(self) -> None:
        status, body = _asgi_request(self.app, "GET", "/capabilities")
        self.assertEqual(status, 200)
        impl_paths = {ep["path"] for ep in body["implemented_endpoints"]}
        plan_paths = {ep["path"] for ep in body["planned_endpoints"]}
        # Phase 1 + Phase 2 + Phase 3 endpoints implemented; /predict remains planned
        self.assertTrue({"/health", "/capabilities", "/analyze"}.issubset(impl_paths))
        self.assertIn("/simulate", impl_paths)
        self.assertIn("/simulation/{id}/status", impl_paths)
        self.assertIn("/simulation/{id}/result", impl_paths)
        self.assertIn("/ws/simulation/{id}", impl_paths)
        self.assertIn("/predict", plan_paths)
        self.assertIn("csv", body["supported_input_formats"])
        self.assertTrue(any("real-world" in lim.lower() for lim in body["limitations"]))
        self.assertNotIn("C:\\", json.dumps(body))

    def test_4_analyze_synthetic_environment_connects_orchestrator(self) -> None:
        status, body = _asgi_request(
            self.app,
            "POST",
            "/analyze",
            {
                "dataset_ref": "synthetic/environment.csv",
                "data_source": "synthetic",
                "available_teams": 3,
            },
        )
        self.assertEqual(status, 200)
        self.assertEqual(body["status"], "completed")
        self.assertEqual(body["record_count"], 4096)
        self.assertEqual(body["column_count"], 15)
        self.assertEqual(body["primary_task"], "fire_spread_forecasting")
        self.assertFalse(body["ml_training_executed"])
        self.assertTrue(body["quality_summary"]["grid_simulation_ready"])
        self.assertGreater(len(body["detected_mappings"]), 5)
        self.assertGreater(len(body["risk_regions"]), 0)
        self.assertNotIn("C:\\", json.dumps(body))
        self.assertNotIn("OneDrive", json.dumps(body))

    def test_5_analyze_synthetic_training_preserves_ambiguity(self) -> None:
        status, body = _asgi_request(
            self.app,
            "POST",
            "/analyze",
            {
                "dataset_ref": "synthetic/fire_training.csv",
                "data_source": "synthetic",
            },
        )
        self.assertEqual(status, 200)
        self.assertEqual(body["record_count"], 30965)
        self.assertFalse(body["ml_training_executed"])
        self.assertFalse(body["target_label_confirmed"])
        self.assertGreater(len(body["target_ambiguities"]), 0)
        self.assertNotIn("C:\\", json.dumps(body))

    def test_6_analyze_validation_errors_and_path_traversal_blocked(self) -> None:
        # Path traversal rejected with 422
        st_trav, body_trav = _asgi_request(
            self.app,
            "POST",
            "/analyze",
            {"dataset_ref": "../backend/README.md"},
        )
        self.assertEqual(st_trav, 422)
        self.assertEqual(body_trav["error_code"], "VALIDATION_ERROR")

        # Absolute Windows path rejected with 422
        st_abs, body_abs = _asgi_request(
            self.app,
            "POST",
            "/analyze",
            {"dataset_ref": "C:/Windows/System32/drivers/etc/hosts"},
        )
        self.assertEqual(st_abs, 422)
        self.assertEqual(body_abs["error_code"], "VALIDATION_ERROR")

        # Extra unexpected field rejected
        st_ext, _ = _asgi_request(
            self.app,
            "POST",
            "/analyze",
            {"dataset_ref": "synthetic/environment.csv", "unexpected": True},
        )
        self.assertEqual(st_ext, 422)

        # Negative team count rejected
        st_neg, _ = _asgi_request(
            self.app,
            "POST",
            "/analyze",
            {"dataset_ref": "synthetic/environment.csv", "available_teams": -2},
        )
        self.assertEqual(st_neg, 422)

        # Missing valid relative ref returns clean 404 without local path
        st_404, body_404 = _asgi_request(
            self.app,
            "POST",
            "/analyze",
            {"dataset_ref": "synthetic/does_not_exist.csv"},
        )
        self.assertEqual(st_404, 404)
        self.assertEqual(body_404["error_code"], "DATASET_NOT_FOUND")
        self.assertNotIn("C:\\", json.dumps(body_404))

    def test_7_unimplemented_predict_endpoint_returns_404(self) -> None:
        st_pred, _ = _asgi_request(self.app, "POST", "/predict", {})
        self.assertEqual(st_pred, 404)


if __name__ == "__main__":
    unittest.main(verbosity=2)
