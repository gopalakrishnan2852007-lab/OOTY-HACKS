"""Automated tests for multipart dataset upload -> validation -> simulation -> ML sidecar.

Covers:
    1. Valid CSV upload (canonical 64x64 grid).
    2. Valid CSV upload with explicit schema_mapping & derived slope_deg.
    3. Valid JSON and JSONL 64x64 uploads.
    4. Invalid extension, empty file, and >10 MB oversized upload rejection.
    5. Path traversal filename protection.
    6. Invalid grid dimensions, duplicate (row, col) coordinates, missing required
       columns, NaN values, and invalid fuel codes (no imputation).
    7. End-to-end upload -> POST /simulate -> WS == /result parity proving the
       simulator ACTUALLY executes on the uploaded environment rather than the
       default synthetic/environment.csv.
    8. Runtime-honest /health & /capabilities ML status (artifact presence !=
       runtime loadability) and fail-soft physics_only simulation behavior.
    9. Isolated unit-test double verifying exact 16-feature extraction from the
       uploaded environment (does NOT claim real sklearn inference).
"""

from __future__ import annotations

import asyncio
import io
import json
import shutil
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from backend.api.app import create_app
from backend.api.services import DEFAULT_MODELS_DIR
from backend.api.simulation_manager import SimulationManager
from backend.api.upload_service import MAX_UPLOAD_BYTES
from backend.data.adapter import StandardizedEnvironment
from backend.ml.inference import (
    FEATURE_COLUMNS,
    IgnitionProbabilitySidecar,
    SELECTED_MODEL_ID,
)
from backend.simulation.config import GRID_COLS, GRID_ROWS
from backend.simulation.fire_simulator import FireSimulator


def _make_valid_env_df(
    *,
    fuel_code: int = 3,
    elevation_base: float = 900.0,
    wind_speed: float = 6.0,
    moisture: float = 0.12,
    non_burnable_except: Optional[Tuple[int, int]] = None,
) -> pd.DataFrame:
    """Create a deterministic 64x64 environment DataFrame for testing."""
    rows, cols = np.meshgrid(
        np.arange(GRID_ROWS, dtype=np.int32),
        np.arange(GRID_COLS, dtype=np.int32),
        indexing="ij",
    )
    elev = elevation_base + rows * 2.0 + cols * 1.5
    fuel = np.full((GRID_ROWS, GRID_COLS), fuel_code, dtype=np.int32)
    veg = np.full((GRID_ROWS, GRID_COLS), 0.85, dtype=np.float64)
    if non_burnable_except is not None:
        fuel[:, :] = 0
        veg[:, :] = 0.0
        er, ec = non_burnable_except
        fuel[er, ec] = fuel_code
        veg[er, ec] = 0.85
    return pd.DataFrame(
        {
            "row": rows.ravel(),
            "col": cols.ravel(),
            "elevation_m": elev.ravel(),
            "slope_deg": np.full(GRID_ROWS * GRID_COLS, 4.5, dtype=np.float64),
            "vegetation_density": veg.ravel(),
            "fuel_type": fuel.ravel(),
            "fuel_moisture": np.full(GRID_ROWS * GRID_COLS, moisture, dtype=np.float64),
            "temperature_c": np.full(GRID_ROWS * GRID_COLS, 34.0, dtype=np.float64),
            "humidity_pct": np.full(GRID_ROWS * GRID_COLS, 25.0, dtype=np.float64),
            "wind_speed_ms": np.full(GRID_ROWS * GRID_COLS, wind_speed, dtype=np.float64),
            "wind_direction_deg": np.full(GRID_ROWS * GRID_COLS, 270.0, dtype=np.float64),
        }
    )


def _encode_multipart(
    files: Dict[str, Tuple[str, bytes, str]],
    fields: Optional[Dict[str, str]] = None,
    boundary: str = "----FirelineTestBoundary7MA4YWxkTrZu0gW",
) -> Tuple[bytes, str]:
    """Encode a valid RFC 7578 multipart/form-data body without external deps."""
    buf = io.BytesIO()
    for name, value in (fields or {}).items():
        buf.write(f"--{boundary}\r\n".encode("utf-8"))
        buf.write(f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode("utf-8"))
        buf.write(value.encode("utf-8"))
        buf.write(b"\r\n")
    for field_name, (filename, content, content_type) in files.items():
        buf.write(f"--{boundary}\r\n".encode("utf-8"))
        buf.write(
            f'Content-Disposition: form-data; name="{field_name}"; filename="{filename}"\r\n'.encode(
                "utf-8"
            )
        )
        buf.write(f"Content-Type: {content_type}\r\n\r\n".encode("utf-8"))
        buf.write(content)
        buf.write(b"\r\n")
    buf.write(f"--{boundary}--\r\n".encode("utf-8"))
    return buf.getvalue(), f"multipart/form-data; boundary={boundary}"


def _asgi_request(
    app: Any,
    method: str,
    path: str,
    *,
    json_body: Optional[Dict[str, Any]] = None,
    raw_body: Optional[bytes] = None,
    headers: Optional[List[Tuple[bytes, bytes]]] = None,
) -> Tuple[int, Dict[str, Any]]:
    body_bytes = raw_body if raw_body is not None else b""
    req_headers: List[Tuple[bytes, bytes]] = list(headers or [])
    if json_body is not None:
        body_bytes = json.dumps(json_body).encode("utf-8")
        req_headers.append((b"content-type", b"application/json"))
    req_headers.append((b"content-length", str(len(body_bytes)).encode("ascii")))

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": b"",
        "headers": req_headers,
    }
    sent = False
    resp_status = 500
    resp_chunks: List[bytes] = []

    async def receive() -> Dict[str, Any]:
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": body_bytes, "more_body": False}
        return {"type": "http.disconnect"}

    async def send(message: Dict[str, Any]) -> None:
        nonlocal resp_status
        if message["type"] == "http.response.start":
            resp_status = int(message["status"])
        elif message["type"] == "http.response.body":
            resp_chunks.append(message.get("body", b""))

    asyncio.run(app(scope, receive, send))
    raw_out = b"".join(resp_chunks)
    parsed = json.loads(raw_out.decode("utf-8")) if raw_out else {}
    return resp_status, parsed


def _asgi_ws_collect(app: Any, path: str) -> List[Dict[str, Any]]:
    scope = {
        "type": "websocket",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "scheme": "ws",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": b"",
        "headers": [],
    }
    events: List[Dict[str, Any]] = []
    disconnected = False

    async def receive() -> Dict[str, Any]:
        nonlocal disconnected
        if not disconnected:
            disconnected = True
            return {"type": "websocket.connect"}
        await asyncio.sleep(0.05)
        return {"type": "websocket.disconnect", "code": 1000}

    async def send(message: Dict[str, Any]) -> None:
        if message["type"] == "websocket.send" and message.get("text"):
            events.append(json.loads(message["text"]))

    asyncio.run(app(scope, receive, send))
    return events


def _wait_for_terminal(app: Any, sim_id: str, timeout: float = 10.0) -> Dict[str, Any]:
    deadline = time.monotonic() + timeout
    last: Dict[str, Any] = {}
    while time.monotonic() < deadline:
        code, body = _asgi_request(app, "GET", f"/simulation/{sim_id}/status")
        assert code == 200, f"Unexpected status code {code}: {body}"
        last = body
        if body["status"] in ("completed", "failed", "timed_out"):
            return body
        time.sleep(0.05)
    raise AssertionError(f"Simulation {sim_id} did not finish within {timeout}s: {last}")


class _RecordingTestDoubleEstimator:
    """Strictly a unit-test double to verify 16-feature plumbing & masking.

    Does NOT represent scikit-learn or real gb_regularized model predictions.
    """

    def __init__(self) -> None:
        self.last_df: Optional[pd.DataFrame] = None

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        self.last_df = df.copy()
        n = len(df)
        p = np.full(n, 0.42, dtype=np.float64)
        return np.column_stack([1.0 - p, p])


class TestDatasetUploadWorkflow(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp_root = Path(tempfile.mkdtemp(prefix="fireline_upload_test_"))
        self.data_root = self._tmp_root / "data"
        (self.data_root / "synthetic").mkdir(parents=True)
        # Copy canonical built-in env for baseline comparison
        repo_env = Path("data/synthetic/environment.csv")
        shutil.copy2(repo_env, self.data_root / "synthetic" / "environment.csv")
        self.sim_mgr = SimulationManager(
            data_root=self.data_root,
            models_dir=DEFAULT_MODELS_DIR,
            max_workers=2,
        )
        self.app = create_app(
            data_root=self.data_root,
            models_dir=DEFAULT_MODELS_DIR,
            simulation_manager=self.sim_mgr,
        )

    def tearDown(self) -> None:
        self.sim_mgr.shutdown()
        shutil.rmtree(self._tmp_root, ignore_errors=True)

    def _upload(
        self,
        filename: str,
        content: bytes,
        content_type: str = "text/csv",
        fields: Optional[Dict[str, str]] = None,
    ) -> Tuple[int, Dict[str, Any]]:
        body, ctype = _encode_multipart(
            {"file": (filename, content, content_type)},
            fields=fields,
        )
        return _asgi_request(
            self.app,
            "POST",
            "/datasets/upload",
            raw_body=body,
            headers=[(b"content-type", ctype.encode("ascii"))],
        )

    def test_1_valid_csv_upload_and_listing(self) -> None:
        csv_bytes = _make_valid_env_df().to_csv(index=False).encode("utf-8")
        status, body = self._upload("fresh_grid.csv", csv_bytes, "text/csv", {"data_source": "official"})
        self.assertEqual(status, 201, body)
        self.assertTrue(body["upload_id"].startswith("upl_"))
        self.assertTrue(body["grid_simulation_ready"])
        self.assertEqual(body["grid_shape"], [64, 64])
        self.assertEqual(body["validation_errors"], [])
        self.assertTrue(body["environment_ref"].startswith("uploads/upl_"))
        self.assertTrue(body["environment_ref"].endswith("/environment.csv"))
        self.assertNotIn("C:\\", json.dumps(body))
        self.assertIsNotNone(body["analysis"])

        # Verify file lives under isolated upload directory and not under original filename
        env_path = self.data_root / body["environment_ref"]
        self.assertTrue(env_path.exists())
        self.assertFalse((self.data_root / "uploads" / "fresh_grid.csv").exists())

        # GET /datasets lists both builtins and uploads
        ls_status, ls_body = _asgi_request(self.app, "GET", "/datasets")
        self.assertEqual(ls_status, 200)
        self.assertTrue(any(u["upload_id"] == body["upload_id"] for u in ls_body["uploads"]))

    def test_2_valid_csv_with_explicit_schema_mapping_and_derived_slope(self) -> None:
        df = _make_valid_env_df(elevation_base=1200.0).drop(columns=["slope_deg"])
        df = df.rename(
            columns={
                "row": "grid_r",
                "col": "grid_c",
                "elevation_m": "elev",
                "vegetation_density": "veg_frac",
                "fuel_type": "fuel_code",
                "fuel_moisture": "moist",
                "temperature_c": "temp_c",
                "humidity_pct": "rh",
                "wind_speed_ms": "wspd",
                "wind_direction_deg": "wdir",
            }
        )
        mapping = {
            "dataset_name": "organiser_aliased",
            "column_mapping": {
                "row": "grid_r",
                "col": "grid_c",
                "elevation_m": "elev",
                "vegetation_density": "veg_frac",
                "fuel_type": "fuel_code",
                "fuel_moisture": "moist",
                "temperature_c": "temp_c",
                "humidity_pct": "rh",
                "wind_speed_ms": "wspd",
                "wind_direction_deg": "wdir",
            },
        }
        status, body = self._upload(
            "aliased_no_slope.csv",
            df.to_csv(index=False).encode("utf-8"),
            "text/csv",
            {"data_source": "official", "schema_mapping": json.dumps(mapping)},
        )
        self.assertEqual(status, 201, body)
        self.assertTrue(body["grid_simulation_ready"], body)
        self.assertTrue(any("compute_slope_deg" in w for w in body["warnings"]))

    def test_3_valid_json_and_jsonl_uploads(self) -> None:
        df = _make_valid_env_df(elevation_base=750.0)
        json_bytes = json.dumps(df.to_dict(orient="records")).encode("utf-8")
        st_j, body_j = self._upload("grid.json", json_bytes, "application/json")
        self.assertEqual(st_j, 201, body_j)
        self.assertTrue(body_j["grid_simulation_ready"])

        jsonl_str = "\n".join(json.dumps(rec) for rec in df.to_dict(orient="records"))
        st_jl, body_jl = self._upload("grid.jsonl", jsonl_str.encode("utf-8"), "application/x-ndjson")
        self.assertEqual(st_jl, 201, body_jl)
        self.assertTrue(body_jl["grid_simulation_ready"])

    def test_4_security_extension_size_empty_and_path_traversal(self) -> None:
        # Invalid extension
        st_ext, b_ext = self._upload("notes.txt", b"hello", "text/plain")
        self.assertEqual(st_ext, 400)
        self.assertEqual(b_ext["error_code"], "UNSUPPORTED_UPLOAD_FORMAT")

        # Empty file
        st_emp, b_emp = self._upload("empty.csv", b"", "text/csv")
        self.assertEqual(st_emp, 400)
        self.assertEqual(b_emp["error_code"], "EMPTY_UPLOAD")

        # Oversized file (>10 MB)
        oversized = b"a" * (MAX_UPLOAD_BYTES + 1024)
        st_big, b_big = self._upload("huge.csv", oversized, "text/csv")
        self.assertEqual(st_big, 413)
        self.assertEqual(b_big["error_code"], "UPLOAD_TOO_LARGE")

        # Path traversal attempts rejected strictly before writing to disk
        for bad_name in ("../../evil.csv", "..\\evil.csv", "/etc/passwd.csv", "sub/file.csv"):
            st_bad, b_bad = self._upload(bad_name, b"row,col\n0,0\n", "text/csv")
            self.assertEqual(st_bad, 400, f"Expected 400 for {bad_name}, got {st_bad}")
            self.assertEqual(b_bad["error_code"], "INVALID_UPLOAD_FILENAME")

        # Confirm nothing was written to uploads directory from rejected uploads
        uploads_dir = self.data_root / "uploads"
        self.assertFalse(uploads_dir.exists())

        # Windows drive-prefixed filename: python-multipart strips directory prefix to basename
        # before FastAPI receives it; verify server still isolates under uploads/upl_<id>/raw.csv
        st_win, b_win = self._upload("C:\\temp\\a.csv", b"row,col\n0,0\n", "text/csv")
        self.assertEqual(st_win, 201)
        self.assertEqual(b_win["original_filename"], "a.csv")
        self.assertTrue(b_win["dataset_ref"].startswith("uploads/upl_"))
        self.assertTrue(b_win["dataset_ref"].endswith("/raw.csv"))
        self.assertFalse(b_win["grid_simulation_ready"])

    def test_5_invalid_grid_dimensions_duplicates_missing_and_nans(self) -> None:
        # Wrong row count (100 rows instead of 4096)
        small_df = _make_valid_env_df().head(100)
        st, body = self._upload("small.csv", small_df.to_csv(index=False).encode("utf-8"))
        self.assertEqual(st, 201)
        self.assertFalse(body["grid_simulation_ready"])
        self.assertIsNone(body["environment_ref"])
        self.assertTrue(any("4096" in e for e in body["validation_errors"]))

        # Duplicate coordinates
        dup_df = _make_valid_env_df()
        dup_df.loc[1, "row"] = dup_df.loc[0, "row"]
        dup_df.loc[1, "col"] = dup_df.loc[0, "col"]
        st_d, body_d = self._upload("dup.csv", dup_df.to_csv(index=False).encode("utf-8"))
        self.assertEqual(st_d, 201)
        self.assertFalse(body_d["grid_simulation_ready"])
        self.assertIsNone(body_d["environment_ref"])
        self.assertTrue(any("duplicate" in e.lower() for e in body_d["validation_errors"]))

        # Missing required columns (no invented values!)
        miss_df = _make_valid_env_df().drop(columns=["wind_speed_ms", "fuel_moisture"])
        st_m, body_m = self._upload("missing.csv", miss_df.to_csv(index=False).encode("utf-8"))
        self.assertEqual(st_m, 201)
        self.assertFalse(body_m["grid_simulation_ready"])
        self.assertIsNone(body_m["environment_ref"])
        self.assertIn("wind_speed_ms", body_m["missing_required_fields"])
        self.assertIn("fuel_moisture", body_m["missing_required_fields"])

        # NaN value + invalid fuel code
        nan_df = _make_valid_env_df()
        nan_df.loc[5, "temperature_c"] = np.nan
        nan_df.loc[10, "fuel_type"] = 99
        st_n, body_n = self._upload("invalid_vals.csv", nan_df.to_csv(index=False).encode("utf-8"))
        self.assertEqual(st_n, 201)
        self.assertFalse(body_n["grid_simulation_ready"])
        self.assertIsNone(body_n["environment_ref"])
        self.assertTrue(any("temperature_c" in e for e in body_n["validation_errors"]))
        self.assertTrue(any("fuel_type" in e for e in body_n["validation_errors"]))

    def test_6_upload_then_simulate_proves_uploaded_env_is_used(self) -> None:
        # Isolated burnable island at (26, 24) surrounded entirely by non_burnable fuel_type=0
        island_df = _make_valid_env_df(
            fuel_code=3,
            wind_speed=12.0,
            moisture=0.05,
            non_burnable_except=(26, 24),
        )
        st_u, up_island = self._upload("island.csv", island_df.to_csv(index=False).encode("utf-8"))
        self.assertEqual(st_u, 201, up_island)
        self.assertTrue(up_island["grid_simulation_ready"])

        # Run baseline built-in synthetic/environment.csv
        st_b, job_b = _asgi_request(
            self.app,
            "POST",
            "/simulate",
            json_body={
                "environment_ref": "synthetic/environment.csv",
                "data_source": "synthetic",
                "ignition_points": [[26, 24]],
                "units": [],
                "strategy": "no_intervention",
                "num_steps": 10,
                "seed": 42,
            },
        )
        self.assertEqual(st_b, 202)
        _wait_for_terminal(self.app, job_b["simulation_id"])
        _, res_builtin = _asgi_request(self.app, "GET", f"/simulation/{job_b['simulation_id']}/result")

        # Run uploaded island environment (fire CANNOT spread beyond (26, 24) -> 1 ha max!)
        st_i, job_i = _asgi_request(
            self.app,
            "POST",
            "/simulate",
            json_body={
                "environment_ref": up_island["environment_ref"],
                "data_source": "official",
                "ignition_points": [[26, 24]],
                "units": [],
                "strategy": "no_intervention",
                "num_steps": 10,
                "seed": 42,
            },
        )
        self.assertEqual(st_i, 202)
        _wait_for_terminal(self.app, job_i["simulation_id"])
        _, res_island = _asgi_request(self.app, "GET", f"/simulation/{job_i['simulation_id']}/result")

        # Proof that uploaded env actually drove FireSimulator (not default synthetic/environment.csv)
        self.assertEqual(res_island["metadata"]["environment_ref"], up_island["environment_ref"])
        self.assertLessEqual(res_island["affected_area_ha"], 1.0)
        self.assertGreater(res_builtin["affected_area_ha"], res_island["affected_area_ha"])

        # Verify WebSocket events match /result and honestly report ML status
        _, health = _asgi_request(self.app, "GET", "/health")
        runtime_loadable = bool(health["ml_model"]["details"]["runtime_loadable"])

        ws_events = _asgi_ws_collect(self.app, f"/ws/simulation/{job_i['simulation_id']}")
        self.assertTrue(any(ev["type"] == "initial_state" for ev in ws_events))
        self.assertTrue(any(ev["type"] == "simulation_completed" for ev in ws_events))
        front_evs = [ev for ev in ws_events if ev["type"] == "front_prediction"]
        self.assertGreater(len(front_evs), 0)

        if runtime_loadable:
            self.assertEqual(front_evs[0]["payload"]["probability_mode"], "hybrid_compare")
            self.assertTrue(front_evs[0]["payload"]["ml_available"])
            self.assertEqual(front_evs[0]["payload"]["model_id"], SELECTED_MODEL_ID)
            self.assertTrue(res_island["metadata"]["ml_model_used"])
            self.assertEqual(res_island["metadata"]["ml_status"]["model_id"], SELECTED_MODEL_ID)
            self.assertEqual(res_island["metadata"]["ml_status"]["probability_mode"], "hybrid_compare")

            # Also verify builtin run produces actual finite non-null p_ml values (and p_combined=None)
            ws_events_b = _asgi_ws_collect(self.app, f"/ws/simulation/{job_b['simulation_id']}")
            front_b = [ev for ev in ws_events_b if ev["type"] == "front_prediction"]
            scored_cells = [
                c for ev in front_b for c in ev["payload"]["cells"] if c.get("p_ml") is not None
            ]
            self.assertGreater(len(scored_cells), 0)
            for cell in scored_cells:
                self.assertTrue(0.0 <= float(cell["p_ml"]) <= 1.0)
                self.assertIsNone(cell["p_combined"])
        else:
            self.assertEqual(front_evs[0]["payload"]["probability_mode"], "physics_only")
            self.assertFalse(front_evs[0]["payload"]["ml_available"])
            self.assertFalse(res_island["metadata"]["ml_model_used"])
            self.assertTrue(bool(res_island["metadata"]["ml_status"]["reason"]))
            for ev in front_evs:
                for cell in ev["payload"]["cells"]:
                    self.assertIsNone(cell["p_ml"])

    def test_7_health_and_capabilities_distinguish_artifact_vs_runtime(self) -> None:
        st_h, health = _asgi_request(self.app, "GET", "/health")
        self.assertEqual(st_h, 200)
        self.assertTrue(health["ml_model"]["details"]["artifact_present"])
        self.assertFalse(health["validated_on_real_wildfires"])
        runtime_loadable = bool(health["ml_model"]["details"]["runtime_loadable"])

        st_c, caps = _asgi_request(self.app, "GET", "/capabilities")
        self.assertEqual(st_c, 200)
        impl_paths = {ep["path"] for ep in caps["implemented_endpoints"]}
        self.assertIn("/datasets/upload", impl_paths)
        self.assertIn("/datasets", impl_paths)

        if runtime_loadable:
            self.assertTrue(health["ml_model"]["available"])
            self.assertEqual(health["ml_model"]["status"], "ready")
            self.assertEqual(health["ml_model"]["details"]["model_id"], SELECTED_MODEL_ID)
            self.assertTrue(caps["ml_status"]["available"])
        else:
            self.assertFalse(health["ml_model"]["available"])
            self.assertEqual(health["ml_model"]["status"], "artifact_present_runtime_unavailable")
            self.assertTrue(bool(health["ml_model"]["details"]["reason"]))
            self.assertFalse(caps["ml_status"]["available"])

    def test_8_sidecar_extracts_exact_16_features_from_uploaded_env(self) -> None:
        # Test double ONLY verifies feature extraction plumbing & p_physics/p_ml separation.
        custom_df = _make_valid_env_df(elevation_base=1500.0, wind_speed=8.0, moisture=0.18)
        st_u, up = self._upload("feat_check.csv", custom_df.to_csv(index=False).encode("utf-8"))
        self.assertEqual(st_u, 201)
        env = StandardizedEnvironment.load_csv(
            self.data_root / up["environment_ref"],
            source_name=up["environment_ref"],
            is_synthetic=False,
        )
        sim = FireSimulator(env)
        state = sim.create_initial_state(ignition_points=[(20, 20)])

        double = _RecordingTestDoubleEstimator()
        sidecar = IgnitionProbabilitySidecar(
            model_path=DEFAULT_MODELS_DIR / "fire_spread_baseline_selected.joblib",
            metadata_path=DEFAULT_MODELS_DIR / "fire_spread_baseline_metadata.json",
            expected_model_id=SELECTED_MODEL_ID,
            loader=lambda _p: double,
        )
        hybrid = sidecar.predict(sim, state)
        self.assertTrue(hybrid.available)
        self.assertEqual(hybrid.probability_mode, "hybrid_compare")
        self.assertIsNotNone(hybrid.p_ml)
        self.assertIsNone(hybrid.p_combined)
        self.assertIsNotNone(double.last_df)
        self.assertEqual(tuple(double.last_df.columns), FEATURE_COLUMNS)
        self.assertEqual(len(double.last_df.columns), 16)
        # Confirm elevation came from uploaded env (~1500+ range), not synthetic default
        self.assertGreater(float(double.last_df["elevation_m"].min()), 1500.0)


if __name__ == "__main__":
    unittest.main()
