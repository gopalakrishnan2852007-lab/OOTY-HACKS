"""Automated WebSocket streaming tests for FIRELINE AI Backend API Phase 3.

Uses an in-process ASGI WebSocket harness (no extra httpx/websocket client
dependency required) so tests execute deterministically and offline.
"""

from __future__ import annotations

import asyncio
import json
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from fastapi import WebSocketDisconnect

from backend.api.app import create_app
from backend.tests.test_api_phase1 import _asgi_request
from backend.tests.test_api_phase2 import _default_units, _poll_until_done


async def _asgi_ws_collect(
    app: Any,
    path: str,
    *,
    max_messages: Optional[int] = None,
    disconnect_after: Optional[int] = None,
) -> Tuple[bool, List[Dict[str, Any]], Optional[int], Optional[str]]:
    """Connect to an ASGI WebSocket route and collect JSON messages until close."""
    scope = {
        "type": "websocket",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "scheme": "ws",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": b"",
        "headers": [(b"host", b"testserver")],
        "server": ("testserver", 80),
        "client": ("127.0.0.1", 12345),
        "subprotocols": [],
    }

    accepted = False
    messages: List[Dict[str, Any]] = []
    close_code: Optional[int] = None
    close_reason: Optional[str] = None
    sent_connect = False
    disconnect_event = asyncio.Event()

    async def receive() -> Dict[str, Any]:
        nonlocal sent_connect
        if not sent_connect:
            sent_connect = True
            return {"type": "websocket.connect"}
        await disconnect_event.wait()
        return {"type": "websocket.disconnect", "code": 1000}

    async def send(message: Dict[str, Any]) -> None:
        nonlocal accepted, close_code, close_reason
        mtype = message["type"]
        if mtype == "websocket.accept":
            accepted = True
        elif mtype == "websocket.send":
            raw = message.get("text")
            if raw is not None:
                messages.append(json.loads(raw))
                if disconnect_after is not None and len(messages) >= disconnect_after:
                    disconnect_event.set()
                    raise WebSocketDisconnect(code=1000)
                if max_messages is not None and len(messages) >= max_messages:
                    disconnect_event.set()
                    raise WebSocketDisconnect(code=1000)
        elif mtype == "websocket.close":
            close_code = message.get("code")
            close_reason = message.get("reason")
            disconnect_event.set()

    try:
        await app(scope, receive, send)
    except WebSocketDisconnect:
        pass
    return accepted, messages, close_code, close_reason


def _run_ws(
    app: Any,
    path: str,
    *,
    max_messages: Optional[int] = None,
    disconnect_after: Optional[int] = None,
) -> Tuple[bool, List[Dict[str, Any]], Optional[int], Optional[str]]:
    return asyncio.run(
        _asgi_ws_collect(
            app,
            path,
            max_messages=max_messages,
            disconnect_after=disconnect_after,
        )
    )


def _assert_envelope(tc: unittest.TestCase, ev: Dict[str, Any], sim_id: str) -> None:
    for key in ("type", "simulation_id", "seq", "timestep", "time_minutes", "timestamp_utc", "payload"):
        tc.assertIn(key, ev, f"Missing required envelope field '{key}' in {ev}")
    tc.assertEqual(ev["simulation_id"], sim_id)
    tc.assertIsInstance(ev["seq"], int)
    tc.assertIsInstance(ev["timestep"], int)
    tc.assertIsInstance(ev["time_minutes"], int)
    tc.assertIsInstance(ev["payload"], dict)


class TestAPIPhase3WebSocket(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp_models = tempfile.TemporaryDirectory()
        self.app = create_app(models_dir=Path(self._tmp_models.name))

    def tearDown(self) -> None:
        self._tmp_models.cleanup()

    def _start_sim(
        self,
        *,
        strategy: str = "predictive_interception_v2_3",
        ignition_points: Optional[List[List[int]]] = None,
        num_steps: int = 8,
        seed: int = 42,
    ) -> str:
        payload: Dict[str, Any] = {
            "environment_ref": "synthetic/environment.csv",
            "data_source": "synthetic",
            "ignition_points": ignition_points or [[32, 32]],
            "strategy": strategy,
            "num_steps": num_steps,
            "seed": seed,
        }
        if strategy != "no_intervention":
            payload["units"] = _default_units()
        st, body = _asgi_request(self.app, "POST", "/simulate", payload)
        self.assertEqual(st, 202, f"Failed to submit simulation: {body}")
        return str(body["simulation_id"])

    def test_1_unknown_simulation_id_returns_error_and_closes_4404(self) -> None:
        accepted, msgs, code, reason = _run_ws(self.app, "/ws/simulation/sim_missing_999")
        self.assertTrue(accepted)
        self.assertEqual(len(msgs), 1)
        _assert_envelope(self, msgs[0], "sim_missing_999")
        self.assertEqual(msgs[0]["type"], "simulation_error")
        self.assertEqual(msgs[0]["payload"]["error_code"], "SIMULATION_NOT_FOUND")
        self.assertFalse(msgs[0]["payload"]["recoverable"])
        self.assertEqual(code, 4404)
        self.assertEqual(reason, "SIMULATION_NOT_FOUND")

    def test_2_initial_grid_deltas_reconstruct_exact_final_state(self) -> None:
        sim_id = self._start_sim(strategy="predictive_interception_v2_3", num_steps=8, seed=42)
        accepted, msgs, code, reason = _run_ws(self.app, f"/ws/simulation/{sim_id}")
        self.assertTrue(accepted)
        self.assertEqual(code, 1000)
        self.assertEqual(reason, "simulation_completed")
        self.assertGreater(len(msgs), 5)

        # Every message has valid envelope & strictly monotonic seq
        seqs = [m["seq"] for m in msgs]
        self.assertEqual(seqs, sorted(seqs))
        self.assertEqual(len(seqs), len(set(seqs)))
        for m in msgs:
            _assert_envelope(self, m, sim_id)
            self.assertNotIn("C:\\", json.dumps(m))

        # Exactly one initial_state delivered first at seq=0
        init_msgs = [m for m in msgs if m["type"] == "initial_state"]
        self.assertEqual(len(init_msgs), 1)
        self.assertEqual(msgs[0]["type"], "initial_state")
        self.assertEqual(msgs[0]["seq"], 0)
        init_p = msgs[0]["payload"]
        self.assertEqual(init_p["rows"], 64)
        self.assertEqual(init_p["cols"], 64)

        # Reconstruct 64x64 grid purely from initial_state + sparse grid_delta tuples
        grid = np.zeros((64, 64), dtype=np.int8)
        for r, c in init_p["burning_cells"]:
            grid[r, c] = 1
        for r, c in init_p["contained_cells"]:
            grid[r, c] = 3

        delta_msgs = [m for m in msgs if m["type"] == "grid_delta"]
        self.assertEqual(len(delta_msgs), 8)
        for dm in delta_msgs:
            for r, c, prev_v, new_v in dm["payload"]["changes"]:
                self.assertEqual(int(grid[r, c]), prev_v)
                self.assertNotEqual(prev_v, new_v)
                grid[r, c] = new_v

        # Compare reconstructed grid strictly against actual /simulation/{id}/result
        st_res, res = _asgi_request(self.app, "GET", f"/simulation/{sim_id}/result")
        self.assertEqual(st_res, 200)
        expected_grid = np.asarray(res["final_grid_state"], dtype=np.int8)
        self.assertTrue(np.array_equal(grid, expected_grid))

        # Completed event must be last and match final affected area
        self.assertEqual(msgs[-1]["type"], "simulation_completed")
        self.assertEqual(msgs[-1]["payload"]["final_affected_area_ha"], res["affected_area_ha"])
        self.assertEqual(msgs[-1]["payload"]["summary_ref"], f"/simulation/{sim_id}/result")

    def test_3_unit_events_and_physics_front_predictions(self) -> None:
        sim_id = self._start_sim(strategy="conventional_nearest", num_steps=10, seed=42)
        accepted, msgs, code, _ = _run_ws(self.app, f"/ws/simulation/{sim_id}")
        self.assertTrue(accepted)
        self.assertEqual(code, 1000)

        move_msgs = [m for m in msgs if m["type"] == "unit_move"]
        status_msgs = [m for m in msgs if m["type"] == "unit_status"]
        front_msgs = [m for m in msgs if m["type"] == "front_prediction"]

        self.assertGreater(len(move_msgs), 0)
        self.assertGreater(len(status_msgs), 0)
        self.assertEqual(len(front_msgs), 10)

        # Verify unit_move payload fields
        first_move = move_msgs[0]["payload"]["moves"][0]
        for k in ("unit_id", "from", "to", "step_dist_cells", "assigned_target"):
            self.assertIn(k, first_move)
        self.assertNotEqual(first_move["from"], first_move["to"])

        # Verify unit_status payload fields
        first_sc = status_msgs[0]["payload"]["changes"][0]
        for k in ("unit_id", "prev_status", "new_status", "remaining_capacity", "cooldown_remaining"):
            self.assertIn(k, first_sc)
        self.assertNotEqual(first_sc["prev_status"], first_sc["new_status"])

        # Verify front_prediction uses physics_only and NEVER fabricates p_ml
        for fm in front_msgs:
            fp = fm["payload"]
            self.assertEqual(fp["probability_mode"], "physics_only")
            self.assertIsNone(fp["model_id"])
            self.assertTrue(fp["is_synthetic"])
            for cell in fp["cells"]:
                self.assertGreater(cell["p_physics"], 0.0)
                self.assertLessEqual(cell["p_physics"], 1.0)
                self.assertIsNone(cell["p_ml"])
                self.assertIsNone(cell["p_combined"])

    def test_4_failed_simulation_emits_simulation_error(self) -> None:
        env_df = pd.read_csv(Path("data/synthetic/environment.csv"))
        nb_row = env_df[env_df["fuel_type"] == 0].iloc[0]
        r, c = int(nb_row["row"]), int(nb_row["col"])

        sim_id = self._start_sim(
            strategy="no_intervention",
            ignition_points=[[r, c]],
            num_steps=4,
        )
        accepted, msgs, code, reason = _run_ws(self.app, f"/ws/simulation/{sim_id}")
        self.assertTrue(accepted)
        self.assertEqual(code, 1000)
        self.assertEqual(reason, "simulation_failed")
        err_msgs = [m for m in msgs if m["type"] == "simulation_error"]
        self.assertEqual(len(err_msgs), 1)
        self.assertEqual(err_msgs[0]["payload"]["error_code"], "SIMULATION_INPUT_ERROR")
        self.assertIn("non-burnable", err_msgs[0]["payload"]["message"])

    def test_5_client_disconnect_does_not_affect_simulation(self) -> None:
        sim_id = self._start_sim(strategy="conventional_nearest", num_steps=8, seed=42)
        accepted, msgs, _, _ = _run_ws(
            self.app, f"/ws/simulation/{sim_id}", disconnect_after=2
        )
        self.assertTrue(accepted)
        self.assertEqual(len(msgs), 2)

        # Simulation must still finish cleanly and be readable via REST & replay WS
        done = _poll_until_done(self.app, sim_id)
        self.assertEqual(done["status"], "completed")
        st_res, res = _asgi_request(self.app, "GET", f"/simulation/{sim_id}/result")
        self.assertEqual(st_res, 200)
        self.assertEqual(res["step_count_executed"], 8)

    def test_6_multiple_clients_receive_identical_ordered_stream(self) -> None:
        sim_id = self._start_sim(strategy="no_intervention", num_steps=6, seed=42)

        async def _run_two() -> Tuple[Any, Any]:
            return await asyncio.gather(
                _asgi_ws_collect(self.app, f"/ws/simulation/{sim_id}"),
                _asgi_ws_collect(self.app, f"/ws/simulation/{sim_id}"),
            )

        (acc1, msgs1, code1, _), (acc2, msgs2, code2, _) = asyncio.run(_run_two())
        self.assertTrue(acc1 and acc2)
        self.assertEqual(code1, 1000)
        self.assertEqual(code2, 1000)
        self.assertEqual(len(msgs1), len(msgs2))
        self.assertEqual([m["seq"] for m in msgs1], [m["seq"] for m in msgs2])
        self.assertEqual([m["type"] for m in msgs1], [m["type"] for m in msgs2])
        self.assertEqual(msgs1[-1]["type"], "simulation_completed")
        self.assertEqual(msgs2[-1]["type"], "simulation_completed")

    def test_7_connect_after_completion_replays_full_trajectory(self) -> None:
        sim_id = self._start_sim(strategy="no_intervention", num_steps=5, seed=42)
        done = _poll_until_done(self.app, sim_id)
        self.assertEqual(done["status"], "completed")

        accepted, msgs, code, _ = _run_ws(self.app, f"/ws/simulation/{sim_id}")
        self.assertTrue(accepted)
        self.assertEqual(code, 1000)
        self.assertEqual(msgs[0]["type"], "initial_state")
        self.assertEqual(msgs[-1]["type"], "simulation_completed")
        self.assertEqual(len([m for m in msgs if m["type"] == "grid_delta"]), 5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
