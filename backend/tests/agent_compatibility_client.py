"""Generic, protocol-agnostic external AI agent compatibility client for FIRELINE AI.

Operates strictly through the documented HTTP REST and WebSocket ASGI interfaces
without importing or calling simulator/coordinator internals directly.

Supports:
    - Raw and JSON HTTP requests (for testing malformed JSON, validation, etc.)
    - Health & capability discovery
    - Analysis & simulation submission
    - Status polling & final result retrieval
    - WebSocket event streaming & replay timing measurement
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any, Dict, List, Optional, Tuple

from fastapi import WebSocketDisconnect


class AgentCompatibilityClient:
    """Simulated independent AI agent communicating solely over HTTP + WebSocket."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def request_raw_async(
        self,
        method: str,
        path: str,
        *,
        body: bytes = b"",
        content_type: Optional[str] = "application/json",
    ) -> Tuple[int, Dict[str, Any], str]:
        """Async in-process ASGI HTTP request returning (status, parsed_json, raw_text)."""
        headers = [(b"host", b"agent-client")]
        if content_type is not None:
            headers.append((b"content-type", content_type.encode("ascii")))
        if body:
            headers.append((b"content-length", str(len(body)).encode("ascii")))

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
            "server": ("agent-client", 80),
            "client": ("127.0.0.1", 54321),
        }

        sent = False
        status_code = 500
        chunks: List[bytes] = []

        async def receive() -> Dict[str, Any]:
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": body, "more_body": False}
            return {"type": "http.disconnect"}

        async def send(message: Dict[str, Any]) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = int(message["status"])
            elif message["type"] == "http.response.body":
                chunks.append(message.get("body", b""))

        await self.app(scope, receive, send)
        raw_text = b"".join(chunks).decode("utf-8", errors="replace")
        try:
            parsed = json.loads(raw_text) if raw_text else {}
        except json.JSONDecodeError:
            parsed = {}
        return status_code, parsed, raw_text

    def request_raw(
        self,
        method: str,
        path: str,
        *,
        body: bytes = b"",
        content_type: Optional[str] = "application/json",
    ) -> Tuple[int, Dict[str, Any], str]:
        """Issue an in-process ASGI HTTP request returning (status, parsed_json, raw_text)."""
        return asyncio.run(
            self.request_raw_async(method, path, body=body, content_type=content_type)
        )

    def request_json(
        self,
        method: str,
        path: str,
        payload: Optional[Dict[str, Any]] = None,
    ) -> Tuple[int, Dict[str, Any]]:
        raw = json.dumps(payload).encode("utf-8") if payload is not None else b""
        st, parsed, _ = self.request_raw(
            method,
            path,
            body=raw,
            content_type="application/json" if payload is not None else None,
        )
        return st, parsed

    def get_health(self) -> Tuple[int, Dict[str, Any]]:
        return self.request_json("GET", "/health")

    def get_capabilities(self) -> Tuple[int, Dict[str, Any]]:
        return self.request_json("GET", "/capabilities")

    def get_openapi(self) -> Tuple[int, Dict[str, Any]]:
        return self.request_json("GET", "/openapi.json")

    def analyze(self, payload: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        return self.request_json("POST", "/analyze", payload)

    def submit_simulation(self, payload: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        return self.request_json("POST", "/simulate", payload)

    def get_simulation_status(self, simulation_id: str) -> Tuple[int, Dict[str, Any]]:
        return self.request_json("GET", f"/simulation/{simulation_id}/status")

    def get_simulation_result(self, simulation_id: str) -> Tuple[int, Dict[str, Any]]:
        return self.request_json("GET", f"/simulation/{simulation_id}/result")

    def poll_until_terminal(
        self,
        simulation_id: str,
        *,
        timeout_s: float = 20.0,
        poll_interval_s: float = 0.02,
    ) -> Dict[str, Any]:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            st, body = self.get_simulation_status(simulation_id)
            if st != 200:
                raise AssertionError(f"Unexpected status {st} polling {simulation_id}: {body}")
            if body["status"] in ("completed", "failed", "timed_out"):
                return body
            time.sleep(poll_interval_s)
        raise TimeoutError(f"Simulation '{simulation_id}' did not finish within {timeout_s}s")

    async def stream_websocket_async(
        self,
        simulation_id: str,
        *,
        record_status_on_receive: bool = False,
        disconnect_after: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Connect to /ws/simulation/{id} and record ordered events and arrival timings."""
        path = f"/ws/simulation/{simulation_id}"
        scope = {
            "type": "websocket",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "scheme": "ws",
            "path": path,
            "raw_path": path.encode("ascii"),
            "query_string": b"",
            "headers": [(b"host", b"agent-client")],
            "server": ("agent-client", 80),
            "client": ("127.0.0.1", 54321),
            "subprotocols": [],
        }

        accepted = False
        events: List[Dict[str, Any]] = []
        event_job_statuses: List[Optional[str]] = []
        arrival_offsets_ms: List[float] = []
        close_code: Optional[int] = None
        close_reason: Optional[str] = None
        sent_connect = False
        disconnect_ev = asyncio.Event()
        t_start = time.monotonic()

        async def receive() -> Dict[str, Any]:
            nonlocal sent_connect
            if not sent_connect:
                sent_connect = True
                return {"type": "websocket.connect"}
            await disconnect_ev.wait()
            return {"type": "websocket.disconnect", "code": 1000}

        async def send(message: Dict[str, Any]) -> None:
            nonlocal accepted, close_code, close_reason
            mt = message["type"]
            if mt == "websocket.accept":
                accepted = True
            elif mt == "websocket.send":
                raw = message.get("text")
                if raw is not None:
                    ev = json.loads(raw)
                    events.append(ev)
                    arrival_offsets_ms.append(round((time.monotonic() - t_start) * 1000.0, 2))
                    if record_status_on_receive:
                        st, sb, _ = await self.request_raw_async(
                            "GET", f"/simulation/{simulation_id}/status", content_type=None
                        )
                        event_job_statuses.append(sb.get("status") if st == 200 else None)
                    else:
                        event_job_statuses.append(None)
                    if disconnect_after is not None and len(events) >= disconnect_after:
                        disconnect_ev.set()
                        raise WebSocketDisconnect(code=1000)
            elif mt == "websocket.close":
                close_code = message.get("code")
                close_reason = message.get("reason")
                disconnect_ev.set()

        try:
            await self.app(scope, receive, send)
        except WebSocketDisconnect:
            pass

        return {
            "accepted": accepted,
            "events": events,
            "event_job_statuses": event_job_statuses,
            "arrival_offsets_ms": arrival_offsets_ms,
            "close_code": close_code,
            "close_reason": close_reason,
        }

    def stream_websocket(
        self,
        simulation_id: str,
        *,
        record_status_on_receive: bool = False,
        disconnect_after: Optional[int] = None,
    ) -> Dict[str, Any]:
        return asyncio.run(
            self.stream_websocket_async(
                simulation_id,
                record_status_on_receive=record_status_on_receive,
                disconnect_after=disconnect_after,
            )
        )
