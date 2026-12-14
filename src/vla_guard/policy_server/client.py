"""HTTP Client-Server policy proxy implementing BasePolicy with action-chunk buffering."""

from __future__ import annotations

import time
from collections import deque

import httpx

from vla_guard.policy_server.base import BasePolicy
from vla_guard.policy_server.protocol import (
    HealthResponse,
    PredictRequest,
    PredictResponse,
    encode_rgb_b64,
)
from vla_guard.schemas import ActionChunk, Observation


class RemotePolicyClient(BasePolicy):
    """Client proxy forwarding predict/reset calls to a decoupled VLA-Guard policy server.

    Supports both live TCP HTTP servers (via base_url) and in-process ASGI transports (for fast
    zero-port CI integration tests).
    """

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000",
        timeout_seconds: float = 120.0,
        image_format: str = "JPEG",
        http_client: httpx.Client | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.image_format = image_format
        self._owns_client = http_client is None
        self._client = http_client or httpx.Client(
            base_url=self.base_url,
            timeout=timeout_seconds,
        )
        self._queue: deque[list[float]] = deque()
        self.last_server_latency_ms: float = 0.0
        self.last_rtt_ms: float = 0.0
        self.model_id: str = ""
        self.policy_type: str = "remote"
        self.action_dim: int = 4
        self.control_mode: str = "delta_eef_osc"

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def _request_with_retry(self, method: str, path: str, **kwargs: object) -> httpx.Response:
        """Send an HTTP request, transparently recovering from stale keep-alive disconnects."""
        try:
            resp = self._client.request(method, path, **kwargs)
        except httpx.RemoteProtocolError:
            if not self._owns_client:
                raise
            self._client.close()
            self._client = httpx.Client(
                base_url=self.base_url,
                timeout=self.timeout_seconds,
            )
            resp = self._client.request(method, path, **kwargs)
        resp.raise_for_status()
        return resp

    def health(self) -> HealthResponse:
        resp = self._request_with_retry("GET", "/health")
        parsed = HealthResponse.model_validate(resp.json())
        self.model_id = parsed.policy_name
        self.policy_type = parsed.policy_type
        self.action_dim = parsed.action_dim
        self.control_mode = parsed.control_mode
        return parsed

    def reset(self) -> None:
        self._queue.clear()
        self._request_with_retry("POST", "/reset")

    def flush_chunks(self) -> None:
        """Clear client action queue AND reset server-side VLA chunk history on recovery."""
        self.reset()

    def predict_chunk(self, obs: Observation, instruction: str) -> ActionChunk:
        images_b64 = {
            cam: encoded
            for cam, frame in obs.all_images().items()
            if (encoded := encode_rgb_b64(frame, fmt=self.image_format)) is not None
        }
        payload = PredictRequest(
            step=obs.step,
            instruction=instruction,
            ee_pos=obs.ee_pos,
            ee_ori=obs.ee_ori,
            qpos=obs.qpos,
            gripper_width=obs.gripper_width,
            rgb_overview_b64=images_b64.get("overview")
            or encode_rgb_b64(obs.rgb_overview, fmt=self.image_format),
            rgb_wrist_b64=images_b64.get("wrist")
            or encode_rgb_b64(obs.rgb_wrist, fmt=self.image_format),
            images_b64=images_b64,
            metadata=obs.metadata,
        )
        t0 = time.perf_counter()
        resp = self._request_with_retry("POST", "/predict", json=payload.model_dump())
        rtt_ms = (time.perf_counter() - t0) * 1000.0
        parsed = PredictResponse.model_validate(resp.json())
        if not self.model_id and parsed.model_name:
            self.model_id = parsed.model_name
        self.last_server_latency_ms = parsed.server_latency_ms
        self.last_rtt_ms = round(rtt_ms, 3)
        return ActionChunk(
            actions=parsed.actions,
            latency_ms=self.last_rtt_ms,
            model_name=parsed.model_name,
        )

    def act(self, obs: Observation, instruction: str) -> tuple[list[float], float]:
        """Serve buffered action or fetch a new chunk from the remote policy server."""
        if not self._queue:
            chunk = self.predict_chunk(obs, instruction)
            self._queue.extend(chunk.actions)
            return self._queue.popleft(), chunk.latency_ms
        return self._queue.popleft(), 0.0
