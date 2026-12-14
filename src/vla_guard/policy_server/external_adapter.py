"""External HTTP/REST policy bridge for third-party VLA servers (OpenPI, Octo, Dockerized VLAs)."""

from __future__ import annotations

import time
from collections import deque
from typing import Any

import httpx

from vla_guard.policy_server.base import BasePolicy
from vla_guard.policy_server.protocol import encode_rgb_b64
from vla_guard.schemas import ActionChunk, Observation


class ExternalHTTPPolicyAdapter(BasePolicy):
    """Bridges an external HTTP VLA server with configurable endpoints and payload format.

    Supports:
    - ``payload_format="vla_guard"``: native VLA-Guard ``/predict`` & ``/reset`` protocol.
    - ``payload_format="openpi_json"``: generic JSON payload carrying ``prompt``, ``images``
      (base64 map), ``state`` / ``qpos`` and accepting ``{"actions": [[...], ...]}`` or
      ``{"action": [...]}``.
    """

    policy_type: str = "external_http"

    def __init__(
        self,
        base_url: str,
        model_name: str = "external_vla",
        predict_path: str = "/act",
        reset_path: str | None = "/reset",
        payload_format: str = "openpi_json",
        timeout_seconds: float = 120.0,
        headers: dict[str, str] | None = None,
        action_dim: int = 7,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.predict_path = predict_path
        self.reset_path = reset_path
        self.payload_format = payload_format
        self.timeout_seconds = timeout_seconds
        self.headers = dict(headers or {})
        self.action_dim = action_dim
        self._owns_client = http_client is None
        self._client = http_client or httpx.Client(
            base_url=self.base_url,
            timeout=timeout_seconds,
            headers=self.headers,
        )
        self._queue: deque[list[float]] = deque()

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def reset(self) -> None:
        self._queue.clear()
        if self.reset_path:
            try:
                resp = self._client.post(self.reset_path)
                resp.raise_for_status()
            except httpx.HTTPError:
                pass

    def flush_chunks(self) -> None:
        self.reset()

    def _build_payload(self, obs: Observation, instruction: str) -> dict[str, Any]:
        images_b64 = {
            cam: encoded
            for cam, frame in obs.all_images().items()
            if (encoded := encode_rgb_b64(frame)) is not None
        }
        state = obs.metadata.get("state")
        if state is None and obs.qpos is not None:
            state = obs.qpos
        if state is None:
            state = list(obs.ee_pos) + list(obs.ee_ori or (0.0, 0.0, 0.0)) + [obs.gripper_width]

        if self.payload_format == "vla_guard":
            return {
                "step": obs.step,
                "instruction": instruction,
                "ee_pos": list(obs.ee_pos),
                "ee_ori": list(obs.ee_ori) if obs.ee_ori is not None else None,
                "qpos": obs.qpos,
                "gripper_width": obs.gripper_width,
                "rgb_overview_b64": images_b64.get("overview"),
                "rgb_wrist_b64": images_b64.get("wrist"),
                "images_b64": images_b64,
                "metadata": obs.metadata,
            }

        return {
            "prompt": instruction,
            "instruction": instruction,
            "step": obs.step,
            "images": images_b64,
            "state": state,
            "qpos": obs.qpos,
            "ee_pos": list(obs.ee_pos),
            "gripper_width": obs.gripper_width,
        }

    def predict_chunk(self, obs: Observation, instruction: str) -> ActionChunk:
        payload = self._build_payload(obs, instruction)
        t0 = time.perf_counter()
        resp = self._client.post(self.predict_path, json=payload)
        resp.raise_for_status()
        rtt_ms = (time.perf_counter() - t0) * 1000.0

        data = resp.json()
        raw_actions = data.get("actions")
        if raw_actions is None and "action" in data:
            single = data["action"]
            raw_actions = [single] if single and not isinstance(single[0], list) else single
        if not raw_actions:
            raise ValueError(f"External policy server returned no actions: {data}")

        actions = [[float(v) for v in row] for row in raw_actions]
        if actions:
            self.action_dim = len(actions[0])

        return ActionChunk(
            actions=actions,
            latency_ms=round(rtt_ms, 3),
            model_name=str(data.get("model_name") or self.model_name),
        )

    def act(self, obs: Observation, instruction: str) -> tuple[list[float], float]:
        if not self._queue:
            chunk = self.predict_chunk(obs, instruction)
            self._queue.extend(chunk.actions)
            return self._queue.popleft(), chunk.latency_ms
        return self._queue.popleft(), 0.0
