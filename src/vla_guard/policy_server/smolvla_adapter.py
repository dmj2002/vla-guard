"""Hugging Face LeRobot SmolVLA adapter supporting low-VRAM BF16/FP16 inference."""

from __future__ import annotations

import time
from collections import deque
from typing import Any

import numpy as np

from vla_guard.policy_server.base import BasePolicy
from vla_guard.schemas import ActionChunk, Observation


def _import_smolvla_cls() -> Any:
    """Import SmolVLAPolicy across LeRobot >=0.3 and legacy module layouts."""
    try:
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

        return SmolVLAPolicy
    except ImportError:
        from lerobot.common.policies.smolvla.modeling_smolvla import SmolVLAPolicy

        return SmolVLAPolicy


def _load_pre_post_processors(policy_config: Any, model_id: str, device: str) -> tuple[Any, Any]:
    """Load official LeRobot pre/post processors if available in the installed version."""
    try:
        from lerobot.policies.factory import make_pre_post_processors

        return make_pre_post_processors(
            policy_config,
            model_id,
            preprocessor_overrides={"device_processor": {"device": device}},
        )
    except Exception:
        return None, None


class SmolVLAPolicyAdapter(BasePolicy):
    """Wraps Hugging Face LeRobot SmolVLAPolicy behind the unified VLA-Guard BasePolicy interface.

    Automatically resolves visual observation feature keys from ``policy.config.input_features``
    so both ``observation.images.image`` / ``image2`` and ``camera1`` / ``camera2`` checkpoints
    work without manual renaming bugs.
    """

    def __init__(
        self,
        model_id: str = "lerobot/smolvla_libero",
        device: str = "cuda",
        dtype: str = "bfloat16",
        chunk_return_steps: int | None = None,
        camera_key_map: dict[str, str] | None = None,
        injected_policy: Any | None = None,
        injected_torch: Any | None = None,
    ) -> None:
        self.model_id = model_id
        self.device = device
        self.dtype = dtype
        self.chunk_return_steps = chunk_return_steps
        self.camera_key_map = camera_key_map or {}
        self._policy = injected_policy
        self._torch = injected_torch
        self._preprocess: Any = None
        self._postprocess: Any = None
        self._image_keys: list[str] = []
        self._state_key: str = "observation.state"
        self._action_queue: deque[list[float]] = deque()

        if self._policy is not None:
            self._discover_feature_keys()

    def load(self) -> None:
        """Eagerly load pretrained weights onto target device (used by policy server startup)."""
        self._ensure_loaded()

    def _ensure_loaded(self) -> None:
        if self._policy is not None:
            return
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError(
                "PyTorch and LeRobot are required for SmolVLAPolicyAdapter. "
                "Install with: uv sync --extra vla"
            ) from exc

        self._torch = torch
        resolved_device = (
            self.device if (self.device == "cpu" or torch.cuda.is_available()) else "cpu"
        )
        self.device = resolved_device

        policy_cls = _import_smolvla_cls()
        self._policy = policy_cls.from_pretrained(self.model_id).to(resolved_device).eval()
        self._preprocess, self._postprocess = _load_pre_post_processors(
            self._policy.config, self.model_id, resolved_device
        )
        self._discover_feature_keys()

    def _discover_feature_keys(self) -> None:
        """Inspect policy input_features to map overview/wrist cameras and proprio state."""
        input_features = getattr(getattr(self._policy, "config", None), "input_features", None)
        if not isinstance(input_features, dict):
            self._image_keys = ["observation.images.image", "observation.images.image2"]
            self._state_key = "observation.state"
            return

        img_keys = [k for k in input_features if "image" in k or "camera" in k]
        self._image_keys = img_keys or ["observation.images.image", "observation.images.image2"]

        state_keys = [k for k in input_features if "state" in k]
        if state_keys:
            self._state_key = state_keys[0]

    def reset(self) -> None:
        self._action_queue.clear()
        if self._policy is not None and hasattr(self._policy, "reset"):
            self._policy.reset()

    def flush_chunks(self) -> None:
        """Flush both adapter buffer and SmolVLA internal Flow-Matching queue on recovery."""
        self.reset()

    def act(self, obs: Observation, instruction: str) -> tuple[list[float], float]:
        """Serve buffered actions from the latest chunk before querying GPU again."""
        if not self._action_queue:
            chunk = self.predict_chunk(obs, instruction)
            self._action_queue.extend(chunk.actions)
            return self._action_queue.popleft(), chunk.latency_ms
        return self._action_queue.popleft(), 0.0

    def build_policy_batch(self, obs: Observation, instruction: str) -> dict[str, Any]:
        """Convert a VLA-Guard Observation into a LeRobot-compatible observation dictionary."""
        torch = self._torch
        batch: dict[str, Any] = {"task": [instruction]}

        overview_key = self.camera_key_map.get("overview", self._image_keys[0])
        wrist_key = self.camera_key_map.get(
            "wrist",
            self._image_keys[1] if len(self._image_keys) > 1 else self._image_keys[0],
        )

        def _img_to_tensor(arr: np.ndarray | None) -> Any:
            if arr is None:
                arr = np.zeros((256, 256, 3), dtype=np.uint8)
            rgb = np.asarray(arr, dtype=np.float32) / 255.0
            chw = np.transpose(rgb, (2, 0, 1))[None, ...]  # (1, C, H, W)
            if torch is not None:
                return torch.from_numpy(chw).to(self.device)
            return chw

        batch[overview_key] = _img_to_tensor(obs.rgb_overview)
        if wrist_key != overview_key:
            batch[wrist_key] = _img_to_tensor(obs.rgb_wrist)

        raw_state = obs.metadata.get("state")
        if raw_state is None:
            raw_state = [
                obs.ee_pos[0],
                obs.ee_pos[1],
                obs.ee_pos[2],
                0.0,
                0.0,
                0.0,
                obs.gripper_width,
                -obs.gripper_width,
            ]
        state_arr = np.asarray(raw_state, dtype=np.float32)[None, ...]
        batch[self._state_key] = (
            torch.from_numpy(state_arr).to(self.device) if torch is not None else state_arr
        )
        return batch

    def _resolve_chunk_steps(self) -> int:
        if self.chunk_return_steps is not None:
            return max(1, self.chunk_return_steps)
        n_steps = getattr(getattr(self._policy, "config", None), "n_action_steps", None)
        if isinstance(n_steps, int) and n_steps >= 1:
            return n_steps
        return 1

    def predict_chunk(self, obs: Observation, instruction: str) -> ActionChunk:
        self._ensure_loaded()
        t0 = time.perf_counter()
        batch = self.build_policy_batch(obs, instruction)
        if self._preprocess is not None:
            batch = self._preprocess(batch)

        n_steps = self._resolve_chunk_steps()
        torch = self._torch
        actions: list[list[float]] = []

        for _ in range(n_steps):
            if torch is not None:
                use_amp = self.device.startswith("cuda") and self.dtype in ("bfloat16", "float16")
                amp_dtype = torch.bfloat16 if self.dtype == "bfloat16" else torch.float16
                with torch.inference_mode():
                    if use_amp:
                        with torch.amp.autocast("cuda", dtype=amp_dtype):
                            raw_action = self._policy.select_action(batch)
                    else:
                        raw_action = self._policy.select_action(batch)
            else:
                raw_action = self._policy.select_action(batch)

            if self._postprocess is not None:
                raw_action = self._postprocess(raw_action)

            action_np = (
                raw_action.detach().cpu().numpy()
                if hasattr(raw_action, "detach")
                else np.asarray(raw_action)
            )
            if action_np.ndim > 1:
                action_np = action_np[0]
            actions.append(action_np.astype(float).tolist())

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return ActionChunk(
            actions=actions,
            latency_ms=round(latency_ms, 3),
            model_name=self.model_id,
        )
