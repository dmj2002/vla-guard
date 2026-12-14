"""Backward-compatible SmolVLA adapter delegating to generic LeRobotPolicyAdapter."""

from __future__ import annotations

from typing import Any

from vla_guard.policy_server.lerobot_adapter import (
    LeRobotPolicyAdapter,
    _load_pre_post_processors,
    _resolve_lerobot_policy_cls,
)


def _import_smolvla_cls() -> Any:
    """Import SmolVLAPolicy across LeRobot >=0.3 and legacy module layouts."""
    cls, _ = _resolve_lerobot_policy_cls("smolvla", "lerobot/smolvla_libero")
    return cls


class SmolVLAPolicyAdapter(LeRobotPolicyAdapter):
    """Convenience subclass pinning LeRobotPolicyAdapter defaults to SmolVLA."""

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
        super().__init__(
            model_id=model_id,
            policy_type="smolvla",
            device=device,
            dtype=dtype,
            chunk_return_steps=chunk_return_steps,
            camera_key_map=camera_key_map,
            injected_policy=injected_policy,
            injected_torch=injected_torch,
        )


__all__ = ["SmolVLAPolicyAdapter", "_import_smolvla_cls", "_load_pre_post_processors"]
