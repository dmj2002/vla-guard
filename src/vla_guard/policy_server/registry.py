"""Plugin registry for VLA-Guard policy backends (LeRobot, OpenVLA, HTTP bridges, Mock)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from vla_guard.policy_server.base import BasePolicy, MockVLAPolicy
from vla_guard.policy_server.client import RemotePolicyClient
from vla_guard.policy_server.external_adapter import ExternalHTTPPolicyAdapter
from vla_guard.policy_server.lerobot_adapter import LeRobotPolicyAdapter
from vla_guard.policy_server.openvla_adapter import OpenVLAPolicyAdapter
from vla_guard.policy_server.smolvla_adapter import SmolVLAPolicyAdapter
from vla_guard.schemas import PolicySpec

PolicyFactory = Callable[..., BasePolicy]

_POLICY_REGISTRY: dict[str, PolicyFactory] = {}


def register_policy(name: str) -> Callable[[PolicyFactory], PolicyFactory]:
    """Decorator registering a policy adapter factory under a canonical policy type name."""
    key = name.strip().lower()

    def _decorator(factory: PolicyFactory) -> PolicyFactory:
        _POLICY_REGISTRY[key] = factory
        return factory

    return _decorator


def list_policies() -> list[str]:
    """Return sorted names of all registered policy backends."""
    return sorted(_POLICY_REGISTRY.keys())


def build_policy(policy: str | PolicySpec, **kwargs: Any) -> BasePolicy:
    """Instantiate a registered policy backend from a policy type name or PolicySpec."""
    if isinstance(policy, PolicySpec):
        if policy.policy_url:
            return RemotePolicyClient(base_url=policy.policy_url)
        name = policy.policy_type.strip().lower()
        merged: dict[str, Any] = {
            "model_id": policy.model_id,
            "device": policy.device,
            "dtype": policy.dtype,
            **policy.kwargs,
            **kwargs,
        }
    else:
        name = policy.strip().lower()
        merged = dict(kwargs)

    if name not in _POLICY_REGISTRY:
        available = ", ".join(list_policies())
        raise ValueError(f"Unknown policy '{name}'. Registered policies: [{available}]")
    return _POLICY_REGISTRY[name](**merged)


@register_policy("mock")
@register_policy("mock_vla")
def _build_mock_policy(**kwargs: Any) -> BasePolicy:
    return MockVLAPolicy(
        chunk_size=int(kwargs.get("chunk_size", 5)),
        seed=int(kwargs.get("seed", 0)),
    )


@register_policy("smolvla")
def _build_smolvla_policy(**kwargs: Any) -> BasePolicy:
    return SmolVLAPolicyAdapter(
        model_id=str(kwargs.get("model_id") or "lerobot/smolvla_libero"),
        device=str(kwargs.get("device", "cuda")),
        dtype=str(kwargs.get("dtype", "bfloat16")),
        chunk_return_steps=kwargs.get("chunk_return_steps"),
        camera_key_map=kwargs.get("camera_key_map"),
        injected_policy=kwargs.get("injected_policy"),
        injected_torch=kwargs.get("injected_torch"),
    )


def _make_lerobot_builder(default_policy_type: str) -> PolicyFactory:
    def _builder(**kwargs: Any) -> BasePolicy:
        return LeRobotPolicyAdapter(
            model_id=str(kwargs.get("model_id") or "lerobot/smolvla_libero"),
            policy_type=str(kwargs.get("policy_type", default_policy_type)),
            device=str(kwargs.get("device", "cuda")),
            dtype=str(kwargs.get("dtype", "bfloat16")),
            chunk_return_steps=kwargs.get("chunk_return_steps"),
            camera_key_map=kwargs.get("camera_key_map"),
            injected_policy=kwargs.get("injected_policy"),
            injected_torch=kwargs.get("injected_torch"),
        )

    return _builder


for _alias, _ptype in (
    ("lerobot", "auto"),
    ("act", "act"),
    ("diffusion", "diffusion"),
    ("xvla", "xvla"),
    ("pi0", "pi0"),
    ("pi05", "pi05"),
    ("pi0fast", "pi0fast"),
    ("vqbet", "vqbet"),
    ("tdmpc", "tdmpc"),
):
    register_policy(_alias)(_make_lerobot_builder(_ptype))


@register_policy("openvla")
def _build_openvla_policy(**kwargs: Any) -> BasePolicy:
    return OpenVLAPolicyAdapter(
        model_id=str(kwargs.get("model_id") or "openvla/openvla-7b"),
        unnorm_key=str(kwargs.get("unnorm_key", "bridge_orig")),
        device=str(kwargs.get("device", "cuda")),
        dtype=str(kwargs.get("dtype", "bfloat16")),
        load_in_4bit=bool(kwargs.get("load_in_4bit", False)),
        load_in_8bit=bool(kwargs.get("load_in_8bit", False)),
        camera_name=str(kwargs.get("camera_name", "overview")),
        prompt_template=str(
            kwargs.get(
                "prompt_template",
                "In: What action should the robot take to {instruction}?\nOut:",
            )
        ),
        injected_processor=kwargs.get("injected_processor"),
        injected_model=kwargs.get("injected_model"),
    )


@register_policy("external_http")
@register_policy("openpi")
def _build_external_http_policy(**kwargs: Any) -> BasePolicy:
    base_url = str(kwargs.get("base_url") or kwargs.get("policy_url") or "http://127.0.0.1:8001")
    return ExternalHTTPPolicyAdapter(
        base_url=base_url,
        model_name=str(kwargs.get("model_name") or kwargs.get("model_id") or "external_vla"),
        predict_path=str(kwargs.get("predict_path", "/act")),
        reset_path=kwargs.get("reset_path", "/reset"),
        payload_format=str(kwargs.get("payload_format", "openpi_json")),
        timeout_seconds=float(kwargs.get("timeout_seconds", 120.0)),
        headers=kwargs.get("headers"),
        action_dim=int(kwargs.get("action_dim", 7)),
        http_client=kwargs.get("http_client"),
    )


@register_policy("remote")
def _build_remote_client(**kwargs: Any) -> BasePolicy:
    base_url = str(kwargs.get("base_url") or kwargs.get("policy_url") or "http://127.0.0.1:8000")
    return RemotePolicyClient(
        base_url=base_url,
        timeout_seconds=float(kwargs.get("timeout_seconds", 120.0)),
        image_format=str(kwargs.get("image_format", "JPEG")),
        http_client=kwargs.get("http_client"),
    )
