"""Plugin registry for VLA-Guard simulation and real-robot sandbox backends."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from vla_guard.sandbox.base import BaseSandboxEnv, MockManipulationEnv
from vla_guard.sandbox.gym_wrapper import (
    GymnasiumSandboxEnv,
    ManiSkillSandboxEnv,
    SimplerEnvSandboxEnv,
)
from vla_guard.sandbox.libero_wrapper import LiberoSandboxEnv
from vla_guard.sandbox.ros2_wrapper import ROS2SandboxEnv, ROS2TopicConfig
from vla_guard.schemas import ControlMode, EnvSpec, RobotSpec

EnvFactory = Callable[..., BaseSandboxEnv]

_ENV_REGISTRY: dict[str, EnvFactory] = {}


def register_env(name: str) -> Callable[[EnvFactory], EnvFactory]:
    """Decorator registering a sandbox environment factory under a canonical backend name."""
    key = name.strip().lower()

    def _decorator(factory: EnvFactory) -> EnvFactory:
        _ENV_REGISTRY[key] = factory
        return factory

    return _decorator


def list_envs() -> list[str]:
    """Return sorted names of all registered sandbox environment backends."""
    return sorted(_ENV_REGISTRY.keys())


def build_env(backend: str | EnvSpec, **kwargs: Any) -> BaseSandboxEnv:
    """Instantiate a registered sandbox environment from a backend name or EnvSpec."""
    if isinstance(backend, EnvSpec):
        name = backend.backend.strip().lower()
        merged: dict[str, Any] = {
            "suite_name": backend.suite,
            "camera_resolution": backend.camera_resolution,
            "max_steps": backend.max_steps,
            **backend.kwargs,
            **kwargs,
        }
    else:
        name = backend.strip().lower()
        merged = dict(kwargs)

    if name not in _ENV_REGISTRY:
        available = ", ".join(list_envs())
        raise ValueError(f"Unknown sandbox backend '{name}'. Registered backends: [{available}]")
    return _ENV_REGISTRY[name](**merged)


@register_env("mock")
def _build_mock_env(**kwargs: Any) -> BaseSandboxEnv:
    return MockManipulationEnv(
        image_size=int(kwargs.get("image_size", 64)),
        max_steps=int(kwargs.get("max_steps", 120)),
    )


@register_env("libero")
def _build_libero_env(**kwargs: Any) -> BaseSandboxEnv:
    return LiberoSandboxEnv(
        suite_name=str(kwargs.get("suite_name") or kwargs.get("suite") or "libero_spatial"),
        camera_resolution=int(kwargs.get("camera_resolution", 256)),
        max_steps=int(kwargs.get("max_steps", 300)),
        rotate_180=bool(kwargs.get("rotate_180", True)),
        settle_steps=int(kwargs.get("settle_steps", 10)),
        control_mode=kwargs.get("control_mode", ControlMode.DELTA_EEF_OSC),
        env_factory=kwargs.get("env_factory"),
    )


@register_env("gym")
def _build_gym_env(**kwargs: Any) -> BaseSandboxEnv:
    ctrl = kwargs.get("control_mode", ControlMode.DELTA_EEF_OSC)
    if isinstance(ctrl, str):
        ctrl = ControlMode(ctrl)
    return GymnasiumSandboxEnv(
        env_id=str(kwargs.get("env_id", "")),
        suite_name=str(kwargs.get("suite_name") or kwargs.get("suite") or "gymnasium"),
        max_steps=int(kwargs.get("max_steps", 200)),
        render_mode=str(kwargs.get("render_mode", "rgb_array")),
        camera_resolution=int(kwargs.get("camera_resolution", 256)),
        control_mode=ctrl,
        control_hz=float(kwargs.get("control_hz", 20.0)),
        gripper_open_val=float(kwargs.get("gripper_open_val", 1.0)),
        gripper_close_val=float(kwargs.get("gripper_close_val", -1.0)),
        env_kwargs=kwargs.get("env_kwargs"),
        env_factory=kwargs.get("env_factory"),
    )


@register_env("maniskill")
def _build_maniskill_env(**kwargs: Any) -> BaseSandboxEnv:
    return ManiSkillSandboxEnv(
        suite_name=str(kwargs.get("suite_name") or kwargs.get("suite") or "maniskill3"),
        control_mode_str=str(kwargs.get("control_mode_str", "pd_ee_delta_pose")),
        obs_mode=str(kwargs.get("obs_mode", "rgbd")),
        camera_resolution=int(kwargs.get("camera_resolution", 256)),
        max_steps=int(kwargs.get("max_steps", 250)),
        env_kwargs=kwargs.get("env_kwargs"),
        env_factory=kwargs.get("env_factory"),
    )


@register_env("simpler")
def _build_simpler_env(**kwargs: Any) -> BaseSandboxEnv:
    return SimplerEnvSandboxEnv(
        suite_name=str(kwargs.get("suite_name") or kwargs.get("suite") or "simpler_widowx"),
        control_hz=float(kwargs.get("control_hz", 5.0)),
        max_steps=int(kwargs.get("max_steps", 120)),
        env_kwargs=kwargs.get("env_kwargs"),
        env_factory=kwargs.get("env_factory"),
    )


@register_env("ros2")
def _build_ros2_env(**kwargs: Any) -> BaseSandboxEnv:
    topics = kwargs.get("topics")
    if isinstance(topics, dict):
        topics = ROS2TopicConfig.model_validate(topics)
    spec = kwargs.get("robot_spec")
    if isinstance(spec, dict):
        spec = RobotSpec.model_validate(spec)
    return ROS2SandboxEnv(
        topics=topics,
        robot_spec=spec,
        max_steps=int(kwargs.get("max_steps", 300)),
        sleep_to_rate=bool(kwargs.get("sleep_to_rate", False)),
        transport=kwargs.get("transport"),
    )
