"""Sandbox environments, multi-simulator/ROS2 adapters, registry, and OOD perturbations."""

from vla_guard.sandbox.base import (
    BaseSandboxEnv,
    MockManipulationEnv,
    SupportsPhysicalPerturbation,
)
from vla_guard.sandbox.gym_wrapper import (
    GymnasiumSandboxEnv,
    ManiSkillSandboxEnv,
    SimplerEnvSandboxEnv,
)
from vla_guard.sandbox.libero_wrapper import LiberoSandboxEnv
from vla_guard.sandbox.perturbations import PerturbationPipeline
from vla_guard.sandbox.registry import build_env, list_envs, register_env
from vla_guard.sandbox.ros2_wrapper import (
    InMemoryROS2Transport,
    RclpyROS2Transport,
    ROS2SandboxEnv,
    ROS2TopicConfig,
)

__all__ = [
    "BaseSandboxEnv",
    "GymnasiumSandboxEnv",
    "InMemoryROS2Transport",
    "LiberoSandboxEnv",
    "ManiSkillSandboxEnv",
    "MockManipulationEnv",
    "PerturbationPipeline",
    "ROS2SandboxEnv",
    "ROS2TopicConfig",
    "RclpyROS2Transport",
    "SimplerEnvSandboxEnv",
    "SupportsPhysicalPerturbation",
    "build_env",
    "list_envs",
    "register_env",
]
