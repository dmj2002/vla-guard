"""Abstract sandbox interface, capability protocols, and deterministic mock environment."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Protocol, runtime_checkable

import numpy as np

from vla_guard.schemas import ControlMode, Observation, RobotSpec


@runtime_checkable
class SupportsPhysicalPerturbation(Protocol):
    """Optional capability protocol for simulators supporting privileged physical injections."""

    def apply_object_shift(self, delta_xyz: tuple[float, float, float]) -> None: ...

    def force_gripper_slip(self) -> None: ...


class BaseSandboxEnv(ABC):
    """Unified simulation / real-robot interface implemented by all VLA-Guard sandboxes."""

    backend_name: str = "generic"
    action_dim: int = 4
    gripper_open_cmd: float = 1.0
    retreat_action_scale: float = 0.04
    reanchor_p_gain: float = 1.0

    @property
    def robot_spec(self) -> RobotSpec:
        """Describe embodiment kinematics, control mode, cameras, and perturbation support."""
        return RobotSpec(
            name=self.backend_name,
            control_mode=ControlMode.DELTA_EEF_OSC,
            control_hz=20.0,
            action_dim=self.action_dim,
            arm_count=1,
            gripper_indices=[-1],
            gripper_open_val=self.gripper_open_cmd,
            gripper_close_val=0.0 if self.gripper_open_cmd > 0 else 1.0,
            retreat_action_scale=self.retreat_action_scale,
            reanchor_p_gain=self.reanchor_p_gain,
            camera_names=["overview", "wrist"],
            supports_object_shift=False,
            supports_gripper_slip=False,
        )

    @abstractmethod
    def reset(self, task: str, seed: int = 0) -> Observation:
        """Reset environment state and return the initial observation."""

    @abstractmethod
    def step(self, action: list[float]) -> tuple[Observation, bool, dict[str, object]]:
        """Execute an action vector and return (obs, done, info)."""

    def apply_object_shift(self, delta_xyz: tuple[float, float, float]) -> None:
        """Optional hook to inject a mid-episode object shift (no-op if unsupported)."""
        _ = delta_xyz

    def force_gripper_slip(self) -> None:  # noqa: B027
        """Optional hook to simulate a mid-lift grasp slip (no-op if unsupported)."""

    def close(self) -> None:  # noqa: B027
        """Release underlying simulator or hardware resources."""


class MockManipulationEnv(BaseSandboxEnv):
    """Lightweight 3D pick-and-place sandbox for CPU CI, tests, and architecture verification.

    Action convention: [dx, dy, dz, gripper_cmd] where gripper_cmd in [0.0 (closed), 1.0 (open)].
    """

    backend_name: str = "mock"

    def __init__(self, image_size: int = 64, max_steps: int = 120) -> None:
        self.image_size = image_size
        self.max_steps = max_steps
        self._rng = np.random.default_rng(0)
        self._task = ""
        self._step = 0
        self._ee_pos = np.array([0.0, 0.0, 0.25], dtype=np.float64)
        self._obj_pos = np.array([0.20, 0.10, 0.02], dtype=np.float64)
        self._goal_pos = np.array([-0.15, 0.15, 0.02], dtype=np.float64)
        self._gripper_width = 1.0
        self._grasped = False
        self._unrecoverable = False

    @property
    def robot_spec(self) -> RobotSpec:
        return RobotSpec(
            name="mock_4dof_arm",
            control_mode=ControlMode.DELTA_EEF_OSC,
            control_hz=20.0,
            action_dim=4,
            arm_count=1,
            gripper_indices=[-1],
            gripper_open_val=1.0,
            gripper_close_val=0.0,
            retreat_action_scale=0.04,
            reanchor_p_gain=1.0,
            camera_names=["overview", "wrist"],
            supports_object_shift=True,
            supports_gripper_slip=True,
        )

    def reset(self, task: str, seed: int = 0) -> Observation:
        self._rng = np.random.default_rng(seed)
        self._task = task
        self._step = 0
        self._ee_pos = np.array([0.0, 0.0, 0.25], dtype=np.float64)
        jitter = self._rng.uniform(-0.02, 0.02, size=2)
        self._obj_pos = np.array([0.20 + jitter[0], 0.10 + jitter[1], 0.02], dtype=np.float64)
        self._goal_pos = np.array([-0.15, 0.15, 0.02], dtype=np.float64)
        self._gripper_width = 1.0
        self._grasped = False
        self._unrecoverable = False
        return self._make_obs()

    def apply_object_shift(self, delta_xyz: tuple[float, float, float]) -> None:
        if not self._grasped:
            self._obj_pos = self._obj_pos + np.array(delta_xyz, dtype=np.float64)
            if float(np.linalg.norm(self._obj_pos[:2])) > 0.65:
                self._unrecoverable = True

    def force_gripper_slip(self) -> None:
        if self._grasped:
            self._grasped = False
            self._obj_pos[2] = 0.02
            self._obj_pos[:2] += self._rng.uniform(-0.04, 0.04, size=2)
            self._gripper_width = 0.02

    def step(self, action: list[float]) -> tuple[Observation, bool, dict[str, object]]:
        self._step += 1
        delta = np.clip(np.array(action[:3], dtype=np.float64), -0.05, 0.05)
        gripper_cmd = float(np.clip(action[-1], 0.0, 1.0))

        self._ee_pos = self._ee_pos + delta
        self._ee_pos[2] = float(np.clip(self._ee_pos[2], 0.01, 0.50))

        dist_to_obj = float(np.linalg.norm(self._ee_pos - self._obj_pos))
        if gripper_cmd < 0.3:
            if (self._grasped or dist_to_obj < 0.045) and not self._unrecoverable:
                self._grasped = True
                self._gripper_width = 0.35  # Holding object width
            else:
                self._grasped = False
                self._gripper_width = 0.02  # Fully closed on empty air
        else:
            self._grasped = False
            self._gripper_width = 1.0

        if self._grasped:
            self._obj_pos = self._ee_pos.copy()
        else:
            self._obj_pos[2] = max(0.02, self._obj_pos[2] - 0.03)

        dist_to_goal = float(np.linalg.norm(self._obj_pos[:2] - self._goal_pos[:2]))
        success = (not self._grasped) and dist_to_goal < 0.05 and self._obj_pos[2] <= 0.04
        done = success or self._step >= self.max_steps
        info: dict[str, object] = {
            "success": success,
            "grasped": self._grasped,
            "unrecoverable": self._unrecoverable,
            "dist_to_obj": dist_to_obj,
            "dist_to_goal": dist_to_goal,
        }
        return self._make_obs(), done, info

    def _render_synthetic_frame(self, wrist: bool = False) -> np.ndarray:
        """Render a tiny synthetic RGB frame encoding object/goal/EE positions."""
        h = w = self.image_size
        frame = np.full((h, w, 3), 230 if not wrist else 200, dtype=np.uint8)

        def _to_px(xy: np.ndarray) -> tuple[int, int]:
            px = int(np.clip((xy[0] + 0.5) * w, 3, w - 4))
            py = int(np.clip((xy[1] + 0.5) * h, 3, h - 4))
            return px, py

        gx, gy = _to_px(self._goal_pos[:2])
        frame[gy - 3 : gy + 4, gx - 3 : gx + 4] = [60, 179, 113]  # Goal (green)

        ox, oy = _to_px(self._obj_pos[:2])
        frame[oy - 2 : oy + 3, ox - 2 : ox + 3] = [220, 60, 60]  # Object (red)

        ex, ey = _to_px(self._ee_pos[:2])
        frame[ey - 2 : ey + 3, ex - 2 : ex + 3] = [40, 90, 220]  # EE (blue)
        return frame

    def _make_obs(self) -> Observation:
        overview = self._render_synthetic_frame(wrist=False)
        wrist = self._render_synthetic_frame(wrist=True)
        return Observation(
            step=self._step,
            instruction=self._task,
            ee_pos=(float(self._ee_pos[0]), float(self._ee_pos[1]), float(self._ee_pos[2])),
            gripper_width=float(self._gripper_width),
            rgb_overview=overview,
            rgb_wrist=wrist,
            images={"overview": overview, "wrist": wrist},
            metadata={
                "obj_pos": self._obj_pos.tolist(),
                "goal_pos": self._goal_pos.tolist(),
                "grasped": self._grasped,
                "unrecoverable": self._unrecoverable,
            },
        )
