"""Closed-loop recovery state machine translating VLM diagnoses into executable primitives."""

from __future__ import annotations

import math
from collections import deque

import numpy as np
from pydantic import BaseModel, Field

from vla_guard.schemas import FSMState, Observation, RecoveryPrimitive, VLMDiagnosis


def _axis_angle_to_rotmat(rotvec: np.ndarray) -> np.ndarray:
    """Exponential map so(3) -> SO(3) via Rodrigues' rotation formula."""
    theta = float(np.linalg.norm(rotvec))
    if theta < 1e-8:
        return np.eye(3, dtype=np.float64)
    k = rotvec / theta
    kx, ky, kz = float(k[0]), float(k[1]), float(k[2])
    K = np.array([[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + math.sin(theta) * K + (1.0 - math.cos(theta)) * (K @ K)


def _rotmat_to_axis_angle(R: np.ndarray) -> np.ndarray:
    """Logarithm map SO(3) -> so(3) returning world-frame axis-angle rotation vector."""
    cos_theta = float(np.clip((np.trace(R) - 1.0) * 0.5, -1.0, 1.0))
    theta = math.acos(cos_theta)
    if theta < 1e-6:
        return np.zeros(3, dtype=np.float64)
    if abs(math.pi - theta) < 1e-4:
        # Near pi: extract axis from diagonal of (R + I) / 2
        diag = np.maximum(0.0, (np.diag(R) + 1.0) * 0.5)
        axis = np.sqrt(diag)
        return axis * theta
    skew = (R - R.T) / (2.0 * math.sin(theta))
    return np.array([skew[2, 1], skew[0, 2], skew[1, 0]], dtype=np.float64) * theta


def so3_rotation_error(target_rotvec: np.ndarray, current_rotvec: np.ndarray) -> np.ndarray:
    """Compute exact world-frame rotation error log(R_target @ R_current^T) in SO(3)."""
    r_target = _axis_angle_to_rotmat(target_rotvec)
    r_curr = _axis_angle_to_rotmat(current_rotvec)
    return _rotmat_to_axis_angle(r_target @ r_curr.T)


class RecoveryConfig(BaseModel):
    max_retries_per_episode: int = Field(default=3, ge=1, le=10)
    retreat_height_delta: float = Field(default=0.12, gt=0.0)
    retreat_steps: int = Field(default=6, ge=1)
    reanchor_steps: int = Field(default=14, ge=0)
    reanchor_tolerance: float = Field(default=0.025, gt=0.0)
    retreat_action_scale: float = Field(default=0.04, gt=0.0)
    reanchor_p_gain: float = Field(default=1.0, gt=0.0)
    flush_action_chunk_on_recovery: bool = True
    abort_on_unrecoverable: bool = True
    min_confidence: float = Field(default=0.55, ge=0.0, le=1.0)
    action_dim: int = Field(default=4, ge=4, le=14)
    gripper_open_cmd: float = Field(default=1.0, ge=-1.0, le=1.0)


class RecoveryFSM:
    """Executes safe open-gripper lift, home-pose re-anchoring, prompt refinement, and safe aborts.

    Two-stage recovery maneuver:
      1. Fixed vertical +Z clearance lift with open gripper to avoid tabletop collisions.
      2. Closed-loop proportional Home-Pose Re-anchoring returning the end-effector to its
         in-distribution step-0 overhead ready pose before flushing VLA action chunks.
    """

    def __init__(self, config: RecoveryConfig | None = None) -> None:
        self.config = config or RecoveryConfig()
        self.state: FSMState = FSMState.NORMAL
        self.retries_used: int = 0
        self.active_instruction: str = ""
        self.home_ee_pos: np.ndarray | None = None
        self.home_ee_ori: np.ndarray | None = None
        self._recovery_actions: deque[list[float]] = deque()
        self._reanchor_remaining: int = 0
        self.should_flush_policy: bool = False

    def reset(
        self,
        instruction: str,
        home_ee_pos: tuple[float, float, float] | None = None,
        home_ee_ori: tuple[float, float, float] | None = None,
    ) -> None:
        self.state = FSMState.NORMAL
        self.retries_used = 0
        self.active_instruction = instruction
        self.home_ee_pos = (
            np.array(home_ee_pos, dtype=np.float64) if home_ee_pos is not None else None
        )
        self.home_ee_ori = (
            np.array(home_ee_ori, dtype=np.float64) if home_ee_ori is not None else None
        )
        self._recovery_actions.clear()
        self._reanchor_remaining = 0
        self.should_flush_policy = False

    def handle_diagnosis(self, diagnosis: VLMDiagnosis, obs: Observation) -> FSMState:
        """Transition state machine based on VLM diagnosis and queue scripted recovery actions."""
        if (
            not diagnosis.failure_detected
            or diagnosis.recovery_primitive == RecoveryPrimitive.CONTINUE
            or diagnosis.confidence < self.config.min_confidence
        ):
            self.state = FSMState.NORMAL
            return self.state

        if (
            diagnosis.recovery_primitive == RecoveryPrimitive.ABORT_SAFE
            and self.config.abort_on_unrecoverable
        ):
            self._recovery_actions.clear()
            self._reanchor_remaining = 0
            self.state = FSMState.ABORTED_SAFE
            return self.state

        if self.retries_used >= self.config.max_retries_per_episode:
            self._recovery_actions.clear()
            self._reanchor_remaining = 0
            self.state = FSMState.ABORTED_SAFE
            return self.state

        self.retries_used += 1
        self.should_flush_policy = self.config.flush_action_chunk_on_recovery
        if diagnosis.refined_prompt:
            self.active_instruction = diagnosis.refined_prompt

        self._recovery_actions.clear()
        self._reanchor_remaining = 0
        if diagnosis.recovery_primitive in (
            RecoveryPrimitive.RETREAT_AND_RETRY,
            RecoveryPrimitive.RE_PROMPT,
            RecoveryPrimitive.MICRO_OFFSET_RETRY,
        ):
            scale = self.config.retreat_action_scale
            dz_cmd = min(
                scale,
                max(scale * 0.75, self.config.retreat_height_delta / self.config.retreat_steps),
            )
            for _ in range(self.config.retreat_steps):
                # Stage 1: Open gripper and lift end-effector along +Z to clear obstacles safely
                step_action = [0.0] * self.config.action_dim
                step_action[2] = dz_cmd
                step_action[-1] = self.config.gripper_open_cmd
                self._recovery_actions.append(step_action)
            if diagnosis.recovery_primitive == RecoveryPrimitive.MICRO_OFFSET_RETRY:
                nudge = [0.0] * self.config.action_dim
                nudge[0] = scale * 0.4
                nudge[1] = -scale * 0.4
                nudge[-1] = self.config.gripper_open_cmd
                self._recovery_actions.append(nudge)
            # Stage 2: Closed-loop proportional re-anchoring back to step-0 home pose
            if self.home_ee_pos is not None:
                self._reanchor_remaining = self.config.reanchor_steps
            self.state = FSMState.RECOVERING
        else:
            self.state = FSMState.NORMAL

        return self.state

    def pop_recovery_action(self, obs: Observation | None = None) -> list[float] | None:
        """Return next recovery action (fixed lift -> proportional home re-anchor -> NORMAL)."""
        if self.state != FSMState.RECOVERING:
            return None

        if self._recovery_actions:
            action = self._recovery_actions.popleft()
            if not self._recovery_actions and (
                self._reanchor_remaining <= 0 or obs is None or self.home_ee_pos is None
            ):
                self.state = FSMState.NORMAL
            return action

        if self._reanchor_remaining > 0 and obs is not None and self.home_ee_pos is not None:
            curr = np.array(obs.ee_pos, dtype=np.float64)
            err = self.home_ee_pos - curr
            dist = float(np.linalg.norm(err))
            self._reanchor_remaining -= 1
            if dist <= self.config.reanchor_tolerance:
                self._reanchor_remaining = 0
                self.state = FSMState.NORMAL
                hold = [0.0] * self.config.action_dim
                hold[-1] = self.config.gripper_open_cmd
                return hold

            scale = self.config.retreat_action_scale
            cmd_xyz = np.clip(err * self.config.reanchor_p_gain, -scale, scale)
            action = [0.0] * self.config.action_dim
            action[0] = float(cmd_xyz[0])
            action[1] = float(cmd_xyz[1])
            action[2] = float(cmd_xyz[2])

            # Exact SO(3) 6-DoF orientation re-anchoring on 7-DoF arms
            raw_state = obs.metadata.get("state")
            if (
                self.config.action_dim >= 7
                and self.home_ee_ori is not None
                and isinstance(raw_state, list)
                and len(raw_state) >= 6
            ):
                curr_ori = np.array(raw_state[3:6], dtype=np.float64)
                ori_err = so3_rotation_error(self.home_ee_ori, curr_ori)
                cmd_ori = np.clip(ori_err * 2.5, -0.5, 0.5)
                action[3] = float(cmd_ori[0])
                action[4] = float(cmd_ori[1])
                action[5] = float(cmd_ori[2])

            action[-1] = self.config.gripper_open_cmd
            if self._reanchor_remaining <= 0:
                self.state = FSMState.NORMAL
            return action

        self.state = FSMState.NORMAL
        return None

    def consume_flush_flag(self) -> bool:
        flag = self.should_flush_policy
        self.should_flush_policy = False
        return flag
