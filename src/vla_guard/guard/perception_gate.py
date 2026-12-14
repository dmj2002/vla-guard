"""Proactive front-end visual health gate, Hold-in-Place interlock, and online exposure recovery.

Runs purely on raw RGB camera frames (<1 ms CPU) with zero privileged simulator state:
  - Detects severe blackout / dark occlusion patches / frozen frames before feeding frames to VLA.
  - Emits a safe zero-velocity hold action while sensors are blinded (up to ``max_hold_steps``),
    preventing frozen VLA policies from flying into out-of-distribution poses during transient
    camera faults.
  - Applies mild online gamma / contrast restoration when lighting is moderately dimmed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from pydantic import BaseModel, Field

from vla_guard.schemas import ControlMode, Observation, RobotSpec


class PerceptionGateConfig(BaseModel):
    """Configuration for the proactive visual perception health gate."""

    enabled: bool = True
    min_brightness: float = Field(default=0.16, ge=0.0, le=1.0)
    max_dark_pixel_ratio: float = Field(default=0.38, ge=0.05, le=1.0)
    dark_pixel_threshold: int = Field(default=18, ge=0, le=128)
    max_hold_steps: int = Field(default=65, ge=1)
    enable_auto_exposure: bool = True
    auto_exposure_trigger_brightness: float = Field(default=0.28, ge=0.05, le=0.8)
    auto_exposure_target_brightness: float = Field(default=0.45, ge=0.15, le=0.85)


@dataclass(slots=True)
class PerceptionStatus:
    """Result of inspecting an observation through PerceptionGate."""

    healthy: bool
    should_hold: bool
    escalate_fault: bool
    restored_obs: Observation
    reason: str = ""
    mean_brightness: float = 1.0
    dark_pixel_ratio: float = 0.0
    frozen_streak: int = 0
    hold_steps: int = 0


def _restore_exposure(frame: np.ndarray, target_brightness: float) -> np.ndarray:
    """Fast gamma + percentile stretch to recover visibility under low-light visual OOD."""
    arr = frame.astype(np.float32) / 255.0
    mean_val = float(arr.mean())
    if mean_val <= 1e-3 or mean_val >= target_brightness:
        return frame
    # Solve mean^gamma ~= target_brightness -> gamma = log(target) / log(mean)
    gamma = float(np.clip(np.log(target_brightness) / np.log(mean_val), 0.25, 0.85))
    corrected = np.power(np.clip(arr, 0.0, 1.0), gamma)
    return np.clip(corrected * 255.0, 0.0, 255.0).astype(np.uint8)


class PerceptionGate:
    """Zero-privileged-state camera health monitor and safe Hold-in-Place interlock."""

    def __init__(
        self,
        config: PerceptionGateConfig | None = None,
        robot_spec: RobotSpec | None = None,
    ) -> None:
        self.config = config or PerceptionGateConfig()
        self.robot_spec = robot_spec or RobotSpec()
        self._prev_frame: np.ndarray | None = None
        self._frozen_streak: int = 0
        self._consecutive_holds: int = 0
        self.total_hold_steps: int = 0
        self._prev_was_holding: bool = False

    def reset(self) -> None:
        self._prev_frame = None
        self._frozen_streak = 0
        self._consecutive_holds = 0
        self.total_hold_steps = 0
        self._prev_was_holding = False

    def _primary_frame(self, obs: Observation) -> np.ndarray | None:
        frame = obs.rgb_overview
        if frame is None:
            cams = obs.all_images()
            frame = next(iter(cams.values()), None)
        if frame is None:
            return None
        return np.asarray(frame)

    def inspect(self, obs: Observation) -> PerceptionStatus:
        """Assess visual integrity, apply mild exposure restoration, or trigger Hold-in-Place."""
        if not self.config.enabled:
            return PerceptionStatus(
                healthy=True,
                should_hold=False,
                escalate_fault=False,
                restored_obs=obs,
            )

        frame = self._primary_frame(obs)
        if frame is None or frame.size == 0:
            return PerceptionStatus(
                healthy=True,
                should_hold=False,
                escalate_fault=False,
                restored_obs=obs,
            )

        # Compute luminance & occlusion statistics
        if frame.ndim == 3 and frame.shape[2] >= 3:
            gray = (
                0.299 * frame[..., 0].astype(np.float32)
                + 0.587 * frame[..., 1].astype(np.float32)
                + 0.114 * frame[..., 2].astype(np.float32)
            )
        else:
            gray = frame.astype(np.float32)

        mean_brightness = float(gray.mean() / 255.0)
        dark_ratio = float((gray <= float(self.config.dark_pixel_threshold)).mean())

        if self._prev_frame is not None and self._prev_frame.shape == frame.shape:
            diff = float(
                np.abs(frame.astype(np.float32) - self._prev_frame.astype(np.float32)).mean()
            )
            self._frozen_streak = self._frozen_streak + 1 if diff <= 1e-3 else 0
        else:
            self._frozen_streak = 0
        self._prev_frame = frame.copy()

        reasons: list[str] = []
        if mean_brightness < self.config.min_brightness:
            reasons.append(f"blackout/low_brightness={mean_brightness:.3f}")
        if dark_ratio > self.config.max_dark_pixel_ratio:
            reasons.append(f"heavy_occlusion={dark_ratio:.2f}")

        if reasons:
            self._consecutive_holds += 1
            self.total_hold_steps += 1
            self._prev_was_holding = True
            escalate = self._consecutive_holds >= self.config.max_hold_steps
            return PerceptionStatus(
                healthy=False,
                should_hold=not escalate,
                escalate_fault=escalate,
                restored_obs=obs,
                reason=", ".join(reasons),
                mean_brightness=mean_brightness,
                dark_pixel_ratio=dark_ratio,
                frozen_streak=self._frozen_streak,
                hold_steps=self._consecutive_holds,
            )

        # Sensor recovered or moderately dimmed
        self._consecutive_holds = 0
        restored_obs = obs
        if (
            self.config.enable_auto_exposure
            and mean_brightness < self.config.auto_exposure_trigger_brightness
        ):
            cams = obs.all_images()
            fixed_cams = {
                name: _restore_exposure(
                    np.asarray(img), self.config.auto_exposure_target_brightness
                )
                for name, img in cams.items()
            }
            restored_obs = obs.model_copy(
                update={
                    "images": fixed_cams,
                    "rgb_overview": fixed_cams.get("overview", obs.rgb_overview),
                    "rgb_wrist": fixed_cams.get("wrist", obs.rgb_wrist),
                }
            )

        return PerceptionStatus(
            healthy=True,
            should_hold=False,
            escalate_fault=False,
            restored_obs=restored_obs,
            mean_brightness=mean_brightness,
            dark_pixel_ratio=dark_ratio,
            frozen_streak=self._frozen_streak,
            hold_steps=0,
        )

    def consume_recovery_edge(self) -> bool:
        """Return True exactly once right after cameras transition from blinded -> healthy."""
        if self._prev_was_holding and self._consecutive_holds == 0:
            self._prev_was_holding = False
            return True
        return False

    def build_hold_action(self, obs: Observation) -> list[float]:
        """Construct a control-space-safe zero-motion Hold-in-Place action."""
        spec = self.robot_spec
        n = spec.action_dim
        gripper_idxs = spec.resolved_gripper_indices(n)
        # Preserve current gripper state (open if width >= 0.5 else close)
        grip_val = spec.gripper_open_val if obs.gripper_width >= 0.5 else spec.gripper_close_val

        if spec.control_mode == ControlMode.JOINT_POS and obs.qpos is not None:
            act = [float(x) for x in obs.qpos[:n]]
            if len(act) < n:
                act.extend([0.0] * (n - len(act)))
            for idx in gripper_idxs:
                act[idx] = grip_val
            return act

        if spec.control_mode == ControlMode.ABS_EEF_POSE:
            act = [0.0] * n
            if n >= 3:
                act[0], act[1], act[2] = (
                    float(obs.ee_pos[0]),
                    float(obs.ee_pos[1]),
                    float(obs.ee_pos[2]),
                )
            if n >= 6 and obs.ee_ori is not None:
                act[3], act[4], act[5] = (
                    float(obs.ee_ori[0]),
                    float(obs.ee_ori[1]),
                    float(obs.ee_ori[2]),
                )
            for idx in gripper_idxs:
                act[idx] = grip_val
            return act

        # DELTA_EEF_OSC / JOINT_DELTA: zero delta, hold gripper
        act = [0.0] * n
        for idx in gripper_idxs:
            act[idx] = grip_val
        return act
