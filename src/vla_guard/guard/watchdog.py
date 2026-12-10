"""Fast-path 20Hz kinematic watchdog for zero-overhead anomaly detection."""

from __future__ import annotations

from collections import deque

import numpy as np
from pydantic import BaseModel, Field

from vla_guard.schemas import Observation, WatchdogAlert, WatchdogTrigger


class WatchdogConfig(BaseModel):
    window_size: int = Field(default=10, ge=4)
    stagnation_min_displacement: float = Field(default=0.012, gt=0.0)
    oscillation_path_ratio: float = Field(default=3.5, gt=1.0)
    oscillation_min_path_length: float = Field(default=0.08, gt=0.0)
    oscillation_min_reversals: int = Field(default=3, ge=2)
    slip_gripper_threshold: float = Field(default=0.08, gt=0.0)
    slip_lift_min_dz: float = Field(default=0.015, gt=0.0)
    cooldown_steps: int = Field(default=12, ge=1)
    max_step_timeout_ratio: float = Field(default=0.85, gt=0.1, le=1.0)


class KinematicWatchdog:
    """Detects stagnation, oscillation, unexpected gripper slip, and timeout at control frequency.

    Relies exclusively on proprioception (end-effector pose + gripper width), requiring zero
    simulator privileged state so the module transfers cleanly to real robot deployments.
    """

    def __init__(self, config: WatchdogConfig | None = None, max_steps: int = 120) -> None:
        self.config = config or WatchdogConfig()
        self.max_steps = max_steps
        self._ee_history: deque[np.ndarray] = deque(maxlen=self.config.window_size)
        self._gripper_history: deque[float] = deque(maxlen=self.config.window_size)
        self._last_alert_step: int = -10_000
        self._had_object_grip: bool = False

    def reset(self, max_steps: int | None = None) -> None:
        if max_steps is not None:
            self.max_steps = max_steps
        self._ee_history.clear()
        self._gripper_history.clear()
        self._last_alert_step = -10_000
        self._had_object_grip = False

    def clear_history(self, current_step: int) -> None:
        """Reset sliding trajectory buffers after a recovery maneuver to avoid false positives."""
        self._ee_history.clear()
        self._gripper_history.clear()
        self._had_object_grip = False
        self._last_alert_step = current_step

    def update(self, obs: Observation) -> WatchdogAlert | None:
        ee = np.array(obs.ee_pos, dtype=np.float64)
        self._ee_history.append(ee)
        self._gripper_history.append(obs.gripper_width)

        # Track whether gripper appeared to hold a non-zero object width (0.12 .. 0.85)
        if 0.12 <= obs.gripper_width <= 0.85:
            self._had_object_grip = True
        elif obs.gripper_width > 0.90:
            self._had_object_grip = False

        if obs.step - self._last_alert_step < self.config.cooldown_steps:
            return None

        # 1. Gripper slip / drop check (fast trigger, only needs 2+ steps)
        if len(self._ee_history) >= 2 and self._had_object_grip:
            prev_ee = self._ee_history[-2]
            prev_g = self._gripper_history[-2]
            dz = float(ee[2] - prev_ee[2])
            if (
                prev_g >= 0.12
                and obs.gripper_width <= self.config.slip_gripper_threshold
                and (dz >= self.config.slip_lift_min_dz or ee[2] > 0.10)
            ):
                self._had_object_grip = False
                return self._emit(
                    step=obs.step,
                    trigger=WatchdogTrigger.GRIPPER_SLIP,
                    score=float(prev_g - obs.gripper_width),
                    details=(
                        f"Gripper collapsed from {prev_g:.2f} to {obs.gripper_width:.2f} "
                        f"at z={ee[2]:.3f}m (likely slip or missed grasp)."
                    ),
                )

        if len(self._ee_history) < self.config.window_size:
            return None

        pts = np.stack(list(self._ee_history), axis=0)
        diffs = np.diff(pts, axis=0)
        step_lengths = np.linalg.norm(diffs, axis=1)
        path_length = float(np.sum(step_lengths))
        net_disp = float(np.linalg.norm(pts[-1] - pts[0]))

        # Count motion direction reversals to distinguish true back-and-forth jitter from
        # normal single-reversal pick-and-lift trajectories (descend -> grasp -> lift).
        reversals = 0
        prev_dir: np.ndarray | None = None
        for vec, length in zip(diffs, step_lengths, strict=True):
            if length < 1e-4:
                continue
            unit = vec / length
            if prev_dir is not None and float(np.dot(prev_dir, unit)) < -0.3:
                reversals += 1
            prev_dir = unit

        # Check whether a deliberate gripper state change (open <-> close) occurred in the window
        g_vals = list(self._gripper_history)
        gripper_transition = (max(g_vals) - min(g_vals)) > 0.25

        # 2. Oscillation / looping check
        if (
            path_length >= self.config.oscillation_min_path_length
            and reversals >= self.config.oscillation_min_reversals
        ):
            ratio = path_length / max(net_disp, 1e-6)
            if ratio >= self.config.oscillation_path_ratio:
                return self._emit(
                    step=obs.step,
                    trigger=WatchdogTrigger.OSCILLATION,
                    score=ratio,
                    details=(
                        f"EE oscillation detected: path/net ratio={ratio:.2f}, "
                        f"reversals={reversals} (path={path_length:.3f}m, net={net_disp:.3f}m)."
                    ),
                )

        # 3. Stagnation / stuck check (skip brief dwell during intentional grasp/release)
        if net_disp < self.config.stagnation_min_displacement and not gripper_transition:
            return self._emit(
                step=obs.step,
                trigger=WatchdogTrigger.STAGNATION,
                score=net_disp,
                details=(
                    f"EE net displacement {net_disp:.4f}m over {self.config.window_size} steps "
                    f"< threshold {self.config.stagnation_min_displacement:.4f}m."
                ),
            )

        # 4. Near-timeout check
        if obs.step >= int(self.max_steps * self.config.max_step_timeout_ratio):
            return self._emit(
                step=obs.step,
                trigger=WatchdogTrigger.TIMEOUT,
                score=float(obs.step) / float(max(1, self.max_steps)),
                details=f"Episode reached step {obs.step}/{self.max_steps} without completion.",
            )

        return None

    def _emit(
        self,
        step: int,
        trigger: WatchdogTrigger,
        score: float,
        details: str,
    ) -> WatchdogAlert:
        self._last_alert_step = step
        return WatchdogAlert(step=step, trigger=trigger, score=score, details=details)
