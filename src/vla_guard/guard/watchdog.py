"""Fast-path kinematic watchdog for zero-overhead, frequency-aware anomaly detection."""

from __future__ import annotations

from collections import deque

import numpy as np
from pydantic import BaseModel, Field

from vla_guard.schemas import Observation, WatchdogAlert, WatchdogTrigger


class WatchdogConfig(BaseModel):
    window_size: int = Field(default=16, ge=4)
    control_hz: float = Field(default=20.0, gt=0.0)
    window_seconds: float | None = Field(default=None, gt=0.0)
    cooldown_seconds: float | None = Field(default=None, gt=0.0)
    stagnation_min_displacement: float = Field(default=0.010, gt=0.0)
    joint_stagnation_min_norm: float = Field(default=0.020, gt=0.0)
    oscillation_path_ratio: float = Field(default=3.5, gt=1.0)
    oscillation_min_path_length: float = Field(default=0.08, gt=0.0)
    oscillation_min_reversals: int = Field(default=3, ge=2)
    slip_gripper_threshold: float = Field(default=0.08, gt=0.0)
    slip_open_jump_threshold: float = Field(default=0.35, gt=0.1)
    slip_lift_min_dz: float = Field(default=0.015, gt=0.0)
    slip_min_height_above_lowest: float = Field(default=0.05, gt=0.0)
    cooldown_steps: int = Field(default=32, ge=1)
    max_step_timeout_ratio: float = Field(default=0.48, gt=0.1, le=1.0)
    enable_action_mismatch: bool = True
    action_mismatch_window: int = Field(default=18, ge=4)
    action_mismatch_min_cmd_norm: float = Field(default=0.45, gt=0.0)
    action_mismatch_max_disp_per_step: float = Field(default=0.0005, gt=0.0)
    enable_confinement_check: bool = True
    confinement_window: int = Field(default=52, ge=16)
    confinement_seconds: float | None = Field(default=None, gt=0.0)
    confinement_max_bbox_diag: float = Field(default=0.055, gt=0.0)
    enable_closed_empty_stall: bool = True
    closed_empty_window: int = Field(default=26, ge=8)
    closed_empty_max_gripper: float = Field(default=0.08, gt=0.0, le=0.25)
    closed_empty_max_ee_disp: float = Field(default=0.055, gt=0.0)
    closed_empty_max_bbox_diag: float = Field(default=0.075, gt=0.0)
    enable_efficiency_check: bool = True
    confinement_min_path_length: float = Field(default=0.10, gt=0.0)
    confinement_max_efficiency: float = Field(default=0.16, gt=0.0, lt=1.0)
    efficiency_max_bbox_diag: float = Field(default=0.10, gt=0.0)
    enable_visual_stagnation: bool = True
    visual_stagnation_window: int = Field(default=48, ge=16)
    visual_stagnation_max_diff: float = Field(default=3.0, gt=0.0)
    visual_stagnation_max_ee_disp: float = Field(default=0.085, gt=0.0)
    visual_min_frame_std: float = Field(default=5.0, ge=0.0)

    def effective_window_size(self) -> int:
        if self.window_seconds is not None:
            return max(4, round(self.window_seconds * self.control_hz))
        return self.window_size

    def effective_confinement_window(self) -> int:
        if self.confinement_seconds is not None:
            return max(16, round(self.confinement_seconds * self.control_hz))
        return self.confinement_window

    def effective_cooldown_steps(self) -> int:
        if self.cooldown_seconds is not None:
            return max(1, round(self.cooldown_seconds * self.control_hz))
        return self.cooldown_steps


class KinematicWatchdog:
    """Detects stagnation, oscillation, unexpected gripper slip, and timeout at control frequency.

    Relies exclusively on proprioception (end-effector pose / joint positions + gripper width),
    requiring zero simulator privileged state so the module transfers cleanly across simulators
    and real ROS2 robot deployments at any control frequency.
    """

    def __init__(self, config: WatchdogConfig | None = None, max_steps: int = 120) -> None:
        self.config = config or WatchdogConfig()
        self.max_steps = max_steps
        self._window = self.config.effective_window_size()
        self._confinement_window = self.config.effective_confinement_window()
        self._cooldown = self.config.effective_cooldown_steps()
        self._ee_history: deque[np.ndarray] = deque(maxlen=self._window)
        self._qpos_history: deque[np.ndarray] = deque(maxlen=self._window)
        self._gripper_history: deque[float] = deque(maxlen=self._window)
        self._long_ee_history: deque[np.ndarray] = deque(maxlen=self._confinement_window)
        self._long_qpos_history: deque[np.ndarray] = deque(maxlen=self._confinement_window)
        self._long_gripper_history: deque[float] = deque(maxlen=self._confinement_window)
        self._visual_thumb_history: deque[np.ndarray] = deque(
            maxlen=self.config.visual_stagnation_window
        )
        self._visual_ee_history: deque[np.ndarray] = deque(
            maxlen=self.config.visual_stagnation_window
        )
        self._cmd_norm_history: deque[float] = deque(maxlen=self.config.action_mismatch_window)
        self._step_disp_history: deque[float] = deque(maxlen=self.config.action_mismatch_window)
        self._last_alert_step: int = -10_000
        self._attempt_start_step: int = 0
        self._had_object_grip: bool = False
        self._min_z_seen: float = float("inf")

    def reset(self, max_steps: int | None = None) -> None:
        if max_steps is not None:
            self.max_steps = max_steps
        self._ee_history.clear()
        self._qpos_history.clear()
        self._gripper_history.clear()
        self._long_ee_history.clear()
        self._long_qpos_history.clear()
        self._long_gripper_history.clear()
        self._visual_thumb_history.clear()
        self._visual_ee_history.clear()
        self._cmd_norm_history.clear()
        self._step_disp_history.clear()
        self._last_alert_step = -10_000
        self._attempt_start_step = 0
        self._had_object_grip = False
        self._min_z_seen = float("inf")

    def clear_history(self, current_step: int) -> None:
        """Reset sliding trajectory buffers and per-attempt timeout clock after recovery."""
        self._ee_history.clear()
        self._qpos_history.clear()
        self._gripper_history.clear()
        self._long_ee_history.clear()
        self._long_qpos_history.clear()
        self._long_gripper_history.clear()
        self._visual_thumb_history.clear()
        self._visual_ee_history.clear()
        self._cmd_norm_history.clear()
        self._step_disp_history.clear()
        self._had_object_grip = False
        self._min_z_seen = float("inf")
        self._attempt_start_step = current_step
        self._last_alert_step = current_step

    def update(
        self,
        obs: Observation,
        last_action: list[float] | None = None,
    ) -> WatchdogAlert | None:
        ee = np.array(obs.ee_pos, dtype=np.float64)
        if self._ee_history:
            step_disp = float(np.linalg.norm(ee - self._ee_history[-1]))
            if last_action is not None and len(last_action) >= 3:
                cmd_norm = float(np.linalg.norm(np.asarray(last_action[:3], dtype=np.float64)))
                self._cmd_norm_history.append(cmd_norm)
                self._step_disp_history.append(step_disp)
        self._ee_history.append(ee)
        self._long_ee_history.append(ee)
        if obs.qpos is not None and len(obs.qpos) > 0:
            q_arr = np.asarray(obs.qpos, dtype=np.float64)
            self._qpos_history.append(q_arr)
            self._long_qpos_history.append(q_arr)
        self._gripper_history.append(obs.gripper_width)
        self._long_gripper_history.append(obs.gripper_width)
        self._min_z_seen = min(self._min_z_seen, float(ee[2]))

        if self.config.enable_visual_stagnation:
            thumb = self._extract_visual_thumb(obs)
            if thumb is not None:
                self._visual_thumb_history.append(thumb)
                self._visual_ee_history.append(ee)

        was_holding = self._had_object_grip
        if 0.12 <= obs.gripper_width <= 0.85:
            self._had_object_grip = True
        elif obs.gripper_width > 0.90:
            self._had_object_grip = False

        if obs.step - self._last_alert_step < self._cooldown:
            return None

        # 1. Gripper slip / drop check (handles both collapse-to-0 and mid-lift open)
        if len(self._ee_history) >= 2 and was_holding:
            prev_ee = self._ee_history[-2]
            prev_g = self._gripper_history[-2]
            dz = float(ee[2] - prev_ee[2])
            height_above_lowest = float(ee[2]) - self._min_z_seen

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

            if (
                prev_g <= 0.70
                and (obs.gripper_width - prev_g) >= self.config.slip_open_jump_threshold
                and height_above_lowest >= self.config.slip_min_height_above_lowest
                and dz >= -0.005
            ):
                self._had_object_grip = False
                return self._emit(
                    step=obs.step,
                    trigger=WatchdogTrigger.GRIPPER_SLIP,
                    score=float(obs.gripper_width - prev_g),
                    details=(
                        f"Gripper popped open mid-lift ({prev_g:.2f} -> {obs.gripper_width:.2f}) "
                        f"at +{height_above_lowest:.3f}m above grasp height."
                    ),
                )

        # 1b. Early command-vs-displacement tracking residual (catches collisions before timeout)
        if (
            self.config.enable_action_mismatch
            and len(self._cmd_norm_history) >= self.config.action_mismatch_window
        ):
            g_recent = list(self._gripper_history)[-self.config.action_mismatch_window :]
            grip_changing = (max(g_recent) - min(g_recent)) > 0.25
            mean_cmd = float(np.mean(self._cmd_norm_history))
            mean_disp = float(np.mean(self._step_disp_history))
            if (
                not grip_changing
                and mean_cmd >= self.config.action_mismatch_min_cmd_norm
                and mean_disp <= self.config.action_mismatch_max_disp_per_step
            ):
                return self._emit(
                    step=obs.step,
                    trigger=WatchdogTrigger.ACTION_MISMATCH,
                    score=mean_cmd / max(mean_disp, 1e-5),
                    details=(
                        f"Command-tracking residual detected over {len(self._cmd_norm_history)} "
                        f"steps: mean |cmd|={mean_cmd:.3f} vs mean EE disp={mean_disp:.4f}m "
                        f"(likely collision/contact jam)."
                    ),
                )

        if len(self._ee_history) < self._window:
            return None

        pts = np.stack(list(self._ee_history), axis=0)
        diffs = np.diff(pts, axis=0)
        step_lengths = np.linalg.norm(diffs, axis=1)
        path_length = float(np.sum(step_lengths))
        net_disp = float(np.linalg.norm(pts[-1] - pts[0]))

        # Joint-space fallback displacement when robot reports qpos without moving Cartesian ee_pos
        q_net_disp: float | None = None
        if len(self._qpos_history) == self._window:
            q_pts = np.stack(list(self._qpos_history), axis=0)
            q_net_disp = float(np.linalg.norm(q_pts[-1] - q_pts[0]))

        reversals = 0
        prev_dir: np.ndarray | None = None
        for vec, length in zip(diffs, step_lengths, strict=True):
            if length < 1e-4:
                continue
            unit = vec / length
            if prev_dir is not None and float(np.dot(prev_dir, unit)) < -0.3:
                reversals += 1
            prev_dir = unit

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
        ee_stagnant = net_disp < self.config.stagnation_min_displacement
        joints_moving = (
            q_net_disp is not None and q_net_disp >= self.config.joint_stagnation_min_norm
        )
        if ee_stagnant and not joints_moving and not gripper_transition:
            return self._emit(
                step=obs.step,
                trigger=WatchdogTrigger.STAGNATION,
                score=net_disp,
                details=(
                    f"EE net displacement {net_disp:.4f}m over {self._window} steps "
                    f"< threshold {self.config.stagnation_min_displacement:.4f}m."
                ),
            )

        # 3a. Closed-empty gripper stall check (catches missed grasps ~60-80 steps before timeout)
        if (
            self.config.enable_closed_empty_stall
            and len(self._long_gripper_history) >= self.config.closed_empty_window
            and len(self._long_ee_history) >= self.config.closed_empty_window
        ):
            ce_w = self.config.closed_empty_window
            ce_g = list(self._long_gripper_history)[-ce_w:]
            if max(ce_g) <= self.config.closed_empty_max_gripper:
                ce_pts = np.stack(list(self._long_ee_history)[-ce_w:], axis=0)
                ce_net = float(np.linalg.norm(ce_pts[-1] - ce_pts[0]))
                ce_bbox = float(np.linalg.norm(np.max(ce_pts, axis=0) - np.min(ce_pts, axis=0)))
                ce_joints_moving = False
                if len(self._long_qpos_history) >= ce_w:
                    ce_q = np.stack(list(self._long_qpos_history)[-ce_w:], axis=0)
                    q_diag = float(np.linalg.norm(np.max(ce_q, axis=0) - np.min(ce_q, axis=0)))
                    ce_joints_moving = q_diag >= self.config.joint_stagnation_min_norm * 2.0
                if (
                    not ce_joints_moving
                    and ce_net <= self.config.closed_empty_max_ee_disp
                    and ce_bbox <= self.config.closed_empty_max_bbox_diag
                ):
                    return self._emit(
                        step=obs.step,
                        trigger=WatchdogTrigger.STAGNATION,
                        score=ce_bbox,
                        details=(
                            f"Closed-empty gripper stall over {ce_w} steps: "
                            f"max gripper={max(ce_g):.2f} <= "
                            f"{self.config.closed_empty_max_gripper:.2f}, "
                            f"EE net={ce_net:.4f}m, bbox={ce_bbox:.4f}m (likely missed grasp)."
                        ),
                    )

        # 3b. Medium-horizon workspace confinement & low-efficiency wandering check
        if (
            self.config.enable_confinement_check
            and len(self._long_ee_history) >= self._confinement_window
        ):
            long_pts = np.stack(list(self._long_ee_history), axis=0)
            bbox_diag = float(np.linalg.norm(np.max(long_pts, axis=0) - np.min(long_pts, axis=0)))
            long_g = list(self._long_gripper_history)
            long_grip_transition = (max(long_g) - min(long_g)) > 0.25
            long_joints_moving = False
            if len(self._long_qpos_history) >= self._confinement_window:
                long_q = np.stack(list(self._long_qpos_history), axis=0)
                q_diag = float(np.linalg.norm(np.max(long_q, axis=0) - np.min(long_q, axis=0)))
                long_joints_moving = q_diag >= self.config.joint_stagnation_min_norm * 2.5
            if (
                bbox_diag < self.config.confinement_max_bbox_diag
                and not long_joints_moving
                and not long_grip_transition
            ):
                return self._emit(
                    step=obs.step,
                    trigger=WatchdogTrigger.STAGNATION,
                    score=bbox_diag,
                    details=(
                        f"Medium-horizon workspace confinement: EE stayed within {bbox_diag:.4f}m "
                        f"3D bbox over {self._confinement_window} steps (hover/slow-drift stall)."
                    ),
                )
            if self.config.enable_efficiency_check and not long_grip_transition:
                long_diffs = np.diff(long_pts, axis=0)
                long_path = float(np.sum(np.linalg.norm(long_diffs, axis=1)))
                long_net = float(np.linalg.norm(long_pts[-1] - long_pts[0]))
                efficiency = long_net / max(long_path, 1e-6)
                if (
                    bbox_diag <= self.config.efficiency_max_bbox_diag
                    and long_path >= self.config.confinement_min_path_length
                    and efficiency < self.config.confinement_max_efficiency
                ):
                    return self._emit(
                        step=obs.step,
                        trigger=WatchdogTrigger.OSCILLATION,
                        score=1.0 / max(efficiency, 1e-4),
                        details=(
                            f"Low-efficiency wandering over {self._confinement_window} steps: "
                            f"net={long_net:.3f}m / path={long_path:.3f}m "
                            f"(eff={efficiency:.2f} < "
                            f"{self.config.confinement_max_efficiency:.2f})."
                        ),
                    )

        # 3c. Zero-privilege visual frame-change stagnation (catches slow hovering/rim jams early)
        if (
            self.config.enable_visual_stagnation
            and len(self._visual_thumb_history) >= self.config.visual_stagnation_window
        ):
            v_g = list(self._long_gripper_history)[-self.config.visual_stagnation_window :]
            v_grip_transition = (max(v_g) - min(v_g)) > 0.25 if v_g else False
            v_ee_pts = np.stack(list(self._visual_ee_history), axis=0)
            v_ee_net = float(np.linalg.norm(v_ee_pts[-1] - v_ee_pts[0]))
            endpoint_diff = float(
                np.mean(np.abs(self._visual_thumb_history[-1] - self._visual_thumb_history[0]))
            )
            mid_idx = len(self._visual_thumb_history) // 2
            mid_diff = float(
                np.mean(
                    np.abs(self._visual_thumb_history[-1] - self._visual_thumb_history[mid_idx])
                )
            )
            if (
                not v_grip_transition
                and v_ee_net <= self.config.visual_stagnation_max_ee_disp
                and endpoint_diff <= self.config.visual_stagnation_max_diff
                and mid_diff <= self.config.visual_stagnation_max_diff
            ):
                return self._emit(
                    step=obs.step,
                    trigger=WatchdogTrigger.STAGNATION,
                    score=endpoint_diff,
                    details=(
                        f"Visual-kinematic stagnation over {self.config.visual_stagnation_window} "
                        f"steps: mean frame delta={endpoint_diff:.2f}, EE net={v_ee_net:.4f}m."
                    ),
                )

        # 4. Per-attempt progress timeout check (measured relative to last recovery start)
        attempt_elapsed = obs.step - self._attempt_start_step
        attempt_budget = int(self.max_steps * self.config.max_step_timeout_ratio)
        if attempt_elapsed >= attempt_budget:
            return self._emit(
                step=obs.step,
                trigger=WatchdogTrigger.TIMEOUT,
                score=float(attempt_elapsed) / float(max(1, self.max_steps)),
                details=(
                    f"Attempt stalled for {attempt_elapsed} steps "
                    f"(episode step {obs.step}/{self.max_steps}) without completion."
                ),
            )

        return None

    def _extract_visual_thumb(self, obs: Observation) -> np.ndarray | None:
        frame = obs.rgb_wrist if obs.rgb_wrist is not None else obs.rgb_overview
        if frame is None:
            return None
        arr = np.asarray(frame, dtype=np.float32)
        if arr.ndim < 2 or arr.shape[0] < 8 or arr.shape[1] < 8:
            return None
        gray = arr.mean(axis=2) if arr.ndim == 3 else arr
        if float(np.std(gray)) < self.config.visual_min_frame_std:
            return None
        h, w = gray.shape[0], gray.shape[1]
        y_idx = np.linspace(0, h - 1, 16, dtype=np.int32)
        x_idx = np.linspace(0, w - 1, 16, dtype=np.int32)
        return gray[np.ix_(y_idx, x_idx)]

    def _emit(
        self,
        step: int,
        trigger: WatchdogTrigger,
        score: float,
        details: str,
    ) -> WatchdogAlert:
        self._last_alert_step = step
        return WatchdogAlert(step=step, trigger=trigger, score=score, details=details)
