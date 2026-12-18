"""Control-space-agnostic closed-loop recovery state machine (Delta-OSC, Abs-Pose, Joint-Space)."""

from __future__ import annotations

import math
from collections import deque

import numpy as np
from pydantic import BaseModel, Field

from vla_guard.schemas import (
    ControlMode,
    FailureType,
    FSMState,
    Observation,
    RecoveryPrimitive,
    RobotSpec,
    VLMDiagnosis,
)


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
    adaptive_reanchor: bool = True
    max_reanchor_steps: int = Field(default=32, ge=1)
    reanchor_tolerance: float = Field(default=0.025, gt=0.0)
    retreat_action_scale: float = Field(default=0.04, gt=0.0)
    reanchor_p_gain: float = Field(default=1.0, gt=0.0)
    ori_p_gain: float = Field(default=2.5, gt=0.0)
    ori_action_clip: float = Field(default=0.5, gt=0.0)
    joint_step_limit: float = Field(default=0.08, gt=0.0)
    joint_tolerance: float = Field(default=0.03, gt=0.0)
    flush_action_chunk_on_recovery: bool = True
    abort_on_unrecoverable: bool = True
    min_confidence: float = Field(default=0.55, ge=0.0, le=1.0)
    control_mode: ControlMode = ControlMode.DELTA_EEF_OSC
    action_dim: int = Field(default=4, ge=1, le=32)
    gripper_open_cmd: float = Field(default=1.0, ge=-1.0, le=1.0)
    gripper_close_cmd: float = Field(default=0.0, ge=-1.0, le=1.0)
    gripper_indices: list[int] = Field(default_factory=lambda: [-1])
    max_spatial_offset: float = Field(default=0.12, gt=0.0)
    enable_multi_anchor_escalation: bool = True
    guard_premature_abort: bool = True
    guard_first_attempt_release: bool = True
    guard_first_attempt_drop: bool = True
    enable_subgoal_prompt_override: bool = True
    enable_anti_repeat_escalation: bool = True
    repeat_site_radius: float = Field(default=0.065, gt=0.0)
    repeat_site_xy_radius: float = Field(default=0.11, gt=0.0)
    repeat_site_z_tolerance: float = Field(default=0.14, gt=0.0)
    pregrasp_hover_clearance: float = Field(default=0.09, gt=0.0)
    bbox_workspace_span_xy: tuple[float, float] = (0.28, 0.28)

    @classmethod
    def from_robot_spec(
        cls,
        spec: RobotSpec,
        base: RecoveryConfig | None = None,
    ) -> RecoveryConfig:
        """Bind a RecoveryConfig cleanly to an environment's RobotSpec."""
        seed = base or cls()
        return seed.model_copy(
            update={
                "control_mode": spec.control_mode,
                "action_dim": spec.action_dim,
                "gripper_open_cmd": spec.gripper_open_val,
                "gripper_close_cmd": spec.gripper_close_val,
                "gripper_indices": list(spec.gripper_indices),
                "retreat_action_scale": spec.retreat_action_scale,
                "reanchor_p_gain": spec.reanchor_p_gain,
                "ori_p_gain": spec.ori_p_gain,
                "ori_action_clip": spec.ori_action_clip,
            }
        )


_MULTI_ANCHOR_OFFSETS: tuple[tuple[float, float, float], ...] = (
    (0.05, -0.03, 0.015),
    (-0.05, 0.035, 0.015),
    (0.0, -0.055, 0.025),
    (0.04, 0.045, 0.02),
)

_LATERAL_UNSTICK_ARCS: tuple[tuple[float, float, float], ...] = (
    (0.075, -0.065, 0.11),
    (-0.075, 0.065, 0.11),
    (0.0, 0.085, 0.12),
)

_PLACEMENT_KEYWORDS: tuple[str, ...] = (
    "plate",
    "basket",
    "stove",
    "burner",
    "drawer",
    "rim",
    "plac",
    "release",
    "drop",
    "put",
)


class RecoveryFSM:
    """Executes safe open-gripper retreat, multi-anchor/spatial pre-grasp recovery, prompt hygiene.

    Supports multiple robot control spaces cleanly via ``config.control_mode``:
      - ``DELTA_EEF_OSC``: Stage 1 +Z lift -> Stage 2 proportional XYZ + exact SO(3) 6-DoF
        re-anchoring to home, offset multi-anchor, or VLM-grounded visual-servo pre-grasp waypoint
      - ``ABS_EEF_POSE``: Stage 1 absolute +Z lift -> Stage 2 interpolated absolute target pose
      - ``JOINT_POS`` / ``JOINT_DELTA``: open all grippers -> smooth bounded-velocity return to
        recorded ``home_qpos`` (compatible with ACT, ALOHA 14-DoF bimanual, and ROS2 joint control)
    """

    def __init__(self, config: RecoveryConfig | None = None) -> None:
        self.config = config or RecoveryConfig()
        self.state: FSMState = FSMState.NORMAL
        self.retries_used: int = 0
        self.active_instruction: str = ""
        self.home_ee_pos: np.ndarray | None = None
        self.home_ee_ori: np.ndarray | None = None
        self.home_qpos: np.ndarray | None = None
        self._target_ee_pos: np.ndarray | None = None
        self._active_gripper_cmd: float = self.config.gripper_open_cmd
        self._recovery_actions: deque[list[float]] = deque()
        self._reanchor_remaining: int = 0
        self._failed_recovery_sites: list[tuple[np.ndarray, bool, RecoveryPrimitive]] = []
        self.should_flush_policy: bool = False

    def _resolved_gripper_indices(self) -> set[int]:
        n = self.config.action_dim
        resolved: set[int] = set()
        for idx in self.config.gripper_indices:
            pos = idx if idx >= 0 else n + idx
            if 0 <= pos < n:
                resolved.add(pos)
        return resolved

    def _apply_open_grippers(self, action: list[float]) -> list[float]:
        for g_idx in self._resolved_gripper_indices():
            action[g_idx] = self._active_gripper_cmd
        return action

    def reset(
        self,
        instruction: str,
        home_ee_pos: tuple[float, float, float] | None = None,
        home_ee_ori: tuple[float, float, float] | None = None,
        home_qpos: list[float] | None = None,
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
        self.home_qpos = np.array(home_qpos, dtype=np.float64) if home_qpos else None
        self._target_ee_pos = self.home_ee_pos.copy() if self.home_ee_pos is not None else None
        self._active_gripper_cmd = self.config.gripper_open_cmd
        self._recovery_actions.clear()
        self._reanchor_remaining = 0
        self._failed_recovery_sites.clear()
        self.should_flush_policy = False

    def _clamp_offset(self, offset_xyz: tuple[float, float, float]) -> np.ndarray:
        lim = self.config.max_spatial_offset
        return np.clip(np.asarray(offset_xyz, dtype=np.float64), -lim, lim)

    def _bbox_to_offset(
        self,
        bbox_norm: list[float],
        obs: Observation | None = None,
    ) -> np.ndarray | None:
        """Map overview target bbox/point to bounded tabletop XY offset.

        Uses exact pinhole camera back-projection when ``obs.depth_overview`` and
        ``obs.camera_intrinsics`` (``fx``, ``fy``, ``cx``, ``cy``) are available; falls back
        cleanly to normalized workspace-span proportional visual servoing on RGB-only cameras.
        """
        if len(bbox_norm) == 4:
            ymin, xmin, ymax, xmax = (float(v) for v in bbox_norm)
            cx = 0.5 * (xmin + xmax)
            cy = 0.5 * (ymin + ymax)
        elif len(bbox_norm) == 2:
            cx, cy = float(bbox_norm[0]), float(bbox_norm[1])
            ymin, xmin, ymax, xmax = cy, cx, cy, cx
        else:
            return None
        cx = float(np.clip(cx, 0.0, 1.0))
        cy = float(np.clip(cy, 0.0, 1.0))

        # Exact metric pinhole 3D back-projection when RGB-D + camera intrinsics are present
        if (
            obs is not None
            and obs.depth_overview is not None
            and isinstance(obs.camera_intrinsics, dict)
        ):
            depth = np.asarray(obs.depth_overview, dtype=np.float64)
            if depth.ndim >= 2 and depth.shape[0] > 0 and depth.shape[1] > 0:
                h, w = depth.shape[0], depth.shape[1]
                fx = float(obs.camera_intrinsics.get("fx", 0.0))
                fy = float(obs.camera_intrinsics.get("fy", 0.0))
                px_cx = float(obs.camera_intrinsics.get("cx", w * 0.5))
                px_cy = float(obs.camera_intrinsics.get("cy", h * 0.5))
                if fx > 1e-3 and fy > 1e-3:
                    y0 = int(np.clip(round(ymin * h), 0, h - 1))
                    y1 = int(np.clip(round(ymax * h), y0 + 1, h))
                    x0 = int(np.clip(round(xmin * w), 0, w - 1))
                    x1 = int(np.clip(round(xmax * w), x0 + 1, w))
                    patch = depth[y0:y1, x0:x1]
                    valid = patch[np.isfinite(patch) & (patch > 0.05)]
                    if valid.size > 0:
                        z_c = float(np.median(valid))
                        u = cx * w
                        v = cy * h
                        cam_dx = (u - px_cx) * z_c / fx
                        cam_dy = (v - px_cy) * z_c / fy
                        # Overview camera convention: +u -> -Y lateral, +v -> -X toward base
                        return self._clamp_offset((-cam_dy, -cam_dx, 0.02))

        # Calibrated RGB-only pinhole ray-plane intersection (zero depth sensor required)
        if (
            obs is not None
            and isinstance(obs.camera_intrinsics, dict)
            and isinstance(obs.camera_extrinsics, dict)
        ):
            fx = float(obs.camera_intrinsics.get("fx", 0.0))
            fy = float(obs.camera_intrinsics.get("fy", 0.0))
            if fx > 1e-3 and fy > 1e-3:
                w_img = int(
                    obs.camera_intrinsics.get("width")
                    or (obs.rgb_overview.shape[1] if obs.rgb_overview is not None else 256)
                )
                h_img = int(
                    obs.camera_intrinsics.get("height")
                    or (obs.rgb_overview.shape[0] if obs.rgb_overview is not None else 256)
                )
                px_cx = float(obs.camera_intrinsics.get("cx", w_img * 0.5))
                px_cy = float(obs.camera_intrinsics.get("cy", h_img * 0.5))
                d_cam = np.array(
                    [(cx * w_img - px_cx) / fx, (cy * h_img - px_cy) / fy, 1.0],
                    dtype=np.float64,
                )
                rot_raw = obs.camera_extrinsics.get("R_world_cam")
                trans_raw = obs.camera_extrinsics.get("t_world_cam")
                if rot_raw is not None and trans_raw is not None:
                    rot = np.asarray(rot_raw, dtype=np.float64)
                    origin = np.asarray(trans_raw, dtype=np.float64).ravel()
                    if rot.shape == (3, 3) and origin.size == 3:
                        d_world = rot @ d_cam
                        ref = (
                            self.home_ee_pos
                            if self.home_ee_pos is not None
                            else np.asarray(obs.ee_pos, dtype=np.float64)
                        )
                        plane_z = float(obs.camera_extrinsics.get("table_z", float(ref[2]) - 0.25))
                        if abs(float(d_world[2])) > 1e-5:
                            s = (plane_z - float(origin[2])) / float(d_world[2])
                            if math.isfinite(s) and 0.05 < s < 5.0:
                                p_world = origin + s * d_world
                                cal_lim = max(self.config.max_spatial_offset, 0.28)
                                dx_c = float(np.clip(p_world[0] - ref[0], -cal_lim, cal_lim))
                                dy_c = float(np.clip(p_world[1] - ref[1], -cal_lim, cal_lim))
                                return np.array([dx_c, dy_c, 0.02], dtype=np.float64)

        span_x, span_y = self.config.bbox_workspace_span_xy
        # Overview camera: image +x maps to lateral Y, image +y maps toward robot base (-X)
        dx = (0.5 - cy) * span_x
        dy = (0.5 - cx) * span_y
        return self._clamp_offset((dx, dy, 0.02))

    def _resolve_target_ee_pos(
        self, diagnosis: VLMDiagnosis, obs: Observation
    ) -> np.ndarray | None:
        """Select the spatial re-anchor / pre-grasp waypoint for this recovery attempt."""
        curr = np.asarray(obs.ee_pos, dtype=np.float64)
        base = self.home_ee_pos.copy() if self.home_ee_pos is not None else curr.copy()
        prim = diagnosis.recovery_primitive

        # 1. Long-horizon local stage recovery: lift locally without sweeping across placed items
        if prim == RecoveryPrimitive.RE_PROMPT and diagnosis.completed_subgoals:
            local_target = curr.copy()
            local_target[2] = max(
                float(curr[2] + self.config.pregrasp_hover_clearance),
                float(base[2]),
            )
            if diagnosis.spatial_offset_xyz is not None:
                local_target += self._clamp_offset(diagnosis.spatial_offset_xyz)
            return local_target

        # 2. Grounded visual-servo pre-grasp waypoint (from VLM offset or 2D bbox)
        if prim == RecoveryPrimitive.VISUAL_SERVO_PREGRASP:
            if diagnosis.spatial_offset_xyz is not None:
                offset = self._clamp_offset(diagnosis.spatial_offset_xyz)
            elif diagnosis.target_bbox_norm is not None:
                offset = self._bbox_to_offset(diagnosis.target_bbox_norm, obs=obs)
                if offset is None:
                    offset = np.asarray(
                        _MULTI_ANCHOR_OFFSETS[(self.retries_used - 1) % len(_MULTI_ANCHOR_OFFSETS)],
                        dtype=np.float64,
                    )
            else:
                offset = np.asarray(
                    _MULTI_ANCHOR_OFFSETS[(self.retries_used - 1) % len(_MULTI_ANCHOR_OFFSETS)],
                    dtype=np.float64,
                )
            target = base + offset
            min_z = max(float(base[2]), float(curr[2] + self.config.pregrasp_hover_clearance))
            target[2] = float(
                np.clip(target[2], min_z, float(base[2]) + self.config.max_spatial_offset)
            )
            return target

        # 3. MICRO_OFFSET_RETRY: persistent offset added to re-anchor waypoint (not cancelled!)
        if prim == RecoveryPrimitive.MICRO_OFFSET_RETRY:
            if diagnosis.spatial_offset_xyz is not None:
                offset = self._clamp_offset(diagnosis.spatial_offset_xyz)
            else:
                offset = np.asarray(
                    _MULTI_ANCHOR_OFFSETS[(self.retries_used - 1) % len(_MULTI_ANCHOR_OFFSETS)],
                    dtype=np.float64,
                )
            return base + offset

        # 4. RETREAT_AND_RETRY / RE_PROMPT: exact home on retry #1, multi-anchor offset on retry >=2
        if diagnosis.spatial_offset_xyz is not None:
            return base + self._clamp_offset(diagnosis.spatial_offset_xyz)
        if self.config.enable_multi_anchor_escalation and self.retries_used >= 2:
            offset = np.asarray(
                _MULTI_ANCHOR_OFFSETS[(self.retries_used - 2) % len(_MULTI_ANCHOR_OFFSETS)],
                dtype=np.float64,
            )
            return base + offset
        return self.home_ee_pos.copy() if self.home_ee_pos is not None else None

    def _compute_reanchor_budget(self, obs: Observation) -> int:
        base_steps = self.config.reanchor_steps
        if base_steps <= 0:
            return 0
        if not self.config.adaptive_reanchor:
            return base_steps

        if self.config.control_mode in (ControlMode.JOINT_POS, ControlMode.JOINT_DELTA):
            if self.home_qpos is not None and obs.qpos is not None:
                n = min(len(self.home_qpos), len(obs.qpos))
                max_err = float(np.max(np.abs(self.home_qpos[:n] - np.asarray(obs.qpos[:n]))))
                needed = math.ceil(max_err / max(self.config.joint_step_limit, 1e-4)) + 2
                return min(self.config.max_reanchor_steps, max(base_steps, needed))
            return base_steps

        target = self._target_ee_pos if self._target_ee_pos is not None else self.home_ee_pos
        if target is not None:
            dist = float(np.linalg.norm(target - np.asarray(obs.ee_pos, dtype=np.float64)))
            # Extra steps when arm drifted far (e.g. >25cm toward side basket)
            extra = int(dist / 0.03)
            return min(self.config.max_reanchor_steps, max(base_steps, extra + 4))
        return base_steps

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
            truly_unrecoverable = (
                not self.config.guard_premature_abort
                or diagnosis.failure_type == FailureType.UNRECOVERABLE
                or self.retries_used >= self.config.max_retries_per_episode
            )
            if truly_unrecoverable:
                self._recovery_actions.clear()
                self._reanchor_remaining = 0
                self.state = FSMState.ABORTED_SAFE
                return self.state
            # Downgrade premature ABORT_SAFE on recoverable collisions while retries remain
            diagnosis = diagnosis.model_copy(
                update={"recovery_primitive": RecoveryPrimitive.MICRO_OFFSET_RETRY}
            )

        if self.retries_used >= self.config.max_retries_per_episode:
            self._recovery_actions.clear()
            self._reanchor_remaining = 0
            self.state = FSMState.ABORTED_SAFE
            return self.state

        self.retries_used += 1
        self.should_flush_policy = self.config.flush_action_chunk_on_recovery

        curr = np.asarray(obs.ee_pos, dtype=np.float64)
        holding_object = 0.08 < obs.gripper_width < 0.80

        # Anti-repeat escalation: break repeated same-site holding rim stalls and cabinet jams
        # Use planar XY radius (matching plate/basket rim diameter) + bounded Z tolerance so an
        # earlier vertical unstick lift never masks a repeat rim collision on the next attempt.
        xy_rad = max(self.config.repeat_site_xy_radius, self.config.repeat_site_radius)
        same_site_holding_repeats = sum(
            1
            for pos, held, _ in self._failed_recovery_sites
            if held
            and float(np.linalg.norm(curr[:2] - pos[:2])) <= xy_rad
            and abs(float(curr[2] - pos[2])) <= self.config.repeat_site_z_tolerance
        )
        same_site_empty_collision_repeats = sum(
            1
            for pos, held, prev_prim in self._failed_recovery_sites
            if (not held)
            and prev_prim
            in (RecoveryPrimitive.MICRO_OFFSET_RETRY, RecoveryPrimitive.VISUAL_SERVO_PREGRASP)
            and float(np.linalg.norm(curr - pos)) <= max(0.085, self.config.repeat_site_radius)
        )

        escalated_backoff = False
        if self.config.enable_anti_repeat_escalation:
            if (
                holding_object
                and same_site_holding_repeats >= 1
                and diagnosis.failure_type == FailureType.COLLISION_STUCK
                and diagnosis.recovery_primitive != RecoveryPrimitive.PLACE_AND_RELEASE
            ):
                cause_lower = (diagnosis.root_cause or "").lower()
                near_goal_placement = (
                    any(kw in cause_lower for kw in _PLACEMENT_KEYWORDS)
                    or bool(diagnosis.sub_goal_prompt)
                    or same_site_holding_repeats >= 2
                )
                if near_goal_placement:
                    diagnosis = diagnosis.model_copy(
                        update={
                            "recovery_primitive": RecoveryPrimitive.PLACE_AND_RELEASE,
                            "preserve_grasp": False,
                        }
                    )
            elif (
                not holding_object
                and same_site_empty_collision_repeats >= 1
                and diagnosis.failure_type == FailureType.COLLISION_STUCK
                and diagnosis.recovery_primitive
                in (RecoveryPrimitive.MICRO_OFFSET_RETRY, RecoveryPrimitive.VISUAL_SERVO_PREGRASP)
            ):
                diagnosis = diagnosis.model_copy(
                    update={"recovery_primitive": RecoveryPrimitive.RETREAT_AND_RETRY}
                )
                escalated_backoff = True

        # Downgrade PLACE_AND_RELEASE if gripper is empty, or on first attempt at a new site
        # (try preserve_grasp lift first so we never drop an item prematurely outside the goal!)
        if diagnosis.recovery_primitive == RecoveryPrimitive.PLACE_AND_RELEASE:
            if not holding_object:
                diagnosis = diagnosis.model_copy(
                    update={"recovery_primitive": RecoveryPrimitive.RETREAT_AND_RETRY}
                )
            elif self.config.guard_first_attempt_release and same_site_holding_repeats == 0:
                diagnosis = diagnosis.model_copy(
                    update={
                        "recovery_primitive": RecoveryPrimitive.MICRO_OFFSET_RETRY,
                        "preserve_grasp": True,
                        "spatial_offset_xyz": diagnosis.spatial_offset_xyz or (0.0, 0.0, 0.08),
                    }
                )
        elif (
            self.config.guard_first_attempt_drop
            and diagnosis.recovery_primitive == RecoveryPrimitive.RETREAT_AND_RETRY
            and diagnosis.failure_type == FailureType.COLLISION_STUCK
            and 0.14 <= obs.gripper_width <= 0.75
            and same_site_holding_repeats == 0
        ):
            # Hardware-grounded anti-drop guard: when gripper fingers physically hold an object
            # on the first collision stall at a site, try grasp-preserving lift before dropping.
            diagnosis = diagnosis.model_copy(
                update={
                    "recovery_primitive": RecoveryPrimitive.MICRO_OFFSET_RETRY,
                    "preserve_grasp": True,
                    "spatial_offset_xyz": diagnosis.spatial_offset_xyz or (0.0, 0.0, 0.08),
                }
            )

        self._failed_recovery_sites.append(
            (curr.copy(), holding_object, diagnosis.recovery_primitive)
        )

        # Grasp-preserving local unstick / pre-place transport when holding an object
        preserve_grasp = bool(
            diagnosis.preserve_grasp
            and holding_object
            and diagnosis.recovery_primitive != RecoveryPrimitive.PLACE_AND_RELEASE
            and self.retries_used <= 2
            and diagnosis.failure_type == FailureType.COLLISION_STUCK
        )
        self._active_gripper_cmd = (
            self.config.gripper_close_cmd if preserve_grasp else self.config.gripper_open_cmd
        )

        # Guard: only switch to a standalone sub_goal_prompt (never a pronoun-dependent fragment
        # like "place it on the plate" that fails after open-gripper retreat releases held items!)
        has_subgoal_trigger = (
            bool(diagnosis.completed_subgoals)
            or self.retries_used >= 2
            or diagnosis.recovery_primitive == RecoveryPrimitive.PLACE_AND_RELEASE
        )
        valid_subgoal = (
            self.config.enable_subgoal_prompt_override
            and has_subgoal_trigger
            and bool(diagnosis.sub_goal_prompt)
            and not any(
                diagnosis.sub_goal_prompt.strip().lower().startswith(p)
                for p in ("place it ", "put it ", "drop it ", "move it ", "set it ")
            )
        )
        if valid_subgoal and diagnosis.sub_goal_prompt:
            self.active_instruction = diagnosis.sub_goal_prompt
        elif diagnosis.refined_prompt:
            self.active_instruction = diagnosis.refined_prompt

        self._recovery_actions.clear()
        self._reanchor_remaining = 0
        if diagnosis.recovery_primitive not in (
            RecoveryPrimitive.RETREAT_AND_RETRY,
            RecoveryPrimitive.RE_PROMPT,
            RecoveryPrimitive.MICRO_OFFSET_RETRY,
            RecoveryPrimitive.VISUAL_SERVO_PREGRASP,
            RecoveryPrimitive.PLACE_AND_RELEASE,
        ):
            self.state = FSMState.NORMAL
            return self.state

        mode = self.config.control_mode

        # Guided PLACE_AND_RELEASE: gentle seat -> open-gripper release -> clear vertical lift
        if diagnosis.recovery_primitive == RecoveryPrimitive.PLACE_AND_RELEASE:
            self._active_gripper_cmd = self.config.gripper_open_cmd
            if mode == ControlMode.DELTA_EEF_OSC:
                scale = self.config.retreat_action_scale
                dz_lift = min(
                    scale,
                    max(scale * 0.75, self.config.retreat_height_delta / self.config.retreat_steps),
                )
                for _ in range(2):
                    seat = [0.0] * self.config.action_dim
                    if self.config.action_dim >= 3:
                        seat[2] = -min(scale * 0.5, 0.025)
                    for g_idx in self._resolved_gripper_indices():
                        seat[g_idx] = self.config.gripper_close_cmd
                    self._recovery_actions.append(seat)
                for _ in range(4):
                    rel = [0.0] * self.config.action_dim
                    self._recovery_actions.append(self._apply_open_grippers(rel))
                for _ in range(max(4, self.config.retreat_steps)):
                    lift = [0.0] * self.config.action_dim
                    if self.config.action_dim >= 3:
                        lift[2] = dz_lift
                    self._recovery_actions.append(self._apply_open_grippers(lift))
                self._target_ee_pos = (
                    self.home_ee_pos.copy() if self.home_ee_pos is not None else None
                )
                if self._target_ee_pos is not None:
                    self._reanchor_remaining = min(14, self._compute_reanchor_budget(obs))
                self.state = FSMState.RECOVERING
                return self.state

        if preserve_grasp:
            base = self.home_ee_pos.copy() if self.home_ee_pos is not None else curr.copy()
            if diagnosis.target_bbox_norm is not None:
                bbox_off = self._bbox_to_offset(diagnosis.target_bbox_norm, obs=obs)
                local_target = base + (
                    bbox_off if bbox_off is not None else np.array([0.0, 0.0, 0.08])
                )
                local_target[2] = max(
                    float(local_target[2]),
                    float(curr[2] + self.config.pregrasp_hover_clearance),
                    float(base[2] + 0.03),
                )
            elif same_site_holding_repeats >= 1:
                arc = _LATERAL_UNSTICK_ARCS[
                    (same_site_holding_repeats - 1) % len(_LATERAL_UNSTICK_ARCS)
                ]
                local_target = curr + np.asarray(arc, dtype=np.float64)
            else:
                local_off = (
                    self._clamp_offset(diagnosis.spatial_offset_xyz)
                    if diagnosis.spatial_offset_xyz is not None
                    else np.array([0.0, 0.0, 0.08], dtype=np.float64)
                )
                local_target = curr + local_off
                local_target[2] = max(float(local_target[2]), float(curr[2] + 0.08))
            self._target_ee_pos = local_target
        else:
            self._target_ee_pos = self._resolve_target_ee_pos(diagnosis, obs)

        if mode in (ControlMode.JOINT_POS, ControlMode.JOINT_DELTA):
            # Stage 1: brief open-gripper dwell before interpolating back to home_qpos
            for _ in range(min(2, self.config.retreat_steps)):
                if mode == ControlMode.JOINT_POS and obs.qpos is not None:
                    base_act = [float(x) for x in obs.qpos[: self.config.action_dim]]
                    if len(base_act) < self.config.action_dim:
                        base_act.extend([0.0] * (self.config.action_dim - len(base_act)))
                else:
                    base_act = [0.0] * self.config.action_dim
                self._recovery_actions.append(self._apply_open_grippers(base_act))
            if self.home_qpos is not None:
                self._reanchor_remaining = self._compute_reanchor_budget(obs)
            self.state = FSMState.RECOVERING
            return self.state

        if mode == ControlMode.ABS_EEF_POSE:
            curr_ori = np.asarray(obs.ee_ori or (0.0, 0.0, 0.0), dtype=np.float64)
            for i in range(1, self.config.retreat_steps + 1):
                frac = i / float(self.config.retreat_steps)
                target_z = float(curr[2] + self.config.retreat_height_delta * frac)
                act = [0.0] * self.config.action_dim
                act[0], act[1], act[2] = float(curr[0]), float(curr[1]), target_z
                if self.config.action_dim >= 7:
                    act[3], act[4], act[5] = (
                        float(curr_ori[0]),
                        float(curr_ori[1]),
                        float(curr_ori[2]),
                    )
                self._recovery_actions.append(self._apply_open_grippers(act))
            if self._target_ee_pos is not None:
                self._reanchor_remaining = self._compute_reanchor_budget(obs)
            self.state = FSMState.RECOVERING
            return self.state

        # Default: DELTA_EEF_OSC
        scale = self.config.retreat_action_scale
        dz_cmd = min(
            scale,
            max(scale * 0.75, self.config.retreat_height_delta / self.config.retreat_steps),
        )
        if escalated_backoff and self.config.action_dim >= 3:
            # Pull horizontally clear of cabinet/drawer faces before vertical lift & SO(3) reset
            for _ in range(3):
                backoff = [0.0] * self.config.action_dim
                backoff[0] = -scale * 0.85
                backoff[2] = dz_cmd * 0.5
                self._recovery_actions.append(self._apply_open_grippers(backoff))
        n_lift = (
            min(4, self.config.retreat_steps)
            if (
                preserve_grasp
                or diagnosis.recovery_primitive == RecoveryPrimitive.VISUAL_SERVO_PREGRASP
            )
            else self.config.retreat_steps
        )
        for _ in range(n_lift):
            step_action = [0.0] * self.config.action_dim
            if self.config.action_dim >= 3:
                step_action[2] = dz_cmd
            self._recovery_actions.append(self._apply_open_grippers(step_action))
        if self._target_ee_pos is not None:
            budget = self._compute_reanchor_budget(obs)
            self._reanchor_remaining = (
                min(12, budget)
                if (preserve_grasp and diagnosis.target_bbox_norm is None)
                else budget
            )
        self.state = FSMState.RECOVERING
        return self.state

    def pop_recovery_action(self, obs: Observation | None = None) -> list[float] | None:
        """Return next recovery action (retreat -> control-space home re-anchor -> NORMAL)."""
        if self.state != FSMState.RECOVERING:
            return None

        if self._recovery_actions:
            action = self._recovery_actions.popleft()
            has_reanchor = (
                self._reanchor_remaining > 0
                and obs is not None
                and (
                    self.home_qpos is not None
                    if self.config.control_mode in (ControlMode.JOINT_POS, ControlMode.JOINT_DELTA)
                    else (self._target_ee_pos is not None or self.home_ee_pos is not None)
                )
            )
            if not self._recovery_actions and not has_reanchor:
                self.state = FSMState.NORMAL
            return action

        if self._reanchor_remaining <= 0 or obs is None:
            self.state = FSMState.NORMAL
            return None

        mode = self.config.control_mode
        if mode in (ControlMode.JOINT_POS, ControlMode.JOINT_DELTA):
            return self._pop_joint_reanchor(obs)
        if mode == ControlMode.ABS_EEF_POSE:
            return self._pop_abs_eef_reanchor(obs)
        return self._pop_delta_osc_reanchor(obs)

    def _pop_joint_reanchor(self, obs: Observation) -> list[float] | None:
        if self.home_qpos is None or obs.qpos is None:
            self._reanchor_remaining = 0
            self.state = FSMState.NORMAL
            return None

        n = min(self.config.action_dim, len(self.home_qpos), len(obs.qpos))
        curr_q = np.asarray(obs.qpos[:n], dtype=np.float64)
        home_q = self.home_qpos[:n]
        err = home_q - curr_q
        gripper_idxs = self._resolved_gripper_indices()
        arm_mask = np.array([i not in gripper_idxs for i in range(n)], dtype=bool)
        max_arm_err = float(np.max(np.abs(err[arm_mask]))) if np.any(arm_mask) else 0.0

        self._reanchor_remaining -= 1
        step_delta = np.clip(err, -self.config.joint_step_limit, self.config.joint_step_limit)
        action = [0.0] * self.config.action_dim
        if self.config.control_mode == ControlMode.JOINT_POS:
            next_q = curr_q + step_delta
            for i in range(n):
                action[i] = float(next_q[i])
        else:
            for i in range(n):
                action[i] = float(step_delta[i])
        self._apply_open_grippers(action)

        if max_arm_err <= self.config.joint_tolerance or self._reanchor_remaining <= 0:
            self._reanchor_remaining = 0
            self.state = FSMState.NORMAL
        return action

    def _pop_abs_eef_reanchor(self, obs: Observation) -> list[float] | None:
        target_ee = self._target_ee_pos if self._target_ee_pos is not None else self.home_ee_pos
        if target_ee is None:
            self._reanchor_remaining = 0
            self.state = FSMState.NORMAL
            return None

        curr = np.asarray(obs.ee_pos, dtype=np.float64)
        err = target_ee - curr
        dist = float(np.linalg.norm(err))
        self._reanchor_remaining -= 1

        step_xyz = np.clip(err, -self.config.retreat_action_scale, self.config.retreat_action_scale)
        target = curr + step_xyz
        action = [0.0] * self.config.action_dim
        action[0], action[1], action[2] = float(target[0]), float(target[1]), float(target[2])
        if self.config.action_dim >= 7 and self.home_ee_ori is not None:
            action[3] = float(self.home_ee_ori[0])
            action[4] = float(self.home_ee_ori[1])
            action[5] = float(self.home_ee_ori[2])
        self._apply_open_grippers(action)

        if dist <= self.config.reanchor_tolerance or self._reanchor_remaining <= 0:
            self._reanchor_remaining = 0
            self.state = FSMState.NORMAL
        return action

    def _pop_delta_osc_reanchor(self, obs: Observation) -> list[float] | None:
        target_ee = self._target_ee_pos if self._target_ee_pos is not None else self.home_ee_pos
        if target_ee is None:
            self._reanchor_remaining = 0
            self.state = FSMState.NORMAL
            return None

        curr = np.array(obs.ee_pos, dtype=np.float64)
        err = target_ee - curr
        dist = float(np.linalg.norm(err))
        self._reanchor_remaining -= 1
        if dist <= self.config.reanchor_tolerance:
            self._reanchor_remaining = 0
            self.state = FSMState.NORMAL
            hold = [0.0] * self.config.action_dim
            return self._apply_open_grippers(hold)

        scale = self.config.retreat_action_scale
        cmd_xyz = np.clip(err * self.config.reanchor_p_gain, -scale, scale)
        action = [0.0] * self.config.action_dim
        action[0] = float(cmd_xyz[0])
        action[1] = float(cmd_xyz[1])
        action[2] = float(cmd_xyz[2])

        # Exact SO(3) 6-DoF orientation re-anchoring on >=7-DoF arms
        curr_ori_arr: np.ndarray | None = None
        if obs.ee_ori is not None:
            curr_ori_arr = np.asarray(obs.ee_ori, dtype=np.float64)
        else:
            raw_state = obs.metadata.get("state")
            if isinstance(raw_state, list) and len(raw_state) >= 6:
                curr_ori_arr = np.array(raw_state[3:6], dtype=np.float64)

        if (
            self.config.action_dim >= 7
            and self.home_ee_ori is not None
            and curr_ori_arr is not None
        ):
            ori_err = so3_rotation_error(self.home_ee_ori, curr_ori_arr)
            cmd_ori = np.clip(
                ori_err * self.config.ori_p_gain,
                -self.config.ori_action_clip,
                self.config.ori_action_clip,
            )
            action[3] = float(cmd_ori[0])
            action[4] = float(cmd_ori[1])
            action[5] = float(cmd_ori[2])

        self._apply_open_grippers(action)
        if self._reanchor_remaining <= 0:
            self.state = FSMState.NORMAL
        return action

    def consume_flush_flag(self) -> bool:
        flag = self.should_flush_policy
        self.should_flush_policy = False
        return flag
