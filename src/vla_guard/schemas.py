"""Strongly typed Pydantic data contracts shared across VLA-Guard modules."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, model_validator


class ControlMode(str, Enum):
    """Low-level robot action representation used by sandbox envs and recovery controllers."""

    DELTA_EEF_OSC = "delta_eef_osc"
    ABS_EEF_POSE = "abs_eef_pose"
    JOINT_POS = "joint_pos"
    JOINT_DELTA = "joint_delta"


class WatchdogTrigger(str, Enum):
    """Fast-path kinematic, tracking, perception, or timing anomalies detected at control rate."""

    STAGNATION = "STAGNATION"
    OSCILLATION = "OSCILLATION"
    GRIPPER_SLIP = "GRIPPER_SLIP"
    ACTION_MISMATCH = "ACTION_MISMATCH"
    PERCEPTION_FAULT = "PERCEPTION_FAULT"
    TIMEOUT = "TIMEOUT"


class FailureType(str, Enum):
    """Structured failure taxonomy emitted by passive analysis or slow-path VLM reasoning."""

    NONE = "NONE"
    GRASP_MISS = "GRASP_MISS"
    SLIP_DROP = "SLIP_DROP"
    COLLISION_STUCK = "COLLISION_STUCK"
    OSCILLATION_LOOP = "OSCILLATION_LOOP"
    WRONG_OBJECT = "WRONG_OBJECT"
    INCOMPLETE_TIMEOUT = "INCOMPLETE_TIMEOUT"
    UNRECOVERABLE = "UNRECOVERABLE"


class RecoveryPrimitive(str, Enum):
    """Executable closed-loop recovery actions supported by RecoveryFSM."""

    CONTINUE = "CONTINUE"
    RETREAT_AND_RETRY = "RETREAT_AND_RETRY"
    RE_PROMPT = "RE_PROMPT"
    MICRO_OFFSET_RETRY = "MICRO_OFFSET_RETRY"
    VISUAL_SERVO_PREGRASP = "VISUAL_SERVO_PREGRASP"
    PLACE_AND_RELEASE = "PLACE_AND_RELEASE"
    ABORT_SAFE = "ABORT_SAFE"


class FSMState(str, Enum):
    """Runtime states for the closed-loop recovery controller."""

    NORMAL = "NORMAL"
    DIAGNOSING = "DIAGNOSING"
    RECOVERING = "RECOVERING"
    ABORTED_SAFE = "ABORTED_SAFE"


class RobotSpec(BaseModel):
    """Hardware / simulator embodiment contract exposed by every sandbox environment.

    Decouples policy adapters, perturbation pipelines, kinematic watchdogs, and recovery
    controllers from hardcoded single-arm Franka / LIBERO assumptions.
    """

    name: str = "generic_arm"
    control_mode: ControlMode = ControlMode.DELTA_EEF_OSC
    control_hz: float = Field(default=20.0, gt=0.0)
    action_dim: int = Field(default=4, ge=1, le=32)
    arm_count: int = Field(default=1, ge=1, le=2)
    gripper_indices: list[int] = Field(default_factory=lambda: [-1])
    gripper_open_val: float = 1.0
    gripper_close_val: float = 0.0
    retreat_action_scale: float = Field(default=0.04, gt=0.0)
    reanchor_p_gain: float = Field(default=1.0, gt=0.0)
    ori_p_gain: float = Field(default=2.5, gt=0.0)
    ori_action_clip: float = Field(default=0.5, gt=0.0)
    camera_names: list[str] = Field(default_factory=lambda: ["overview", "wrist"])
    supports_object_shift: bool = False
    supports_gripper_slip: bool = False

    def resolved_gripper_indices(self, dim: int | None = None) -> set[int]:
        """Resolve possibly negative gripper indices into canonical non-negative indices."""
        n = dim if dim is not None else self.action_dim
        resolved: set[int] = set()
        for idx in self.gripper_indices:
            pos = idx if idx >= 0 else n + idx
            if 0 <= pos < n:
                resolved.add(pos)
        return resolved


class Observation(BaseModel):
    """Unified multi-camera, multi-embodiment observation shared across sandbox, policy & guard."""

    step: int = Field(ge=0)
    instruction: str
    ee_pos: tuple[float, float, float]
    gripper_width: float = Field(ge=0.0, le=1.0)
    rgb_overview: Any = None
    rgb_wrist: Any = None
    images: dict[str, Any] = Field(default_factory=dict)
    depth_overview: Any = None
    camera_intrinsics: dict[str, float] | None = None
    camera_extrinsics: dict[str, Any] | None = None
    ee_ori: tuple[float, float, float] | None = None
    qpos: list[float] | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _sync_cameras_and_pose(self) -> Observation:
        merged = dict(self.images)
        if self.rgb_overview is not None and "overview" not in merged:
            merged["overview"] = self.rgb_overview
        if self.rgb_wrist is not None and "wrist" not in merged:
            merged["wrist"] = self.rgb_wrist

        if self.rgb_overview is None and "overview" in merged:
            self.rgb_overview = merged["overview"]
        elif self.rgb_overview is None and merged:
            first_key = next(iter(merged))
            self.rgb_overview = merged[first_key]

        if self.rgb_wrist is None and "wrist" in merged:
            self.rgb_wrist = merged["wrist"]
        self.images = merged

        if self.ee_ori is None:
            raw_state = self.metadata.get("state")
            if isinstance(raw_state, list) and len(raw_state) >= 6:
                self.ee_ori = (
                    float(raw_state[3]),
                    float(raw_state[4]),
                    float(raw_state[5]),
                )
        return self

    def all_images(self) -> dict[str, Any]:
        """Return all non-None camera frames keyed by camera name."""
        cams: dict[str, Any] = {k: v for k, v in self.images.items() if v is not None}
        if self.rgb_overview is not None and "overview" not in cams:
            cams["overview"] = self.rgb_overview
        if self.rgb_wrist is not None and "wrist" not in cams:
            cams["wrist"] = self.rgb_wrist
        return cams


class ActionChunk(BaseModel):
    """Action chunk predicted by a VLA or imitation learning policy."""

    actions: list[list[float]]
    latency_ms: float = Field(default=0.0, ge=0.0)
    model_name: str = "unknown"


class EnvSpec(BaseModel):
    """Declarative environment specification for Env Registry instantiation."""

    backend: str = "mock"
    suite: str = ""
    camera_resolution: int = 256
    max_steps: int = 120
    kwargs: dict[str, Any] = Field(default_factory=dict)


class PolicySpec(BaseModel):
    """Declarative policy specification for Policy Registry instantiation."""

    policy_type: str = "mock"
    model_id: str = ""
    device: str = "cuda"
    dtype: str = "bfloat16"
    policy_url: str | None = None
    kwargs: dict[str, Any] = Field(default_factory=dict)


class VLMReasonerConfig(BaseModel):
    """Declarative slow-path VLM reasoner configuration."""

    provider: str = "mock_vlm"
    model: str | None = None
    base_url: str | None = None
    timeout_seconds: float = Field(default=30.0, gt=0.0)
    min_confidence: float = Field(default=0.55, ge=0.0, le=1.0)
    stream: bool | None = None
    prompt_context: str = ""
    load_in_4bit: bool = False
    extra_body: dict[str, Any] = Field(default_factory=dict)


class VisualPerturbationConfig(BaseModel):
    enabled: bool = False
    brightness_delta: float = Field(default=0.0, ge=-0.95, le=0.8)
    color_jitter_rgb: tuple[float, float, float] = (0.0, 0.0, 0.0)
    gaussian_noise_std: float = Field(default=0.0, ge=0.0, le=64.0)
    gaussian_blur_radius: float = Field(default=0.0, ge=0.0, le=5.0)
    occlusion_prob: float = Field(default=0.0, ge=0.0, le=1.0)
    occlusion_patch_ratio: float = Field(default=0.15, ge=0.05, le=0.95)
    active_until_step: int | None = Field(default=None, ge=1)
    target_cameras: list[str] | None = None


class ControlPerturbationConfig(BaseModel):
    enabled: bool = False
    action_delay_steps: int = Field(default=0, ge=0, le=10)
    action_noise_std: float = Field(default=0.0, ge=0.0, le=0.5)
    frame_drop_prob: float = Field(default=0.0, ge=0.0, le=0.8)
    active_until_step: int | None = Field(default=None, ge=1)


class PhysicalPerturbationConfig(BaseModel):
    enabled: bool = False
    trigger_step: int = Field(default=25, ge=1)
    object_shift_xyz: tuple[float, float, float] = (0.05, -0.04, 0.0)
    gripper_slip_prob: float = Field(default=0.0, ge=0.0, le=1.0)


class PromptPerturbationConfig(BaseModel):
    enabled: bool = False
    paraphrase_style: str = "noisy_colloquial"
    domain: str = "generic"
    custom_prefixes: list[str] = Field(default_factory=list)
    custom_distractors: list[str] = Field(default_factory=list)


class PerturbationConfig(BaseModel):
    enabled: bool = False
    visual: VisualPerturbationConfig = Field(default_factory=VisualPerturbationConfig)
    control: ControlPerturbationConfig = Field(default_factory=ControlPerturbationConfig)
    physical: PhysicalPerturbationConfig = Field(default_factory=PhysicalPerturbationConfig)
    prompt: PromptPerturbationConfig = Field(default_factory=PromptPerturbationConfig)


class WatchdogAlert(BaseModel):
    step: int
    trigger: WatchdogTrigger
    score: float
    details: str


class VLMDiagnosis(BaseModel):
    failure_detected: bool
    failure_type: FailureType
    root_cause: str
    recovery_primitive: RecoveryPrimitive
    refined_prompt: str | None = None
    spatial_offset_xyz: tuple[float, float, float] | None = None
    target_bbox_norm: list[float] | None = None
    sub_goal_prompt: str | None = None
    completed_subgoals: list[str] = Field(default_factory=list)
    preserve_grasp: bool = False
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    latency_ms: float = Field(default=0.0, ge=0.0)


class RecoveryAttemptRecord(BaseModel):
    """One past recovery attempt stored in per-episode episodic memory for the slow-path VLM."""

    attempt: int
    step: int
    trigger: str
    ee_pos: tuple[float, float, float]
    primitive: str
    prompt_used: str
    spatial_offset_xyz: tuple[float, float, float] | None = None
    root_cause: str = ""


class EpisodeSummary(BaseModel):
    episode_id: int
    task: str
    mode: str
    success: bool
    aborted_safe: bool = False
    steps: int
    watchdog_alerts: int = 0
    vlm_calls: int = 0
    grounding_calls: int = 0
    mid_episode_vlm_calls: int = 0
    perception_hold_steps: int = 0
    recoveries_attempted: int = 0
    recovered_after_failure: bool = False
    failure_types: list[FailureType] = Field(default_factory=list)
    passive_failure_mode: FailureType = FailureType.NONE
    first_anomaly_step: int | None = None
    perturbation_events: list[str] = Field(default_factory=list)
    mean_policy_latency_ms: float = 0.0
    total_vlm_latency_ms: float = 0.0
    env_backend: str = ""
    suite: str = ""
    policy_name: str = ""
    vlm_model: str = ""
    seed: int | None = None


class StressConditionSpec(BaseModel):
    """Named perturbation condition inside a multi-condition OOD stress-test matrix."""

    name: str
    description: str = ""
    guard_mode: str = "disabled"
    perturbation: PerturbationConfig = Field(default_factory=PerturbationConfig)


class ModeMetrics(BaseModel):
    mode: str
    num_episodes: int
    success_rate: float
    safe_abort_rate: float
    recovery_success_rate: float
    avg_steps: float
    avg_watchdog_alerts: float
    avg_vlm_calls: float
    mean_policy_latency_ms: float
    failure_taxonomy: dict[str, int] = Field(default_factory=dict)


class RunManifest(BaseModel):
    """Self-describing experiment metadata written to `run_manifest.json` for every run."""

    experiment_name: str
    env_backend: str = "mock"
    suite: str = ""
    policy_type: str = "mock"
    model_id: str = ""
    vlm_provider: str = "mock_vlm"
    vlm_model: str = ""
    control_mode: str = ControlMode.DELTA_EEF_OSC.value
    action_dim: int = 4
    arm_count: int = 1
    hardware: str = ""
    is_simulated_3d: bool = False
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )
    extra: dict[str, Any] = Field(default_factory=dict)
