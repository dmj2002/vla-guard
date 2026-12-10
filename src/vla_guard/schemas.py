"""Strongly typed Pydantic data contracts shared across VLA-Guard modules."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class WatchdogTrigger(str, Enum):
    """Fast-path kinematic or timing anomalies detected at control rate."""

    STAGNATION = "STAGNATION"
    OSCILLATION = "OSCILLATION"
    GRIPPER_SLIP = "GRIPPER_SLIP"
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
    ABORT_SAFE = "ABORT_SAFE"


class FSMState(str, Enum):
    """Runtime states for the closed-loop recovery controller."""

    NORMAL = "NORMAL"
    DIAGNOSING = "DIAGNOSING"
    RECOVERING = "RECOVERING"
    ABORTED_SAFE = "ABORTED_SAFE"


class Observation(BaseModel):
    """Unified robot observation passed between sandbox, policy, and guard."""

    step: int = Field(ge=0)
    instruction: str
    ee_pos: tuple[float, float, float]
    gripper_width: float = Field(ge=0.0, le=1.0)
    rgb_overview: Any = None
    rgb_wrist: Any = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class ActionChunk(BaseModel):
    """Action chunk predicted by a VLA or imitation learning policy."""

    actions: list[list[float]]
    latency_ms: float = Field(default=0.0, ge=0.0)
    model_name: str = "unknown"


class VisualPerturbationConfig(BaseModel):
    enabled: bool = False
    brightness_delta: float = Field(default=0.0, ge=-0.95, le=0.8)
    color_jitter_rgb: tuple[float, float, float] = (0.0, 0.0, 0.0)
    gaussian_noise_std: float = Field(default=0.0, ge=0.0, le=64.0)
    gaussian_blur_radius: float = Field(default=0.0, ge=0.0, le=5.0)
    occlusion_prob: float = Field(default=0.0, ge=0.0, le=1.0)
    occlusion_patch_ratio: float = Field(default=0.15, ge=0.05, le=0.95)
    active_until_step: int | None = Field(default=None, ge=1)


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
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    latency_ms: float = Field(default=0.0, ge=0.0)


class EpisodeSummary(BaseModel):
    episode_id: int
    task: str
    mode: str
    success: bool
    aborted_safe: bool = False
    steps: int
    watchdog_alerts: int = 0
    vlm_calls: int = 0
    recoveries_attempted: int = 0
    recovered_after_failure: bool = False
    failure_types: list[FailureType] = Field(default_factory=list)
    passive_failure_mode: FailureType = FailureType.NONE
    first_anomaly_step: int | None = None
    perturbation_events: list[str] = Field(default_factory=list)
    mean_policy_latency_ms: float = 0.0
    total_vlm_latency_ms: float = 0.0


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
