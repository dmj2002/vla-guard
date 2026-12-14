"""Fast-slow hierarchical guard: PerceptionGate, Watchdog, Recovery FSM, PromptGuard, VLM."""

from vla_guard.guard.perception_gate import (
    PerceptionGate,
    PerceptionGateConfig,
    PerceptionStatus,
)
from vla_guard.guard.prompt_guard import (
    needs_instruction_grounding,
    sanitize_noisy_instruction,
    verify_and_project_refined_prompt,
)
from vla_guard.guard.recovery_fsm import RecoveryConfig, RecoveryFSM, so3_rotation_error
from vla_guard.guard.registry import build_reasoner, list_reasoners, register_reasoner
from vla_guard.guard.vlm_reasoner import (
    BaseVLMReasoner,
    LocalHFVLMReasoner,
    OpenAICompatibleVLMReasoner,
    RuleBasedMockReasoner,
    build_keyframe_grid,
)
from vla_guard.guard.watchdog import KinematicWatchdog, WatchdogConfig

__all__ = [
    "BaseVLMReasoner",
    "KinematicWatchdog",
    "LocalHFVLMReasoner",
    "OpenAICompatibleVLMReasoner",
    "PerceptionGate",
    "PerceptionGateConfig",
    "PerceptionStatus",
    "RecoveryConfig",
    "RecoveryFSM",
    "RuleBasedMockReasoner",
    "WatchdogConfig",
    "build_keyframe_grid",
    "build_reasoner",
    "list_reasoners",
    "needs_instruction_grounding",
    "register_reasoner",
    "sanitize_noisy_instruction",
    "so3_rotation_error",
    "verify_and_project_refined_prompt",
]
