"""Closed-loop recovery state machine translating VLM diagnoses into executable primitives."""

from __future__ import annotations

from collections import deque

from pydantic import BaseModel, Field

from vla_guard.schemas import FSMState, Observation, RecoveryPrimitive, VLMDiagnosis


class RecoveryConfig(BaseModel):
    max_retries_per_episode: int = Field(default=3, ge=1, le=10)
    retreat_height_delta: float = Field(default=0.12, gt=0.0)
    retreat_steps: int = Field(default=6, ge=1)
    flush_action_chunk_on_recovery: bool = True
    abort_on_unrecoverable: bool = True
    min_confidence: float = Field(default=0.55, ge=0.0, le=1.0)
    action_dim: int = Field(default=4, ge=4, le=14)
    gripper_open_cmd: float = Field(default=1.0, ge=-1.0, le=1.0)


class RecoveryFSM:
    """Executes safe open-gripper retreat, prompt refinement, chunk flushing, and safe aborts."""

    def __init__(self, config: RecoveryConfig | None = None) -> None:
        self.config = config or RecoveryConfig()
        self.state: FSMState = FSMState.NORMAL
        self.retries_used: int = 0
        self.active_instruction: str = ""
        self._recovery_actions: deque[list[float]] = deque()
        self.should_flush_policy: bool = False

    def reset(self, instruction: str) -> None:
        self.state = FSMState.NORMAL
        self.retries_used = 0
        self.active_instruction = instruction
        self._recovery_actions.clear()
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
            self.state = FSMState.ABORTED_SAFE
            return self.state

        if self.retries_used >= self.config.max_retries_per_episode:
            self._recovery_actions.clear()
            self.state = FSMState.ABORTED_SAFE
            return self.state

        self.retries_used += 1
        self.should_flush_policy = self.config.flush_action_chunk_on_recovery
        if diagnosis.refined_prompt:
            self.active_instruction = diagnosis.refined_prompt

        self._recovery_actions.clear()
        if diagnosis.recovery_primitive in (
            RecoveryPrimitive.RETREAT_AND_RETRY,
            RecoveryPrimitive.RE_PROMPT,
            RecoveryPrimitive.MICRO_OFFSET_RETRY,
        ):
            dz_per_step = min(0.04, self.config.retreat_height_delta / self.config.retreat_steps)
            for _ in range(self.config.retreat_steps):
                # Open gripper and lift end-effector along +Z to clear obstacles safely
                step_action = [0.0] * self.config.action_dim
                step_action[2] = dz_per_step
                step_action[-1] = self.config.gripper_open_cmd
                self._recovery_actions.append(step_action)
            if diagnosis.recovery_primitive == RecoveryPrimitive.MICRO_OFFSET_RETRY:
                nudge = [0.0] * self.config.action_dim
                nudge[0] = 0.02
                nudge[1] = -0.02
                nudge[-1] = self.config.gripper_open_cmd
                self._recovery_actions.append(nudge)
            self.state = FSMState.RECOVERING
        else:
            self.state = FSMState.NORMAL

        return self.state

    def pop_recovery_action(self) -> list[float] | None:
        """Pop the next scripted recovery action; transitions back to NORMAL when complete."""
        if self.state != FSMState.RECOVERING:
            return None
        if self._recovery_actions:
            action = self._recovery_actions.popleft()
            if not self._recovery_actions:
                self.state = FSMState.NORMAL
            return action
        self.state = FSMState.NORMAL
        return None

    def consume_flush_flag(self) -> bool:
        flag = self.should_flush_policy
        self.should_flush_policy = False
        return flag
