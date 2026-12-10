"""Unit tests for the closed-loop recovery state machine."""

from __future__ import annotations

from vla_guard.guard.recovery_fsm import RecoveryConfig, RecoveryFSM
from vla_guard.schemas import (
    FailureType,
    FSMState,
    Observation,
    RecoveryPrimitive,
    VLMDiagnosis,
)


def _dummy_obs(step: int = 10) -> Observation:
    return Observation(step=step, instruction="orig", ee_pos=(0.2, 0.1, 0.05), gripper_width=0.02)


def test_fsm_retreat_flushes_policy_and_returns_to_normal() -> None:
    fsm = RecoveryFSM(RecoveryConfig(max_retries_per_episode=2, retreat_steps=3))
    fsm.reset("noisy prompt")

    diag = VLMDiagnosis(
        failure_detected=True,
        failure_type=FailureType.GRASP_MISS,
        root_cause="Missed bowl due to noisy instruction",
        recovery_primitive=RecoveryPrimitive.RE_PROMPT,
        refined_prompt="pick up the black bowl",
        confidence=0.9,
    )
    state = fsm.handle_diagnosis(diag, _dummy_obs())
    assert state == FSMState.RECOVERING
    assert fsm.active_instruction == "pick up the black bowl"
    assert fsm.consume_flush_flag() is True
    assert fsm.consume_flush_flag() is False

    actions = []
    while fsm.state == FSMState.RECOVERING:
        act = fsm.pop_recovery_action()
        assert act is not None
        actions.append(act)

    assert len(actions) == 3
    assert all(a[2] > 0.0 and a[-1] == 1.0 for a in actions)
    assert fsm.state == FSMState.NORMAL


def test_fsm_aborts_safely_on_unrecoverable_or_retry_exhaustion() -> None:
    fsm = RecoveryFSM(RecoveryConfig(max_retries_per_episode=1, retreat_steps=1))
    fsm.reset("pick up bowl")

    unrecoverable = VLMDiagnosis(
        failure_detected=True,
        failure_type=FailureType.UNRECOVERABLE,
        root_cause="Object fell off table.",
        recovery_primitive=RecoveryPrimitive.ABORT_SAFE,
        confidence=0.95,
    )
    assert fsm.handle_diagnosis(unrecoverable, _dummy_obs()) == FSMState.ABORTED_SAFE

    fsm.reset("pick up bowl")
    retry_diag = VLMDiagnosis(
        failure_detected=True,
        failure_type=FailureType.SLIP_DROP,
        root_cause="Slipped.",
        recovery_primitive=RecoveryPrimitive.RETREAT_AND_RETRY,
        confidence=0.85,
    )
    assert fsm.handle_diagnosis(retry_diag, _dummy_obs()) == FSMState.RECOVERING
    fsm.pop_recovery_action()
    assert fsm.state == FSMState.NORMAL
    # Second retry exceeds max_retries_per_episode=1 -> safe abort
    assert fsm.handle_diagnosis(retry_diag, _dummy_obs()) == FSMState.ABORTED_SAFE


def test_so3_rotation_error_handles_downward_gripper_without_sign_flip() -> None:
    import numpy as np

    from vla_guard.guard.recovery_fsm import so3_rotation_error

    home_ori = np.array([np.pi, 0.0, -0.07])
    same_ori = np.array([-np.pi, 0.0, 0.07])  # Opposite sign near pi
    assert float(np.linalg.norm(so3_rotation_error(home_ori, home_ori))) < 1e-5
    # Verify error stays bounded and smooth even near pi singularity
    err = so3_rotation_error(home_ori, same_ori)
    assert float(np.linalg.norm(err)) < 0.25
