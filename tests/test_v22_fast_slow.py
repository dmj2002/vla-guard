"""Unit tests for VLA-Guard v2.2 fast-slow coordination upgrades.

Covers:
  1. Multi-scale Watchdog 52-step medium-horizon workspace confinement detection (catches slow
     hovering/drifting before timeout while keeping 0% false positives on normal reaching)
  2. Resilient VLM JSON payload normalization (_normalize_vlm_payload eliminating ValidationError)
  3. Grasp-state injection (HOLDING_OBJECT / OPEN_EMPTY / CLOSED_EMPTY) in VLM user prompt
  4. RecoveryFSM grasp-preserving local unstick (keeps gripper closed & lifts locally)
  5. RecoveryFSM guarded safe-abort downgrade (downgrades premature ABORT_SAFE on COLLISION_STUCK)
  6. Retry #2+ standalone sub-goal activation without requiring completed_subgoals
"""

from __future__ import annotations

import json
import math
from typing import Any

import pytest

from vla_guard.guard.recovery_fsm import RecoveryConfig, RecoveryFSM
from vla_guard.guard.vlm_reasoner import (
    LocalHFVLMReasoner,
    _build_user_text,
    _normalize_vlm_payload,
)
from vla_guard.guard.watchdog import KinematicWatchdog, WatchdogConfig
from vla_guard.schemas import (
    ControlMode,
    FailureType,
    FSMState,
    Observation,
    RecoveryPrimitive,
    VLMDiagnosis,
    WatchdogAlert,
    WatchdogTrigger,
)


def test_watchdog_medium_horizon_confinement_catches_slow_hover_early() -> None:
    dog = KinematicWatchdog(
        WatchdogConfig(
            window_size=16,
            stagnation_min_displacement=0.008,
            enable_confinement_check=True,
            confinement_window=30,
            confinement_max_bbox_diag=0.05,
        ),
        max_steps=340,
    )
    alert = None
    # Arm slowly circles inside a 3 cm diameter hover zone (evades 16-step short stagnation!)
    for step in range(45):
        angle = step * 0.25
        ee = (0.10 + 0.015 * math.cos(angle), -0.05 + 0.015 * math.sin(angle), 0.30)
        obs = Observation(step=step, instruction="pick ketchup", ee_pos=ee, gripper_width=0.98)
        alert = dog.update(obs)
        if alert is not None:
            break
    assert alert is not None
    assert alert.trigger == WatchdogTrigger.STAGNATION
    assert "Medium-horizon workspace confinement" in alert.details
    assert alert.step <= 32

    # Clean reaching trajectory moving steadily across 25cm must NOT trigger confinement
    dog.reset()
    for step in range(40):
        obs = Observation(
            step=step,
            instruction="pick ketchup",
            ee_pos=(0.01 * step, 0.0, 0.30 - 0.004 * step),
            gripper_width=0.98,
        )
        assert dog.update(obs) is None


def test_vlm_payload_normalizer_eliminates_validation_errors() -> None:
    quirky_llm_json: dict[str, Any] = {
        "failure_type": "STAGNATION",
        "recovery_primitive": "PREGRASP",
        "root_cause": "Arm hovered too high.",
        "completed_subgoals": None,
        "spatial_offset_xyz": {"dx": 0.04, "dy": -0.02, "dz": 0.05},
        "target_bbox_norm": [0.1, 0.2, 0.3],  # invalid length 3 -> safely dropped to None
        "confidence": 92,  # percentage -> 0.92
        "preserve_grasp": True,
        "refined_prompt": "null",
    }
    normalized = _normalize_vlm_payload(quirky_llm_json)
    diag = VLMDiagnosis.model_validate(normalized)
    assert diag.failure_type == FailureType.COLLISION_STUCK
    assert diag.recovery_primitive == RecoveryPrimitive.VISUAL_SERVO_PREGRASP
    assert diag.completed_subgoals == []
    assert diag.spatial_offset_xyz == pytest.approx((0.04, -0.02, 0.05))
    assert diag.target_bbox_norm is None
    assert diag.confidence == pytest.approx(0.92)
    assert diag.preserve_grasp is True
    assert diag.refined_prompt is None

    # End-to-end via LocalHFVLMReasoner: must NOT fall back on quirky JSON
    vlm = LocalHFVLMReasoner(
        model="test-vlm",
        injected_generator=lambda _g, _s, _u: json.dumps(quirky_llm_json),
    )
    alert = WatchdogAlert(step=120, trigger=WatchdogTrigger.STAGNATION, score=0.02, details="hover")
    obs = Observation(step=120, instruction="pick mug", ee_pos=(0.1, 0.0, 0.2), gripper_width=0.45)
    usr = _build_user_text("pick mug", alert, obs)
    assert "gripper_state=HOLDING_OBJECT" in usr
    out = vlm.diagnose("pick mug", alert, [("1. Start", None)], obs)
    assert "fallback" not in out.root_cause.lower()
    assert out.preserve_grasp is True


def test_recovery_fsm_grasp_preserving_unstick_and_guarded_abort_and_subgoal() -> None:
    fsm = RecoveryFSM(
        RecoveryConfig(
            control_mode=ControlMode.DELTA_EEF_OSC,
            action_dim=7,
            gripper_open_cmd=-1.0,
            gripper_close_cmd=1.0,
            retreat_steps=6,
            reanchor_steps=14,
            max_retries_per_episode=3,
            guard_premature_abort=True,
        )
    )
    fsm.reset("put white mug on plate and put pudding right of plate", home_ee_pos=(0.0, 0.0, 0.45))

    # 1. Holding object + COLLISION_STUCK + preserve_grasp=True -> closed-gripper local lift!
    obs_hold = Observation(
        step=120,
        instruction="put white mug on plate and put pudding right of plate",
        ee_pos=(0.25, -0.15, 0.20),
        gripper_width=0.45,
    )
    diag_keep = VLMDiagnosis(
        failure_detected=True,
        failure_type=FailureType.COLLISION_STUCK,
        root_cause="Held mug rim snagged on plate edge.",
        recovery_primitive=RecoveryPrimitive.MICRO_OFFSET_RETRY,
        spatial_offset_xyz=(0.03, 0.0, 0.09),
        preserve_grasp=True,
        confidence=0.95,
    )
    assert fsm.handle_diagnosis(diag_keep, obs_hold) == FSMState.RECOVERING
    act1 = fsm.pop_recovery_action(obs_hold)
    assert act1 is not None
    # Must KEEP gripper CLOSED (1.0), NOT open (-1.0), and stay local around (0.28, -0.15, 0.29)!
    assert act1[-1] == 1.0
    assert act1[2] > 0.0
    assert fsm._target_ee_pos is not None
    assert fsm._target_ee_pos == pytest.approx([0.28, -0.15, 0.29])

    # 2. Premature ABORT_SAFE on recoverable COLLISION_STUCK -> downgraded to retry!
    obs_open = obs_hold.model_copy(update={"step": 200, "gripper_width": 0.95})
    diag_premature_abort = VLMDiagnosis(
        failure_detected=True,
        failure_type=FailureType.COLLISION_STUCK,
        root_cause="Collided with rack edge.",
        recovery_primitive=RecoveryPrimitive.ABORT_SAFE,
        sub_goal_prompt="put pudding right of plate",
        confidence=0.90,
    )
    assert fsm.handle_diagnosis(diag_premature_abort, obs_open) == FSMState.RECOVERING
    # Retry #2 also activates standalone sub_goal_prompt even when completed_subgoals is empty!
    assert fsm.active_instruction == "put pudding right of plate"
    act2 = fsm.pop_recovery_action(obs_open)
    assert act2 is not None and act2[-1] == -1.0  # Open gripper on normal non-preserve recovery

    # 3. Genuine UNRECOVERABLE -> immediately aborts safely even with retries remaining
    diag_true_unrec = VLMDiagnosis(
        failure_detected=True,
        failure_type=FailureType.UNRECOVERABLE,
        root_cause="Bottle fell off table.",
        recovery_primitive=RecoveryPrimitive.ABORT_SAFE,
        confidence=0.95,
    )
    assert fsm.handle_diagnosis(diag_true_unrec, obs_open) == FSMState.ABORTED_SAFE
