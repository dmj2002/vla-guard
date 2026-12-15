"""Unit tests for VLA-Guard v2.3 fast-slow ceiling upgrades."""

from __future__ import annotations

import math

import numpy as np

from vla_guard.guard.prompt_guard import verify_and_project_refined_prompt
from vla_guard.guard.recovery_fsm import RecoveryConfig, RecoveryFSM
from vla_guard.guard.vlm_reasoner import _normalize_vlm_payload
from vla_guard.guard.watchdog import KinematicWatchdog, WatchdogConfig
from vla_guard.schemas import (
    ControlMode,
    FailureType,
    FSMState,
    Observation,
    RecoveryPrimitive,
    VLMDiagnosis,
    WatchdogTrigger,
)


def test_watchdog_efficiency_and_visual_stagnation() -> None:
    """Mid-horizon low-efficiency circling and visual frame freeze trigger well before timeout."""
    # 1. Slow circling > 5.5cm bbox diag (escapes pure confinement) but < 16% net efficiency
    wd = KinematicWatchdog(
        config=WatchdogConfig(
            window_size=12,
            stagnation_min_displacement=0.005,
            oscillation_min_reversals=99,  # disable short-window reversal trigger
            confinement_window=40,
            confinement_max_bbox_diag=0.05,
            enable_efficiency_check=True,
            confinement_min_path_length=0.10,
            confinement_max_efficiency=0.20,
            enable_visual_stagnation=False,
            max_step_timeout_ratio=0.95,
        ),
        max_steps=340,
    )
    alert = None
    for step in range(45):
        angle = 2.0 * math.pi * (step / 20.0)
        ee = (0.032 * math.cos(angle), 0.032 * math.sin(angle), 0.15)
        obs = Observation(step=step, instruction="pick up bowl", ee_pos=ee, gripper_width=0.95)
        alert = wd.update(obs)
        if alert is not None:
            break
    assert alert is not None
    assert alert.trigger == WatchdogTrigger.OSCILLATION
    assert alert.step < 50

    # Wide U-shaped pick-and-carry arc (>0.10m bbox) must NOT trigger efficiency false alarm
    wd.reset()
    u_alert = None
    for step in range(42):
        frac = step / 41.0
        # Wide 3D transport arc (>0.10m bbox) with small net displacement over 40 steps
        x = 0.22 * math.sin(math.pi * frac)
        y = 0.03 * frac
        z = 0.05 + 0.15 * math.sin(math.pi * frac)
        obs = Observation(step=step, instruction="carry bowl", ee_pos=(x, y, z), gripper_width=0.4)
        u_alert = wd.update(obs)
        if u_alert is not None:
            break
    assert u_alert is None

    # 2. Visual frame stagnation catches frozen textured wrist image even with gentle EE drift
    rng = np.random.default_rng(7)
    base_frame = rng.integers(30, 220, size=(64, 64, 3), dtype=np.uint8)
    wd_vis = KinematicWatchdog(
        config=WatchdogConfig(
            window_size=12,
            stagnation_min_displacement=0.001,
            enable_confinement_check=False,
            enable_visual_stagnation=True,
            visual_stagnation_window=30,
            visual_stagnation_max_diff=3.0,
            visual_stagnation_max_ee_disp=0.085,
            max_step_timeout_ratio=0.95,
        ),
        max_steps=340,
    )
    vis_alert = None
    for step in range(36):
        # Slow drift (total ~0.06m < 0.085m) with tiny camera noise (diff ~1.0 < 3.0)
        ee = (step * 0.0018, 0.0, 0.15)
        noisy = np.clip(
            base_frame.astype(np.int16) + rng.integers(-1, 2, size=base_frame.shape), 0, 255
        ).astype(np.uint8)
        obs = Observation(
            step=step,
            instruction="pick up butter",
            ee_pos=ee,
            gripper_width=0.95,
            rgb_wrist=noisy,
        )
        vis_alert = wd_vis.update(obs)
        if vis_alert is not None:
            break
    assert vis_alert is not None
    assert vis_alert.trigger == WatchdogTrigger.STAGNATION
    assert "Visual-kinematic stagnation" in vis_alert.details


def test_place_and_release_and_anti_repeat_escalation() -> None:
    """Anti-repeat escalates holding rim jams to PLACE_AND_RELEASE and cabinet jams to backoff."""
    cfg = RecoveryConfig(
        control_mode=ControlMode.DELTA_EEF_OSC,
        action_dim=7,
        gripper_open_cmd=-1.0,
        gripper_close_cmd=1.0,
        retreat_action_scale=0.5,
        retreat_steps=6,
        max_retries_per_episode=3,
        enable_anti_repeat_escalation=True,
    )
    fsm = RecoveryFSM(cfg)
    fsm.reset(
        instruction=(
            "put the white mug on the plate and put the chocolate pudding to the right of the plate"
        ),
        home_ee_pos=(0.0, 0.0, 0.25),
        home_ee_ori=(0.0, 0.0, 0.0),
    )

    stuck_obs = Observation(
        step=160,
        instruction=fsm.active_instruction,
        ee_pos=(0.12, -0.04, 0.07),
        gripper_width=0.42,  # HOLDING_OBJECT
    )
    # Attempt 1: even if VLM asks for PLACE_AND_RELEASE on first try, guard downgrades to
    # preserve_grasp closed-gripper lift/transport so we never drop prematurely outside the goal!
    d1 = VLMDiagnosis(
        failure_detected=True,
        failure_type=FailureType.COLLISION_STUCK,
        root_cause="Held white mug collided with the plate rim.",
        recovery_primitive=RecoveryPrimitive.PLACE_AND_RELEASE,
        preserve_grasp=False,
        target_bbox_norm=[0.3, 0.35, 0.5, 0.55],
        confidence=0.9,
    )
    assert fsm.handle_diagnosis(d1, stuck_obs) == FSMState.RECOVERING
    first_act = fsm.pop_recovery_action(stuck_obs)
    assert first_act is not None
    assert first_act[2] > 0.0  # Lifts up instead of releasing prematurely on attempt #1
    assert first_act[-1] == 1.0  # Gripper kept closed while lifting/carrying

    # Attempt 2 at the SAME site while STILL holding -> auto-escalates to PLACE_AND_RELEASE!
    d2 = VLMDiagnosis(
        failure_detected=True,
        failure_type=FailureType.COLLISION_STUCK,
        root_cause="Held white mug is still stuck against the plate rim.",
        recovery_primitive=RecoveryPrimitive.MICRO_OFFSET_RETRY,
        preserve_grasp=True,
        sub_goal_prompt="put the chocolate pudding to the right of the plate",
        confidence=0.9,
    )
    assert fsm.handle_diagnosis(d2, stuck_obs) == FSMState.RECOVERING
    assert fsm.active_instruction == "put the chocolate pudding to the right of the plate"
    actions = [fsm.pop_recovery_action(stuck_obs) for _ in range(12)]
    # First 2 steps: gentle downward seat with gripper closed
    assert actions[0] is not None and actions[0][2] < 0.0 and actions[0][-1] == 1.0
    assert actions[1] is not None and actions[1][2] < 0.0 and actions[1][-1] == 1.0
    # Next 4 steps: open gripper in place
    assert actions[2] is not None and actions[2][2] == 0.0 and actions[2][-1] == -1.0
    assert actions[5] is not None and actions[5][2] == 0.0 and actions[5][-1] == -1.0
    # Next steps: lift straight up with gripper open
    assert actions[6] is not None and actions[6][2] > 0.0 and actions[6][-1] == -1.0

    # Empty-gripper cabinet jam repeat -> escalates to horizontal backoff (-x) + full retreat
    fsm.reset(
        instruction="open the middle drawer of the cabinet",
        home_ee_pos=(0.0, 0.0, 0.25),
        home_ee_ori=(0.0, 0.0, 0.0),
    )
    cabinet_obs = Observation(
        step=120,
        instruction=fsm.active_instruction,
        ee_pos=(0.18, 0.02, 0.14),
        gripper_width=0.95,  # OPEN_EMPTY
    )
    d_cab = VLMDiagnosis(
        failure_detected=True,
        failure_type=FailureType.COLLISION_STUCK,
        root_cause="Arm collided with cabinet front face.",
        recovery_primitive=RecoveryPrimitive.MICRO_OFFSET_RETRY,
        spatial_offset_xyz=(0.0, -0.05, 0.0),
        confidence=0.9,
    )
    assert fsm.handle_diagnosis(d_cab, cabinet_obs) == FSMState.RECOVERING
    assert fsm.handle_diagnosis(d_cab, cabinet_obs) == FSMState.RECOVERING
    backoff_act = fsm.pop_recovery_action(cabinet_obs)
    assert backoff_act is not None
    assert backoff_act[0] < 0.0  # Pulled horizontally away from cabinet face
    assert backoff_act[-1] == -1.0  # Gripper open


def test_prompt_grammar_guard_and_place_release_alias() -> None:
    """PromptGuard blocks verb-less fragments and VLM normalizer maps PLACE_AND_RELEASE."""
    orig = "put both the alphabet soup and the tomato sauce in the basket"
    # Full-instruction projection must NOT turn "pick up ... place it ..." into "up ... and it ..."
    proj_full = verify_and_project_refined_prompt(
        orig,
        "pick up the tomato sauce and place it in the basket",
        allow_subgoal_subset=False,
    )
    assert proj_full is None or not proj_full.startswith("up ")

    # Sub-goal projection preserves valid manipulation verb
    proj_sub = verify_and_project_refined_prompt(
        orig,
        "pick up the tomato sauce and place it in the basket",
        allow_subgoal_subset=True,
    )
    assert proj_sub == "pick up the tomato sauce and place it in the basket"

    # Verb-less sub-goal fragment gets repaired with leading verb from original instruction
    repaired_sub = verify_and_project_refined_prompt(
        "put both the alphabet soup and the cream cheese box in the basket",
        "the cream cheese box in the basket",
        allow_subgoal_subset=True,
    )
    assert repaired_sub == "put the cream cheese box in the basket"

    # Normalizer maps PLACE_AND_RELEASE and aliases
    norm = _normalize_vlm_payload(
        {
            "failure_type": "COLLISION_STUCK",
            "recovery_primitive": "release_and_retreat",
            "root_cause": "Mug resting on plate rim.",
            "confidence": 0.9,
        }
    )
    assert norm["recovery_primitive"] == "PLACE_AND_RELEASE"
