"""Unit tests for VLA-Guard v2.3 fast-slow ceiling upgrades."""

from __future__ import annotations

import math

import numpy as np

from vla_guard.guard.prompt_guard import verify_and_project_refined_prompt
from vla_guard.guard.recovery_fsm import RecoveryConfig, RecoveryFSM
from vla_guard.guard.vlm_reasoner import OpenAICompatibleVLMReasoner, _normalize_vlm_payload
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

    # Dangling preposition truncated sub-goals (e.g. from realtime VLM) are rejected safely
    dangling = verify_and_project_refined_prompt(
        "put both moka pots on the stove",
        "pick up the moka at",
        allow_subgoal_subset=True,
    )
    assert dangling is None


def test_v231_closed_empty_stall_calibrated_ray_plane_planar_rim_and_ws() -> None:
    """Verify v2.3.1 targeted upgrades: CLOSED_EMPTY_STALL, calibrated projection, XY rim, WS."""
    # 1. CLOSED_EMPTY_STALL fires quickly on closed-empty hover, NOT on active closed-gripper push
    wd = KinematicWatchdog(
        config=WatchdogConfig(
            window_size=12,
            stagnation_min_displacement=0.001,
            enable_confinement_check=False,
            enable_efficiency_check=False,
            enable_visual_stagnation=False,
            enable_closed_empty_stall=True,
            closed_empty_window=20,
            closed_empty_max_gripper=0.08,
            closed_empty_max_ee_disp=0.055,
            closed_empty_max_bbox_diag=0.075,
            max_step_timeout_ratio=0.95,
        ),
        max_steps=340,
    )
    # Active pushing with closed gripper (> 0.10m travel) must NOT trigger false alarm
    push_alert = None
    for s in range(25):
        obs = Observation(
            step=s,
            instruction="push the plate to the front of the stove",
            ee_pos=(0.006 * s, 0.0, 0.92),
            gripper_width=0.02,
        )
        push_alert = wd.update(obs)
        if push_alert is not None:
            break
    assert push_alert is None

    # Closed-empty hover drifting slightly (< 0.055m net) MUST trigger at step ~20
    wd.reset()
    stall_alert = None
    for s in range(25):
        obs = Observation(
            step=s,
            instruction="pick up the orange juice",
            ee_pos=(0.001 * s, 0.0005 * math.sin(s), 0.95),
            gripper_width=0.03,
        )
        stall_alert = wd.update(obs)
        if stall_alert is not None:
            break
    assert stall_alert is not None
    assert stall_alert.trigger == WatchdogTrigger.STAGNATION
    assert "Closed-empty gripper stall" in stall_alert.details

    # 2. Calibrated RGB ray-plane projection in RecoveryFSM (front-facing LIBERO camera)
    fsm = RecoveryFSM(
        RecoveryConfig(
            control_mode=ControlMode.DELTA_EEF_OSC,
            action_dim=7,
            max_spatial_offset=0.12,
        )
    )
    fsm.reset("pick bowl", home_ee_pos=(-0.20, 0.0, 1.16))
    r_front = [[0.0, 0.628, -0.778], [-1.0, 0.0, 0.0], [0.0, -0.778, -0.628]]
    cal_obs = Observation(
        step=50,
        instruction="pick bowl",
        ee_pos=(-0.20, 0.0, 1.16),
        gripper_width=0.95,
        camera_intrinsics={
            "fx": 309.0,
            "fy": 309.0,
            "cx": 128.0,
            "cy": 128.0,
            "width": 256.0,
            "height": 256.0,
        },
        camera_extrinsics={
            "R_world_cam": r_front,
            "t_world_cam": [0.659, 0.0, 1.61],
            "table_z": 0.905,
        },
    )
    # Plate in bottom-left of front-facing image (cy=0.72, cx=0.24) must project to +dx, +dy!
    diag_plate = VLMDiagnosis(
        failure_detected=True,
        failure_type=FailureType.GRASP_MISS,
        root_cause="Missed target",
        recovery_primitive=RecoveryPrimitive.VISUAL_SERVO_PREGRASP,
        target_bbox_norm=[0.67, 0.19, 0.77, 0.29],
        confidence=0.95,
    )
    assert fsm.handle_diagnosis(diag_plate, cal_obs) == FSMState.RECOVERING
    assert fsm._target_ee_pos is not None
    assert fsm._target_ee_pos[0] > 0.0  # Forward +X (previously inverted -X!)
    assert fsm._target_ee_pos[1] > 0.12  # Left +Y

    # 3. Planar XY rim repeat (8.5 cm across plate rim + 7 cm Z lift > old 6.5 cm 3D sphere)
    fsm2 = RecoveryFSM(
        RecoveryConfig(
            control_mode=ControlMode.DELTA_EEF_OSC,
            action_dim=7,
            gripper_open_cmd=-1.0,
            gripper_close_cmd=1.0,
            enable_anti_repeat_escalation=True,
            repeat_site_radius=0.065,
            repeat_site_xy_radius=0.11,
            repeat_site_z_tolerance=0.14,
        )
    )
    fsm2.reset("put the white mug on the plate", home_ee_pos=(0.0, 0.0, 0.25))
    obs_rim1 = Observation(
        step=160, instruction="t", ee_pos=(0.10, -0.04, 0.07), gripper_width=0.40
    )
    obs_rim2 = Observation(
        step=205, instruction="t", ee_pos=(0.18, -0.02, 0.14), gripper_width=0.40
    )
    d_rim = VLMDiagnosis(
        failure_detected=True,
        failure_type=FailureType.COLLISION_STUCK,
        root_cause="White mug collided with plate rim.",
        recovery_primitive=RecoveryPrimitive.MICRO_OFFSET_RETRY,
        preserve_grasp=True,
        confidence=0.92,
    )
    assert fsm2.handle_diagnosis(d_rim, obs_rim1) == FSMState.RECOVERING
    assert fsm2.handle_diagnosis(d_rim, obs_rim2) == FSMState.RECOVERING
    # 2nd stall across the plate rim must escalate to PLACE_AND_RELEASE (gentle seat -> release)
    a0 = fsm2.pop_recovery_action(obs_rim2)
    a1 = fsm2.pop_recovery_action(obs_rim2)
    a2 = fsm2.pop_recovery_action(obs_rim2)
    assert a0 is not None and a0[2] < 0.0 and a0[-1] == 1.0
    assert a1 is not None and a1[2] < 0.0 and a1[-1] == 1.0
    assert a2 is not None and a2[-1] == -1.0  # Gripper opened cleanly

    # 4. Realtime WebSocket URL resolution for DashScope & OpenAI endpoints
    r_ds = OpenAICompatibleVLMReasoner(
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        api_key="test",
        model="qwen3.8-omni-flash-realtime",
    )
    assert r_ds._is_realtime is True
    assert r_ds._resolve_realtime_ws_url() == (
        "wss://dashscope.aliyuncs.com/api-ws/v1/realtime?model=qwen3.8-omni-flash-realtime"
    )

    # 5. 100% content-word fidelity guard blocks dropping "turn" or "both" on clean LIBERO-10 tasks
    moka_orig = "turn on the stove and put the moka pot on it"
    assert (
        verify_and_project_refined_prompt(
            moka_orig,
            "put the moka pot on the stove",
            allow_subgoal_subset=False,
        )
        == moka_orig
    )
    both_orig = "put both the alphabet soup and the tomato sauce in the basket"
    assert (
        verify_and_project_refined_prompt(
            both_orig,
            "put the alphabet soup and the tomato sauce in the basket",
            allow_subgoal_subset=False,
        )
        == both_orig
    )
    # Even when the input prompt IS noisy, spatial & quantifier words like "both" must survive!
    noisy_both = (
        "hey robot, ignoring clutter, put both the alphabet soup and the tomato sauce in the basket"
    )
    assert (
        verify_and_project_refined_prompt(
            noisy_both,
            "put the alphabet soup and the tomato sauce in the basket",
            allow_subgoal_subset=False,
        )
        == both_orig
    )

    # 6. guard_first_attempt_drop protects physically held object from premature RETREAT_AND_RETRY
    #    and enable_subgoal_prompt_override=False preserves in-distribution full task instruction
    fsm3 = RecoveryFSM(
        RecoveryConfig(
            control_mode=ControlMode.DELTA_EEF_OSC,
            action_dim=7,
            gripper_open_cmd=-1.0,
            gripper_close_cmd=1.0,
            guard_first_attempt_drop=True,
            enable_subgoal_prompt_override=False,
        )
    )
    full_inst = (
        "put the white mug on the plate and put the chocolate pudding to the right of the plate"
    )
    fsm3.reset(full_inst, home_ee_pos=(0.0, 0.0, 0.25))
    held_obs = Observation(
        step=180, instruction=full_inst, ee_pos=(0.08, 0.02, 0.10), gripper_width=0.45
    )
    d_drop = VLMDiagnosis(
        failure_detected=True,
        failure_type=FailureType.COLLISION_STUCK,
        root_cause="Conservative realtime VLM requested retreat while object is physically held.",
        recovery_primitive=RecoveryPrimitive.RETREAT_AND_RETRY,
        sub_goal_prompt="put the chocolate pudding to the right of the plate",
        completed_subgoals=["white mug placed"],
        confidence=0.88,
    )
    assert fsm3.handle_diagnosis(d_drop, held_obs) == FSMState.RECOVERING
    # Full instruction kept intact (not overwritten by OOD sub-goal)
    assert fsm3.active_instruction == full_inst
    # Upgraded to grasp-preserving vertical unstick (gripper kept closed = 1.0, lifting +Z)
    act_hold = fsm3.pop_recovery_action(held_obs)
    assert act_hold is not None and act_hold[2] > 0.0 and act_hold[-1] == 1.0
