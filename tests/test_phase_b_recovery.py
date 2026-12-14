"""Unit & integration tests for Phase B closed-loop recovery upgrades.

Covers:
  - PerceptionGate (blackout Hold-in-Place, auto-exposure restoration, persistent fault escalation)
  - PromptGuard (deterministic sanitizer + VLM lexical drift guardrail verifier)
  - Watchdog early command-vs-displacement tracking residual (ACTION_MISMATCH)
  - RecoveryFSM (persistent MICRO_OFFSET_RETRY, VISUAL_SERVO_PREGRASP, multi-anchor, sub-goal lift)
  - VLM Episodic Failure Memory & end-to-end EvaluationRunner integration
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pytest

from vla_guard.eval.runner import EvaluationRunner
from vla_guard.guard.perception_gate import PerceptionGate, PerceptionGateConfig
from vla_guard.guard.prompt_guard import (
    needs_instruction_grounding,
    sanitize_noisy_instruction,
    verify_and_project_refined_prompt,
)
from vla_guard.guard.recovery_fsm import RecoveryConfig, RecoveryFSM
from vla_guard.guard.vlm_reasoner import LocalHFVLMReasoner, RuleBasedMockReasoner
from vla_guard.guard.watchdog import KinematicWatchdog, WatchdogConfig
from vla_guard.schemas import (
    ControlMode,
    FailureType,
    FSMState,
    Observation,
    PerturbationConfig,
    RecoveryAttemptRecord,
    RecoveryPrimitive,
    RobotSpec,
    VisualPerturbationConfig,
    VLMDiagnosis,
    WatchdogAlert,
    WatchdogTrigger,
)


def _img(val: int, size: int = 32) -> np.ndarray:
    return np.full((size, size, 3), val, dtype=np.uint8)


# ---------------------------------------------------------------------------
# 1. PerceptionGate
# ---------------------------------------------------------------------------


def test_perception_gate_blackout_hold_recovery_and_escalation() -> None:
    gate = PerceptionGate(
        config=PerceptionGateConfig(min_brightness=0.16, max_hold_steps=3),
        robot_spec=RobotSpec(action_dim=7, control_mode=ControlMode.DELTA_EEF_OSC),
    )
    dark_obs = Observation(
        step=1, instruction="pick", ee_pos=(0.1, 0.2, 0.3), gripper_width=1.0, rgb_overview=_img(15)
    )
    s1 = gate.inspect(dark_obs)
    assert not s1.healthy and s1.should_hold and not s1.escalate_fault
    hold_act = gate.build_hold_action(dark_obs)
    assert hold_act[:6] == [0.0] * 6 and hold_act[-1] == 1.0

    # Recovery to healthy bright frame triggers recovery edge exactly once
    bright_obs = dark_obs.model_copy(update={"step": 2, "rgb_overview": _img(140), "images": {}})
    s2 = gate.inspect(bright_obs)
    assert s2.healthy and not s2.should_hold
    assert gate.consume_recovery_edge() is True
    assert gate.consume_recovery_edge() is False

    # Persistent blackout beyond max_hold_steps=3 escalates fault
    for step in range(3, 6):
        st = gate.inspect(dark_obs.model_copy(update={"step": step}))
    assert st.escalate_fault is True and st.should_hold is False


def test_perception_gate_auto_exposure_and_joint_hold() -> None:
    gate = PerceptionGate(
        config=PerceptionGateConfig(
            min_brightness=0.14,
            enable_auto_exposure=True,
            auto_exposure_trigger_brightness=0.30,
            auto_exposure_target_brightness=0.48,
        ),
        robot_spec=RobotSpec(
            control_mode=ControlMode.JOINT_POS,
            action_dim=7,
            gripper_indices=[-1],
            gripper_open_val=1.0,
        ),
    )
    dim_obs = Observation(
        step=5,
        instruction="pick",
        ee_pos=(0.0, 0.0, 0.3),
        qpos=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8],
        gripper_width=0.9,
        rgb_overview=_img(55),
    )
    status = gate.inspect(dim_obs)
    assert status.healthy and not status.should_hold
    # Restored brightness must be meaningfully brighter than raw 55/255 (~0.215)
    assert float(status.restored_obs.rgb_overview.mean()) > 95.0

    j_hold = gate.build_hold_action(dim_obs)
    assert j_hold[:6] == pytest.approx([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    assert j_hold[6] == 1.0


# ---------------------------------------------------------------------------
# 2. PromptGuard (Sanitizer + Lexical Drift Guardrail)
# ---------------------------------------------------------------------------


def test_prompt_guard_strips_noise_and_blocks_vlm_lexical_drift() -> None:
    noisy = (
        "Hey robot, could you please pick up the salad dressing and place it in the basket, "
        "even though the workspace looks slightly cluttered right away."
    )
    cleaned, changed = sanitize_noisy_instruction(noisy)
    assert changed is True
    assert cleaned == "pick up the salad dressing and place it in the basket"

    # Leading distractor clause (actual LIBERO distractor_clauses template) must be stripped cleanly
    leading_noisy = (
        "Carefully even though the lighting is dim and someone moved nearby items earlier, "
        "pick up the black bowl from table center and place it on the plate right away."
    )
    cleaned_lead, lead_changed = sanitize_noisy_instruction(leading_noisy)
    assert lead_changed is True
    assert cleaned_lead == "pick up the black bowl from table center and place it on the plate"

    # VLM candidate with 1 hallucinated word must NEVER revert back to the dirty noisy original!
    proj_lead = verify_and_project_refined_prompt(
        leading_noisy,
        "pick up the dark black bowl from table center and place it on the plate",
    )
    assert proj_lead == "pick up the black bowl from table center and place it on the plate"

    # Real VLM hallucination observed in libero_object ("bottle" added)
    projected = verify_and_project_refined_prompt(
        noisy,
        "pick up the salad dressing bottle and place it in the basket",
    )
    assert projected == "pick up the salad dressing and place it in the basket"

    # Real VLM hallucination observed in libero_goal ("silver", "white", verb rewrite)
    orig_goal = "put the bowl on the stove, even though nearby objects are shiny"
    projected_goal = verify_and_project_refined_prompt(
        orig_goal,
        "pick up the silver bowl and place it on the white stove",
    )
    assert projected_goal == "put the bowl on the stove"

    # Multi-stage sub-goal subset preserves original vocabulary while pruning hallucinated "cans"
    orig_long = "put both the alphabet soup and the tomato sauce in the basket"
    sub = verify_and_project_refined_prompt(
        orig_long,
        "put the tomato sauce cans in the basket",
        allow_subgoal_subset=True,
    )
    assert sub == "put the tomato sauce in the basket"

    # Domain-agnostic grounding trigger: False on canonical clean commands, True on noisy clauses
    assert needs_instruction_grounding(orig_long) is False
    assert (
        needs_instruction_grounding(
            "pick up the black bowl in the top drawer of the wooden cabinet "
            "and place it on the plate"
        )
        is False
    )
    assert needs_instruction_grounding(leading_noisy) is True
    assert needs_instruction_grounding("Hey robot, pick up the cup") is True


# ---------------------------------------------------------------------------
# 3. Watchdog Early Action-Tracking Residual (ACTION_MISMATCH)
# ---------------------------------------------------------------------------


def test_watchdog_early_action_mismatch_collision_detection() -> None:
    dog = KinematicWatchdog(
        WatchdogConfig(
            window_size=24,
            enable_action_mismatch=True,
            action_mismatch_window=8,
            action_mismatch_min_cmd_norm=0.18,
            action_mismatch_max_disp_per_step=0.002,
        ),
        max_steps=300,
    )
    alert = None
    for step in range(12):
        # Arm is jammed against obstacle: policy pushes hard [0.25, 0, 0], EE barely moves 0.0002m
        obs = Observation(
            step=step,
            instruction="open drawer",
            ee_pos=(0.1 + 0.0002 * step, 0.0, 0.2),
            gripper_width=0.95,
        )
        alert = dog.update(obs, last_action=[0.25, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])
        if alert is not None:
            break
    assert alert is not None
    assert alert.trigger == WatchdogTrigger.ACTION_MISMATCH
    assert alert.step <= 10


# ---------------------------------------------------------------------------
# 4. RecoveryFSM Phase B: Persistent Offset, Visual-Servo Pre-Grasp, Multi-Anchor, Sub-Goal
# ---------------------------------------------------------------------------


def test_recovery_fsm_micro_offset_visual_servo_multi_anchor_and_subgoal() -> None:
    cfg = RecoveryConfig(
        control_mode=ControlMode.DELTA_EEF_OSC,
        action_dim=7,
        retreat_steps=2,
        reanchor_steps=10,
        reanchor_p_gain=2.0,
        retreat_action_scale=0.5,
        reanchor_tolerance=0.015,
        max_spatial_offset=0.12,
        enable_multi_anchor_escalation=True,
    )
    fsm = RecoveryFSM(cfg)
    home = (0.0, 0.0, 0.40)
    fsm.reset("put both the soup and the butter in the basket", home_ee_pos=home)

    # A. MICRO_OFFSET_RETRY persists offset into target_ee_pos (does NOT cancel back to home!)
    obs = Observation(step=40, instruction="t", ee_pos=(0.0, 0.0, 0.30), gripper_width=1.0)
    diag_offset = VLMDiagnosis(
        failure_detected=True,
        failure_type=FailureType.GRASP_MISS,
        root_cause="Missed to left",
        recovery_primitive=RecoveryPrimitive.MICRO_OFFSET_RETRY,
        spatial_offset_xyz=(0.08, -0.05, 0.02),
        confidence=0.9,
    )
    assert fsm.handle_diagnosis(diag_offset, obs) == FSMState.RECOVERING
    assert fsm._target_ee_pos is not None
    assert fsm._target_ee_pos == pytest.approx([0.08, -0.05, 0.42])

    # B. VISUAL_SERVO_PREGRASP maps normalized 2D bbox into clamped tabletop XY hover waypoint
    diag_vs = VLMDiagnosis(
        failure_detected=True,
        failure_type=FailureType.SLIP_DROP,
        root_cause="Object shifted toward top-left of image",
        recovery_primitive=RecoveryPrimitive.VISUAL_SERVO_PREGRASP,
        target_bbox_norm=[0.1, 0.1, 0.3, 0.3],  # center (0.2, 0.2) -> positive dx, dy
        confidence=0.92,
    )
    assert fsm.handle_diagnosis(diag_vs, obs) == FSMState.RECOVERING
    assert fsm._target_ee_pos is not None
    assert fsm._target_ee_pos[0] > 0.03 and fsm._target_ee_pos[1] > 0.03
    assert fsm._target_ee_pos[2] >= 0.39  # safe hover clearance above curr_z=0.30

    # C. Long-horizon sub-goal RE_PROMPT updates instruction & lifts locally without sweeping home
    far_obs = Observation(step=90, instruction="t", ee_pos=(0.25, -0.20, 0.25), gripper_width=1.0)
    diag_sub = VLMDiagnosis(
        failure_detected=True,
        failure_type=FailureType.COLLISION_STUCK,
        root_cause="Soup already in basket, stuck reaching butter.",
        recovery_primitive=RecoveryPrimitive.RE_PROMPT,
        completed_subgoals=["soup placed in basket"],
        sub_goal_prompt="put the butter in the basket",
        confidence=0.93,
    )
    assert fsm.handle_diagnosis(diag_sub, far_obs) == FSMState.RECOVERING
    assert fsm.active_instruction == "put the butter in the basket"
    assert fsm._target_ee_pos is not None
    # Local safe lift stays near (0.25, -0.20) in XY instead of sweeping back to (0, 0)
    assert fsm._target_ee_pos[0] == pytest.approx(0.25)
    assert fsm._target_ee_pos[1] == pytest.approx(-0.20)
    assert fsm._target_ee_pos[2] >= 0.40


# ---------------------------------------------------------------------------
# 5. VLM Episodic Memory & End-to-End PerceptionGate Runner Integration
# ---------------------------------------------------------------------------


def test_vlm_episodic_memory_and_lexical_postprocess() -> None:
    seen_user_prompts: list[str] = []

    def _fake_gen(_grid: Any, _sys: str, usr: str) -> str:
        seen_user_prompts.append(usr)
        return json.dumps(
            {
                "failure_detected": True,
                "failure_type": "GRASP_MISS",
                "root_cause": "Still missed right",
                "recovery_primitive": "VISUAL_SERVO_PREGRASP",
                "refined_prompt": "pick up the red ketchup bottle and place it in the basket",
                "spatial_offset_xyz": [0.5, -0.04, 0.02],  # 0.5 must be clamped to 0.15
                "confidence": 0.91,
            }
        )

    vlm = LocalHFVLMReasoner(model="local-test", injected_generator=_fake_gen)
    history = [
        RecoveryAttemptRecord(
            attempt=1,
            step=90,
            trigger="STAGNATION",
            ee_pos=(0.1, 0.0, 0.3),
            primitive="RETREAT_AND_RETRY",
            prompt_used="pick up the ketchup and place it in the basket",
        )
    ]
    alert = WatchdogAlert(
        step=140, trigger=WatchdogTrigger.ACTION_MISMATCH, score=9.0, details="jam"
    )
    obs = Observation(
        step=140,
        instruction="pick up the ketchup and place it in the basket",
        ee_pos=(0.1, 0.0, 0.3),
        gripper_width=1.0,
        rgb_overview=_img(120),
    )
    diag = vlm.diagnose(
        instruction="pick up the ketchup and place it in the basket, even though cluttered",
        alert=alert,
        keyframes=[("1. Start", _img(120))],
        current_obs=obs,
        attempt_history=history,
    )
    assert "Prior failed recovery attempts" in seen_user_prompts[0]
    assert "Attempt #1" in seen_user_prompts[0]
    # Lexical guardrail stripped hallucinated "red" & "bottle"!
    assert diag.refined_prompt == "pick up the ketchup and place it in the basket"
    assert diag.spatial_offset_xyz == (0.15, -0.04, 0.02)

    # RuleBasedMockReasoner also escalates on prior attempt
    mock_vlm = RuleBasedMockReasoner()
    mock_diag = mock_vlm.diagnose(
        instruction="pick up the ketchup",
        alert=alert,
        keyframes=[("1. Start", _img(120))],
        current_obs=obs,
        attempt_history=history,
    )
    assert mock_diag.recovery_primitive == RecoveryPrimitive.MICRO_OFFSET_RETRY


def test_runner_perception_gate_transient_vs_persistent_blackout() -> None:
    # A. Transient blackout (steps 0..12) -> PerceptionGate holds cleanly, then finishes task!
    transient_ood = PerturbationConfig(
        enabled=True,
        visual=VisualPerturbationConfig(
            enabled=True,
            brightness_delta=-0.92,
            occlusion_prob=1.0,
            occlusion_patch_ratio=0.70,
            active_until_step=12,
        ),
    )
    runner = EvaluationRunner(
        max_steps=120,
        perception_config=PerceptionGateConfig(enabled=True, max_hold_steps=40),
    )
    ep = runner.run_episode(
        episode_id=0,
        task="pick up bowl",
        seed=42,
        perturbation_cfg=transient_ood,
        guard_mode="full_vla_guard",
    )
    assert ep.success is True
    assert ep.aborted_safe is False

    # B. Permanent blackout (all steps) -> exceeds max_hold_steps=8 -> escalates ABORT_SAFE!
    perm_ood = PerturbationConfig(
        enabled=True,
        visual=VisualPerturbationConfig(
            enabled=True,
            brightness_delta=-0.95,
            occlusion_prob=1.0,
            occlusion_patch_ratio=0.90,
        ),
    )
    runner_perm = EvaluationRunner(
        max_steps=60,
        perception_config=PerceptionGateConfig(enabled=True, max_hold_steps=8),
    )
    ep_perm = runner_perm.run_episode(
        episode_id=1,
        task="pick up bowl",
        seed=42,
        perturbation_cfg=perm_ood,
        guard_mode="full_vla_guard",
    )
    assert ep_perm.aborted_safe is True
    assert ep_perm.steps <= 12
