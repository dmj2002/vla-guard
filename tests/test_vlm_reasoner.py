"""Unit tests for Qwen-Omni SSE parsing, .env loading, and Home-Pose Re-anchoring FSM."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from vla_guard.guard.recovery_fsm import RecoveryConfig, RecoveryFSM
from vla_guard.guard.vlm_reasoner import (
    OpenAICompatibleVLMReasoner,
    load_dotenv_file,
    parse_sse_text_chunks,
)
from vla_guard.schemas import (
    FailureType,
    FSMState,
    Observation,
    RecoveryPrimitive,
    VLMDiagnosis,
)


def test_parse_sse_text_chunks() -> None:
    sse_lines = [
        'data: {"choices":[{"delta":{"role":"assistant","content":"","reasoning_content":"hmm"}}]}',
        'data: {"choices":[{"delta":{"content":"{\\"failure_detected\\": true, "}}]}',
        'data: {"choices":[{"delta":{"content":"\\"confidence\\": 0.9}"}}]}',
        "data: [DONE]",
    ]
    text = parse_sse_text_chunks(sse_lines)
    assert text == '{"failure_detected": true, "confidence": 0.9}'


def test_dotenv_and_aliyuncs_url_normalization(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "VLA_GUARD_TEST_KEY=hello\n# comment\nVLA_GUARD_TEST_QUOTED='world'\n",
        encoding="utf-8",
    )
    loaded = load_dotenv_file(env_file)
    assert loaded["VLA_GUARD_TEST_KEY"] == "hello"
    assert loaded["VLA_GUARD_TEST_QUOTED"] == "world"

    reasoner = OpenAICompatibleVLMReasoner(
        base_url="https://ws-demo.cn-beijing.maas.aliyuncs.com/api/v1",
        api_key="dummy",
        model="qwen3.8-omni-flash",
        env_path=tmp_path / "missing.env",
    )
    assert reasoner.base_url.endswith("/compatible-mode/v1")
    assert reasoner.stream is True


def test_vlm_reasoner_resumes_call_counter(tmp_path: Path) -> None:
    art_dir = tmp_path / "vlm_keyframes"
    art_dir.mkdir()
    (art_dir / "call_001_step_100_diagnosis.json").write_text("{}", encoding="utf-8")
    (art_dir / "call_004_step_112_diagnosis.json").write_text("{}", encoding="utf-8")
    reasoner = OpenAICompatibleVLMReasoner(
        api_key="dummy",
        save_artifacts_dir=art_dir,
        env_path=tmp_path / "missing.env",
    )
    assert reasoner._call_counter == 4


def test_fsm_two_stage_lift_and_home_pose_reanchoring() -> None:
    fsm = RecoveryFSM(
        RecoveryConfig(
            action_dim=7,
            gripper_open_cmd=-1.0,
            retreat_steps=2,
            reanchor_steps=5,
            retreat_action_scale=0.6,
            reanchor_p_gain=10.0,
            reanchor_tolerance=0.02,
        )
    )
    home = (-0.20, 0.00, 1.18)
    fsm.reset("pick up bowl", home_ee_pos=home)

    diag = VLMDiagnosis(
        failure_detected=True,
        failure_type=FailureType.SLIP_DROP,
        root_cause="Slipped mid-lift",
        recovery_primitive=RecoveryPrimitive.RETREAT_AND_RETRY,
        confidence=0.92,
    )
    curr_obs = Observation(
        step=50, instruction="pick up bowl", ee_pos=(-0.05, 0.20, 0.95), gripper_width=0.02
    )
    assert fsm.handle_diagnosis(diag, curr_obs) == FSMState.RECOVERING

    # Stage 1: 2 vertical lift actions with open gripper (-1.0)
    a1 = fsm.pop_recovery_action(curr_obs)
    a2 = fsm.pop_recovery_action(curr_obs)
    assert a1 is not None and a2 is not None
    assert a1[2] > 0.0 and a1[-1] == -1.0
    assert fsm.state == FSMState.RECOVERING

    # Stage 2: proportional move toward home (-0.20, 0.00, 1.18) from (-0.05, 0.20, 1.05)
    far_obs = Observation(
        step=52, instruction="pick up bowl", ee_pos=(-0.05, 0.20, 1.05), gripper_width=1.0
    )
    a3 = fsm.pop_recovery_action(far_obs)
    assert a3 is not None
    assert a3[0] < 0.0 and a3[1] < 0.0 and a3[2] > 0.0 and a3[-1] == -1.0

    # Early exit back to NORMAL once within reanchor_tolerance of home pose
    near_obs = Observation(
        step=53,
        instruction="pick up bowl",
        ee_pos=tuple(np.array(home) + np.array([0.005, -0.005, 0.005])),
        gripper_width=1.0,
    )
    _ = fsm.pop_recovery_action(near_obs)
    assert fsm.state == FSMState.NORMAL
