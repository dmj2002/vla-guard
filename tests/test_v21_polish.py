"""Unit & integration tests for v2.1 production polish upgrades.

Covers:
  1. RemotePolicyClient /health metadata caching (model_id, policy_type, action_dim)
  2. OpenAICompatibleVLMReasoner short-backoff retry on transient HTTP failures
  3. RecoveryFSM exact pinhole camera depth 3D back-projection for VISUAL_SERVO_PREGRASP
  4. EvaluationRunner non-blocking async_vlm_diagnosis (holds pose while VLM runs in thread)
  5. EvaluationRunner temporal EMA action smoothing (preserving discrete gripper dims)
  6. Fine-grained EpisodeSummary attribution telemetry + loader comparison/attribution helpers
  7. Unified v2.1 portfolio HTML rendering (v1 vs v2.1 per-suite breakdown + plugin cards)
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from vla_guard.eval.loader import (
    ExperimentRun,
    build_cross_run_comparison_rows,
    compute_recovery_attribution,
)
from vla_guard.eval.report import render_portfolio_html
from vla_guard.eval.runner import EvaluationRunner
from vla_guard.guard.recovery_fsm import RecoveryConfig, RecoveryFSM
from vla_guard.guard.vlm_reasoner import BaseVLMReasoner, OpenAICompatibleVLMReasoner
from vla_guard.guard.watchdog import WatchdogConfig
from vla_guard.policy_server.base import BasePolicy
from vla_guard.policy_server.client import RemotePolicyClient
from vla_guard.policy_server.server import create_policy_app
from vla_guard.sandbox.ros2_wrapper import (
    InMemoryROS2Transport,
    ROS2SandboxEnv,
    ROS2TopicConfig,
)
from vla_guard.schemas import (
    ActionChunk,
    ControlMode,
    EpisodeSummary,
    FailureType,
    FSMState,
    ModeMetrics,
    Observation,
    PerturbationConfig,
    PromptPerturbationConfig,
    RecoveryPrimitive,
    RobotSpec,
    RunManifest,
    VisualPerturbationConfig,
    VLMDiagnosis,
    WatchdogAlert,
    WatchdogTrigger,
)


def _img(val: int = 120, size: int = 32) -> np.ndarray:
    return np.full((size, size, 3), val, dtype=np.uint8)


def test_remote_policy_client_caches_health_metadata() -> None:
    class _TaggedPolicy(BasePolicy):
        policy_type = "smolvla"
        action_dim = 7
        control_mode = ControlMode.DELTA_EEF_OSC.value

        def reset(self) -> None:
            return None

        def predict_chunk(self, obs: Observation, instruction: str) -> ActionChunk:
            return ActionChunk(actions=[[0.0] * 7], model_name="lerobot/smolvla_libero")

    app = create_policy_app(
        policy=_TaggedPolicy(),
        policy_name="lerobot/smolvla_libero",
        device="cuda",
    )
    tc = TestClient(app)
    client = RemotePolicyClient(base_url="http://testserver", http_client=tc)  # type: ignore[arg-type]
    health = client.health()
    assert health.policy_name == "lerobot/smolvla_libero"
    assert client.model_id == "lerobot/smolvla_libero"
    assert client.policy_type == "smolvla"
    assert client.action_dim == 7


def test_vlm_reasoner_retries_once_on_transient_error_without_fallback() -> None:
    attempts = 0

    def _flaky_handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(503, json={"error": "transient overload"})
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "failure_detected": True,
                                    "failure_type": "GRASP_MISS",
                                    "root_cause": "Recovered on retry.",
                                    "recovery_primitive": "RETREAT_AND_RETRY",
                                    "refined_prompt": "pick up the bowl",
                                    "confidence": 0.94,
                                }
                            )
                        }
                    }
                ]
            },
        )

    mock_http = httpx.Client(transport=httpx.MockTransport(_flaky_handler))
    reasoner = OpenAICompatibleVLMReasoner(
        base_url="http://mock-vlm.local/v1",
        api_key="test",
        model="gpt-4o-mini",
        stream=False,
        max_retries=1,
        retry_backoff_seconds=0.0,
        http_client=mock_http,
    )
    alert = WatchdogAlert(step=50, trigger=WatchdogTrigger.STAGNATION, score=0.001, details="stuck")
    obs = Observation(
        step=50,
        instruction="pick up the bowl",
        ee_pos=(0.0, 0.0, 0.2),
        gripper_width=1.0,
        rgb_overview=_img(120),
    )
    diag = reasoner.diagnose("pick up the bowl", alert, [("1. Start", _img(120))], obs)
    assert attempts == 2
    assert diag.root_cause == "Recovered on retry."
    assert "fallback" not in diag.root_cause.lower()
    mock_http.close()


def test_recovery_fsm_pinhole_depth_3d_backprojection() -> None:
    fsm = RecoveryFSM(
        RecoveryConfig(
            control_mode=ControlMode.DELTA_EEF_OSC,
            action_dim=7,
            max_spatial_offset=0.20,
            pregrasp_hover_clearance=0.08,
        )
    )
    fsm.reset("pick bowl", home_ee_pos=(0.0, 0.0, 0.35))

    # 100x100 depth map at z_c = 0.50m; fx = fy = 200 px, cx = cy = 50 px
    # Target box centered at u=70 px (cx_norm=0.70), v=30 px (cy_norm=0.30)
    # cam_dx = (70 - 50) * 0.5 / 200 = +0.05m -> workspace dy = -0.05m
    # cam_dy = (30 - 50) * 0.5 / 200 = -0.05m -> workspace dx = +0.05m
    depth = np.full((100, 100), 0.50, dtype=np.float32)
    obs = Observation(
        step=30,
        instruction="pick bowl",
        ee_pos=(0.0, 0.0, 0.25),
        gripper_width=1.0,
        depth_overview=depth,
        camera_intrinsics={"fx": 200.0, "fy": 200.0, "cx": 50.0, "cy": 50.0},
    )
    diag = VLMDiagnosis(
        failure_detected=True,
        failure_type=FailureType.SLIP_DROP,
        root_cause="Target shifted.",
        recovery_primitive=RecoveryPrimitive.VISUAL_SERVO_PREGRASP,
        target_bbox_norm=[0.20, 0.60, 0.40, 0.80],
        confidence=0.95,
    )
    assert fsm.handle_diagnosis(diag, obs) == FSMState.RECOVERING
    assert fsm._target_ee_pos is not None
    assert fsm._target_ee_pos[0] == pytest.approx(0.05, abs=1e-4)
    assert fsm._target_ee_pos[1] == pytest.approx(-0.05, abs=1e-4)


def test_async_vlm_diagnosis_and_ema_smoothing_and_attribution_telemetry() -> None:
    # A. Non-blocking async VLM keeps sending HOLD actions while VLM thinks in background thread
    class _SlowAbortVLM(BaseVLMReasoner):
        model_name = "slow_async_vlm"

        def diagnose(
            self,
            instruction: str,
            alert: WatchdogAlert,
            keyframes: list[tuple[str, Any]],
            current_obs: Observation,
            attempt_history: Any = None,
        ) -> VLMDiagnosis:
            time.sleep(0.06)
            return VLMDiagnosis(
                failure_detected=True,
                failure_type=FailureType.UNRECOVERABLE,
                root_cause="Async abort after non-blocking hold.",
                recovery_primitive=RecoveryPrimitive.ABORT_SAFE,
                confidence=0.99,
            )

    class _OscillatingPolicy(BasePolicy):
        action_dim = 7

        def __init__(self) -> None:
            self.step = 0

        def reset(self) -> None:
            self.step = 0

        def predict_chunk(self, obs: Observation, instruction: str) -> ActionChunk:
            self.step += 1
            sign = 1.0 if self.step % 2 == 0 else -1.0
            return ActionChunk(actions=[[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, sign]])

    transport = InMemoryROS2Transport(initial_qpos=[0.0] * 7, action_dim=7)
    ros_env = ROS2SandboxEnv(
        topics=ROS2TopicConfig(),
        robot_spec=RobotSpec(
            name="ros2_async_test",
            control_mode=ControlMode.DELTA_EEF_OSC,
            control_hz=20.0,
            action_dim=7,
            gripper_indices=[-1],
        ),
        max_steps=40,
        transport=transport,
    )
    # Slow down step slightly so async thread finishes within a few hold ticks
    orig_step = ros_env.step

    def _paced_step(act: list[float]) -> tuple[Observation, bool, dict[str, object]]:
        time.sleep(0.015)
        return orig_step(act)

    ros_env.step = _paced_step  # type: ignore[method-assign]

    runner = EvaluationRunner(
        env=ros_env,
        policy=_OscillatingPolicy(),
        reasoner=_SlowAbortVLM(),
        watchdog_config=WatchdogConfig(
            window_size=5,
            stagnation_min_displacement=0.05,
            joint_stagnation_min_norm=10.0,
        ),
        async_vlm_diagnosis=True,
        action_ema_alpha=0.5,
        max_steps=30,
    )
    ep = runner.run_episode(
        episode_id=0,
        task="pick bolt",
        seed=0,
        perturbation_cfg=PerturbationConfig(enabled=False),
        guard_mode="full_vla_guard",
    )
    assert ep.aborted_safe is True
    assert ep.mid_episode_vlm_calls == 1
    assert transport.estopped is True

    # B. Verify fine-grained grounding_calls + perception_hold_steps telemetry on mock env
    ood = PerturbationConfig(
        enabled=True,
        visual=VisualPerturbationConfig(
            enabled=True,
            brightness_delta=-0.92,
            occlusion_prob=1.0,
            occlusion_patch_ratio=0.70,
            active_until_step=5,
        ),
        prompt=PromptPerturbationConfig(enabled=True, paraphrase_style="distractor_clauses"),
    )
    ep2 = EvaluationRunner(max_steps=120, action_ema_alpha=0.8).run_episode(
        episode_id=1,
        task="pick up the bowl",
        seed=42,
        perturbation_cfg=ood,
        guard_mode="full_vla_guard",
    )
    assert ep2.success is True
    assert ep2.grounding_calls == 1
    assert ep2.perception_hold_steps >= 5


def test_loader_comparison_attribution_and_v21_portfolio_html(tmp_path: Path) -> None:
    run = ExperimentRun(
        name="libero_v21",
        path=tmp_path,
        manifest=RunManifest(
            experiment_name="libero_v21",
            env_backend="libero",
            policy_type="smolvla",
            model_id="lerobot/smolvla_libero",
            vlm_model="qwen3.8-omni-flash",
            is_simulated_3d=True,
        ),
        metrics=[
            ModeMetrics(
                mode="clean_baseline",
                num_episodes=10,
                success_rate=0.8,
                safe_abort_rate=0.0,
                recovery_success_rate=0.0,
                avg_steps=120.0,
                avg_watchdog_alerts=0.0,
                avg_vlm_calls=0.0,
                mean_policy_latency_ms=800.0,
            ),
            ModeMetrics(
                mode="ood_no_guard",
                num_episodes=10,
                success_rate=0.0,
                safe_abort_rate=0.0,
                recovery_success_rate=0.0,
                avg_steps=340.0,
                avg_watchdog_alerts=0.0,
                avg_vlm_calls=0.0,
                mean_policy_latency_ms=800.0,
            ),
            ModeMetrics(
                mode="full_vla_guard",
                num_episodes=10,
                success_rate=0.7,
                safe_abort_rate=0.0,
                recovery_success_rate=0.7,
                avg_steps=200.0,
                avg_watchdog_alerts=0.4,
                avg_vlm_calls=1.4,
                mean_policy_latency_ms=820.0,
            ),
        ],
        episodes=[
            EpisodeSummary(
                episode_id=0,
                task="t0",
                mode="full_vla_guard",
                success=True,
                steps=150,
                vlm_calls=1,
                grounding_calls=1,
                perception_hold_steps=55,
                recoveries_attempted=0,
                recovered_after_failure=True,
            ),
            EpisodeSummary(
                episode_id=1,
                task="t1",
                mode="full_vla_guard",
                success=True,
                steps=220,
                vlm_calls=2,
                grounding_calls=1,
                mid_episode_vlm_calls=1,
                perception_hold_steps=55,
                recoveries_attempted=1,
                recovered_after_failure=True,
            ),
        ],
    )
    rows = build_cross_run_comparison_rows([run])
    assert len(rows) == 1
    assert rows[0]["Backend"] == "libero"
    assert rows[0]["Policy"] == "lerobot/smolvla_libero"
    assert rows[0]["Guard Gain (pp)"] == 70.0

    attrib = compute_recovery_attribution(run)
    assert attrib["proactive_rescued"] == 1
    assert attrib["mid_episode_rescued"] == 1
    assert attrib["avg_perception_hold_steps"] == 55.0

    v1_metrics = [
        ModeMetrics(
            mode="full_vla_guard",
            num_episodes=10,
            success_rate=0.2,
            safe_abort_rate=0.1,
            recovery_success_rate=0.2,
            avg_steps=340.0,
            avg_watchdog_alerts=1.9,
            avg_vlm_calls=1.9,
            mean_policy_latency_ms=800.0,
        )
    ]
    html = render_portfolio_html(
        recovery_metrics=run.metrics,
        v1_recovery_metrics=v1_metrics,
        per_suite_v2={
            "suites": {
                "libero_object": {
                    "metrics": [
                        {"mode": "clean_baseline", "num_episodes": 10, "success_rate": 0.8},
                        {"mode": "ood_no_guard", "num_episodes": 10, "success_rate": 0.0},
                        {
                            "mode": "full_vla_guard",
                            "num_episodes": 10,
                            "success_rate": 0.7,
                            "avg_vlm_calls": 1.7,
                        },
                    ]
                }
            }
        },
        per_suite_v1={
            "suites": {
                "libero_object": {
                    "metrics": [{"mode": "full_vla_guard", "num_episodes": 10, "success_rate": 0.0}]
                }
            }
        },
    )
    assert "VLA-Guard v1" in html
    assert "VLA-Guard v2.3" in html
    assert "+70.0 pp" in html
    assert "Multi-Environment, Multi-VLA" in html
