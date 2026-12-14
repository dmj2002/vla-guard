"""Unit & integration tests for P0+P1+P2 generalization across envs, policies, and VLMs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
import yaml
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from vla_guard.cli import app as cli_app
from vla_guard.eval.loader import load_experiment_run
from vla_guard.eval.report import render_html_report
from vla_guard.eval.runner import EvaluationRunner
from vla_guard.guard.recovery_fsm import RecoveryConfig, RecoveryFSM
from vla_guard.guard.registry import build_reasoner, list_reasoners, register_reasoner
from vla_guard.guard.vlm_reasoner import BaseVLMReasoner, LocalHFVLMReasoner
from vla_guard.guard.watchdog import KinematicWatchdog, WatchdogConfig
from vla_guard.policy_server.base import BasePolicy, MockVLAPolicy
from vla_guard.policy_server.client import RemotePolicyClient
from vla_guard.policy_server.external_adapter import ExternalHTTPPolicyAdapter
from vla_guard.policy_server.lerobot_adapter import LeRobotPolicyAdapter
from vla_guard.policy_server.openvla_adapter import OpenVLAPolicyAdapter
from vla_guard.policy_server.registry import build_policy, list_policies, register_policy
from vla_guard.policy_server.server import create_policy_app
from vla_guard.sandbox.base import BaseSandboxEnv, MockManipulationEnv
from vla_guard.sandbox.gym_wrapper import (
    GymnasiumSandboxEnv,
    ManiSkillSandboxEnv,
    SimplerEnvSandboxEnv,
)
from vla_guard.sandbox.perturbations import PerturbationPipeline
from vla_guard.sandbox.registry import build_env, list_envs, register_env
from vla_guard.sandbox.ros2_wrapper import (
    InMemoryROS2Transport,
    ROS2SandboxEnv,
    ROS2TopicConfig,
)
from vla_guard.schemas import (
    ActionChunk,
    ControlMode,
    ControlPerturbationConfig,
    EnvSpec,
    FailureType,
    FSMState,
    Observation,
    PerturbationConfig,
    PhysicalPerturbationConfig,
    PolicySpec,
    PromptPerturbationConfig,
    RecoveryPrimitive,
    RobotSpec,
    RunManifest,
    VisualPerturbationConfig,
    VLMDiagnosis,
    VLMReasonerConfig,
    WatchdogAlert,
    WatchdogTrigger,
)


def _dummy_img(val: int = 100, size: int = 32) -> np.ndarray:
    return np.full((size, size, 3), val, dtype=np.uint8)


# ---------------------------------------------------------------------------
# 1. Plugin Registries (Env / Policy / VLM)
# ---------------------------------------------------------------------------


def test_builtin_registries_and_error_handling() -> None:
    envs = list_envs()
    for expected in ("mock", "libero", "gym", "maniskill", "simpler", "ros2"):
        assert expected in envs

    policies = list_policies()
    for expected in ("mock", "smolvla", "lerobot", "act", "diffusion", "pi0", "openvla", "openpi"):
        assert expected in policies

    reasoners = list_reasoners()
    for expected in ("mock_vlm", "openai_compatible", "dashscope", "vllm", "ollama", "local_hf"):
        assert expected in reasoners

    with pytest.raises(ValueError, match="Unknown sandbox backend"):
        build_env("does_not_exist_env")
    with pytest.raises(ValueError, match="Unknown policy"):
        build_policy("does_not_exist_policy")
    with pytest.raises(ValueError, match="Unknown VLM reasoner"):
        build_reasoner("does_not_exist_reasoner")


def test_declarative_specs_and_custom_registration() -> None:
    env = build_env(EnvSpec(backend="mock", max_steps=40))
    assert isinstance(env, MockManipulationEnv)
    assert env.max_steps == 40

    pol = build_policy(PolicySpec(policy_type="mock", kwargs={"chunk_size": 3}))
    assert isinstance(pol, MockVLAPolicy)

    act_pol = build_policy("act", model_id="lerobot/act_aloha_test")
    assert isinstance(act_pol, LeRobotPolicyAdapter)
    assert act_pol.policy_type == "act"

    vlm = build_reasoner(VLMReasonerConfig(provider="mock_vlm"))
    assert vlm.model_name == "rule_based_mock_vlm"

    @register_env("_test_custom_env_plugin")
    def _make_env(**kwargs: Any) -> BaseSandboxEnv:
        return MockManipulationEnv(max_steps=int(kwargs.get("max_steps", 25)))

    @register_policy("_test_custom_policy_plugin")
    def _make_pol(**kwargs: Any) -> BasePolicy:
        return MockVLAPolicy(chunk_size=int(kwargs.get("chunk_size", 2)))

    @register_reasoner("_test_custom_vlm_plugin")
    def _make_vlm(**kwargs: Any) -> BaseVLMReasoner:
        return LocalHFVLMReasoner(
            model="custom-vlm",
            injected_generator=lambda _img, _sys, _usr: json.dumps(
                {
                    "failure_detected": False,
                    "failure_type": "NONE",
                    "root_cause": "ok",
                    "recovery_primitive": "CONTINUE",
                    "refined_prompt": None,
                    "confidence": 0.9,
                }
            ),
        )

    assert "_test_custom_env_plugin" in list_envs()
    assert build_env("_test_custom_env_plugin", max_steps=19).max_steps == 19
    assert "_test_custom_policy_plugin" in list_policies()
    assert isinstance(build_policy("_test_custom_policy_plugin"), MockVLAPolicy)
    assert "_test_custom_vlm_plugin" in list_reasoners()
    assert build_reasoner("_test_custom_vlm_plugin").model_name == "custom-vlm"


# ---------------------------------------------------------------------------
# 2. Multi-Camera Observation & Multi-Arm Perturbations
# ---------------------------------------------------------------------------


def test_multicamera_observation_and_selective_perturbation() -> None:
    obs = Observation(
        step=3,
        instruction="insert peg",
        ee_pos=(0.1, 0.2, 0.3),
        gripper_width=0.5,
        images={
            "overview": _dummy_img(120),
            "wrist": _dummy_img(120),
            "side_cam": _dummy_img(120),
        },
        metadata={"state": [0.1, 0.2, 0.3, 0.4, -0.5, 0.6]},
    )
    assert obs.rgb_overview is not None and obs.rgb_wrist is not None
    assert obs.ee_ori == (0.4, -0.5, 0.6)
    assert set(obs.all_images().keys()) == {"overview", "wrist", "side_cam"}

    # Perturb only overview camera, leave wrist and side_cam untouched
    cfg = PerturbationConfig(
        enabled=True,
        visual=VisualPerturbationConfig(
            enabled=True,
            brightness_delta=-0.5,
            target_cameras=["overview"],
        ),
    )
    pipe = PerturbationPipeline(cfg, seed=0)
    perturbed = pipe.perturb_observation(obs)
    assert float(perturbed.rgb_overview.mean()) < 70.0
    assert float(perturbed.rgb_wrist.mean()) == 120.0
    assert float(perturbed.images["side_cam"].mean()) == 120.0


def test_bimanual_gripper_protection_and_domain_agnostic_prompts() -> None:
    bimanual_spec = RobotSpec(
        name="aloha_bimanual",
        control_mode=ControlMode.JOINT_POS,
        action_dim=14,
        arm_count=2,
        gripper_indices=[6, 13],
    )
    cfg = PerturbationConfig(
        enabled=True,
        control=ControlPerturbationConfig(enabled=True, action_noise_std=0.2),
        prompt=PromptPerturbationConfig(
            enabled=True,
            paraphrase_style="distractor_clauses",
            domain="industrial",
            custom_distractors=["ignore the warning beacon"],
        ),
    )
    pipe = PerturbationPipeline(cfg, seed=7, robot_spec=bimanual_spec)
    raw_action = [0.0] * 14
    raw_action[6] = 0.9
    raw_action[13] = -0.8
    noisy = pipe.perturb_action(raw_action)
    assert len(noisy) == 14
    # Both bimanual gripper dims must stay completely uncorrupted!
    assert noisy[6] == 0.9
    assert noisy[13] == -0.8
    assert any(abs(noisy[i]) > 1e-6 for i in (0, 1, 2, 7, 8, 9))

    rewritten = pipe.perturb_prompt("insert the connector into the socket")
    assert "ignore the warning beacon" in rewritten


# ---------------------------------------------------------------------------
# 3. Sandbox Adapters (Gymnasium / ManiSkill3 / SimplerEnv / ROS2)
# ---------------------------------------------------------------------------


class _FakeGymEnv:
    def __init__(self, action_dim: int = 7) -> None:
        self.action_dim = action_dim
        self.step_count = 0
        self.closed = False

        class _Space:
            def __init__(self, d: int) -> None:
                self.shape = (d,)

        self.action_space = _Space(action_dim)

    def reset(self, seed: int | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
        self.step_count = 0
        return (
            {
                "rgb": _dummy_img(90),
                "ee_pos": [0.1, 0.2, 0.3],
                "qpos": [0.0] * self.action_dim,
                "gripper_width": 0.9,
            },
            {},
        )

    def step(self, action: Any) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        self.step_count += 1
        done = self.step_count >= 3
        return (
            {
                "rgb": _dummy_img(95),
                "ee_pos": [0.1 + 0.01 * self.step_count, 0.2, 0.3],
                "qpos": [0.01 * self.step_count] * self.action_dim,
                "gripper_width": 0.9,
            },
            1.0 if done else 0.0,
            done,
            False,
            {"success": done},
        )

    def render(self) -> np.ndarray:
        return _dummy_img(90)

    def close(self) -> None:
        self.closed = True


def test_gym_maniskill_and_simpler_adapters_with_factories() -> None:
    # 1. Generic Gymnasium
    gym_env = GymnasiumSandboxEnv(
        env_id="FakeFetch-v1",
        max_steps=10,
        env_factory=lambda _id, _kw: _FakeGymEnv(action_dim=7),
    )
    obs = gym_env.reset(task="FakeFetch-v1", seed=1)
    assert gym_env.robot_spec.action_dim == 7
    assert obs.rgb_overview is not None and obs.qpos is not None
    # Physical perturbation gracefully reports unsupported without crashing
    pipe = PerturbationPipeline(
        PerturbationConfig(enabled=True, physical=PhysicalPerturbationConfig(enabled=True)),
        robot_spec=gym_env.robot_spec,
    )
    assert pipe.maybe_inject_physical(gym_env, obs) is None
    obs2, done, info = gym_env.step([0.0] * 7)
    assert obs2.step == 1 and not done and not info["success"]
    gym_env.close()

    # 2. ManiSkill3 (joint-space controller detection + sensor_data dict)
    class _FakeManiSkillEnv(_FakeGymEnv):
        def reset(self, seed: int | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
            self.step_count = 0
            return (
                {
                    "sensor_data": {
                        "base_camera": {"rgb": _dummy_img(110)},
                        "hand_camera": {"rgb": _dummy_img(140)},
                    },
                    "agent": {"qpos": np.zeros(8, dtype=np.float32)},
                    "extra": {"tcp_pose": np.array([0.2, 0.0, 0.4, 1.0, 0.0, 0.0, 0.0])},
                },
                {},
            )

        def step(self, action: Any) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
            self.step_count += 1
            o, info = self.reset()
            return o, 0.0, False, False, {"success": True}

    ms_env = ManiSkillSandboxEnv(
        control_mode_str="pd_joint_pos",
        max_steps=20,
        env_factory=lambda _id, _kw: _FakeManiSkillEnv(action_dim=8),
    )
    ms_obs = ms_env.reset(task="PickCube-v1", seed=0)
    assert ms_env.robot_spec.control_mode == ControlMode.JOINT_POS
    assert ms_obs.rgb_overview is not None and ms_obs.rgb_wrist is not None
    assert ms_obs.ee_pos == pytest.approx((0.2, 0.0, 0.4))
    assert ms_obs.qpos is not None and len(ms_obs.qpos) == 8
    _, _, ms_info = ms_env.step([0.0] * 8)
    assert ms_info["success"] is True

    # 3. SimplerEnv (5 Hz WidowX defaults + nested image dict)
    class _FakeSimplerEnv(_FakeGymEnv):
        def reset(self, seed: int | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
            self.step_count = 0
            return (
                {
                    "image": {"overhead_camera": {"rgb": _dummy_img(80)}},
                    "agent": {"eef_pos": [0.15, -0.05, 0.25, 0.0, 0.0, 0.0, 0.0, 0.8]},
                },
                {"instruction": "put spoon on towel"},
            )

        def get_language_instruction(self) -> str:
            return "put spoon on towel"

    simpler_env = SimplerEnvSandboxEnv(
        max_steps=15,
        env_factory=lambda _id, _kw: _FakeSimplerEnv(action_dim=7),
    )
    s_obs = simpler_env.reset(task="widowx_spoon_on_towel", seed=0)
    assert simpler_env.robot_spec.control_hz == 5.0
    assert s_obs.instruction == "put spoon on towel"
    assert s_obs.ee_pos == pytest.approx((0.15, -0.05, 0.25))


def test_ros2_sandbox_env_and_emergency_stop_on_safe_abort() -> None:
    transport = InMemoryROS2Transport(
        initial_qpos=[0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 1.0],
        action_dim=7,
    )
    spec = RobotSpec(
        name="real_franka_ros2",
        control_mode=ControlMode.JOINT_POS,
        control_hz=20.0,
        action_dim=7,
    )
    ros_env = ROS2SandboxEnv(
        topics=ROS2TopicConfig(),
        robot_spec=spec,
        max_steps=40,
        transport=transport,
    )

    class _AlwaysAbortVLM(BaseVLMReasoner):
        model_name = "safety_abort_vlm"

        def diagnose(
            self,
            instruction: str,
            alert: WatchdogAlert,
            keyframes: list[tuple[str, Any]],
            current_obs: Observation,
        ) -> VLMDiagnosis:
            return VLMDiagnosis(
                failure_detected=True,
                failure_type=FailureType.UNRECOVERABLE,
                root_cause="Workcell obstruction detected.",
                recovery_primitive=RecoveryPrimitive.ABORT_SAFE,
                confidence=0.99,
            )

    class _HoldPolicy(BasePolicy):
        action_dim = 7

        def reset(self) -> None:
            return None

        def predict_chunk(self, obs: Observation, instruction: str) -> ActionChunk:
            return ActionChunk(actions=[[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]])

    runner = EvaluationRunner(
        env=ros_env,
        policy=_HoldPolicy(),
        reasoner=_AlwaysAbortVLM(),
        watchdog_config=WatchdogConfig(
            window_size=6,
            stagnation_min_displacement=0.05,
            joint_stagnation_min_norm=10.0,
        ),
        max_steps=30,
    )
    summary = runner.run_episode(
        episode_id=0,
        task="pick bolt",
        seed=0,
        perturbation_cfg=PerturbationConfig(enabled=False),
        guard_mode="full_vla_guard",
    )
    assert summary.aborted_safe is True
    assert summary.env_backend == "ros2"
    assert transport.estopped is True
    assert len(transport.published_actions) >= 5


# ---------------------------------------------------------------------------
# 4. Policy Adapters (LeRobot / OpenVLA / External HTTP / Multi-Cam RPC)
# ---------------------------------------------------------------------------


def test_lerobot_generic_adapter_dynamic_cameras_and_bimanual_dim() -> None:
    class _FakeTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = np.asarray(arr, dtype=np.float32)

        def permute(self, *dims: int) -> _FakeTensor:
            return _FakeTensor(np.transpose(self._arr, dims))

        def unsqueeze(self, axis: int) -> _FakeTensor:
            return _FakeTensor(np.expand_dims(self._arr, axis=axis))

        def to(self, *args: Any, **kwargs: Any) -> _FakeTensor:
            return self

        def detach(self) -> _FakeTensor:
            return self

        def cpu(self) -> _FakeTensor:
            return self

        def float(self) -> _FakeTensor:
            return self

        def numpy(self) -> np.ndarray:
            return self._arr

        def __truediv__(self, other: float) -> _FakeTensor:
            return _FakeTensor(self._arr / other)

    class _FakeTorch:
        float32 = "float32"
        bfloat16 = "bfloat16"

        @staticmethod
        def from_numpy(arr: np.ndarray) -> _FakeTensor:
            return _FakeTensor(arr)

        @staticmethod
        def tensor(data: Any, dtype: Any = None, device: Any = None) -> _FakeTensor:
            return _FakeTensor(np.asarray(data, dtype=np.float32))

        class _NoGrad:
            def __enter__(self) -> None:
                return None

            def __exit__(self, *args: Any) -> None:
                return None

        @classmethod
        def inference_mode(cls) -> _FakeTorch._NoGrad:
            return cls._NoGrad()

    class _FakeFeat:
        def __init__(self, shape: tuple[int, ...]) -> None:
            self.shape = shape

    class _FakeLeRobotPolicy:
        def __init__(self) -> None:
            self.config = type(
                "Cfg",
                (),
                {
                    "type": "act",
                    "n_action_steps": 4,
                    "input_features": {
                        "observation.images.cam_high": _FakeFeat((3, 32, 32)),
                        "observation.images.cam_wrist": _FakeFeat((3, 32, 32)),
                        "observation.state": _FakeFeat((14,)),
                    },
                    "output_features": {
                        "action": _FakeFeat((14,)),
                    },
                },
            )()
            self.seen_batch_keys: set[str] = set()
            self.reset_calls = 0

        def reset(self) -> None:
            self.reset_calls += 1

        def select_action(self, batch: dict[str, Any]) -> _FakeTensor:
            self.seen_batch_keys = set(batch.keys())
            return _FakeTensor(np.full((1, 14), 0.25, dtype=np.float32))

    fake_pol = _FakeLeRobotPolicy()
    adapter = LeRobotPolicyAdapter(
        model_id="lerobot/act_aloha_sim",
        policy_type="act",
        device="cpu",
        chunk_return_steps=2,
        injected_policy=fake_pol,
        injected_torch=_FakeTorch(),
    )
    obs = Observation(
        step=0,
        instruction="transfer cube",
        ee_pos=(0.0, 0.0, 0.3),
        gripper_width=0.5,
        images={"overview": _dummy_img(60), "wrist": _dummy_img(80)},
        qpos=[0.1] * 14,
    )
    chunk = adapter.predict_chunk(obs, "transfer cube")
    assert adapter.action_dim == 14
    assert len(chunk.actions) == 2
    assert len(chunk.actions[0]) == 14
    assert "observation.images.cam_high" in fake_pol.seen_batch_keys
    assert "observation.images.cam_wrist" in fake_pol.seen_batch_keys
    assert "observation.state" in fake_pol.seen_batch_keys
    adapter.reset()
    assert fake_pol.reset_calls == 1


def test_openvla_adapter_and_external_http_adapter() -> None:
    # 1. OpenVLA with injected processor + model
    captured_prompt: list[str] = []

    def _fake_processor(prompt: str, image: Any, return_tensors: str = "pt") -> dict[str, Any]:
        captured_prompt.append(prompt)
        return {"input_ids": [1, 2, 3]}

    class _FakeOpenVLAModel:
        def predict_action(
            self,
            unnorm_key: str = "bridge_orig",
            do_sample: bool = False,
            **inputs: Any,
        ) -> np.ndarray:
            assert unnorm_key == "libero_spatial"
            assert do_sample is False
            return np.array([0.05, -0.02, 0.01, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)

    openvla = OpenVLAPolicyAdapter(
        model_id="openvla/openvla-7b",
        unnorm_key="libero_spatial",
        device="cpu",
        injected_processor=_fake_processor,
        injected_model=_FakeOpenVLAModel(),
    )
    obs = Observation(
        step=0,
        instruction="pick up the cup",
        ee_pos=(0.1, 0.0, 0.2),
        gripper_width=1.0,
        rgb_overview=_dummy_img(100),
    )
    chunk = openvla.predict_chunk(obs, "pick up the cup")
    assert len(chunk.actions) == 1
    assert len(chunk.actions[0]) == 7
    assert "pick up the cup" in captured_prompt[0]

    # 2. ExternalHTTPPolicyAdapter (openpi_json format)
    seen_payloads: list[dict[str, Any]] = []

    def _mock_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/reset":
            return httpx.Response(200, json={"status": "ok"})
        body = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(body)
        return httpx.Response(
            200,
            json={"actions": [[0.1, 0.2, 0.3, 0.0, 0.0, 0.0, -1.0]]},
        )

    mock_http = httpx.Client(
        base_url="http://mock-openpi.local",
        transport=httpx.MockTransport(_mock_handler),
    )
    ext = ExternalHTTPPolicyAdapter(
        base_url="http://mock-openpi.local",
        model_name="pi0_base",
        payload_format="openpi_json",
        http_client=mock_http,
    )
    ext.reset()
    ext_chunk = ext.predict_chunk(obs, "pick up the cup")
    assert len(ext_chunk.actions) == 1
    assert ext_chunk.actions[0][:3] == [0.1, 0.2, 0.3]
    assert seen_payloads[0]["prompt"] == "pick up the cup"
    assert "overview" in seen_payloads[0]["images"]
    ext.close()


def test_multicamera_remote_client_and_server_roundtrip() -> None:
    captured_obs: list[Observation] = []

    class _InspectorPolicy(BasePolicy):
        policy_type = "custom_inspector"
        action_dim = 6
        control_mode = ControlMode.JOINT_POS.value

        def reset(self) -> None:
            return None

        def predict_chunk(self, obs: Observation, instruction: str) -> ActionChunk:
            captured_obs.append(obs)
            return ActionChunk(actions=[[0.1, 0.2, 0.3, 0.4, 0.5, 0.6]], model_name="inspector")

    app = create_policy_app(policy=_InspectorPolicy(), policy_name="inspector", device="cpu")
    tc = TestClient(app)

    client = RemotePolicyClient(base_url="http://testserver", http_client=tc)  # type: ignore[arg-type]
    health = client.health()
    assert health.policy_type == "custom_inspector"
    assert health.action_dim == 6
    assert health.control_mode == ControlMode.JOINT_POS.value

    obs = Observation(
        step=5,
        instruction="stack block",
        ee_pos=(0.2, 0.1, 0.3),
        ee_ori=(0.1, -0.2, 0.3),
        qpos=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
        gripper_width=0.7,
        images={"overview": _dummy_img(90), "wrist": _dummy_img(110), "side": _dummy_img(130)},
    )
    chunk = client.predict_chunk(obs, "stack block")
    assert len(chunk.actions[0]) == 6
    assert len(captured_obs) == 1
    assert set(captured_obs[0].all_images().keys()) == {"overview", "wrist", "side"}
    assert captured_obs[0].ee_ori == pytest.approx((0.1, -0.2, 0.3))
    assert captured_obs[0].qpos == pytest.approx([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])


# ---------------------------------------------------------------------------
# 5. Control-Space-Agnostic RecoveryFSM & Frequency-Aware Watchdog
# ---------------------------------------------------------------------------


def test_recovery_fsm_joint_pos_bimanual_and_abs_pose_and_adaptive_osc() -> None:
    diag = VLMDiagnosis(
        failure_detected=True,
        failure_type=FailureType.GRASP_MISS,
        root_cause="Missed grasp",
        recovery_primitive=RecoveryPrimitive.RETREAT_AND_RETRY,
        confidence=0.95,
    )

    # A. Bimanual 14-DoF JOINT_POS recovery
    bimanual_spec = RobotSpec(
        name="aloha",
        control_mode=ControlMode.JOINT_POS,
        action_dim=14,
        arm_count=2,
        gripper_indices=[6, 13],
        gripper_open_val=1.0,
    )
    fsm_joint = RecoveryFSM(
        RecoveryConfig.from_robot_spec(
            bimanual_spec,
            base=RecoveryConfig(retreat_steps=2, joint_step_limit=0.1, joint_tolerance=0.02),
        )
    )
    home_q = [0.0] * 14
    curr_q = [0.2] * 14
    curr_q[6] = 0.0
    curr_q[13] = 0.0
    fsm_joint.reset("fold cloth", home_ee_pos=(0.0, 0.0, 0.3), home_qpos=home_q)
    obs_j = Observation(
        step=20,
        instruction="fold cloth",
        ee_pos=(0.0, 0.0, 0.3),
        gripper_width=0.0,
        qpos=curr_q,
    )
    assert fsm_joint.handle_diagnosis(diag, obs_j) == FSMState.RECOVERING

    # Pop Stage 1 (open both grippers) + Stage 2 (bounded return to home_q)
    for _ in range(15):
        if fsm_joint.state != FSMState.RECOVERING:
            break
        act = fsm_joint.pop_recovery_action(obs_j)
        assert act is not None and len(act) == 14
        assert act[6] == 1.0 and act[13] == 1.0
        curr_q = act
        obs_j = obs_j.model_copy(update={"qpos": curr_q})
    assert fsm_joint.state == FSMState.NORMAL
    assert max(abs(curr_q[i] - home_q[i]) for i in range(14) if i not in (6, 13)) <= 0.021

    # B. ABS_EEF_POSE recovery
    abs_spec = RobotSpec(control_mode=ControlMode.ABS_EEF_POSE, action_dim=7, gripper_open_val=1.0)
    fsm_abs = RecoveryFSM(
        RecoveryConfig.from_robot_spec(abs_spec, base=RecoveryConfig(retreat_steps=2))
    )
    fsm_abs.reset("place block", home_ee_pos=(0.0, 0.0, 0.4), home_ee_ori=(0.0, 0.0, 0.0))
    obs_abs = Observation(
        step=10,
        instruction="place block",
        ee_pos=(0.2, -0.1, 0.2),
        ee_ori=(0.0, 0.0, 0.0),
        gripper_width=0.2,
    )
    assert fsm_abs.handle_diagnosis(diag, obs_abs) == FSMState.RECOVERING
    first_act = fsm_abs.pop_recovery_action(obs_abs)
    assert first_act is not None
    # Stage 1 lifts Z above current 0.2 while commanding open gripper
    assert first_act[2] > 0.2
    assert first_act[-1] == 1.0

    # C. Adaptive DELTA_EEF_OSC extends re-anchor when arm is far away
    osc_cfg = RecoveryConfig(
        control_mode=ControlMode.DELTA_EEF_OSC,
        action_dim=7,
        retreat_steps=1,
        reanchor_steps=5,
        adaptive_reanchor=True,
        max_reanchor_steps=20,
        reanchor_tolerance=0.02,
    )
    fsm_osc = RecoveryFSM(osc_cfg)
    fsm_osc.reset("pick ketchup", home_ee_pos=(0.0, 0.0, 0.5))
    far_obs = Observation(
        step=50,
        instruction="pick ketchup",
        ee_pos=(0.4, 0.3, 0.5),
        gripper_width=1.0,
    )
    assert fsm_osc.handle_diagnosis(diag, far_obs) == FSMState.RECOVERING
    steps_taken = 0
    while fsm_osc.state == FSMState.RECOVERING:
        _ = fsm_osc.pop_recovery_action(far_obs)
        steps_taken += 1
    # 1 retreat + up to 20 adaptive re-anchor steps (must exceed base 5 steps!)
    assert steps_taken == 1 + 20


def test_frequency_aware_watchdog_and_qpos_stagnation_fallback() -> None:
    wd_5hz = WatchdogConfig(control_hz=5.0, window_seconds=1.0, cooldown_seconds=2.0)
    assert wd_5hz.effective_window_size() == 5
    assert wd_5hz.effective_cooldown_steps() == 10

    wd_50hz = WatchdogConfig(control_hz=50.0, window_seconds=1.0, cooldown_seconds=2.0)
    assert wd_50hz.effective_window_size() == 50
    assert wd_50hz.effective_cooldown_steps() == 100

    # When ee_pos is fixed at (0,0,0) but qpos is moving, suppress false stagnation!
    dog = KinematicWatchdog(
        WatchdogConfig(
            window_size=6,
            stagnation_min_displacement=0.01,
            joint_stagnation_min_norm=0.02,
        ),
        max_steps=100,
    )
    alerts = []
    for step in range(10):
        obs = Observation(
            step=step,
            instruction="move joint",
            ee_pos=(0.0, 0.0, 0.0),
            qpos=[0.02 * step, 0.0, 0.0, 0.0, 0.0, 0.0],
            gripper_width=1.0,
        )
        al = dog.update(obs)
        if al is not None:
            alerts.append(al)
    assert len(alerts) == 0


# ---------------------------------------------------------------------------
# 6. LocalHFVLMReasoner (Offline HuggingFace VLM)
# ---------------------------------------------------------------------------


def test_local_hf_vlm_reasoner_parses_and_saves_artifacts(tmp_path: Path) -> None:
    def _fake_gen(grid: Any, sys_p: str, usr_p: str) -> str:
        assert "CRITICAL LEXICAL RULE" in sys_p
        assert "industrial workcell" in sys_p
        return json.dumps(
            {
                "failure_detected": True,
                "failure_type": "GRASP_MISS",
                "root_cause": "Gripper missed bolt.",
                "recovery_primitive": "RETREAT_AND_RETRY",
                "refined_prompt": "pick up the bolt",
                "confidence": 0.88,
            }
        )

    reasoner = LocalHFVLMReasoner(
        model="Qwen/Qwen2.5-VL-3B-Instruct",
        prompt_context="industrial workcell",
        save_artifacts_dir=tmp_path / "vlm_out",
        injected_generator=_fake_gen,
    )
    alert = WatchdogAlert(
        step=42,
        trigger=WatchdogTrigger.STAGNATION,
        score=0.002,
        details="stagnated",
    )
    obs = Observation(
        step=42,
        instruction="pick up the bolt immediately",
        ee_pos=(0.1, 0.0, 0.2),
        gripper_width=1.0,
        rgb_overview=_dummy_img(80),
        rgb_wrist=_dummy_img(100),
    )
    diag = reasoner.diagnose(
        instruction="pick up the bolt immediately",
        alert=alert,
        keyframes=[("1. Start", _dummy_img(70)), ("3. Overview", _dummy_img(80))],
        current_obs=obs,
    )
    assert diag.failure_type == FailureType.GRASP_MISS
    assert diag.recovery_primitive == RecoveryPrimitive.RETREAT_AND_RETRY
    assert diag.refined_prompt == "pick up the bolt"
    assert (tmp_path / "vlm_out" / "call_001_step_042_grid.jpg").is_file()
    assert (tmp_path / "vlm_out" / "call_001_step_042_diagnosis.json").is_file()


# ---------------------------------------------------------------------------
# 7. RunManifest, Loader, Report, YAML Templates, and CLI Wiring
# ---------------------------------------------------------------------------


def test_run_manifest_loader_report_and_yaml_templates(tmp_path: Path) -> None:
    # Verify all new YAML config templates parse cleanly
    for cfg_name in (
        "recovery_fsm.yaml",
        "maniskill_lerobot.yaml",
        "simpler_openvla.yaml",
        "gym_metaworld_template.yaml",
        "ros2_real_robot.yaml",
    ):
        data = yaml.safe_load((Path("configs") / cfg_name).read_text(encoding="utf-8"))
        assert isinstance(data, dict)

    # Run ablation suite -> writes run_manifest.json -> loader reads it
    out_dir = tmp_path / "custom_run_xyz"
    runner = EvaluationRunner(max_steps=40)
    metrics = runner.run_ablation_suite(
        tasks=["pick up block"],
        ood_config=PerturbationConfig(enabled=False),
        num_episodes_per_mode=1,
        seed=0,
        output_dir=out_dir,
        experiment_name="custom_run_xyz",
    )
    assert (out_dir / "run_manifest.json").is_file()

    # Overwrite manifest as if run on ManiSkill + OpenVLA to test non-heuristic detection
    manifest = RunManifest(
        experiment_name="custom_run_xyz",
        env_backend="maniskill",
        suite="PickCube-v1",
        policy_type="openvla",
        model_id="openvla/openvla-7b",
        vlm_provider="LocalHFVLMReasoner",
        vlm_model="Qwen/Qwen2.5-VL-3B-Instruct",
        control_mode=ControlMode.DELTA_EEF_OSC.value,
        action_dim=7,
        is_simulated_3d=True,
    )
    (out_dir / "run_manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

    loaded = load_experiment_run(out_dir)
    assert loaded.manifest is not None
    assert loaded.is_real_3d is True
    assert loaded.env_backend == "maniskill"
    assert loaded.policy_label == "openvla/openvla-7b"
    assert loaded.display_tag == "MANISKILL · openvla"

    html = render_html_report(metrics, manifest=manifest)
    assert "maniskill" in html
    assert "openvla/openvla-7b" in html
    assert "Qwen/Qwen2.5-VL-3B-Instruct" in html


def test_cli_list_plugins_and_eval_with_guard_config(tmp_path: Path) -> None:
    cli_runner = CliRunner()

    res_plugins = cli_runner.invoke(cli_app, ["list-plugins"])
    assert res_plugins.exit_code == 0, res_plugins.output
    for token in ("maniskill", "simpler", "ros2", "openvla", "lerobot", "local_hf"):
        assert token in res_plugins.output

    cfg_path = tmp_path / "eval_cfg.yaml"
    out_dir = tmp_path / "eval_out"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "experiment_name": "cli_guard_test",
                "backend": "mock",
                "policy": "mock_vla",
                "max_steps": 50,
                "num_episodes": 2,
                "output_dir": str(out_dir),
                "tasks": ["pick up cube"],
                "perturbation": {"enabled": False},
            }
        ),
        encoding="utf-8",
    )
    res_eval = cli_runner.invoke(
        cli_app,
        [
            "eval",
            "--config",
            str(cfg_path),
            "--guard-mode",
            "full_vla_guard",
            "--guard-config",
            "configs/recovery_fsm.yaml",
            "--reasoner",
            "mock_vlm",
        ],
    )
    assert res_eval.exit_code == 0, res_eval.output
    assert (out_dir / "run_manifest.json").is_file()
    assert (out_dir / "summary.json").is_file()
    loaded_manifest = RunManifest.model_validate_json(
        (out_dir / "run_manifest.json").read_text(encoding="utf-8")
    )
    assert loaded_manifest.env_backend == "mock"
    assert loaded_manifest.vlm_model == "rule_based_mock_vlm"
