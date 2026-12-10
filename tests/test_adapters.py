"""Unit tests for SmolVLAPolicyAdapter, LiberoSandboxEnv, 7-DoF RecoveryFSM, and GIF recorder."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from PIL import Image

from vla_guard.eval.recorder import EpisodeGifRecorder, save_side_by_side_gif
from vla_guard.guard.recovery_fsm import RecoveryConfig, RecoveryFSM
from vla_guard.policy_server.smolvla_adapter import SmolVLAPolicyAdapter
from vla_guard.sandbox.libero_wrapper import (
    LiberoSandboxEnv,
    normalize_franka_gripper,
    quat_to_axis_angle,
)
from vla_guard.schemas import (
    FailureType,
    FSMState,
    Observation,
    RecoveryPrimitive,
    VLMDiagnosis,
)


class _FakeSmolVLA:
    def __init__(self, image_keys: list[str]) -> None:
        features = {k: {"shape": (3, 256, 256)} for k in image_keys}
        features["observation.state"] = {"shape": (8,)}
        self.config = SimpleNamespace(input_features=features)
        self.reset_calls = 0
        self.last_batch: dict[str, Any] = {}

    def reset(self) -> None:
        self.reset_calls += 1

    def select_action(self, batch: dict[str, Any]) -> np.ndarray:
        self.last_batch = batch
        return np.array([[0.01, -0.02, 0.03, 0.0, 0.0, 0.0, -1.0]], dtype=np.float32)


class _FakeLiberoEnv:
    def __init__(self) -> None:
        self.qpos = np.array([0.0, 0.0, 0.0, 0.1, 0.2, 0.05, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.forward_calls = 0
        self.last_action: list[float] = []
        self.closed = False

        model = SimpleNamespace(
            joint_names=("robot0_joint1", "black_bowl_joint0"),
            get_joint_qpos_addr=lambda name: (3, 10) if "bowl" in name else 0,
        )
        data = SimpleNamespace(qpos=self.qpos)
        self.sim = SimpleNamespace(
            model=model,
            data=data,
            forward=self._forward,
        )

    def _forward(self) -> None:
        self.forward_calls += 1

    def _raw_obs(self) -> dict[str, Any]:
        img = np.zeros((32, 32, 3), dtype=np.uint8)
        img[0, 0] = [255, 0, 0]  # Top-left marker to verify 180-deg flip
        return {
            "agentview_image": img,
            "robot0_eye_in_hand_image": img,
            "robot0_eef_pos": np.array([0.1, 0.2, 0.3]),
            "robot0_eef_quat": np.array([0.0, 0.0, 0.0, 1.0]),
            "robot0_gripper_qpos": np.array([0.04, -0.04]),
        }

    def reset(self) -> dict[str, Any]:
        return self._raw_obs()

    def step(self, action: list[float]) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
        self.last_action = list(action)
        return self._raw_obs(), 0.0, False, {}

    def check_success(self) -> bool:
        return False

    def close(self) -> None:
        self.closed = True


def test_smolvla_adapter_auto_maps_camera_keys_and_flushes() -> None:
    fake_model = _FakeSmolVLA(["observation.images.camera1", "observation.images.camera2"])
    adapter = SmolVLAPolicyAdapter(
        model_id="lerobot/smolvla_libero",
        device="cpu",
        injected_policy=fake_model,
    )

    obs = Observation(
        step=3,
        instruction="pick up the black bowl",
        ee_pos=(0.1, 0.2, 0.3),
        gripper_width=0.9,
        rgb_overview=np.full((64, 64, 3), 255, dtype=np.uint8),
        rgb_wrist=np.full((64, 64, 3), 128, dtype=np.uint8),
        metadata={"state": [0.1, 0.2, 0.3, 0.0, 0.0, 0.0, 0.04, -0.04]},
    )
    chunk = adapter.predict_chunk(obs, "pick up the black bowl")
    assert len(chunk.actions) == 1
    assert len(chunk.actions[0]) == 7
    assert "observation.images.camera1" in fake_model.last_batch
    assert "observation.images.camera2" in fake_model.last_batch
    assert fake_model.last_batch["observation.images.camera1"].shape == (1, 3, 64, 64)
    assert fake_model.last_batch["observation.state"].shape == (1, 8)

    adapter.flush_chunks()
    assert fake_model.reset_calls == 1


def test_libero_wrapper_math_orient_shift_and_7dof_recovery() -> None:
    assert np.allclose(quat_to_axis_angle(np.array([0.0, 0.0, 0.0, 1.0])), [0.0, 0.0, 0.0])
    assert normalize_franka_gripper(np.array([0.04, -0.04])) == 1.0
    assert normalize_franka_gripper(np.array([0.0, 0.0])) == 0.0

    fake_env = _FakeLiberoEnv()
    wrapper = LiberoSandboxEnv(
        suite_name="libero_spatial",
        rotate_180=True,
        env_factory=lambda _task, _seed: (fake_env, "pick up the black bowl"),
    )
    obs = wrapper.reset("0", seed=0)
    assert wrapper.action_dim == 7
    assert wrapper.gripper_open_cmd == -1.0
    assert obs.gripper_width == 1.0
    assert len(obs.metadata["state"]) == 8
    # Top-left pixel [255,0,0] rotated 180 deg moves to bottom-right
    assert tuple(obs.rgb_overview[-1, -1]) == (255, 0, 0)

    # Physical shift mutates MuJoCo free-joint object qpos[:3] and calls sim.forward()
    wrapper.apply_object_shift((0.05, -0.03, 0.0))
    assert np.allclose(fake_env.qpos[3:6], [0.15, 0.17, 0.05])
    assert fake_env.forward_calls == 1

    # Gripper slip forces open command (-1.0)
    wrapper.force_gripper_slip()
    _, _, _ = wrapper.step([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
    assert fake_env.last_action[-1] == -1.0

    # Verify 7-DoF RecoveryFSM generates valid LIBERO retreat actions with gripper=-1.0
    fsm = RecoveryFSM(
        RecoveryConfig(
            action_dim=wrapper.action_dim,
            gripper_open_cmd=wrapper.gripper_open_cmd,
            retreat_steps=2,
        )
    )
    fsm.reset("pick up the black bowl")
    diag = VLMDiagnosis(
        failure_detected=True,
        failure_type=FailureType.SLIP_DROP,
        root_cause="Object slipped",
        recovery_primitive=RecoveryPrimitive.RETREAT_AND_RETRY,
        confidence=0.9,
    )
    assert fsm.handle_diagnosis(diag, obs) == FSMState.RECOVERING
    retreat_act = fsm.pop_recovery_action()
    assert retreat_act is not None
    assert len(retreat_act) == 7
    assert retreat_act[2] > 0.0
    assert retreat_act[-1] == -1.0
    wrapper.close()
    assert fake_env.closed is True


def test_runner_passes_resolved_env_instruction_instead_of_task_id() -> None:
    """When config passes numeric LIBERO task IDs like '0', policy must receive obs.instruction."""
    from vla_guard.eval.runner import EvaluationRunner
    from vla_guard.policy_server.base import BasePolicy
    from vla_guard.schemas import ActionChunk, PerturbationConfig

    seen_instructions: list[str] = []

    class _SpyPolicy(BasePolicy):
        def reset(self) -> None:
            pass

        def predict_chunk(self, obs: Observation, instruction: str) -> ActionChunk:
            seen_instructions.append(instruction)
            return ActionChunk(actions=[[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]], latency_ms=1.0)

    fake_env = _FakeLiberoEnv()
    wrapper = LiberoSandboxEnv(
        suite_name="libero_spatial",
        env_factory=lambda _task, _seed: (fake_env, "pick up the black bowl"),
    )
    runner = EvaluationRunner(env=wrapper, policy=_SpyPolicy(), max_steps=2)
    ep = runner.run_episode(
        episode_id=0,
        task="0",
        seed=0,
        perturbation_cfg=PerturbationConfig(enabled=False),
        guard_mode="disabled",
    )
    assert seen_instructions
    assert all(instr == "pick up the black bowl" for instr in seen_instructions)
    assert ep.task == "pick up the black bowl"


def test_gif_recorder_and_side_by_side_export(tmp_path: Path) -> None:
    left = EpisodeGifRecorder("Left", frame_size=64)
    right = EpisodeGifRecorder("Right", frame_size=64)
    frame = np.full((32, 32, 3), 180, dtype=np.uint8)
    for step in range(3):
        left.add_frame(frame, step=step, status="ALERT", banner="Stagnation")
        right.add_frame(frame, step=step, status="RECOVERING", banner="Retreat + Retry")

    single_gif = left.save_gif(tmp_path / "single.gif", fps=8, stride=1)
    pair_gif = save_side_by_side_gif(left, right, tmp_path / "pair.gif", fps=8, stride=1)

    assert single_gif.exists() and single_gif.stat().st_size > 100
    assert pair_gif.exists() and pair_gif.stat().st_size > 100
    with Image.open(pair_gif) as im:
        assert im.format == "GIF"
        assert getattr(im, "n_frames", 1) >= 3
