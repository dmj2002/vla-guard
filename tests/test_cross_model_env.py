"""Unit tests for v2.3 cross-environment (ALOHA 14-DoF) and cross-model (X-VLA ee6d) support."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np

from vla_guard.policy_server.lerobot_adapter import (
    LeRobotPolicyAdapter,
    _rot6d_to_axis_angle,
)
from vla_guard.policy_server.registry import list_policies
from vla_guard.sandbox.gym_wrapper import GymnasiumSandboxEnv
from vla_guard.sandbox.libero_wrapper import (
    LiberoSandboxEnv,
    _rotmat_to_axis_angle_exact,
)
from vla_guard.schemas import ControlMode, Observation


def test_aloha_14dof_gym_wrapper_auto_config_and_obs_parsing() -> None:
    """GymnasiumSandboxEnv auto-detects ALOHA 14-DoF bimanual JOINT_POS and parses dict pixels."""

    class _FakeAlohaEnv:
        action_space = SimpleNamespace(shape=(14,))

        def reset(self, seed: int = 0) -> tuple[dict[str, Any], dict[str, Any]]:
            return {
                "pixels": {"top": np.full((64, 64, 3), 40, dtype=np.uint8)},
                "agent_pos": np.array(
                    [0.0, -0.96, 1.16, 0.0, -0.3, 0.0, 0.8, 0.0, -0.96, 1.16, 0.0, -0.3, 0.0, 0.6],
                    dtype=np.float64,
                ),
            }, {}

        def step(
            self, action: np.ndarray
        ) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
            obs, _ = self.reset()
            return obs, 4.0, False, False, {"is_success": True}

        def close(self) -> None:
            pass

    env = GymnasiumSandboxEnv(
        env_id="gym_aloha/AlohaTransferCube-v0",
        suite_name="aloha_transfer_cube",
        max_steps=450,
        env_factory=lambda _task, _seed: _FakeAlohaEnv(),
    )
    spec = env.robot_spec
    assert spec.control_mode == ControlMode.JOINT_POS
    assert spec.control_hz == 50.0
    assert spec.action_dim == 14
    assert spec.arm_count == 2
    assert spec.gripper_indices == [6, 13]

    obs = env.reset(task="transfer cube", seed=0)
    assert obs.qpos is not None and len(obs.qpos) == 14
    assert np.isclose(obs.gripper_width, 0.7)
    assert obs.rgb_overview is not None and obs.rgb_overview.shape == (64, 64, 3)
    assert "top" in obs.images

    _, done, info = env.step([0.0] * 14)
    assert done is True
    assert info["success"] is True


def test_xvla_ee6d_rot6d_math_and_libero_abs_eef_pose() -> None:
    """X-VLA ee6d adapter & LiberoSandboxEnv ABS_EEF_POSE handle theta=pi rotation sign-exactly."""
    assert "xvla" in list_policies()
    assert "pi05" in list_policies()

    # Exact pi-rotation matrix used by Franka downward wrist in LIBERO: [0,1,0; 1,0,0; 0,0,-1]
    rot_mat = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
    aa_from_mat = _rotmat_to_axis_angle_exact(rot_mat)
    rot6d = np.concatenate([rot_mat[:, 0], rot_mat[:, 1]], axis=0)
    aa_from_6d = _rot6d_to_axis_angle(rot6d)
    assert np.allclose(aa_from_mat, aa_from_6d, atol=1e-4)
    assert np.isclose(np.linalg.norm(aa_from_6d), np.pi, atol=1e-4)
    # Off-diagonal signs must agree (both +2.22 or both -2.22, never [3.14, 0, 0])
    assert abs(aa_from_6d[0]) > 2.0 and abs(aa_from_6d[1]) > 2.0
    assert np.sign(aa_from_6d[0]) == np.sign(aa_from_6d[1])

    # Verify LiberoSandboxEnv ABS_EEF_POSE robot_spec
    libero_abs = LiberoSandboxEnv(
        suite_name="libero_spatial",
        control_mode="abs_eef_pose",
    )
    assert libero_abs.robot_spec.control_mode == ControlMode.ABS_EEF_POSE
    assert libero_abs.robot_spec.retreat_action_scale == 0.04

    # Verify LeRobotPolicyAdapter XVLA ee6d batch building & 20D -> 7D action decoding
    class _FakeXVLA:
        config = SimpleNamespace(
            action_mode="ee6d",
            n_action_steps=1,
            input_features={
                "observation.images.image": SimpleNamespace(shape=(3, 224, 224)),
                "observation.images.image2": SimpleNamespace(shape=(3, 224, 224)),
                "observation.images.empty_camera_0": SimpleNamespace(shape=(3, 224, 224)),
                "observation.state": SimpleNamespace(shape=(20,)),
            },
            output_features={"action": SimpleNamespace(shape=(20,))},
        )

        def reset(self) -> None:
            pass

        def select_action(self, batch: dict[str, Any]) -> np.ndarray:
            assert batch["observation.images.image"].shape == (1, 3, 224, 224)
            assert batch["observation.images.image2"].shape == (1, 3, 224, 224)
            assert batch["observation.state"].shape == (1, 20)
            out = np.zeros((1, 20), dtype=np.float32)
            out[0, :3] = [-0.20, 0.01, 1.18]
            out[0, 3:9] = rot6d.astype(np.float32)
            out[0, 9] = 0.9  # > 0.5 -> +1.0 close
            return out

    adapter = LeRobotPolicyAdapter(
        model_id="lerobot/xvla-libero",
        policy_type="xvla",
        device="cpu",
        injected_policy=_FakeXVLA(),
    )
    assert adapter.action_dim == 7
    assert adapter.control_mode == "abs_eef_pose"

    obs = Observation(
        step=0,
        instruction="pick up bowl",
        ee_pos=(-0.2, 0.01, 1.18),
        ee_ori=tuple(aa_from_mat.tolist()),
        gripper_width=0.95,
        rgb_overview=np.full((256, 256, 3), 128, dtype=np.uint8),
        rgb_wrist=np.full((256, 256, 3), 64, dtype=np.uint8),
        metadata={"ee_ori_mat": rot_mat.tolist()},
    )
    chunk = adapter.predict_chunk(obs, "pick up bowl")
    assert len(chunk.actions) == 1
    assert len(chunk.actions[0]) == 7
    assert np.allclose(chunk.actions[0][:3], [-0.20, 0.01, 1.18], atol=1e-4)
    assert np.allclose(chunk.actions[0][3:6], aa_from_6d, atol=1e-3)
    assert chunk.actions[0][6] == 1.0
