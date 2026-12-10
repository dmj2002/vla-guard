"""Integration tests for the decoupled FastAPI Policy Server and RemotePolicyClient."""

from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient

from vla_guard.eval.runner import EvaluationRunner
from vla_guard.policy_server.base import MockVLAPolicy
from vla_guard.policy_server.client import RemotePolicyClient
from vla_guard.policy_server.protocol import decode_rgb_b64, encode_rgb_b64
from vla_guard.policy_server.server import create_policy_app
from vla_guard.schemas import (
    ControlPerturbationConfig,
    Observation,
    PerturbationConfig,
    PhysicalPerturbationConfig,
    PromptPerturbationConfig,
)


def test_rgb_base64_roundtrip() -> None:
    img = np.full((32, 32, 3), 128, dtype=np.uint8)
    encoded = encode_rgb_b64(img, fmt="PNG")
    assert encoded is not None
    decoded = decode_rgb_b64(encoded)
    assert decoded is not None
    assert decoded.shape == (32, 32, 3)
    assert np.array_equal(decoded, img)
    assert encode_rgb_b64(None) is None
    assert decode_rgb_b64(None) is None


def test_policy_server_endpoints_and_remote_client_recovery() -> None:
    app = create_policy_app(
        policy=MockVLAPolicy(chunk_size=4),
        policy_name="mock_vla_server",
        device="cpu",
        action_dim=4,
    )
    with TestClient(app) as http_client:
        remote = RemotePolicyClient(base_url="http://testserver", http_client=http_client)
        health = remote.health()
        assert health.status == "ok"
        assert health.policy_name == "mock_vla_server"
        assert health.action_dim == 4

        obs = Observation(
            step=0,
            instruction="pick up bowl",
            ee_pos=(0.0, 0.0, 0.25),
            gripper_width=1.0,
            rgb_overview=np.zeros((32, 32, 3), dtype=np.uint8),
            rgb_wrist=np.zeros((32, 32, 3), dtype=np.uint8),
            metadata={"obj_pos": [0.2, 0.1, 0.02], "goal_pos": [-0.15, 0.15, 0.02]},
        )
        chunk = remote.predict_chunk(obs, "pick up bowl")
        assert len(chunk.actions) == 4
        assert remote.last_server_latency_ms >= 0.0
        assert remote.last_rtt_ms >= 0.0

        # End-to-end EvaluationRunner driven entirely through RemotePolicyClient
        runner = EvaluationRunner(policy=remote, max_steps=120)
        clean_ep = runner.run_episode(
            episode_id=0,
            task="pick_up_the_black_bowl",
            seed=42,
            perturbation_cfg=PerturbationConfig(enabled=False),
            guard_mode="disabled",
        )
        assert clean_ep.success is True

        ood_cfg = PerturbationConfig(
            enabled=True,
            control=ControlPerturbationConfig(
                enabled=True, action_delay_steps=1, action_noise_std=0.004
            ),
            physical=PhysicalPerturbationConfig(
                enabled=True, trigger_step=14, object_shift_xyz=(0.06, -0.05, 0.0)
            ),
            prompt=PromptPerturbationConfig(enabled=True),
        )
        guarded_ep = runner.run_episode(
            episode_id=1,
            task="pick_up_the_black_bowl",
            seed=42,
            perturbation_cfg=ood_cfg,
            guard_mode="full_vla_guard",
        )
        assert guarded_ep.vlm_calls >= 1
        assert guarded_ep.recoveries_attempted >= 1
        assert guarded_ep.success is True
