"""Unit tests for the four-dimensional OOD perturbation pipeline."""

from __future__ import annotations

import numpy as np

from vla_guard.sandbox.perturbations import PerturbationPipeline
from vla_guard.schemas import (
    ControlPerturbationConfig,
    Observation,
    PerturbationConfig,
    PromptPerturbationConfig,
    VisualPerturbationConfig,
)


def test_action_delay_buffer_and_flush() -> None:
    cfg = PerturbationConfig(
        enabled=True,
        control=ControlPerturbationConfig(enabled=True, action_delay_steps=2, action_noise_std=0.0),
    )
    pipe = PerturbationPipeline(cfg, seed=0)

    a1 = pipe.perturb_action([0.04, 0.0, 0.0, 1.0])
    a2 = pipe.perturb_action([0.03, 0.0, 0.0, 1.0])
    a3 = pipe.perturb_action([0.02, 0.0, 0.0, 0.0])

    assert a1[:3] == [0.0, 0.0, 0.0]
    assert a2[:3] == [0.0, 0.0, 0.0]
    assert a3 == [0.04, 0.0, 0.0, 1.0]

    pipe.flush_latency_buffer()
    after_flush = pipe.perturb_action([0.01, 0.0, 0.0, 1.0])
    assert after_flush[:3] == [0.0, 0.0, 0.0]


def test_visual_and_prompt_perturbation_preserve_bounds() -> None:
    cfg = PerturbationConfig(
        enabled=True,
        visual=VisualPerturbationConfig(
            enabled=True,
            brightness_delta=-0.3,
            gaussian_noise_std=10.0,
            occlusion_prob=1.0,
            occlusion_patch_ratio=0.25,
        ),
        prompt=PromptPerturbationConfig(enabled=True),
    )
    pipe = PerturbationPipeline(cfg, seed=7)

    raw_img = np.full((64, 64, 3), 200, dtype=np.uint8)
    obs = Observation(
        step=1,
        instruction="pick_up_bowl",
        ee_pos=(0.0, 0.0, 0.2),
        gripper_width=1.0,
        rgb_overview=raw_img,
        rgb_wrist=raw_img,
    )
    perturbed = pipe.perturb_observation(obs)
    assert perturbed.rgb_overview.shape == (64, 64, 3)
    assert perturbed.rgb_overview.dtype == np.uint8
    assert (perturbed.rgb_overview == 0).any()  # Occlusion patch applied

    noisy_prompt = pipe.perturb_prompt("pick_up_bowl")
    assert "pick up bowl" in noisy_prompt
    assert noisy_prompt != "pick_up_bowl"
