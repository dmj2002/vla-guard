"""Unit tests for PassiveFailureAnalyzer, resumable stress matrix, and OOD report rendering."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np

from vla_guard.eval.failure_analyzer import PassiveFailureAnalyzer
from vla_guard.eval.report import render_html_report
from vla_guard.eval.runner import EvaluationRunner
from vla_guard.eval.stress_suite import run_stress_matrix
from vla_guard.policy_server.smolvla_adapter import SmolVLAPolicyAdapter
from vla_guard.sandbox.perturbations import PerturbationPipeline
from vla_guard.schemas import (
    FailureType,
    Observation,
    PerturbationConfig,
    PhysicalPerturbationConfig,
    PromptPerturbationConfig,
    StressConditionSpec,
    VisualPerturbationConfig,
)


def test_passive_failure_analyzer_classifications() -> None:
    analyzer = PassiveFailureAnalyzer(max_steps=100)
    assert analyzer.classify(success=True, perturbation_events=[]) == FailureType.NONE

    analyzer.reset(max_steps=100)
    for step in range(1, 14):
        analyzer.observe(
            Observation(step=step, instruction="t", ee_pos=(0.1, 0.1, 0.05), gripper_width=0.02)
        )
    assert analyzer.first_anomaly_step is not None
    assert analyzer.classify(success=False, perturbation_events=[]) == FailureType.GRASP_MISS

    analyzer.reset(max_steps=100)
    analyzer.observe(
        Observation(step=1, instruction="t", ee_pos=(0.2, 0.1, 0.05), gripper_width=0.35)
    )
    analyzer.observe(
        Observation(step=2, instruction="t", ee_pos=(0.2, 0.1, 0.15), gripper_width=0.02)
    )
    assert analyzer.classify(success=False, perturbation_events=[]) == FailureType.SLIP_DROP


def test_blur_color_jitter_and_distractor_prompt() -> None:
    cfg = PerturbationConfig(
        enabled=True,
        visual=VisualPerturbationConfig(
            enabled=True,
            brightness_delta=-0.2,
            color_jitter_rgb=(0.2, -0.1, 0.0),
            gaussian_blur_radius=1.2,
            gaussian_noise_std=5.0,
        ),
        prompt=PromptPerturbationConfig(enabled=True, paraphrase_style="distractor_clauses"),
    )
    pipe = PerturbationPipeline(cfg, seed=1)
    img = np.full((64, 64, 3), 180, dtype=np.uint8)
    obs = Observation(
        step=1, instruction="pick bowl", ee_pos=(0.0, 0.0, 0.2), gripper_width=1.0, rgb_overview=img
    )
    out = pipe.perturb_observation(obs)
    assert out.rgb_overview.shape == (64, 64, 3)
    rewritten = pipe.perturb_prompt("pick bowl")
    assert "pick bowl" in rewritten
    assert any(ev.startswith("PROMPT_REWRITE") for ev in pipe.events)


def test_resumable_stress_matrix_and_clips(tmp_path: Path) -> None:
    conditions = [
        StressConditionSpec(name="clean", perturbation=PerturbationConfig(enabled=False)),
        StressConditionSpec(
            name="ood_physical",
            perturbation=PerturbationConfig(
                enabled=True,
                physical=PhysicalPerturbationConfig(
                    enabled=True, trigger_step=10, object_shift_xyz=(0.08, -0.06, 0.0)
                ),
                prompt=PromptPerturbationConfig(enabled=True),
            ),
        ),
    ]
    runner = EvaluationRunner(max_steps=110)
    run_calls = 0

    def _count(_ep: object) -> None:
        nonlocal run_calls
        run_calls += 1

    comp_gif = tmp_path / "comparison.gif"
    metrics1 = run_stress_matrix(
        runner=runner,
        tasks=["pick_up_the_black_bowl"],
        conditions=conditions,
        episodes_per_condition=2,
        seed=42,
        output_dir=tmp_path / "out",
        resume=False,
        record_failure_clips=True,
        comparison_gif_out=comp_gif,
        on_episode_done=_count,
    )
    assert run_calls == 4
    assert (tmp_path / "out" / "summary.json").exists()
    assert comp_gif.exists()

    # Re-running with resume=True must execute 0 new episodes
    run_calls = 0
    metrics2 = run_stress_matrix(
        runner=runner,
        tasks=["pick_up_the_black_bowl"],
        conditions=conditions,
        episodes_per_condition=2,
        seed=42,
        output_dir=tmp_path / "out",
        resume=True,
        record_failure_clips=False,
        on_episode_done=_count,
    )
    assert run_calls == 0
    assert [m.success_rate for m in metrics1] == [m.success_rate for m in metrics2]

    html = render_html_report(metrics2)
    assert "Worst OOD Drop" in html
    assert "Dominant Failure Mode" in html


def test_smolvla_adapter_batches_n_action_steps() -> None:
    class _ChunkPolicy:
        def __init__(self) -> None:
            self.config = SimpleNamespace(
                input_features={"observation.images.camera1": {}, "observation.state": {}},
                n_action_steps=5,
            )
            self.calls = 0

        def select_action(self, _batch: object) -> np.ndarray:
            self.calls += 1
            return np.array([[0.01 * self.calls, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]])

    fake = _ChunkPolicy()
    adapter = SmolVLAPolicyAdapter(device="cpu", injected_policy=fake)
    obs = Observation(
        step=0,
        instruction="pick bowl",
        ee_pos=(0.0, 0.0, 0.2),
        gripper_width=1.0,
        rgb_overview=np.zeros((32, 32, 3), dtype=np.uint8),
    )
    chunk = adapter.predict_chunk(obs, "pick bowl")
    assert len(chunk.actions) == 5
    assert fake.calls == 5
