"""End-to-end ablation test verifying VLA-Guard improves OOD success over baseline modes."""

from __future__ import annotations

from pathlib import Path

from vla_guard.eval.report import render_html_report
from vla_guard.eval.runner import EvaluationRunner
from vla_guard.schemas import (
    ControlPerturbationConfig,
    PerturbationConfig,
    PhysicalPerturbationConfig,
    PromptPerturbationConfig,
    VisualPerturbationConfig,
)


def test_full_ablation_suite_end_to_end(tmp_path: Path) -> None:
    ood_cfg = PerturbationConfig(
        enabled=True,
        visual=VisualPerturbationConfig(
            enabled=True, brightness_delta=-0.2, gaussian_noise_std=5.0
        ),
        control=ControlPerturbationConfig(
            enabled=True, action_delay_steps=1, action_noise_std=0.005
        ),
        physical=PhysicalPerturbationConfig(
            enabled=True,
            trigger_step=12,
            object_shift_xyz=(0.06, -0.05, 0.0),
            gripper_slip_prob=0.3,
        ),
        prompt=PromptPerturbationConfig(enabled=True),
    )

    runner = EvaluationRunner(max_steps=120)
    results = runner.run_ablation_suite(
        tasks=[
            "pick_up_the_black_bowl_and_place_it_on_the_plate",
            "put_the_cream_cheese_in_the_bowl",
        ],
        ood_config=ood_cfg,
        num_episodes_per_mode=6,
        seed=42,
        output_dir=tmp_path,
    )

    by_mode = {m.mode: m for m in results}
    assert by_mode["clean_baseline"].success_rate == 1.0
    assert by_mode["ood_no_guard"].success_rate < by_mode["clean_baseline"].success_rate
    assert by_mode["full_vla_guard"].success_rate > by_mode["ood_no_guard"].success_rate
    assert by_mode["full_vla_guard"].success_rate >= by_mode["naive_retry"].success_rate
    assert (tmp_path / "episodes.jsonl").exists()
    assert (tmp_path / "summary.json").exists()

    html = render_html_report(results)
    assert "VLA-Guard" in html
    assert "Exp 4" in html
