"""Unit tests for the resumable multi-suite 40-task LIBERO ablation runner."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from vla_guard.eval.full40_ablation import (
    Full40AblationConfig,
    SuiteAblationSpec,
    run_full_ablation,
)
from vla_guard.eval.loader import load_experiment_run
from vla_guard.guard.vlm_reasoner import RuleBasedMockReasoner
from vla_guard.policy_server.base import MockVLAPolicy
from vla_guard.sandbox.base import MockManipulationEnv
from vla_guard.schemas import (
    PerturbationConfig,
    PhysicalPerturbationConfig,
    PromptPerturbationConfig,
    StressConditionSpec,
)


def _make_test_config(output_dir: Path) -> Full40AblationConfig:
    ood = PerturbationConfig(
        enabled=True,
        physical=PhysicalPerturbationConfig(
            enabled=True, trigger_step=12, object_shift_xyz=(0.06, -0.05, 0.0)
        ),
        prompt=PromptPerturbationConfig(enabled=True, paraphrase_style="distractor_clauses"),
    )
    return Full40AblationConfig(
        experiment_name="test_full_ablation",
        seed=7,
        backend="mock",
        output_dir=str(output_dir),
        suites=[
            SuiteAblationSpec(name="libero_spatial", max_steps=100, tasks=["0", "1"]),
            SuiteAblationSpec(name="libero_object", max_steps=100, tasks=["0", "1"]),
        ],
        conditions=[
            StressConditionSpec(
                name="clean_baseline",
                guard_mode="disabled",
                perturbation=PerturbationConfig(enabled=False),
            ),
            StressConditionSpec(name="ood_no_guard", guard_mode="disabled", perturbation=ood),
            StressConditionSpec(name="naive_retry", guard_mode="naive_retry", perturbation=ood),
            StressConditionSpec(
                name="full_vla_guard", guard_mode="full_vla_guard", perturbation=ood
            ),
        ],
    )


def test_full40_ablation_yaml_schema_valid() -> None:
    raw = yaml.safe_load(Path("configs/libero_full40_ablation.yaml").read_text(encoding="utf-8"))
    cfg = Full40AblationConfig.model_validate(raw)
    assert len(cfg.suites) == 4
    assert sum(len(s.tasks) for s in cfg.suites) == 40
    assert [c.name for c in cfg.conditions] == [
        "clean_baseline",
        "ood_no_guard",
        "naive_retry",
        "full_vla_guard",
    ]


def test_run_full_ablation_suite_filter_and_resume(tmp_path: Path) -> None:
    cfg = _make_test_config(tmp_path / "out")
    calls = 0

    def _on_done(suite_name: str, ep, elapsed: float) -> None:  # type: ignore[no-untyped-def]
        nonlocal calls
        calls += 1

    # Run only libero_spatial first (2 tasks x 4 modes = 8 episodes)
    overall1, by_suite1 = run_full_ablation(
        config=cfg,
        env_builder=lambda s: MockManipulationEnv(max_steps=s.max_steps),
        policy=MockVLAPolicy(),
        reasoner_builder=lambda _d: RuleBasedMockReasoner(),
        suite_filter={"libero_spatial"},
        resume=True,
        record_clips=False,
        on_episode_done=_on_done,
    )
    assert calls == 8
    assert list(by_suite1.keys()) == ["libero_spatial"]
    assert all(m.num_episodes == 2 for m in overall1)

    # Now run ALL suites with resume=True: libero_spatial must be skipped, only libero_object runs
    overall2, by_suite2 = run_full_ablation(
        config=cfg,
        env_builder=lambda s: MockManipulationEnv(max_steps=s.max_steps),
        policy=MockVLAPolicy(),
        reasoner_builder=lambda _d: RuleBasedMockReasoner(),
        suite_filter=None,
        resume=True,
        record_clips=False,
        on_episode_done=_on_done,
    )
    assert calls == 16
    assert set(by_suite2.keys()) == {"libero_spatial", "libero_object"}
    assert all(m.num_episodes == 4 for m in overall2)

    # Verify outputs are loadable by dashboard loader & report files exist
    loaded = load_experiment_run(tmp_path / "out")
    assert len(loaded.episodes) == 16
    assert len(loaded.metrics) == 4
    by_suite_json = json.loads((tmp_path / "out" / "summary_by_suite.json").read_text("utf-8"))
    assert set(by_suite_json["suites"].keys()) == {"libero_spatial", "libero_object"}
    md = (tmp_path / "out" / "ablation_report.md").read_text("utf-8")
    assert "libero_spatial" in md and "libero_object" in md
