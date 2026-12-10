"""Unit tests for Phase 4 experiment artifact loading and unified portfolio HTML rendering."""

from __future__ import annotations

import json
from pathlib import Path

from vla_guard.eval.loader import (
    compute_run_kpis,
    discover_runs,
    load_experiment_run,
    match_clip_for_episode,
)
from vla_guard.eval.report import render_html_report, render_portfolio_html
from vla_guard.schemas import (
    EpisodeSummary,
    FailureType,
    ModeMetrics,
    RecoveryPrimitive,
    VLMDiagnosis,
)


def _sample_episodes() -> list[EpisodeSummary]:
    return [
        EpisodeSummary(
            episode_id=0,
            task="pick up the black bowl",
            mode="clean_baseline",
            success=True,
            steps=80,
            first_anomaly_step=None,
            mean_policy_latency_ms=720.0,
        ),
        EpisodeSummary(
            episode_id=0,
            task="pick up the black bowl",
            mode="ood_no_guard",
            success=False,
            steps=260,
            first_anomaly_step=95,
            passive_failure_mode=FailureType.COLLISION_STUCK,
            mean_policy_latency_ms=750.0,
        ),
        EpisodeSummary(
            episode_id=0,
            task="pick up the black bowl",
            mode="full_vla_guard",
            success=True,
            steps=206,
            watchdog_alerts=1,
            vlm_calls=1,
            recoveries_attempted=1,
            recovered_after_failure=True,
            failure_types=[FailureType.GRASP_MISS],
            first_anomaly_step=112,
            mean_policy_latency_ms=740.0,
            total_vlm_latency_ms=2366.8,
        ),
    ]


def test_load_and_discover_runs_with_vlm_and_clips(tmp_path: Path) -> None:
    run_dir = tmp_path / "libero_phase3_recovery"
    (run_dir / "clips").mkdir(parents=True)
    (run_dir / "vlm_keyframes").mkdir(parents=True)

    episodes = _sample_episodes()
    (run_dir / "episodes.jsonl").write_text(
        "\n".join(ep.model_dump_json() for ep in episodes) + "\n",
        encoding="utf-8",
    )
    # Deliberately omit summary.json to verify fallback recomputation from episodes.jsonl.
    clip_file = run_dir / "clips" / "full_vla_guard_recovered_ep0.gif"
    clip_file.write_bytes(b"GIF89a")

    diag = VLMDiagnosis(
        failure_detected=True,
        failure_type=FailureType.GRASP_MISS,
        root_cause="Gripper stalled above the workspace.",
        recovery_primitive=RecoveryPrimitive.RETREAT_AND_RETRY,
        refined_prompt="pick up the black bowl",
        confidence=0.95,
        latency_ms=2366.8,
    )
    (run_dir / "vlm_keyframes" / "call_001_step_112_diagnosis.json").write_text(
        json.dumps(diag.model_dump()),
        encoding="utf-8",
    )
    (run_dir / "vlm_keyframes" / "call_001_step_112_grid.jpg").write_bytes(b"\xff\xd8\xff")

    runs = discover_runs(tmp_path)
    assert len(runs) == 1
    run = runs[0]
    assert run.is_real_3d is True
    assert run.has_ablation_modes is True
    assert len(run.metrics) == 3
    assert len(run.episodes) == 3
    assert len(run.vlm_artifacts) == 1
    assert run.vlm_artifacts[0].step == 112
    assert run.vlm_artifacts[0].grid_image_path is not None

    matched = match_clip_for_episode(run, episodes[2])
    assert matched == clip_file

    kpis = compute_run_kpis(run)
    assert kpis["kind"] == "ablation"
    assert kpis["primary_value"] == "+100.0 pp"
    assert kpis["watchdog_recall"] == 1.0
    assert kpis["watchdog_fpr"] == 0.0


def test_compute_kpis_for_matrix_and_artifacts_only(tmp_path: Path) -> None:
    matrix_dir = tmp_path / "libero_matrix"
    matrix_dir.mkdir()
    metrics = [
        ModeMetrics(
            mode="clean",
            num_episodes=3,
            success_rate=1.0,
            safe_abort_rate=0.0,
            recovery_success_rate=0.0,
            avg_steps=83.3,
            avg_watchdog_alerts=0.0,
            avg_vlm_calls=0.0,
            mean_policy_latency_ms=900.0,
        ),
        ModeMetrics(
            mode="ood_physical",
            num_episodes=3,
            success_rate=0.0,
            safe_abort_rate=0.0,
            recovery_success_rate=0.0,
            avg_steps=200.0,
            avg_watchdog_alerts=0.0,
            avg_vlm_calls=0.0,
            mean_policy_latency_ms=950.0,
            failure_taxonomy={"SLIP_DROP": 3},
        ),
    ]
    (matrix_dir / "summary.json").write_text(
        json.dumps([m.model_dump() for m in metrics]),
        encoding="utf-8",
    )
    run = load_experiment_run(matrix_dir)
    kpis = compute_run_kpis(run)
    assert kpis["kind"] == "matrix"
    assert kpis["primary_value"] == "100.0%"
    assert kpis["secondary_value"] == "-100.0 pp"

    smoke_dir = tmp_path / "vlm_smoke"
    smoke_dir.mkdir()
    diag = VLMDiagnosis(
        failure_detected=True,
        failure_type=FailureType.SLIP_DROP,
        root_cause="Object slipped.",
        recovery_primitive=RecoveryPrimitive.RETREAT_AND_RETRY,
        confidence=0.9,
        latency_ms=1500.0,
    )
    (smoke_dir / "call_001_step_085_diagnosis.json").write_text(
        json.dumps(diag.model_dump()),
        encoding="utf-8",
    )
    smoke_run = load_experiment_run(smoke_dir)
    smoke_kpis = compute_run_kpis(smoke_run)
    assert smoke_kpis["kind"] == "artifacts_only"
    assert smoke_kpis["primary_value"] == "1"


def test_render_portfolio_html_and_legacy_report() -> None:
    rec = [
        ModeMetrics(
            mode="ood_no_guard",
            num_episodes=3,
            success_rate=0.0,
            safe_abort_rate=0.0,
            recovery_success_rate=0.0,
            avg_steps=253.3,
            avg_watchdog_alerts=0.0,
            avg_vlm_calls=0.0,
            mean_policy_latency_ms=818.7,
        ),
        ModeMetrics(
            mode="full_vla_guard",
            num_episodes=3,
            success_rate=0.3333,
            safe_abort_rate=0.0,
            recovery_success_rate=0.3333,
            avg_steps=242.0,
            avg_watchdog_alerts=1.33,
            avg_vlm_calls=1.33,
            mean_policy_latency_ms=757.4,
        ),
    ]
    stress = [
        ModeMetrics(
            mode="clean",
            num_episodes=3,
            success_rate=1.0,
            safe_abort_rate=0.0,
            recovery_success_rate=0.0,
            avg_steps=83.3,
            avg_watchdog_alerts=0.0,
            avg_vlm_calls=0.0,
            mean_policy_latency_ms=1063.0,
        ),
        ModeMetrics(
            mode="ood_physical",
            num_episodes=3,
            success_rate=0.0,
            safe_abort_rate=0.0,
            recovery_success_rate=0.0,
            avg_steps=200.0,
            avg_watchdog_alerts=0.0,
            avg_vlm_calls=0.0,
            mean_policy_latency_ms=954.6,
            failure_taxonomy={"SLIP_DROP": 3},
        ),
    ]
    suites = [
        ModeMetrics(
            mode="libero_goal",
            num_episodes=3,
            success_rate=0.6667,
            safe_abort_rate=0.0,
            recovery_success_rate=0.0,
            avg_steps=140.0,
            avg_watchdog_alerts=0.0,
            avg_vlm_calls=0.0,
            mean_policy_latency_ms=780.0,
        ),
    ]
    vlm = VLMDiagnosis(
        failure_detected=True,
        failure_type=FailureType.GRASP_MISS,
        root_cause="Stalled above <cookie> box.",
        recovery_primitive=RecoveryPrimitive.RETREAT_AND_RETRY,
        refined_prompt="pick up the black bowl on the cookie box and place it on the plate",
        confidence=0.95,
        latency_ms=2366.8,
    )

    html = render_portfolio_html(
        recovery_metrics=rec,
        stress_metrics=stress,
        multisuites_metrics=suites,
        vlm_sample=vlm,
        has_multisuites_gif=True,
    )
    assert "+33.3 pp" in html
    assert "100% → 0%" in html
    assert "libero_vla_guard_recovery.gif" in html
    assert "libero_multisuites_showcase.gif" in html
    assert "Stalled above &lt;cookie&gt; box." in html
    assert "LIBERO-Goal" in html

    legacy_html = render_html_report(rec)
    assert "+33.3 pp" in legacy_html
