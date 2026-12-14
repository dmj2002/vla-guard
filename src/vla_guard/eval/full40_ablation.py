"""Resumable multi-suite LIBERO 40-task x 4-mode closed-loop recovery ablation runner."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from vla_guard.eval.recorder import EpisodeGifRecorder, save_side_by_side_gif
from vla_guard.eval.runner import EvaluationRunner, aggregate_metrics
from vla_guard.guard.perception_gate import PerceptionGateConfig
from vla_guard.guard.recovery_fsm import RecoveryConfig
from vla_guard.guard.vlm_reasoner import BaseVLMReasoner
from vla_guard.guard.watchdog import WatchdogConfig
from vla_guard.policy_server.base import BasePolicy
from vla_guard.sandbox.base import BaseSandboxEnv
from vla_guard.schemas import (
    EpisodeSummary,
    ModeMetrics,
    RunManifest,
    StressConditionSpec,
    VLMReasonerConfig,
)


class SuiteAblationSpec(BaseModel):
    """Configuration for one LIBERO benchmark suite inside a multi-suite ablation."""

    name: str
    label: str = ""
    max_steps: int = Field(default=340, ge=20)
    watchdog: WatchdogConfig = Field(default_factory=WatchdogConfig)
    tasks: list[str] = Field(default_factory=lambda: [str(i) for i in range(10)])


class Full40AblationConfig(BaseModel):
    """Top-level YAML schema for multi-suite closed-loop recovery ablation."""

    experiment_name: str = "libero_full40_ablation"
    seed: int = 42
    backend: str = "libero"
    camera_resolution: int = 256
    policy: str = "smolvla"
    model_id: str = "lerobot/smolvla_libero"
    device: str = "cuda"
    dtype: str = "bfloat16"
    output_dir: str = "outputs/libero_full40_ablation"
    guard_config: str | None = None
    env_kwargs: dict[str, Any] = Field(default_factory=dict)
    policy_kwargs: dict[str, Any] = Field(default_factory=dict)
    perception_gate: PerceptionGateConfig | None = None
    recovery_fsm: RecoveryConfig | None = None
    vlm_reasoner: VLMReasonerConfig | None = None
    suites: list[SuiteAblationSpec]
    conditions: list[StressConditionSpec]


def _load_jsonl(jsonl_path: Path) -> list[EpisodeSummary]:
    if not jsonl_path.is_file():
        return []
    episodes: list[EpisodeSummary] = []
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        episodes.append(EpisodeSummary.model_validate_json(stripped))
    return episodes


def _compute_suite_watchdog_stats(episodes: list[EpisodeSummary]) -> dict[str, Any]:
    clean_ok = [ep for ep in episodes if ep.mode == "clean_baseline" and ep.success]
    clean_fp = sum(1 for ep in clean_ok if ep.first_anomaly_step is not None)
    ood_fails = [ep for ep in episodes if ep.mode == "ood_no_guard" and not ep.success]
    ood_detected = sum(1 for ep in ood_fails if ep.first_anomaly_step is not None)
    return {
        "clean_passing_episodes": len(clean_ok),
        "clean_false_positives": clean_fp,
        "clean_fpr": round(clean_fp / len(clean_ok), 4) if clean_ok else None,
        "ood_failed_episodes": len(ood_fails),
        "ood_detected_failures": ood_detected,
        "ood_failure_recall": round(ood_detected / len(ood_fails), 4) if ood_fails else None,
    }


def render_ablation_markdown(
    config: Full40AblationConfig,
    overall_metrics: list[ModeMetrics],
    by_suite: dict[str, list[ModeMetrics]],
    by_suite_episodes: dict[str, list[EpisodeSummary]],
) -> str:
    """Render a publication-ready Markdown summary across all suites and ablation modes."""
    header_overall = (
        "| Mode | Episodes | Success Rate | Recovery Rate (RSR) | Safe Abort "
        "| Avg Steps | Alerts/Ep | VLM Calls/Ep | Policy ms |"
    )
    lines: list[str] = [
        f"# {config.experiment_name} — Multi-Suite Recovery Ablation Report",
        "",
        f"> Backend: `{config.backend}` · Policy: `{config.policy}` (`{config.model_id}`)",
        "",
        "## 1. Overall Aggregated Results (All Completed Suites)",
        "",
        header_overall,
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m in overall_metrics:
        ok = round(m.success_rate * m.num_episodes)
        sr_cell = f"**{m.success_rate * 100:.1f}% ({ok}/{m.num_episodes})**"
        lines.append(
            f"| `{m.mode}` | {m.num_episodes} | {sr_cell} "
            f"| {m.recovery_success_rate * 100:.1f}% | {m.safe_abort_rate * 100:.1f}% "
            f"| {m.avg_steps:.1f} | {m.avg_watchdog_alerts:.2f} | {m.avg_vlm_calls:.2f} "
            f"| {m.mean_policy_latency_ms:.1f} |"
        )

    header_suite = (
        "| Suite | Tasks | `clean_baseline` | `ood_no_guard` | `naive_retry` "
        "| `full_vla_guard` | Gain vs No-Guard | Gain vs Naive | VLM Calls/Ep |"
    )
    lines.extend(
        [
            "",
            "## 2. Per-Suite Success Rate Breakdown",
            "",
            header_suite,
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for suite in config.suites:
        s_metrics = by_suite.get(suite.name, [])
        if not s_metrics:
            continue
        m_map = {m.mode: m for m in s_metrics}

        def _fmt_sr(mode_name: str, mm: dict[str, ModeMetrics] = m_map) -> str:
            m = mm.get(mode_name)
            if m is None or m.num_episodes == 0:
                return "—"
            ok = round(m.success_rate * m.num_episodes)
            return f"{m.success_rate * 100:.1f}% ({ok}/{m.num_episodes})"

        ood_m = m_map.get("ood_no_guard")
        naive_m = m_map.get("naive_retry")
        full_m = m_map.get("full_vla_guard")
        gain_ood = (
            f"{(full_m.success_rate - ood_m.success_rate) * 100:+.1f} pp"
            if (full_m and ood_m)
            else "—"
        )
        gain_naive = (
            f"{(full_m.success_rate - naive_m.success_rate) * 100:+.1f} pp"
            if (full_m and naive_m)
            else "—"
        )
        vlm_str = f"{full_m.avg_vlm_calls:.2f}" if full_m else "—"
        n_tasks = max((m.num_episodes for m in s_metrics), default=0)
        clean_s = _fmt_sr("clean_baseline")
        ood_s = _fmt_sr("ood_no_guard")
        naive_s = _fmt_sr("naive_retry")
        full_s = _fmt_sr("full_vla_guard")
        lines.append(
            f"| `{suite.name}` | {n_tasks} | {clean_s} | {ood_s} "
            f"| {naive_s} | **{full_s}** "
            f"| **{gain_ood}** | **{gain_naive}** | {vlm_str} |"
        )

    lines.extend(["", "## 3. Recovered Tasks Detail (`full_vla_guard`)", ""])
    recovered_rows = 0
    for suite in config.suites:
        eps = by_suite_episodes.get(suite.name, [])
        for ep in eps:
            if ep.mode == "full_vla_guard" and ep.success:
                tag = "RECOVERED" if ep.recovered_after_failure else "CLEAN-PASS"
                lines.append(
                    f"- `{suite.name}` task `{ep.episode_id}` [{tag}] "
                    f"steps={ep.steps}, alerts={ep.watchdog_alerts}, vlm={ep.vlm_calls} — {ep.task}"
                )
                recovered_rows += 1
    if recovered_rows == 0:
        lines.append("- (No passing `full_vla_guard` episodes recorded yet.)")

    return "\n".join(lines) + "\n"


def run_full_ablation(
    config: Full40AblationConfig,
    env_builder: Callable[[SuiteAblationSpec], BaseSandboxEnv],
    policy: BasePolicy,
    reasoner_builder: Callable[[Path], BaseVLMReasoner],
    suite_filter: set[str] | None = None,
    resume: bool = True,
    record_clips: bool = True,
    on_episode_done: Callable[[str, EpisodeSummary, float], None] | None = None,
) -> tuple[list[ModeMetrics], dict[str, list[ModeMetrics]]]:
    """Execute resumable multi-suite ablation with per-suite & aggregate JSONL/JSON/MD outputs."""
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    by_suite_episodes: dict[str, list[EpisodeSummary]] = {}
    by_suite_metrics: dict[str, list[ModeMetrics]] = {}
    condition_names = [c.name for c in config.conditions]
    last_manifest: RunManifest | None = None

    for suite in config.suites:
        suite_dir = output_dir / suite.name
        jsonl_path = suite_dir / "episodes.jsonl"
        clips_dir = suite_dir / "clips"

        should_run = suite_filter is None or suite.name in suite_filter
        if should_run:
            suite_dir.mkdir(parents=True, exist_ok=True)
            if resume:
                existing = _load_jsonl(jsonl_path)
            else:
                existing = []
                if jsonl_path.exists():
                    jsonl_path.unlink()
        else:
            existing = _load_jsonl(jsonl_path)

        completed: dict[tuple[str, int], EpisodeSummary] = {
            (ep.mode, ep.episode_id): ep for ep in existing
        }

        if should_run:
            expected_total = len(config.conditions) * len(suite.tasks)
            if len(completed) < expected_total:
                env = env_builder(suite)
                reasoner = reasoner_builder(suite_dir / "vlm_keyframes")
                runner = EvaluationRunner(
                    env=env,
                    policy=policy,
                    reasoner=reasoner,
                    watchdog_config=suite.watchdog,
                    recovery_config=config.recovery_fsm,
                    perception_config=config.perception_gate,
                    max_steps=suite.max_steps,
                )
                suite_manifest = runner.build_manifest(
                    experiment_name=f"{config.experiment_name}:{suite.name}",
                    extra={"suite": suite.name, "seed": config.seed},
                )
                (suite_dir / "run_manifest.json").write_text(
                    suite_manifest.model_dump_json(indent=2),
                    encoding="utf-8",
                )
                last_manifest = suite_manifest

                # Track per-task recorders for side-by-side failure vs recovery comparison GIFs
                ood_fail_recs: dict[int, EpisodeGifRecorder] = {}
                saved_comparison = False

                try:
                    with jsonl_path.open("a", encoding="utf-8") as log_f:
                        for cond in config.conditions:
                            saved_fail_clip = False
                            saved_rec_clip = False
                            for task_idx, task_id in enumerate(suite.tasks):
                                key = (cond.name, task_idx)
                                if key in completed:
                                    continue

                                want_rec = record_clips and (
                                    (cond.name == "ood_no_guard" and len(ood_fail_recs) < 3)
                                    or (cond.name == "full_vla_guard" and not saved_rec_clip)
                                )
                                rec = (
                                    EpisodeGifRecorder(
                                        label=f"{suite.name}:{cond.name}",
                                        frame_size=240,
                                    )
                                    if want_rec
                                    else None
                                )

                                t0 = time.perf_counter()
                                ep = runner.run_episode(
                                    episode_id=task_idx,
                                    task=task_id,
                                    seed=config.seed + task_idx,
                                    perturbation_cfg=cond.perturbation,
                                    guard_mode=cond.guard_mode,
                                    recorder=rec,
                                )
                                ep.mode = cond.name
                                elapsed = time.perf_counter() - t0

                                completed[key] = ep
                                log_f.write(ep.model_dump_json() + "\n")
                                log_f.flush()

                                if on_episode_done is not None:
                                    on_episode_done(suite.name, ep, elapsed)

                                if rec is not None and rec.frames:
                                    if cond.name == "ood_no_guard" and not ep.success:
                                        ood_fail_recs[task_idx] = rec
                                        if not saved_fail_clip:
                                            clips_dir.mkdir(parents=True, exist_ok=True)
                                            rec.save_gif(
                                                clips_dir / f"ood_no_guard_fail_ep{task_idx}.gif",
                                                fps=12,
                                                stride=2,
                                                colors=128,
                                            )
                                            saved_fail_clip = True
                                    elif cond.name == "full_vla_guard" and ep.success:
                                        clips_dir.mkdir(parents=True, exist_ok=True)
                                        rec.save_gif(
                                            clips_dir
                                            / f"full_vla_guard_recovered_ep{task_idx}.gif",
                                            fps=12,
                                            stride=2,
                                            colors=128,
                                        )
                                        if ep.recovered_after_failure:
                                            saved_rec_clip = True
                                        if not saved_comparison and ood_fail_recs:
                                            left_rec = ood_fail_recs.get(
                                                task_idx, next(iter(ood_fail_recs.values()))
                                            )
                                            save_side_by_side_gif(
                                                left_rec,
                                                rec,
                                                clips_dir / f"{suite.name}_recovery_comparison.gif",
                                                fps=12,
                                                stride=2,
                                                colors=128,
                                            )
                                            saved_comparison = True
                finally:
                    if hasattr(env, "close"):
                        env.close()

        # Order episodes deterministically per suite & write suite summary.json
        ordered_suite_eps: list[EpisodeSummary] = []
        suite_metrics: list[ModeMetrics] = []
        for cond_name in condition_names:
            cond_eps = [
                completed[(cond_name, idx)]
                for idx in range(len(suite.tasks))
                if (cond_name, idx) in completed
            ]
            if cond_eps:
                ordered_suite_eps.extend(cond_eps)
                suite_metrics.append(aggregate_metrics(cond_name, cond_eps))

        if ordered_suite_eps:
            by_suite_episodes[suite.name] = ordered_suite_eps
            by_suite_metrics[suite.name] = suite_metrics
            suite_dir.mkdir(parents=True, exist_ok=True)
            (suite_dir / "summary.json").write_text(
                json.dumps([m.model_dump() for m in suite_metrics], indent=2),
                encoding="utf-8",
            )

    # Rebuild combined cross-suite JSONL, summary.json, summary_by_suite.json, and Markdown report
    combined_by_mode: dict[str, list[EpisodeSummary]] = {c: [] for c in condition_names}
    combined_episodes: list[EpisodeSummary] = []
    for suite_idx, suite in enumerate(config.suites):
        for ep in by_suite_episodes.get(suite.name, []):
            combined_ep = ep.model_copy(
                update={
                    "episode_id": suite_idx * 10 + ep.episode_id,
                    "task": f"[{suite.name}] {ep.task}",
                }
            )
            combined_episodes.append(combined_ep)
            if ep.mode in combined_by_mode:
                combined_by_mode[ep.mode].append(combined_ep)

    overall_metrics = [
        aggregate_metrics(mode_name, eps) for mode_name, eps in combined_by_mode.items() if eps
    ]

    with (output_dir / "episodes.jsonl").open("w", encoding="utf-8") as f:
        for ep in combined_episodes:
            f.write(ep.model_dump_json() + "\n")

    (output_dir / "summary.json").write_text(
        json.dumps([m.model_dump() for m in overall_metrics], indent=2),
        encoding="utf-8",
    )

    by_suite_payload: dict[str, Any] = {
        "experiment_name": config.experiment_name,
        "overall": [m.model_dump() for m in overall_metrics],
        "suites": {
            suite.name: {
                "label": suite.label or suite.name,
                "max_steps": suite.max_steps,
                "watchdog": suite.watchdog.model_dump(),
                "watchdog_stats": _compute_suite_watchdog_stats(
                    by_suite_episodes.get(suite.name, [])
                ),
                "metrics": [m.model_dump() for m in by_suite_metrics.get(suite.name, [])],
            }
            for suite in config.suites
            if suite.name in by_suite_metrics
        },
    }
    (output_dir / "summary_by_suite.json").write_text(
        json.dumps(by_suite_payload, indent=2),
        encoding="utf-8",
    )

    md = render_ablation_markdown(config, overall_metrics, by_suite_metrics, by_suite_episodes)
    (output_dir / "ablation_report.md").write_text(md, encoding="utf-8")

    if last_manifest is not None:
        top_manifest = last_manifest.model_copy(
            update={
                "experiment_name": config.experiment_name,
                "suite": ",".join(s.name for s in config.suites),
            }
        )
    else:
        top_manifest = RunManifest(
            experiment_name=config.experiment_name,
            env_backend=config.backend,
            suite=",".join(s.name for s in config.suites),
            policy_type=config.policy,
            model_id=config.model_id,
            vlm_provider=(
                config.vlm_reasoner.provider if config.vlm_reasoner is not None else "unknown"
            ),
            vlm_model=str(
                (config.vlm_reasoner.model if config.vlm_reasoner is not None else "") or ""
            ),
            is_simulated_3d=config.backend not in ("", "mock"),
        )
    (output_dir / "run_manifest.json").write_text(
        top_manifest.model_dump_json(indent=2),
        encoding="utf-8",
    )

    return overall_metrics, by_suite_metrics
