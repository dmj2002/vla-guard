"""Resumable multi-condition OOD stress-testing runner with automatic failure clip export."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

from vla_guard.eval.recorder import EpisodeGifRecorder, save_side_by_side_gif
from vla_guard.eval.runner import EvaluationRunner, aggregate_metrics
from vla_guard.schemas import EpisodeSummary, ModeMetrics, RunManifest, StressConditionSpec


def _load_existing_episodes(jsonl_path: Path) -> list[EpisodeSummary]:
    if not jsonl_path.exists():
        return []
    loaded: list[EpisodeSummary] = []
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        loaded.append(EpisodeSummary.model_validate_json(line))
    return loaded


def run_stress_matrix(
    runner: EvaluationRunner,
    tasks: list[str],
    conditions: list[StressConditionSpec],
    episodes_per_condition: int,
    seed: int,
    output_dir: Path,
    resume: bool = True,
    record_failure_clips: bool = True,
    comparison_gif_out: Path | None = None,
    on_episode_done: Callable[[EpisodeSummary], None] | None = None,
    experiment_name: str | None = None,
    manifest: RunManifest | None = None,
) -> list[ModeMetrics]:
    """Execute a multi-condition OOD benchmark with incremental JSONL checkpointing & resume."""
    output_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = output_dir / "episodes.jsonl"
    clips_dir = output_dir / "clips"

    if resume:
        existing = _load_existing_episodes(jsonl_path)
    else:
        existing = []
        if jsonl_path.exists():
            jsonl_path.unlink()

    completed_keys: dict[tuple[str, int], EpisodeSummary] = {
        (ep.mode, ep.episode_id): ep for ep in existing
    }

    clean_success_rec: EpisodeGifRecorder | None = None
    featured_fail_rec: EpisodeGifRecorder | None = None
    featured_recovered_rec: EpisodeGifRecorder | None = None

    with jsonl_path.open("a", encoding="utf-8") as log_file:
        for cond in conditions:
            recorded_fail_for_cond = False
            recorded_recovery_for_cond = False
            for ep_idx in range(episodes_per_condition):
                key = (cond.name, ep_idx)
                if key in completed_keys:
                    continue

                task = str(tasks[ep_idx % len(tasks)])
                should_record = record_failure_clips and (
                    (cond.name == "clean" and clean_success_rec is None)
                    or (
                        cond.guard_mode == "disabled"
                        and cond.name != "clean"
                        and not recorded_fail_for_cond
                    )
                    or (cond.guard_mode != "disabled" and not recorded_recovery_for_cond)
                )
                rec = EpisodeGifRecorder(label=cond.name, frame_size=240) if should_record else None

                summary = runner.run_episode(
                    episode_id=ep_idx,
                    task=task,
                    seed=seed + ep_idx,
                    perturbation_cfg=cond.perturbation,
                    guard_mode=cond.guard_mode,
                    recorder=rec,
                )
                summary.mode = cond.name
                completed_keys[key] = summary
                log_file.write(summary.model_dump_json() + "\n")
                log_file.flush()

                if on_episode_done is not None:
                    on_episode_done(summary)

                if rec is not None and rec.frames:
                    if cond.name == "clean" and summary.success and clean_success_rec is None:
                        clean_success_rec = rec
                        rec.save_gif(clips_dir / "clean_success.gif", fps=12, stride=2, colors=128)
                    elif cond.guard_mode != "disabled" and (
                        summary.recovered_after_failure
                        or (summary.success and featured_recovered_rec is None)
                    ):
                        if summary.recovered_after_failure:
                            recorded_recovery_for_cond = True
                        rec.save_gif(
                            clips_dir / f"{cond.name}_recovered_ep{ep_idx}.gif",
                            fps=12,
                            stride=2,
                            colors=128,
                        )
                        if (
                            featured_recovered_rec is None
                            or summary.recovered_after_failure
                            or cond.name == "full_vla_guard"
                        ):
                            featured_recovered_rec = rec
                    elif (
                        cond.guard_mode == "disabled"
                        and cond.name != "clean"
                        and not summary.success
                    ):
                        recorded_fail_for_cond = True
                        rec.save_gif(
                            clips_dir / f"{cond.name}_fail_ep{ep_idx}.gif",
                            fps=12,
                            stride=2,
                            colors=128,
                        )
                        if featured_fail_rec is None or cond.name in (
                            "ood_no_guard",
                            "ood_physical",
                        ):
                            featured_fail_rec = rec

    if comparison_gif_out is not None and featured_fail_rec is not None:
        if featured_recovered_rec is not None:
            # Phase 3 showcase: OOD No-Guard (Fail) vs Full VLA-Guard (Recovered Success)
            save_side_by_side_gif(
                featured_fail_rec,
                featured_recovered_rec,
                comparison_gif_out,
                fps=12,
                stride=2,
                colors=128,
            )
        elif clean_success_rec is not None:
            # Phase 2 showcase: Clean Baseline (Success) vs OOD Perturbed (Fail)
            save_side_by_side_gif(
                clean_success_rec,
                featured_fail_rec,
                comparison_gif_out,
                fps=12,
                stride=2,
                colors=128,
            )

    metrics: list[ModeMetrics] = []
    for cond in conditions:
        cond_eps = [
            completed_keys[(cond.name, i)]
            for i in range(episodes_per_condition)
            if (cond.name, i) in completed_keys
        ]
        metrics.append(aggregate_metrics(cond.name, cond_eps))

    with (output_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump([m.model_dump() for m in metrics], f, indent=2)

    resolved_manifest = manifest or runner.build_manifest(experiment_name or output_dir.name)
    (output_dir / "run_manifest.json").write_text(
        resolved_manifest.model_dump_json(indent=2),
        encoding="utf-8",
    )

    return metrics
