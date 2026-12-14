"""Experiment artifact loader for VLA-Guard dashboards and portfolio reports.

Pure Python (zero Streamlit dependency) so it stays fast and unit-testable in CI.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from vla_guard.eval.runner import aggregate_metrics
from vla_guard.schemas import EpisodeSummary, ModeMetrics, RunManifest, VLMDiagnosis

_STEP_RE = re.compile(r"step_(\d+)")


@dataclass(slots=True)
class VLMArtifactRecord:
    """One saved slow-path VLM diagnosis paired with its 2x2 keyframe grid."""

    call_id: str
    step: int | None
    diagnosis: VLMDiagnosis
    diagnosis_json_path: Path
    grid_image_path: Path | None = None


@dataclass(slots=True)
class ExperimentRun:
    """Loaded telemetry, aggregated metrics, GIF clips, and VLM artifacts for a run directory."""

    name: str
    path: Path
    metrics: list[ModeMetrics] = field(default_factory=list)
    episodes: list[EpisodeSummary] = field(default_factory=list)
    clips: list[Path] = field(default_factory=list)
    vlm_artifacts: list[VLMArtifactRecord] = field(default_factory=list)
    manifest: RunManifest | None = None

    @property
    def is_real_3d(self) -> bool:
        if self.manifest is not None:
            return bool(
                self.manifest.is_simulated_3d
                or self.manifest.env_backend.lower() not in ("", "mock")
            )
        lower = self.name.lower()
        return any(
            token in lower
            for token in (
                "libero",
                "smolvla",
                "multisuit",
                "maniskill",
                "simpler",
                "ros2",
                "openvla",
                "pi0",
            )
        )

    @property
    def env_backend(self) -> str:
        if self.manifest is not None and self.manifest.env_backend:
            return self.manifest.env_backend
        for ep in self.episodes:
            if ep.env_backend:
                return ep.env_backend
        return "libero" if self.is_real_3d else "mock"

    @property
    def policy_label(self) -> str:
        if self.manifest is not None:
            return self.manifest.model_id or self.manifest.policy_type or "unknown"
        for ep in self.episodes:
            if ep.policy_name:
                return ep.policy_name
        return "smolvla" if self.is_real_3d else "mock_vla"

    @property
    def vlm_label(self) -> str:
        if self.manifest is not None:
            return self.manifest.vlm_model or self.manifest.vlm_provider or ""
        for ep in self.episodes:
            if ep.vlm_model:
                return ep.vlm_model
        return ""

    @property
    def display_tag(self) -> str:
        if self.manifest is not None:
            if not self.metrics and self.vlm_artifacts:
                return "VLM Smoke"
            backend = self.manifest.env_backend.upper() or "ENV"
            policy = self.manifest.policy_type or "policy"
            return f"{backend} · {policy}"
        return (
            "Real 3D LIBERO"
            if self.is_real_3d
            else ("VLM Smoke" if not self.metrics else "Mock CI")
        )

    @property
    def has_ablation_modes(self) -> bool:
        modes = {m.mode for m in self.metrics}
        return "ood_no_guard" in modes and "full_vla_guard" in modes


def _parse_step_from_name(stem: str) -> int | None:
    match = _STEP_RE.search(stem)
    return int(match.group(1)) if match else None


def load_vlm_artifacts(run_dir: Path) -> list[VLMArtifactRecord]:
    """Scan `vlm_keyframes/` (and run root as fallback) for saved VLM diagnosis artifacts."""
    search_dirs: list[Path] = []
    keyframes_dir = run_dir / "vlm_keyframes"
    if keyframes_dir.is_dir():
        search_dirs.append(keyframes_dir)
    search_dirs.append(run_dir)

    seen: set[Path] = set()
    records: list[VLMArtifactRecord] = []
    for directory in search_dirs:
        for diag_path in sorted(directory.glob("*_diagnosis.json")):
            resolved = diag_path.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            try:
                raw = json.loads(diag_path.read_text(encoding="utf-8"))
                diagnosis = VLMDiagnosis.model_validate(raw)
            except Exception:
                continue

            prefix = diag_path.name[: -len("_diagnosis.json")]
            grid_candidate = diag_path.with_name(f"{prefix}_grid.jpg")
            grid_path = grid_candidate if grid_candidate.is_file() else None
            records.append(
                VLMArtifactRecord(
                    call_id=prefix,
                    step=_parse_step_from_name(prefix),
                    diagnosis=diagnosis,
                    diagnosis_json_path=diag_path,
                    grid_image_path=grid_path,
                )
            )
    return records


def load_experiment_run(run_dir: Path) -> ExperimentRun:
    """Load summary metrics, episode JSONL logs, GIF clips, and VLM keyframes from a directory."""
    episodes: list[EpisodeSummary] = []
    episodes_path = run_dir / "episodes.jsonl"
    if episodes_path.is_file():
        for line in episodes_path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            try:
                episodes.append(EpisodeSummary.model_validate_json(stripped))
            except Exception:
                continue

    metrics: list[ModeMetrics] = []
    summary_path = run_dir / "summary.json"
    if summary_path.is_file():
        try:
            raw_summary = json.loads(summary_path.read_text(encoding="utf-8"))
            if isinstance(raw_summary, list):
                metrics = [ModeMetrics.model_validate(item) for item in raw_summary]
        except Exception:
            metrics = []

    if not metrics and episodes:
        by_mode: dict[str, list[EpisodeSummary]] = {}
        for ep in episodes:
            by_mode.setdefault(ep.mode, []).append(ep)
        metrics = [aggregate_metrics(mode, eps) for mode, eps in by_mode.items()]

    clips_dir = run_dir / "clips"
    clips: list[Path] = []
    if clips_dir.is_dir():
        clips.extend(sorted(clips_dir.glob("*.gif")))
    clips.extend(sorted(p for p in run_dir.glob("*.gif") if p not in clips))

    vlm_artifacts = load_vlm_artifacts(run_dir)

    manifest: RunManifest | None = None
    manifest_path = run_dir / "run_manifest.json"
    if manifest_path.is_file():
        try:
            manifest = RunManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            manifest = None

    return ExperimentRun(
        name=run_dir.name,
        path=run_dir,
        metrics=metrics,
        episodes=episodes,
        clips=clips,
        vlm_artifacts=vlm_artifacts,
        manifest=manifest,
    )


def discover_runs(outputs_root: Path = Path("outputs")) -> list[ExperimentRun]:
    """Discover all valid VLA-Guard experiment run directories under `outputs_root`."""
    if not outputs_root.is_dir():
        return []

    runs: list[ExperimentRun] = []
    for child in sorted(outputs_root.iterdir()):
        if not child.is_dir():
            continue
        has_artifacts = (
            (child / "summary.json").is_file()
            or (child / "episodes.jsonl").is_file()
            or (child / "vlm_keyframes").is_dir()
            or any(child.glob("*_diagnosis.json"))
        )
        if not has_artifacts:
            continue
        run = load_experiment_run(child)
        if run.metrics or run.episodes or run.vlm_artifacts:
            runs.append(run)

    # Sort real 3D LIBERO runs first, then runs with metrics, then alphabetically.
    runs.sort(key=lambda r: (not r.is_real_3d, not bool(r.metrics), r.name))
    return runs


def match_clip_for_episode(run: ExperimentRun, ep: EpisodeSummary) -> Path | None:
    """Find the recorded GIF clip matching a specific `(mode, episode_id)` if present."""
    suffix = f"_ep{ep.episode_id}.gif"
    prefix = f"{ep.mode}_"
    for clip in run.clips:
        name = clip.name
        if name.startswith(prefix) and name.endswith(suffix):
            return clip
    return None


def compute_run_kpis(run: ExperimentRun) -> dict[str, Any]:
    """Compute high-level KPI summary fields for both ablation and stress-matrix runs."""
    total_episodes = len(run.episodes) or sum(m.num_episodes for m in run.metrics)
    total_vlm_calls = sum(ep.vlm_calls for ep in run.episodes)
    vlm_latencies = [a.diagnosis.latency_ms for a in run.vlm_artifacts if a.diagnosis.latency_ms]
    mean_vlm_ms = sum(vlm_latencies) / len(vlm_latencies) if vlm_latencies else 0.0

    # Watchdog passive recall & FPR on episodes (where first_anomaly_step is logged).
    failed_eps = [ep for ep in run.episodes if not ep.success]
    succeeded_clean_eps = [
        ep for ep in run.episodes if ep.success and ep.mode in ("clean", "clean_baseline")
    ]
    passive_detected_fails = sum(1 for ep in failed_eps if ep.first_anomaly_step is not None)
    clean_false_positives = sum(
        1 for ep in succeeded_clean_eps if ep.first_anomaly_step is not None
    )
    watchdog_recall = (passive_detected_fails / len(failed_eps)) if failed_eps else None
    watchdog_fpr = (
        (clean_false_positives / len(succeeded_clean_eps)) if succeeded_clean_eps else None
    )

    kpis: dict[str, Any] = {
        "total_episodes": total_episodes,
        "total_vlm_calls": total_vlm_calls,
        "mean_vlm_latency_ms": round(mean_vlm_ms, 1),
        "watchdog_recall": watchdog_recall,
        "watchdog_fpr": watchdog_fpr,
    }

    ood = next((m for m in run.metrics if m.mode == "ood_no_guard"), None)
    ours = next((m for m in run.metrics if m.mode == "full_vla_guard"), None)
    clean_m = next((m for m in run.metrics if m.mode in ("clean", "clean_baseline")), None)

    if ood is not None and ours is not None:
        kpis["kind"] = "ablation"
        kpis["primary_label"] = "OOD Success Gain (vs No-Guard)"
        kpis["primary_value"] = f"+{(ours.success_rate - ood.success_rate) * 100:.1f} pp"
        kpis["secondary_label"] = "Post-Failure Recovery Rate (RSR)"
        kpis["secondary_value"] = f"{ours.recovery_success_rate * 100:.1f}%"
        kpis["tertiary_label"] = "Avg VLM Calls / Ep"
        kpis["tertiary_value"] = f"{ours.avg_vlm_calls:.2f}"
    elif run.metrics:
        kpis["kind"] = "matrix"
        ood_modes = [m for m in run.metrics if m.mode not in ("clean", "clean_baseline")]
        worst = min(ood_modes, key=lambda x: x.success_rate) if ood_modes else None
        kpis["primary_label"] = "Clean Baseline Success"
        if clean_m is not None:
            kpis["primary_value"] = f"{clean_m.success_rate * 100:.1f}%"
        else:
            avg_sr = sum(m.success_rate for m in run.metrics) / len(run.metrics)
            kpis["primary_label"] = "Mean Suite Success Rate"
            kpis["primary_value"] = f"{avg_sr * 100:.1f}%"
        if clean_m is not None and worst is not None:
            kpis["secondary_label"] = f"Worst OOD Drop ({worst.mode})"
            kpis["secondary_value"] = f"{(worst.success_rate - clean_m.success_rate) * 100:.1f} pp"
        else:
            kpis["secondary_label"] = "Evaluated Conditions"
            kpis["secondary_value"] = str(len(run.metrics))
        kpis["tertiary_label"] = "Watchdog Passive Recall"
        kpis["tertiary_value"] = (
            f"{watchdog_recall * 100:.1f}%" if watchdog_recall is not None else "N/A"
        )
    else:
        kpis["kind"] = "artifacts_only"
        kpis["primary_label"] = "Saved VLM Diagnoses"
        kpis["primary_value"] = str(len(run.vlm_artifacts))
        kpis["secondary_label"] = "Mean VLM Latency"
        kpis["secondary_value"] = f"{mean_vlm_ms:.0f} ms" if mean_vlm_ms else "N/A"
        kpis["tertiary_label"] = "Mean Confidence"
        confs = [a.diagnosis.confidence for a in run.vlm_artifacts]
        kpis["tertiary_value"] = f"{(sum(confs) / len(confs)):.2f}" if confs else "N/A"

    return kpis


def compute_recovery_attribution(run: ExperimentRun) -> dict[str, Any]:
    """Decompose guarded episode successes into proactive front-end vs mid-episode recovery."""
    guard_eps = [ep for ep in run.episodes if ep.mode == "full_vla_guard"]
    total = len(guard_eps)
    succeeded = [ep for ep in guard_eps if ep.success]
    mid_episode_rescued = sum(1 for ep in succeeded if ep.recoveries_attempted > 0)
    proactive_rescued = sum(
        1
        for ep in succeeded
        if ep.recoveries_attempted == 0
        and (ep.recovered_after_failure or ep.grounding_calls > 0 or ep.perception_hold_steps > 0)
    )
    clean_pass = len(succeeded) - mid_episode_rescued - proactive_rescued
    safe_aborts = sum(1 for ep in guard_eps if ep.aborted_safe)
    failed = total - len(succeeded) - safe_aborts
    avg_hold = (
        round(sum(ep.perception_hold_steps for ep in guard_eps) / total, 1) if total > 0 else 0.0
    )
    total_grounding = sum(ep.grounding_calls for ep in guard_eps)
    total_mid_vlm = sum(
        ep.mid_episode_vlm_calls
        if ep.mid_episode_vlm_calls
        else max(0, ep.vlm_calls - ep.grounding_calls)
        for ep in guard_eps
    )
    return {
        "total_guard_episodes": total,
        "total_succeeded": len(succeeded),
        "proactive_rescued": proactive_rescued,
        "mid_episode_rescued": mid_episode_rescued,
        "clean_pass": clean_pass,
        "safe_aborts": safe_aborts,
        "failed": max(0, failed),
        "avg_perception_hold_steps": avg_hold,
        "total_grounding_calls": total_grounding,
        "total_mid_episode_vlm_calls": total_mid_vlm,
    }


def build_cross_run_comparison_rows(runs: list[ExperimentRun]) -> list[dict[str, Any]]:
    """Build pure-Python cross-model / cross-environment comparison rows for dashboards & CI."""
    rows: list[dict[str, Any]] = []
    for r in runs:
        if not r.metrics:
            continue
        m_map = {m.mode: m for m in r.metrics}
        clean_m = m_map.get("clean_baseline") or m_map.get("clean")
        ood_m = m_map.get("ood_no_guard")
        naive_m = m_map.get("naive_retry")
        guard_m = m_map.get("full_vla_guard")
        gain_pp = (
            round((guard_m.success_rate - ood_m.success_rate) * 100.0, 1)
            if (guard_m is not None and ood_m is not None)
            else None
        )
        n_eps = len(r.episodes) or sum(m.num_episodes for m in r.metrics)
        rows.append(
            {
                "Run": r.name,
                "Backend": r.env_backend,
                "Policy": r.policy_label,
                "VLM": r.vlm_label or "—",
                "Control": r.manifest.control_mode if r.manifest else "delta_eef_osc",
                "Episodes": n_eps,
                "Clean SR (%)": (
                    round(clean_m.success_rate * 100.0, 1) if clean_m is not None else None
                ),
                "OOD No-Guard (%)": (
                    round(ood_m.success_rate * 100.0, 1) if ood_m is not None else None
                ),
                "Naive Retry (%)": (
                    round(naive_m.success_rate * 100.0, 1) if naive_m is not None else None
                ),
                "Full VLA-Guard (%)": (
                    round(guard_m.success_rate * 100.0, 1) if guard_m is not None else None
                ),
                "Guard Gain (pp)": gain_pp,
                "VLM Calls/Ep": (round(guard_m.avg_vlm_calls, 2) if guard_m is not None else None),
            }
        )
    return rows
