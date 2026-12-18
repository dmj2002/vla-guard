"""Command-line interface for VLA-Guard policy serving, evaluation, demos, and HTML reports."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import typer
import yaml
from rich.console import Console
from rich.table import Table

from vla_guard.eval.full40_ablation import (
    Full40AblationConfig,
    SuiteAblationSpec,
    run_full_ablation,
)
from vla_guard.eval.loader import load_experiment_run
from vla_guard.eval.recorder import EpisodeGifRecorder, save_side_by_side_gif
from vla_guard.eval.report import render_html_report, render_portfolio_html
from vla_guard.eval.runner import EvaluationRunner, aggregate_metrics
from vla_guard.eval.stress_suite import run_stress_matrix
from vla_guard.guard.perception_gate import PerceptionGateConfig
from vla_guard.guard.recovery_fsm import RecoveryConfig
from vla_guard.guard.registry import build_reasoner, list_reasoners
from vla_guard.guard.vlm_reasoner import BaseVLMReasoner
from vla_guard.guard.watchdog import WatchdogConfig
from vla_guard.policy_server.base import BasePolicy
from vla_guard.policy_server.client import RemotePolicyClient
from vla_guard.policy_server.registry import build_policy, list_policies
from vla_guard.sandbox.base import BaseSandboxEnv
from vla_guard.sandbox.registry import build_env, list_envs
from vla_guard.schemas import (
    ModeMetrics,
    PerturbationConfig,
    RunManifest,
    StressConditionSpec,
    VLMReasonerConfig,
)

app = typer.Typer(
    name="vla-guard",
    help="VLA-Guard: OOD stress-testing sandbox & hierarchical VLM recovery for VLA policies.",
    no_args_is_help=True,
)
console = Console()


def _render_metrics_table(title: str, metrics: list[ModeMetrics]) -> None:
    table = Table(title=title)
    table.add_column("Mode", style="cyan", no_wrap=True)
    table.add_column("Success Rate", justify="right", style="green")
    table.add_column("Recovery Rate", justify="right")
    table.add_column("Safe Abort", justify="right")
    table.add_column("Avg Steps", justify="right")
    table.add_column("Alerts/Ep", justify="right")
    table.add_column("VLM Calls/Ep", justify="right")
    table.add_column("Policy ms", justify="right")

    for m in metrics:
        table.add_row(
            m.mode,
            f"{m.success_rate * 100:.1f}%",
            f"{m.recovery_success_rate * 100:.1f}%",
            f"{m.safe_abort_rate * 100:.1f}%",
            f"{m.avg_steps:.1f}",
            f"{m.avg_watchdog_alerts:.2f}",
            f"{m.avg_vlm_calls:.2f}",
            f"{m.mean_policy_latency_ms:.2f}",
        )
    console.print(table)


def _load_guard_configs(
    raw: dict[str, Any],
    guard_config_path: Path | None = None,
    config_base_dir: Path | None = None,
) -> tuple[
    WatchdogConfig | None,
    RecoveryConfig | None,
    VLMReasonerConfig | None,
    PerceptionGateConfig | None,
]:
    """Load and merge Watchdog / RecoveryFSM / VLM / PerceptionGate configs."""
    base_doc: dict[str, Any] = {}
    resolved_guard_path = guard_config_path
    if resolved_guard_path is None and raw.get("guard_config"):
        cand = Path(str(raw["guard_config"]))
        if not cand.is_file() and config_base_dir is not None:
            alt = config_base_dir / cand
            if alt.is_file():
                cand = alt
        resolved_guard_path = cand

    if resolved_guard_path is not None:
        if not resolved_guard_path.is_file():
            raise typer.BadParameter(f"Guard config file not found: {resolved_guard_path}")
        loaded = yaml.safe_load(resolved_guard_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            base_doc = loaded

    def _merge_section(key: str) -> dict[str, Any] | None:
        sec_base = base_doc.get(key)
        sec_inline = raw.get(key)
        if not isinstance(sec_base, dict) and not isinstance(sec_inline, dict):
            return None
        merged: dict[str, Any] = {}
        if isinstance(sec_base, dict):
            merged.update(sec_base)
        if isinstance(sec_inline, dict):
            merged.update(sec_inline)
        return merged

    wd_dict = _merge_section("watchdog")
    vlm_dict = _merge_section("vlm_reasoner")
    rec_dict = _merge_section("recovery_fsm")
    pg_dict = _merge_section("perception_gate")

    wd_cfg = WatchdogConfig.model_validate(wd_dict) if wd_dict is not None else None
    vlm_cfg = VLMReasonerConfig.model_validate(vlm_dict) if vlm_dict is not None else None
    pg_cfg = PerceptionGateConfig.model_validate(pg_dict) if pg_dict is not None else None
    if rec_dict is not None:
        if vlm_cfg is not None and "min_confidence" not in rec_dict:
            rec_dict["min_confidence"] = vlm_cfg.min_confidence
        rec_cfg: RecoveryConfig | None = RecoveryConfig.model_validate(rec_dict)
    elif vlm_cfg is not None and "min_confidence" in vlm_cfg.model_fields_set:
        rec_cfg = RecoveryConfig(min_confidence=vlm_cfg.min_confidence)
    else:
        rec_cfg = None

    return wd_cfg, rec_cfg, vlm_cfg, pg_cfg


def _build_env_from_raw(
    backend_name: str,
    raw: dict[str, Any],
    max_steps: int,
    suite_override: str = "",
) -> BaseSandboxEnv:
    env_kwargs: dict[str, Any] = dict(raw.get("env_kwargs") or {})
    for key in (
        "suite",
        "suite_name",
        "camera_resolution",
        "env_id",
        "control_mode",
        "control_mode_str",
        "obs_mode",
        "control_hz",
        "gripper_open_val",
        "gripper_close_val",
        "rotate_180",
        "settle_steps",
        "topics",
        "robot_spec",
        "sleep_to_rate",
        "render_mode",
        "image_size",
    ):
        if key in raw and key not in env_kwargs:
            env_kwargs[key] = raw[key]
    if suite_override:
        env_kwargs["suite_name"] = suite_override
    env_kwargs["max_steps"] = max_steps
    try:
        return build_env(backend_name, **env_kwargs)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc


def _build_policy_from_raw(
    raw: dict[str, Any],
    policy_url: str | None = None,
    policy_override: str = "",
    model_id_override: str = "",
) -> tuple[BasePolicy, RemotePolicyClient | None]:
    resolved_url = policy_url or raw.get("policy_url")
    if resolved_url:
        remote_client = RemotePolicyClient(base_url=str(resolved_url))
        health = remote_client.health()
        console.print(
            f"[green]Connected to remote policy server:[/green] "
            f"{health.policy_name} (type={health.policy_type}, device={health.device}, "
            f"action_dim={health.action_dim})"
        )
        return remote_client, remote_client

    resolved_policy = policy_override or str(raw.get("policy", "mock_vla"))
    pol_kwargs: dict[str, Any] = dict(raw.get("policy_kwargs") or {})
    for key in (
        "model_id",
        "device",
        "dtype",
        "unnorm_key",
        "load_in_4bit",
        "load_in_8bit",
        "camera_key_map",
        "chunk_return_steps",
        "predict_path",
        "reset_path",
        "payload_format",
        "base_url",
        "action_dim",
        "camera_name",
        "prompt_template",
    ):
        if key in raw and key not in pol_kwargs:
            pol_kwargs[key] = raw[key]
    if model_id_override:
        pol_kwargs["model_id"] = model_id_override

    try:
        return build_policy(resolved_policy, **pol_kwargs), None
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc


def _build_reasoner_from_options(
    reasoner_override: str,
    default_provider: str,
    vlm_cfg: VLMReasonerConfig | None = None,
    vlm_model: str | None = None,
    vlm_base_url: str | None = None,
    save_artifacts_dir: Path | None = None,
) -> BaseVLMReasoner:
    provider = reasoner_override or (vlm_cfg.provider if vlm_cfg is not None else default_provider)
    try:
        if vlm_cfg is not None:
            updates: dict[str, Any] = {"provider": provider}
            if vlm_model:
                updates["model"] = vlm_model
            if vlm_base_url:
                updates["base_url"] = vlm_base_url
            merged_cfg = vlm_cfg.model_copy(update=updates)
            return build_reasoner(merged_cfg, save_artifacts_dir=save_artifacts_dir)
        extra: dict[str, Any] = {}
        if vlm_model:
            extra["model"] = vlm_model
        if vlm_base_url:
            extra["base_url"] = vlm_base_url
        return build_reasoner(provider, save_artifacts_dir=save_artifacts_dir, **extra)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc


@app.command(name="list-plugins")
def list_plugins() -> None:
    """Display all registered sandbox environments, policy adapters, and VLM reasoners."""
    table = Table(title="VLA-Guard Registered Plugins")
    table.add_column("Category", style="bold cyan", no_wrap=True)
    table.add_column("Registered Names", style="green")
    table.add_row("Sandboxes (Env Registry)", ", ".join(list_envs()))
    table.add_row("Policies (Policy Registry)", ", ".join(list_policies()))
    table.add_row("VLM Reasoners (Guard Registry)", ", ".join(list_reasoners()))
    console.print(table)


@app.command()
def serve(
    policy: str = typer.Option(
        "mock",
        "--policy",
        "-p",
        help="Registered policy backend (e.g. mock | smolvla | lerobot | act | pi0 | openvla).",
    ),
    model_id: str = typer.Option(
        "",
        "--model-id",
        help="Hugging Face checkpoint ID or local path (optional for mock).",
    ),
    device: str = typer.Option("cuda", "--device", help="Inference device: cuda | cpu"),
    dtype: str = typer.Option(
        "bfloat16", "--dtype", help="CUDA autocast dtype: bfloat16 | float16 | float32"
    ),
    unnorm_key: str = typer.Option(
        "bridge_orig", "--unnorm-key", help="Action un-normalization key (for OpenVLA)."
    ),
    load_in_4bit: bool = typer.Option(
        False,
        "--load-in-4bit",
        help="Enable 4-bit bitsandbytes quantization (OpenVLA / large VLA).",
    ),
    load_in_8bit: bool = typer.Option(
        False, "--load-in-8bit", help="Enable 8-bit bitsandbytes quantization."
    ),
    host: str = typer.Option("127.0.0.1", "--host", help="Bind host address."),
    port: int = typer.Option(8000, "--port", help="Bind TCP port."),
) -> None:
    """Start the decoupled FastAPI VLA policy inference server for any registered policy."""
    from vla_guard.policy_server.server import run_policy_server

    pol_kwargs: dict[str, Any] = {
        "device": device,
        "dtype": dtype,
        "unnorm_key": unnorm_key,
        "load_in_4bit": load_in_4bit,
        "load_in_8bit": load_in_8bit,
    }
    if model_id:
        pol_kwargs["model_id"] = model_id

    try:
        pol = build_policy(policy, **pol_kwargs)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc

    resolved_name = (
        str(getattr(pol, "model_id", "") or getattr(pol, "model_name", "") or policy)
        if policy not in ("mock", "mock_vla")
        else "mock_vla"
    )
    resolved_device = "cpu" if policy in ("mock", "mock_vla") else device
    resolved_type = str(getattr(pol, "policy_type", policy))

    console.print(
        f"[bold cyan]Starting VLA-Guard Policy Server[/bold cyan] "
        f"({resolved_name}, type={resolved_type}, device={resolved_device}) at http://{host}:{port}"
    )
    run_policy_server(
        policy=pol,
        host=host,
        port=port,
        policy_name=resolved_name,
        device=resolved_device,
        policy_type=resolved_type,
    )


@app.command(name="eval")
def evaluate(
    config_path: Path = typer.Option(
        Path("configs/bench_clean.yaml"),
        "--config",
        "-c",
        help="YAML benchmark config path.",
    ),
    backend: str = typer.Option(
        "",
        "--backend",
        help="Override sandbox backend (e.g. mock | libero | gym | maniskill | simpler | ros2).",
    ),
    suite: str = typer.Option(
        "",
        "--suite",
        help="Override benchmark suite / env suite name (defaults to YAML value).",
    ),
    policy: str = typer.Option(
        "",
        "--policy",
        help="Override registered policy backend (defaults to YAML value).",
    ),
    model_id: str = typer.Option(
        "",
        "--model-id",
        help="Override policy checkpoint ID.",
    ),
    policy_url: str | None = typer.Option(
        None,
        "--policy-url",
        help="URL of a running `vla-guard serve` instance (e.g. http://127.0.0.1:8000).",
    ),
    guard_mode: str = typer.Option(
        "disabled",
        "--guard-mode",
        help="Guard mode: disabled | naive_retry | full_vla_guard",
    ),
    guard_config: Path | None = typer.Option(
        None,
        "--guard-config",
        help="Optional YAML file defining watchdog / recovery_fsm / vlm_reasoner parameters.",
    ),
    reasoner: str = typer.Option(
        "",
        "--reasoner",
        help="VLM reasoner backend: mock_vlm | openai_compatible | local_hf | ollama | vllm",
    ),
    vlm_model: str | None = typer.Option(
        None,
        "--vlm-model",
        help="Optional override for slow-path VLM model ID.",
    ),
    vlm_base_url: str | None = typer.Option(
        None,
        "--vlm-base-url",
        help="Optional override for OpenAI-compatible VLM API base URL.",
    ),
    episodes: int | None = typer.Option(
        None, "--episodes", "-n", help="Override number of episodes."
    ),
    async_vlm: bool = typer.Option(
        False,
        "--async-vlm",
        help="Run slow-path VLM in a background thread while holding pose (ideal for ROS2).",
    ),
    action_ema: float = typer.Option(
        1.0,
        "--action-ema",
        help="Optional EMA temporal action smoothing alpha in (0, 1] (1.0 = off).",
    ),
    record_gif: Path | None = typer.Option(
        None, "--record-gif", help="Record the first episode as an annotated HUD GIF."
    ),
    html_out: Path | None = typer.Option(
        None, "--html-out", help="Optional static HTML report destination."
    ),
) -> None:
    """Evaluate any registered local or remote policy against any registered sandbox backend."""
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    resolved_backend = backend or str(raw.get("backend", "mock"))
    tasks: list[str] = [str(t) for t in raw.get("tasks", ["0"])]
    num_eps = episodes if episodes is not None else int(raw.get("num_episodes", 5))
    seed = int(raw.get("seed", 42))
    max_steps = int(raw.get("max_steps", 120))
    pert_cfg = PerturbationConfig.model_validate(raw.get("perturbation", {}))
    output_dir = Path(raw.get("output_dir", "outputs/eval_run"))
    experiment_name = str(raw.get("experiment_name", guard_mode))

    wd_cfg, rec_cfg, vlm_cfg, pg_cfg = _load_guard_configs(
        raw, guard_config_path=guard_config, config_base_dir=config_path.parent
    )
    env = _build_env_from_raw(resolved_backend, raw=raw, max_steps=max_steps, suite_override=suite)
    pol, remote_client = _build_policy_from_raw(
        raw,
        policy_url=policy_url,
        policy_override=policy,
        model_id_override=model_id,
    )
    vlm = _build_reasoner_from_options(
        reasoner_override=reasoner,
        default_provider="mock_vlm",
        vlm_cfg=vlm_cfg,
        vlm_model=vlm_model,
        vlm_base_url=vlm_base_url,
        save_artifacts_dir=output_dir / "vlm_keyframes" if guard_mode == "full_vla_guard" else None,
    )
    runner = EvaluationRunner(
        env=env,
        policy=pol,
        reasoner=vlm,
        watchdog_config=wd_cfg,
        recovery_config=rec_cfg,
        perception_config=pg_cfg,
        async_vlm_diagnosis=async_vlm,
        action_ema_alpha=action_ema,
        max_steps=max_steps,
    )

    summaries = []
    try:
        for ep_idx in range(num_eps):
            task = str(tasks[ep_idx % len(tasks)])
            rec = (
                EpisodeGifRecorder(label=f"{resolved_backend}:{guard_mode}")
                if (record_gif is not None and ep_idx == 0)
                else None
            )
            ep = runner.run_episode(
                episode_id=ep_idx,
                task=task,
                seed=seed + ep_idx,
                perturbation_cfg=pert_cfg,
                guard_mode=guard_mode,
                recorder=rec,
            )
            ep.mode = experiment_name
            summaries.append(ep)
            if rec is not None and record_gif is not None:
                rec.save_gif(record_gif, fps=12, stride=2, colors=128)
                console.print(f"[bold green]Saved HUD GIF -> {record_gif}[/bold green]")
    finally:
        if remote_client is not None:
            remote_client.close()
        env.close()

    metrics = [aggregate_metrics(experiment_name, summaries)]
    manifest = runner.build_manifest(
        experiment_name, extra={"guard_mode": guard_mode, "seed": seed}
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "episodes.jsonl").open("w", encoding="utf-8") as f:
        for ep in summaries:
            f.write(ep.model_dump_json() + "\n")
    with (output_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump([m.model_dump() for m in metrics], f, indent=2)
    (output_dir / "run_manifest.json").write_text(
        manifest.model_dump_json(indent=2),
        encoding="utf-8",
    )

    _render_metrics_table(f"VLA-Guard Eval ({resolved_backend})", metrics)

    if html_out is not None:
        html_out.parent.mkdir(parents=True, exist_ok=True)
        html_out.write_text(
            render_html_report(
                metrics,
                subtitle=f"Backend: {resolved_backend} · Guard: {guard_mode}",
                manifest=manifest,
            ),
            encoding="utf-8",
        )
        console.print(f"[bold green]Exported static HTML report -> {html_out}[/bold green]")


@app.command()
def demo(
    config_path: Path = typer.Option(
        Path("configs/bench_ood_suite.yaml"),
        "--config",
        "-c",
        help="Path to the YAML benchmark configuration.",
    ),
    guard_config: Path | None = typer.Option(
        None,
        "--guard-config",
        help="Optional YAML file defining watchdog / recovery_fsm / vlm_reasoner parameters.",
    ),
    episodes: int = typer.Option(12, "--episodes", "-n", help="Episodes per ablation mode."),
    output_dir: Path = typer.Option(
        Path("outputs/demo_ablation"),
        "--output",
        "-o",
        help="Directory to write JSONL logs and summary metrics.",
    ),
    html_out: Path | None = typer.Option(
        Path("docs/index.html"),
        "--html-out",
        help="Optional output path for the GitHub Pages static HTML report.",
    ),
    record_gif: Path | None = typer.Option(
        Path("assets/vla_guard_demo.gif"),
        "--record-gif",
        help="Optional output path for a side-by-side No-Guard vs VLA-Guard comparison GIF.",
    ),
) -> None:
    """Run the 4-mode ablation suite on the local mock sandbox and export report + demo GIF."""
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    ood_cfg = PerturbationConfig.model_validate(raw.get("perturbation", {}))
    tasks = raw.get("tasks", ["pick_up_the_black_bowl_and_place_it_on_the_plate"])
    seed = int(raw.get("seed", 42))
    max_steps = int(raw.get("max_steps", 120))
    wd_cfg, rec_cfg, _, pg_cfg = _load_guard_configs(
        raw, guard_config_path=guard_config, config_base_dir=config_path.parent
    )

    runner = EvaluationRunner(
        watchdog_config=wd_cfg,
        recovery_config=rec_cfg,
        perception_config=pg_cfg,
        max_steps=max_steps,
    )
    metrics = runner.run_ablation_suite(
        tasks=tasks,
        ood_config=ood_cfg,
        num_episodes_per_mode=episodes,
        seed=seed,
        output_dir=output_dir,
        experiment_name=str(raw.get("experiment_name", output_dir.name)),
    )
    _render_metrics_table("VLA-Guard Ablation Summary (Mock 3D Sandbox)", metrics)

    if record_gif is not None:
        left_rec = EpisodeGifRecorder(label="OOD No-Guard", frame_size=220)
        right_rec = EpisodeGifRecorder(label="Full VLA-Guard", frame_size=220)
        runner.run_episode(0, tasks[0], seed, ood_cfg, guard_mode="disabled", recorder=left_rec)
        runner.run_episode(
            0, tasks[0], seed, ood_cfg, guard_mode="full_vla_guard", recorder=right_rec
        )
        save_side_by_side_gif(left_rec, right_rec, record_gif, fps=10)
        console.print(f"[bold green]Saved side-by-side demo GIF -> {record_gif}[/bold green]")

    if html_out is not None:
        html_out.parent.mkdir(parents=True, exist_ok=True)
        manifest = runner.build_manifest(str(raw.get("experiment_name", output_dir.name)))
        html_out.write_text(render_html_report(metrics, manifest=manifest), encoding="utf-8")
        console.print(f"[bold green]Exported static HTML report -> {html_out}[/bold green]")


@app.command()
def stress(
    config_path: Path = typer.Option(
        Path("configs/libero_ood_matrix.yaml"),
        "--config",
        "-c",
        help="YAML multi-condition OOD stress-test matrix config.",
    ),
    backend: str = typer.Option(
        "",
        "--backend",
        help="Override sandbox backend (e.g. mock | libero | gym | maniskill | simpler | ros2).",
    ),
    policy: str = typer.Option(
        "",
        "--policy",
        help="Override registered policy backend.",
    ),
    model_id: str = typer.Option(
        "",
        "--model-id",
        help="Override policy checkpoint ID.",
    ),
    policy_url: str | None = typer.Option(
        None,
        "--policy-url",
        help="Remote `vla-guard serve` URL (e.g. http://127.0.0.1:8000).",
    ),
    guard_config: Path | None = typer.Option(
        None,
        "--guard-config",
        help="Optional YAML file defining watchdog / recovery_fsm / vlm_reasoner parameters.",
    ),
    reasoner: str = typer.Option(
        "",
        "--reasoner",
        help="VLM reasoner backend: mock_vlm | openai_compatible | local_hf | ollama | vllm",
    ),
    vlm_model: str | None = typer.Option(
        None, "--vlm-model", help="Optional override for slow-path VLM model ID."
    ),
    vlm_base_url: str | None = typer.Option(
        None, "--vlm-base-url", help="Optional override for OpenAI-compatible VLM API base URL."
    ),
    episodes: int | None = typer.Option(
        None, "--episodes", "-n", help="Override episodes per OOD condition."
    ),
    async_vlm: bool = typer.Option(
        False,
        "--async-vlm",
        help="Run slow-path VLM in a background thread while holding pose (ideal for ROS2).",
    ),
    action_ema: float = typer.Option(
        1.0,
        "--action-ema",
        help="Optional EMA temporal action smoothing alpha in (0, 1] (1.0 = off).",
    ),
    resume: bool = typer.Option(
        True,
        "--resume/--no-resume",
        help="Resume from existing episodes.jsonl checkpoint in output_dir.",
    ),
    record_failures: bool = typer.Option(
        True,
        "--record-failures/--no-record-failures",
        help="Save annotated GIF clips for failing episodes.",
    ),
    comparison_gif: Path | None = typer.Option(
        None,
        "--comparison-gif",
        help="Optional side-by-side Clean vs OOD-Failure comparison GIF path.",
    ),
    html_out: Path | None = typer.Option(
        Path("docs/index.html"),
        "--html-out",
        help="Optional static HTML report destination.",
    ),
) -> None:
    """Run a resumable multi-condition 4D OOD stress-test matrix and classify Failure Taxonomy."""
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    resolved_backend = backend or str(raw.get("backend", "mock"))
    tasks: list[str] = [str(t) for t in raw.get("tasks", ["0"])]
    num_eps = episodes if episodes is not None else int(raw.get("episodes_per_condition", 5))
    seed = int(raw.get("seed", 42))
    max_steps = int(raw.get("max_steps", 260))
    output_dir = Path(raw.get("output_dir", "outputs/ood_matrix"))
    experiment_name = str(raw.get("experiment_name", output_dir.name))
    conditions = [StressConditionSpec.model_validate(item) for item in raw.get("conditions", [])]

    wd_cfg, rec_cfg, vlm_cfg, pg_cfg = _load_guard_configs(
        raw, guard_config_path=guard_config, config_base_dir=config_path.parent
    )
    env = _build_env_from_raw(resolved_backend, raw=raw, max_steps=max_steps)
    pol, remote_client = _build_policy_from_raw(
        raw,
        policy_url=policy_url,
        policy_override=policy,
        model_id_override=model_id,
    )
    vlm = _build_reasoner_from_options(
        reasoner_override=reasoner,
        default_provider="mock_vlm",
        vlm_cfg=vlm_cfg,
        vlm_model=vlm_model,
        vlm_base_url=vlm_base_url,
        save_artifacts_dir=output_dir / "vlm_keyframes",
    )
    runner = EvaluationRunner(
        env=env,
        policy=pol,
        reasoner=vlm,
        watchdog_config=wd_cfg,
        recovery_config=rec_cfg,
        perception_config=pg_cfg,
        async_vlm_diagnosis=async_vlm,
        action_ema_alpha=action_ema,
        max_steps=max_steps,
    )
    manifest = runner.build_manifest(experiment_name, extra={"seed": seed})

    def _log_ep(ep: Any) -> None:
        if ep.success and ep.recovered_after_failure:
            status = "[bold green]RECOVERED[/bold green]"
        elif ep.success:
            status = "[green]OK[/green]"
        elif ep.aborted_safe:
            status = "[magenta]ABORT_SAFE[/magenta]"
        else:
            status = f"[red]FAIL ({ep.passive_failure_mode.value})[/red]"
        console.print(
            f"  [{ep.mode}] ep={ep.episode_id} | {status} | steps={ep.steps} | "
            f"alerts={ep.watchdog_alerts} | vlm={ep.vlm_calls} | events={ep.perturbation_events}"
        )

    try:
        metrics = run_stress_matrix(
            runner=runner,
            tasks=tasks,
            conditions=conditions,
            episodes_per_condition=num_eps,
            seed=seed,
            output_dir=output_dir,
            resume=resume,
            record_failure_clips=record_failures,
            comparison_gif_out=comparison_gif,
            on_episode_done=_log_ep,
            experiment_name=experiment_name,
            manifest=manifest,
        )
    finally:
        if remote_client is not None:
            remote_client.close()
        env.close()

    _render_metrics_table(f"VLA-Guard 4D OOD Stress Matrix ({resolved_backend})", metrics)

    if html_out is not None:
        html_out.parent.mkdir(parents=True, exist_ok=True)
        html_out.write_text(
            render_html_report(
                metrics,
                title="VLA-Guard · 4D OOD Stress-Test Benchmark",
                subtitle=(
                    f"Backend: {resolved_backend} · "
                    f"Suite: {raw.get('suite', resolved_backend)} · {num_eps} eps/condition"
                ),
                manifest=manifest,
            ),
            encoding="utf-8",
        )
        console.print(f"[bold green]Exported static HTML report -> {html_out}[/bold green]")


@app.command(name="ablation-all")
def ablation_all(
    config_path: Path = typer.Option(
        Path("configs/libero_full40_ablation.yaml"),
        "--config",
        "-c",
        help="Multi-suite recovery ablation YAML config.",
    ),
    backend: str = typer.Option(
        "",
        "--backend",
        help="Override sandbox backend (e.g. mock | libero | gym | maniskill | simpler | ros2).",
    ),
    policy: str = typer.Option(
        "",
        "--policy",
        help="Override registered policy backend.",
    ),
    model_id: str = typer.Option(
        "",
        "--model-id",
        help="Override policy checkpoint ID.",
    ),
    policy_url: str | None = typer.Option(
        None,
        "--policy-url",
        help="Remote `vla-guard serve` URL (e.g. http://127.0.0.1:8000).",
    ),
    guard_config: Path | None = typer.Option(
        None,
        "--guard-config",
        help="Optional YAML file defining watchdog / recovery_fsm / vlm_reasoner parameters.",
    ),
    reasoner: str = typer.Option(
        "",
        "--reasoner",
        help="VLM reasoner backend: mock_vlm | openai_compatible | local_hf | ollama | vllm",
    ),
    vlm_model: str | None = typer.Option(
        None, "--vlm-model", help="Optional override for slow-path VLM model ID."
    ),
    vlm_base_url: str | None = typer.Option(
        None, "--vlm-base-url", help="Optional override for OpenAI-compatible VLM API base URL."
    ),
    suites: str | None = typer.Option(
        None,
        "--suites",
        help="Optional comma-separated suite filter (e.g. libero_spatial,libero_object).",
    ),
    resume: bool = typer.Option(
        True,
        "--resume/--no-resume",
        help="Resume from per-suite episodes.jsonl checkpoints.",
    ),
    record_clips: bool = typer.Option(
        True,
        "--record-clips/--no-record-clips",
        help="Save per-suite failure/recovery GIF clips.",
    ),
) -> None:
    """Run resumable multi-suite closed-loop recovery ablation and aggregate all results."""
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    cfg = Full40AblationConfig.model_validate(raw)
    resolved_backend = backend or cfg.backend
    suite_filter = (
        {s.strip() for s in suites.split(",") if s.strip()} if suites is not None else None
    )

    _, rec_cfg, vlm_cfg, pg_cfg = _load_guard_configs(
        raw, guard_config_path=guard_config, config_base_dir=config_path.parent
    )
    updates: dict[str, Any] = {}
    if rec_cfg is not None:
        updates["recovery_fsm"] = rec_cfg
    if vlm_cfg is not None:
        updates["vlm_reasoner"] = vlm_cfg
    if pg_cfg is not None:
        updates["perception_gate"] = pg_cfg
    if updates:
        cfg = cfg.model_copy(update=updates)

    def _build_suite_env(suite_spec: SuiteAblationSpec) -> BaseSandboxEnv:
        suite_raw = {
            **raw,
            "camera_resolution": cfg.camera_resolution,
            "suite": suite_spec.name,
            "env_kwargs": dict(cfg.env_kwargs),
        }
        return _build_env_from_raw(
            resolved_backend,
            raw=suite_raw,
            max_steps=suite_spec.max_steps,
            suite_override=suite_spec.name,
        )

    def _build_suite_reasoner(vlm_dir: Path) -> BaseVLMReasoner:
        return _build_reasoner_from_options(
            reasoner_override=reasoner,
            default_provider="openai_compatible",
            vlm_cfg=cfg.vlm_reasoner,
            vlm_model=vlm_model,
            vlm_base_url=vlm_base_url,
            save_artifacts_dir=vlm_dir,
        )

    pol_raw = {
        **raw,
        "policy": cfg.policy,
        "model_id": cfg.model_id,
        "device": cfg.device,
        "dtype": cfg.dtype,
        "policy_kwargs": dict(cfg.policy_kwargs),
    }
    pol, remote_client = _build_policy_from_raw(
        pol_raw,
        policy_url=policy_url,
        policy_override=policy,
        model_id_override=model_id,
    )

    def _log_ep(suite_name: str, ep: Any, elapsed: float) -> None:
        if ep.success and ep.recovered_after_failure:
            status = "[bold green]RECOVERED[/bold green]"
        elif ep.success:
            status = "[green]OK[/green]"
        elif ep.aborted_safe:
            status = "[magenta]ABORT_SAFE[/magenta]"
        else:
            status = f"[red]FAIL ({ep.passive_failure_mode.value})[/red]"
        console.print(
            f"  [{suite_name} | {ep.mode}] t={ep.episode_id} | {status} | "
            f"steps={ep.steps} | alerts={ep.watchdog_alerts} | vlm={ep.vlm_calls} | "
            f"{elapsed:.1f}s | {ep.task}"
        )

    try:
        overall, by_suite = run_full_ablation(
            config=cfg,
            env_builder=_build_suite_env,
            policy=pol,
            reasoner_builder=_build_suite_reasoner,
            suite_filter=suite_filter,
            resume=resume,
            record_clips=record_clips,
            on_episode_done=_log_ep,
        )
    finally:
        if remote_client is not None:
            remote_client.close()

    for suite_name, s_metrics in by_suite.items():
        _render_metrics_table(f"Suite Summary · {suite_name}", s_metrics)
    if overall:
        _render_metrics_table(f"Overall Multi-Suite Ablation ({resolved_backend})", overall)
    console.print(
        f"[bold green]Saved aggregated outputs -> {cfg.output_dir}/ablation_report.md[/bold green]"
    )


@app.command()
def report(
    summary_json: Path = typer.Argument(
        ...,
        help="Path to a summary.json generated by EvaluationRunner.",
    ),
    html_out: Path = typer.Option(
        Path("docs/index.html"),
        "--html-out",
        help="Output path for the static HTML report.",
    ),
    subtitle: str | None = typer.Option(
        None,
        "--subtitle",
        help="Optional header subtitle (auto-derived from run_manifest.json if omitted).",
    ),
) -> None:
    """Regenerate the GitHub Pages static HTML report from a saved summary.json."""
    raw = json.loads(summary_json.read_text(encoding="utf-8"))
    metrics = [ModeMetrics.model_validate(item) for item in raw]
    manifest: RunManifest | None = None
    manifest_path = summary_json.parent / "run_manifest.json"
    if manifest_path.is_file():
        try:
            manifest = RunManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            manifest = None
    html_out.parent.mkdir(parents=True, exist_ok=True)
    html_out.write_text(
        render_html_report(metrics, subtitle=subtitle, manifest=manifest),
        encoding="utf-8",
    )
    console.print(f"[bold green]Rendered HTML report -> {html_out}[/bold green]")


@app.command()
def portfolio(
    recovery_dir: Path = typer.Option(
        Path("outputs/libero_full40_ablation_v231"),
        "--recovery-dir",
        help="Primary recovery ablation output directory (v2.3.1 / v2.2 / v2.1 / Phase 3).",
    ),
    v1_recovery_dir: Path = typer.Option(
        Path("outputs/libero_full40_ablation"),
        "--v1-recovery-dir",
        help="Optional v1 recovery ablation directory for side-by-side v1 vs v2.1 comparison.",
    ),
    stress_dir: Path = typer.Option(
        Path("outputs/libero_spatial_4d_ood_matrix"),
        "--stress-dir",
        help="Phase 2 4D OOD stress-test matrix output directory.",
    ),
    multisuites_dir: Path = typer.Option(
        Path("outputs/libero_full40_benchmark"),
        "--multisuites-dir",
        help="Full 40-task or cross-suite LIBERO benchmark output directory.",
    ),
    vlm_diagnosis_json: Path | None = typer.Option(
        Path("outputs/libero_phase3_recovery/vlm_keyframes/call_004_step_112_diagnosis.json"),
        "--vlm-diagnosis",
        help="Saved VLM diagnosis JSON displayed in the Diagnosis Inspector card.",
    ),
    html_out: Path = typer.Option(
        Path("docs/index.html"),
        "--html-out",
        help="Destination path for the unified GitHub Pages showcase.",
    ),
) -> None:
    """Generate the unified multi-phase GitHub Pages portfolio portal."""
    from vla_guard.schemas import FailureType, RecoveryPrimitive, VLMDiagnosis

    resolved_rec_dir = (
        recovery_dir if recovery_dir.is_dir() else Path("outputs/libero_phase3_recovery")
    )
    rec_run = load_experiment_run(resolved_rec_dir)
    if not rec_run.metrics:
        console.print(f"[red]No recovery metrics found in {resolved_rec_dir}[/red]")
        raise typer.Exit(code=1)

    v1_metrics = load_experiment_run(v1_recovery_dir).metrics if v1_recovery_dir.is_dir() else None
    per_suite_v2_path = resolved_rec_dir / "summary_by_suite.json"
    per_suite_v2 = (
        json.loads(per_suite_v2_path.read_text(encoding="utf-8"))
        if per_suite_v2_path.is_file()
        else None
    )
    per_suite_v1_path = v1_recovery_dir / "summary_by_suite.json"
    per_suite_v1 = (
        json.loads(per_suite_v1_path.read_text(encoding="utf-8"))
        if per_suite_v1_path.is_file()
        else None
    )

    stress_metrics = load_experiment_run(stress_dir).metrics if stress_dir.is_dir() else None
    if not stress_metrics:
        # Preserve published Phase 2 18-episode real 3D LIBERO-Spatial OOD matrix when gitignored
        stress_metrics = [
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
                mode="ood_prompt",
                num_episodes=3,
                success_rate=0.6667,
                safe_abort_rate=0.0,
                recovery_success_rate=0.0,
                avg_steps=129.7,
                avg_watchdog_alerts=0.0,
                avg_vlm_calls=0.0,
                mean_policy_latency_ms=980.0,
                failure_taxonomy={"INCOMPLETE_TIMEOUT": 1},
            ),
            ModeMetrics(
                mode="ood_visual",
                num_episodes=3,
                success_rate=0.3333,
                safe_abort_rate=0.0,
                recovery_success_rate=0.0,
                avg_steps=155.0,
                avg_watchdog_alerts=0.0,
                avg_vlm_calls=0.0,
                mean_policy_latency_ms=995.0,
                failure_taxonomy={"COLLISION_STUCK": 2},
            ),
            ModeMetrics(
                mode="ood_control",
                num_episodes=3,
                success_rate=0.0,
                safe_abort_rate=0.0,
                recovery_success_rate=0.0,
                avg_steps=200.0,
                avg_watchdog_alerts=0.0,
                avg_vlm_calls=0.0,
                mean_policy_latency_ms=970.0,
                failure_taxonomy={"COLLISION_STUCK": 3},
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
            ModeMetrics(
                mode="ood_combined",
                num_episodes=3,
                success_rate=0.0,
                safe_abort_rate=0.0,
                recovery_success_rate=0.0,
                avg_steps=200.0,
                avg_watchdog_alerts=0.0,
                avg_vlm_calls=0.0,
                mean_policy_latency_ms=960.0,
                failure_taxonomy={"SLIP_DROP": 3},
            ),
        ]

    resolved_ms_dir = (
        multisuites_dir if multisuites_dir.is_dir() else Path("outputs/libero_multisuites_showcase")
    )
    ms_metrics = load_experiment_run(resolved_ms_dir).metrics if resolved_ms_dir.is_dir() else None
    if not ms_metrics:
        # Preserve published Phase 5 40/40 LIBERO benchmark results when gitignored
        ms_metrics = [
            ModeMetrics(
                mode="libero_spatial",
                num_episodes=10,
                success_rate=0.70,
                safe_abort_rate=0.0,
                recovery_success_rate=0.0,
                avg_steps=151.7,
                avg_watchdog_alerts=0.0,
                avg_vlm_calls=0.0,
                mean_policy_latency_ms=849.8,
            ),
            ModeMetrics(
                mode="libero_object",
                num_episodes=10,
                success_rate=1.0,
                safe_abort_rate=0.0,
                recovery_success_rate=0.0,
                avg_steps=134.8,
                avg_watchdog_alerts=0.0,
                avg_vlm_calls=0.0,
                mean_policy_latency_ms=840.0,
            ),
            ModeMetrics(
                mode="libero_goal",
                num_episodes=10,
                success_rate=0.90,
                safe_abort_rate=0.0,
                recovery_success_rate=0.0,
                avg_steps=130.0,
                avg_watchdog_alerts=0.0,
                avg_vlm_calls=0.0,
                mean_policy_latency_ms=825.1,
            ),
            ModeMetrics(
                mode="libero_10",
                num_episodes=10,
                success_rate=0.70,
                safe_abort_rate=0.0,
                recovery_success_rate=0.0,
                avg_steps=309.2,
                avg_watchdog_alerts=0.0,
                avg_vlm_calls=0.0,
                mean_policy_latency_ms=792.6,
            ),
        ]

    vlm_sample: VLMDiagnosis | None = None
    if vlm_diagnosis_json is not None and vlm_diagnosis_json.is_file():
        vlm_sample = VLMDiagnosis.model_validate_json(
            vlm_diagnosis_json.read_text(encoding="utf-8")
        )
    elif rec_run.vlm_artifacts:
        vlm_sample = rec_run.vlm_artifacts[-1].diagnosis
    else:
        vlm_sample = VLMDiagnosis(
            failure_detected=True,
            failure_type=FailureType.GRASP_MISS,
            root_cause=(
                "The robot arm stalled in mid-air above the workspace without reaching "
                "or grasping the target black bowl on the cookie box."
            ),
            recovery_primitive=RecoveryPrimitive.RETREAT_AND_RETRY,
            refined_prompt="pick up the black bowl on the cookie box and place it on the plate",
            confidence=0.95,
            latency_ms=2366.81,
        )

    def _summarize_cross_run(
        run_dir: Path,
        *,
        stack: str,
        embodiment: str,
        control_space: str,
        policy_label: str,
        fallback: dict[str, str],
    ) -> dict[str, str]:
        if run_dir.is_dir():
            loaded = load_experiment_run(run_dir).metrics
            by_mode = {m.mode: m for m in loaded}
            c_m = by_mode.get("clean_baseline")
            o_m = by_mode.get("ood_no_guard")
            n_m = by_mode.get("naive_retry")
            g_m = by_mode.get("full_vla_guard")
            if c_m and o_m and n_m and g_m:
                gain_pp = (g_m.success_rate - o_m.success_rate) * 100.0
                return {
                    "stack": stack,
                    "embodiment": embodiment,
                    "control_space": control_space,
                    "policy": policy_label,
                    "clean_sr": f"{c_m.success_rate * 100:.1f}%",
                    "ood_sr": f"{o_m.success_rate * 100:.1f}%",
                    "naive_sr": f"{n_m.success_rate * 100:.1f}%",
                    "guard_sr": f"{g_m.success_rate * 100:.1f}%",
                    "gain": f"+{gain_pp:.1f} pp",
                    "vlm_calls": f"{g_m.avg_vlm_calls:.2f}",
                }
        return {
            "stack": stack,
            "embodiment": embodiment,
            "control_space": control_space,
            "policy": policy_label,
            **fallback,
        }

    cross_gen_runs = [
        _summarize_cross_run(
            resolved_rec_dir,
            stack="LIBERO Full-40 (4 Suites)",
            embodiment="MuJoCo / robosuite · 7-DoF Franka",
            control_space="DELTA_EEF_OSC · 20 Hz",
            policy_label="SmolVLA (925 MiB)",
            fallback={
                "clean_sr": "77.5%",
                "ood_sr": "0.0%",
                "naive_sr": "2.5%",
                "guard_sr": "72.5%",
                "gain": "+72.5 pp",
                "vlm_calls": "1.90",
            },
        ),
        _summarize_cross_run(
            Path("outputs/libero_xvla_ablation"),
            stack="LIBERO-Spatial (Cross-Model)",
            embodiment="MuJoCo / robosuite · 7-DoF Franka",
            control_space="ABS_EEF_POSE · 20 Hz",
            policy_label="X-VLA Florence-2 (4,950 MiB)",
            fallback={
                "clean_sr": "90.0%",
                "ood_sr": "0.0%",
                "naive_sr": "0.0%",
                "guard_sr": "80.0%",
                "gain": "+80.0 pp",
                "vlm_calls": "1.30",
            },
        ),
        _summarize_cross_run(
            Path("outputs/aloha_act_ablation"),
            stack="ALOHA TransferCube (Cross-Env)",
            embodiment="dm_control · 14-DoF Bimanual ViperX",
            control_space="JOINT_POS · 50 Hz",
            policy_label="ACT CVAE (197 MiB)",
            fallback={
                "clean_sr": "100.0%",
                "ood_sr": "20.0%",
                "naive_sr": "0.0%",
                "guard_sr": "70.0%",
                "gain": "+50.0 pp",
                "vlm_calls": "0.40",
            },
        ),
    ]

    has_ms_gif = Path("assets/libero_multisuites_showcase.gif").is_file()
    has_long_gif = Path("assets/libero_long_showcase.gif").is_file()
    html = render_portfolio_html(
        recovery_metrics=rec_run.metrics,
        stress_metrics=stress_metrics or None,
        multisuites_metrics=ms_metrics or None,
        vlm_sample=vlm_sample,
        has_multisuites_gif=has_ms_gif,
        has_long_gif=has_long_gif,
        v1_recovery_metrics=v1_metrics or None,
        per_suite_v2=per_suite_v2,
        per_suite_v1=per_suite_v1,
        cross_generalization_runs=cross_gen_runs,
    )
    html_out.parent.mkdir(parents=True, exist_ok=True)
    html_out.write_text(html, encoding="utf-8")
    console.print(f"[bold green]Rendered unified portfolio portal -> {html_out}[/bold green]")


@app.command()
def dashboard(
    outputs_dir: Path = typer.Option(
        Path("outputs"),
        "--outputs-dir",
        "-o",
        help="Root directory containing VLA-Guard experiment output folders.",
    ),
    assets_dir: Path = typer.Option(
        Path("assets"),
        "--assets-dir",
        help="Directory containing portfolio showcase GIFs.",
    ),
    port: int = typer.Option(8501, "--port", help="Streamlit server port."),
    headless: bool = typer.Option(
        False, "--headless", help="Run Streamlit without automatically opening a browser."
    ),
) -> None:
    """Launch the interactive Streamlit telemetry & replay dashboard."""
    app_path = Path("dashboard/app.py")
    if not app_path.is_file():
        app_path = Path(__file__).resolve().parents[2] / "dashboard" / "app.py"
    if not app_path.is_file():
        console.print("[red]Could not locate dashboard/app.py.[/red]")
        raise typer.Exit(code=1)

    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(app_path),
        "--server.port",
        str(port),
    ]
    if headless:
        cmd.extend(["--server.headless", "true"])
    cmd.extend(["--", "--outputs-dir", str(outputs_dir), "--assets-dir", str(assets_dir)])

    console.print(
        f"[bold cyan]Launching VLA-Guard Dashboard[/bold cyan] at http://localhost:{port}"
    )
    try:
        subprocess.run(cmd, check=True)
    except FileNotFoundError as exc:
        console.print(
            "[red]Streamlit is not installed. Run `uv sync --extra dashboard` first.[/red]"
        )
        raise typer.Exit(code=1) from exc


if __name__ == "__main__":
    app()
