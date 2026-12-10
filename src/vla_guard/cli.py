"""Command-line interface for VLA-Guard policy serving, evaluation, demos, and HTML reports."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import typer
import yaml
from rich.console import Console
from rich.table import Table

from vla_guard.eval.loader import load_experiment_run
from vla_guard.eval.recorder import EpisodeGifRecorder, save_side_by_side_gif
from vla_guard.eval.report import render_html_report, render_portfolio_html
from vla_guard.eval.runner import EvaluationRunner, aggregate_metrics
from vla_guard.eval.stress_suite import run_stress_matrix
from vla_guard.guard.vlm_reasoner import OpenAICompatibleVLMReasoner, RuleBasedMockReasoner
from vla_guard.policy_server.base import BasePolicy, MockVLAPolicy
from vla_guard.policy_server.client import RemotePolicyClient
from vla_guard.policy_server.smolvla_adapter import SmolVLAPolicyAdapter
from vla_guard.sandbox.base import BaseSandboxEnv, MockManipulationEnv
from vla_guard.sandbox.libero_wrapper import LiberoSandboxEnv
from vla_guard.schemas import ModeMetrics, PerturbationConfig, StressConditionSpec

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


@app.command()
def serve(
    policy: str = typer.Option("mock", "--policy", "-p", help="Policy backend: mock | smolvla"),
    model_id: str = typer.Option(
        "lerobot/smolvla_libero",
        "--model-id",
        help="Hugging Face checkpoint ID when --policy=smolvla.",
    ),
    device: str = typer.Option("cuda", "--device", help="Inference device: cuda | cpu"),
    dtype: str = typer.Option(
        "bfloat16", "--dtype", help="CUDA autocast dtype: bfloat16 | float16 | float32"
    ),
    host: str = typer.Option("127.0.0.1", "--host", help="Bind host address."),
    port: int = typer.Option(8000, "--port", help="Bind TCP port."),
) -> None:
    """Start the decoupled FastAPI VLA policy inference server."""
    from vla_guard.policy_server.server import run_policy_server

    if policy == "mock":
        pol: BasePolicy = MockVLAPolicy()
        name, action_dim, resolved_device = "mock_vla", 4, "cpu"
    elif policy == "smolvla":
        pol = SmolVLAPolicyAdapter(model_id=model_id, device=device, dtype=dtype)
        name, action_dim, resolved_device = model_id, 7, device
    else:
        raise typer.BadParameter(f"Unsupported policy '{policy}'. Use 'mock' or 'smolvla'.")

    console.print(
        f"[bold cyan]Starting VLA-Guard Policy Server[/bold cyan] "
        f"({name}, action_dim={action_dim}) at http://{host}:{port}"
    )
    run_policy_server(
        policy=pol,
        host=host,
        port=port,
        policy_name=name,
        device=resolved_device,
        action_dim=action_dim,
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
        help="Override sandbox backend: mock | libero (defaults to YAML value).",
    ),
    suite: str = typer.Option(
        "libero_spatial",
        "--suite",
        help="LIBERO benchmark suite when backend=libero.",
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
    reasoner: str = typer.Option(
        "mock_vlm",
        "--reasoner",
        help="VLM reasoner backend: mock_vlm | openai_compatible",
    ),
    episodes: int | None = typer.Option(
        None, "--episodes", "-n", help="Override number of episodes."
    ),
    record_gif: Path | None = typer.Option(
        None, "--record-gif", help="Record the first episode as an annotated HUD GIF."
    ),
    html_out: Path | None = typer.Option(
        None, "--html-out", help="Optional static HTML report destination."
    ),
) -> None:
    """Evaluate a local or remote C/S policy against Mock or LIBERO environments."""
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    resolved_backend = backend or str(raw.get("backend", "mock"))
    tasks: list[str] = raw.get("tasks", ["0"])
    num_eps = episodes if episodes is not None else int(raw.get("num_episodes", 5))
    seed = int(raw.get("seed", 42))
    max_steps = int(raw.get("max_steps", 120))
    pert_cfg = PerturbationConfig.model_validate(raw.get("perturbation", {}))
    output_dir = Path(raw.get("output_dir", "outputs/eval_run"))

    env: BaseSandboxEnv
    if resolved_backend == "mock":
        env = MockManipulationEnv(max_steps=max_steps)
    elif resolved_backend == "libero":
        env = LiberoSandboxEnv(
            suite_name=str(raw.get("suite", suite)),
            camera_resolution=int(raw.get("camera_resolution", 256)),
            max_steps=max_steps,
        )
    else:
        raise typer.BadParameter(f"Unknown backend '{resolved_backend}'. Use 'mock' or 'libero'.")

    pol: BasePolicy
    remote_client: RemotePolicyClient | None = None
    if policy_url:
        remote_client = RemotePolicyClient(base_url=policy_url)
        health = remote_client.health()
        console.print(
            f"[green]Connected to remote policy server:[/green] "
            f"{health.policy_name} (device={health.device}, action_dim={health.action_dim})"
        )
        pol = remote_client
    elif str(raw.get("policy", "mock_vla")) == "smolvla":
        pol = SmolVLAPolicyAdapter(
            model_id=str(raw.get("model_id", "lerobot/smolvla_libero")),
            device=str(raw.get("device", "cuda")),
        )
    else:
        pol = MockVLAPolicy()

    vlm = (
        OpenAICompatibleVLMReasoner()
        if reasoner == "openai_compatible"
        else RuleBasedMockReasoner()
    )
    runner = EvaluationRunner(env=env, policy=pol, reasoner=vlm, max_steps=max_steps)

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
            ep.mode = str(raw.get("experiment_name", guard_mode))
            summaries.append(ep)
            if rec is not None and record_gif is not None:
                rec.save_gif(record_gif, fps=12, stride=2, colors=128)
                console.print(f"[bold green]Saved HUD GIF -> {record_gif}[/bold green]")
    finally:
        if remote_client is not None:
            remote_client.close()
        if isinstance(env, LiberoSandboxEnv):
            env.close()

    metrics = [aggregate_metrics(str(raw.get("experiment_name", guard_mode)), summaries)]
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "episodes.jsonl").open("w", encoding="utf-8") as f:
        for ep in summaries:
            f.write(ep.model_dump_json() + "\n")
    with (output_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump([m.model_dump() for m in metrics], f, indent=2)

    _render_metrics_table(f"VLA-Guard Eval ({resolved_backend})", metrics)

    if html_out is not None:
        html_out.parent.mkdir(parents=True, exist_ok=True)
        html_out.write_text(
            render_html_report(
                metrics,
                subtitle=f"Backend: {resolved_backend} · Guard: {guard_mode}",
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
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    ood_cfg = PerturbationConfig.model_validate(raw.get("perturbation", {}))
    tasks = raw.get("tasks", ["pick_up_the_black_bowl_and_place_it_on_the_plate"])
    seed = int(raw.get("seed", 42))
    max_steps = int(raw.get("max_steps", 120))

    runner = EvaluationRunner(max_steps=max_steps)
    metrics = runner.run_ablation_suite(
        tasks=tasks,
        ood_config=ood_cfg,
        num_episodes_per_mode=episodes,
        seed=seed,
        output_dir=output_dir,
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
        html_out.write_text(render_html_report(metrics), encoding="utf-8")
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
        help="Override sandbox backend: mock | libero",
    ),
    policy_url: str | None = typer.Option(
        None,
        "--policy-url",
        help="Remote `vla-guard serve` URL (e.g. http://127.0.0.1:8000).",
    ),
    reasoner: str = typer.Option(
        "mock_vlm",
        "--reasoner",
        help="VLM reasoner backend: mock_vlm | openai_compatible",
    ),
    episodes: int | None = typer.Option(
        None, "--episodes", "-n", help="Override episodes per OOD condition."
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
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    resolved_backend = backend or str(raw.get("backend", "mock"))
    tasks: list[str] = [str(t) for t in raw.get("tasks", ["0"])]
    num_eps = episodes if episodes is not None else int(raw.get("episodes_per_condition", 5))
    seed = int(raw.get("seed", 42))
    max_steps = int(raw.get("max_steps", 260))
    output_dir = Path(raw.get("output_dir", "outputs/ood_matrix"))
    conditions = [StressConditionSpec.model_validate(item) for item in raw.get("conditions", [])]

    env: BaseSandboxEnv
    if resolved_backend == "mock":
        env = MockManipulationEnv(max_steps=max_steps)
    elif resolved_backend == "libero":
        env = LiberoSandboxEnv(
            suite_name=str(raw.get("suite", "libero_spatial")),
            camera_resolution=int(raw.get("camera_resolution", 256)),
            max_steps=max_steps,
        )
    else:
        raise typer.BadParameter(f"Unknown backend '{resolved_backend}'.")

    pol: BasePolicy
    remote_client: RemotePolicyClient | None = None
    if policy_url:
        remote_client = RemotePolicyClient(base_url=policy_url)
        health = remote_client.health()
        console.print(
            f"[green]Connected to remote policy server:[/green] "
            f"{health.policy_name} (device={health.device}, action_dim={health.action_dim})"
        )
        pol = remote_client
    elif str(raw.get("policy", "mock_vla")) == "smolvla":
        pol = SmolVLAPolicyAdapter(
            model_id=str(raw.get("model_id", "lerobot/smolvla_libero")),
            device=str(raw.get("device", "cuda")),
        )
    else:
        pol = MockVLAPolicy()

    vlm = (
        OpenAICompatibleVLMReasoner(save_artifacts_dir=output_dir / "vlm_keyframes")
        if reasoner == "openai_compatible"
        else RuleBasedMockReasoner()
    )
    runner = EvaluationRunner(env=env, policy=pol, reasoner=vlm, max_steps=max_steps)

    def _log_ep(ep) -> None:  # type: ignore[no-untyped-def]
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
        )
    finally:
        if remote_client is not None:
            remote_client.close()
        if isinstance(env, LiberoSandboxEnv):
            env.close()

    _render_metrics_table(f"VLA-Guard 4D OOD Stress Matrix ({resolved_backend})", metrics)

    if html_out is not None:
        html_out.parent.mkdir(parents=True, exist_ok=True)
        html_out.write_text(
            render_html_report(
                metrics,
                title="VLA-Guard · 4D OOD Stress-Test Benchmark",
                subtitle=(
                    f"Real 3D Benchmark · Backend: {resolved_backend} · "
                    f"Suite: {raw.get('suite', 'mock')} · {num_eps} eps/condition"
                ),
            ),
            encoding="utf-8",
        )
        console.print(f"[bold green]Exported static HTML report -> {html_out}[/bold green]")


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
    subtitle: str = typer.Option(
        "VLA-Guard Evaluation Results",
        "--subtitle",
        help="Subtitle displayed on the report header.",
    ),
) -> None:
    """Regenerate the GitHub Pages static HTML report from a saved summary.json."""
    raw = json.loads(summary_json.read_text(encoding="utf-8"))
    metrics = [ModeMetrics.model_validate(item) for item in raw]
    html_out.parent.mkdir(parents=True, exist_ok=True)
    html_out.write_text(render_html_report(metrics, subtitle=subtitle), encoding="utf-8")
    console.print(f"[bold green]Rendered HTML report -> {html_out}[/bold green]")


@app.command()
def portfolio(
    recovery_dir: Path = typer.Option(
        Path("outputs/libero_phase3_recovery"),
        "--recovery-dir",
        help="Phase 3 recovery ablation output directory.",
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
    from vla_guard.schemas import VLMDiagnosis

    rec_run = load_experiment_run(recovery_dir)
    if not rec_run.metrics:
        console.print(f"[red]No recovery metrics found in {recovery_dir}[/red]")
        raise typer.Exit(code=1)

    stress_metrics = load_experiment_run(stress_dir).metrics if stress_dir.is_dir() else None
    resolved_ms_dir = (
        multisuites_dir if multisuites_dir.is_dir() else Path("outputs/libero_multisuites_showcase")
    )
    ms_metrics = load_experiment_run(resolved_ms_dir).metrics if resolved_ms_dir.is_dir() else None

    vlm_sample: VLMDiagnosis | None = None
    if vlm_diagnosis_json is not None and vlm_diagnosis_json.is_file():
        vlm_sample = VLMDiagnosis.model_validate_json(
            vlm_diagnosis_json.read_text(encoding="utf-8")
        )
    elif rec_run.vlm_artifacts:
        vlm_sample = rec_run.vlm_artifacts[-1].diagnosis

    has_ms_gif = Path("assets/libero_multisuites_showcase.gif").is_file()
    has_long_gif = Path("assets/libero_long_showcase.gif").is_file()
    html = render_portfolio_html(
        recovery_metrics=rec_run.metrics,
        stress_metrics=stress_metrics or None,
        multisuites_metrics=ms_metrics or None,
        vlm_sample=vlm_sample,
        has_multisuites_gif=has_ms_gif,
        has_long_gif=has_long_gif,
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
