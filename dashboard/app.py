"""Interactive Streamlit Telemetry & Replay Dashboard for VLA-Guard.

Launch via:
    uv run vla-guard dashboard
or:
    uv run streamlit run dashboard/app.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from vla_guard.eval.loader import (
    ExperimentRun,
    compute_run_kpis,
    discover_runs,
    match_clip_for_episode,
)

_MODE_COLORS = {
    "clean_baseline": "#38bdf8",
    "ood_no_guard": "#f87171",
    "naive_retry": "#fbbf24",
    "full_vla_guard": "#34d399",
    "clean": "#38bdf8",
    "ood_visual": "#a78bfa",
    "ood_control": "#fbbf24",
    "ood_physical": "#fb7185",
    "ood_prompt": "#60a5fa",
    "ood_combined": "#ef4444",
    "libero_spatial": "#38bdf8",
    "libero_object": "#34d399",
    "libero_goal": "#a78bfa",
    "libero_10": "#f59e0b",
}

_FAIL_COLORS = {
    "SLIP_DROP": "#fb7185",
    "COLLISION_STUCK": "#fbbf24",
    "GRASP_MISS": "#f97316",
    "OSCILLATION_LOOP": "#a78bfa",
    "WRONG_OBJECT": "#60a5fa",
    "INCOMPLETE_TIMEOUT": "#94a3b8",
    "UNRECOVERABLE": "#ef4444",
}


def _parse_cli_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--outputs-dir", type=str, default="outputs")
    parser.add_argument("--assets-dir", type=str, default="assets")
    args, _ = parser.parse_known_args()
    return args


def _format_run_label(run: ExperimentRun) -> str:
    tag = run.display_tag
    n_eps = len(run.episodes) or sum(m.num_episodes for m in run.metrics)
    return f"[{tag}] {run.name} ({n_eps} eps)"


def _render_overview_tab(run: ExperimentRun) -> None:
    kpis = compute_run_kpis(run)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(kpis["primary_label"], kpis["primary_value"])
    c2.metric(kpis["secondary_label"], kpis["secondary_value"])
    c3.metric(kpis["tertiary_label"], kpis["tertiary_value"])
    fpr_str = f"{kpis['watchdog_fpr'] * 100:.1f}%" if kpis["watchdog_fpr"] is not None else "N/A"
    c4.metric("Total Episodes / Clean FPR", f"{kpis['total_episodes']} / {fpr_str}")

    if not run.metrics:
        st.info(
            "This run contains standalone VLM diagnosis artifacts without episode summaries. "
            "Switch to the **VLM Diagnosis Inspector** tab to inspect the keyframe grid & JSON."
        )
        return

    df_m = pd.DataFrame(
        [
            {
                "Mode": m.mode,
                "Episodes": m.num_episodes,
                "Success Rate (%)": round(m.success_rate * 100.0, 1),
                "Recovery Rate (%)": round(m.recovery_success_rate * 100.0, 1),
                "Safe Abort (%)": round(m.safe_abort_rate * 100.0, 1),
                "Avg Steps": round(m.avg_steps, 1),
                "Watchdog Alerts/Ep": round(m.avg_watchdog_alerts, 2),
                "VLM Calls/Ep": round(m.avg_vlm_calls, 2),
                "Policy Latency (ms)": round(m.mean_policy_latency_ms, 1),
            }
            for m in run.metrics
        ]
    )

    col_left, col_right = st.columns([3, 2])
    with col_left:
        st.subheader("Success & Recovery Rate by Mode / Condition")
        fig = go.Figure()
        fig.add_trace(
            go.Bar(
                name="Success Rate (%)",
                x=df_m["Mode"],
                y=df_m["Success Rate (%)"],
                marker_color=[_MODE_COLORS.get(m, "#38bdf8") for m in df_m["Mode"]],
                text=[f"{v:.1f}%" for v in df_m["Success Rate (%)"]],
                textposition="outside",
            )
        )
        if df_m["Recovery Rate (%)"].sum() > 0:
            fig.add_trace(
                go.Bar(
                    name="Recovery Rate (%)",
                    x=df_m["Mode"],
                    y=df_m["Recovery Rate (%)"],
                    marker_color="#2dd4bf",
                    text=[f"{v:.1f}%" for v in df_m["Recovery Rate (%)"]],
                    textposition="outside",
                )
            )
        fig.update_layout(
            barmode="group",
            yaxis={"range": [0, 115], "title": "Percentage (%)"},
            xaxis={"title": ""},
            template="plotly_dark",
            height=360,
            margin={"l": 20, "r": 20, "t": 30, "b": 40},
            legend={"orientation": "h", "y": 1.12},
        )
        st.plotly_chart(fig, width="stretch")

    with col_right:
        st.subheader("Average Episode Steps & VLM Overhead")
        fig_steps = go.Figure()
        fig_steps.add_trace(
            go.Bar(
                name="Avg Steps",
                x=df_m["Mode"],
                y=df_m["Avg Steps"],
                marker_color="#60a5fa",
                text=[f"{v:.0f}" for v in df_m["Avg Steps"]],
                textposition="outside",
            )
        )
        fig_steps.update_layout(
            yaxis={"title": "Steps"},
            xaxis={"title": ""},
            template="plotly_dark",
            height=360,
            margin={"l": 20, "r": 20, "t": 30, "b": 40},
        )
        st.plotly_chart(fig_steps, width="stretch")

    st.subheader("Quantitative Benchmark Table")
    st.dataframe(df_m, width="stretch", hide_index=True)


def _render_taxonomy_tab(run: ExperimentRun) -> None:
    if not run.metrics and not run.episodes:
        st.info("No episode telemetry logged for this run.")
        return

    rows: list[dict[str, object]] = []
    totals: dict[str, int] = {}
    for m in run.metrics:
        for fail_type, count in m.failure_taxonomy.items():
            totals[fail_type] = totals.get(fail_type, 0) + count
            rows.append({"Mode": m.mode, "Failure Type": fail_type, "Count": count})

    if not rows:
        st.success("Zero failure events recorded across all evaluated episodes in this run!")
        return

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Overall Failure Taxonomy Distribution")
        df_tot = pd.DataFrame(
            [
                {"Failure Type": k, "Count": v}
                for k, v in sorted(totals.items(), key=lambda x: -x[1])
            ]
        )
        fig_pie = px.pie(
            df_tot,
            names="Failure Type",
            values="Count",
            hole=0.45,
            color="Failure Type",
            color_discrete_map=_FAIL_COLORS,
            template="plotly_dark",
        )
        fig_pie.update_layout(height=360, margin={"l": 10, "r": 10, "t": 30, "b": 10})
        st.plotly_chart(fig_pie, width="stretch")

    with col2:
        st.subheader("Failure Modes by Condition / Mode")
        df_rows = pd.DataFrame(rows)
        fig_stack = px.bar(
            df_rows,
            x="Mode",
            y="Count",
            color="Failure Type",
            color_discrete_map=_FAIL_COLORS,
            barmode="stack",
            template="plotly_dark",
        )
        fig_stack.update_layout(height=360, margin={"l": 10, "r": 10, "t": 30, "b": 40})
        st.plotly_chart(fig_stack, width="stretch")

    anomalies = [
        {
            "Mode": ep.mode,
            "Episode": ep.episode_id,
            "Task": ep.task,
            "First Anomaly Step": ep.first_anomaly_step,
            "Outcome": "RECOVERED"
            if ep.recovered_after_failure
            else ("SUCCESS" if ep.success else ep.passive_failure_mode.value),
        }
        for ep in run.episodes
        if ep.first_anomaly_step is not None
    ]
    if anomalies:
        st.subheader("Watchdog First Anomaly Detection Timing")
        st.dataframe(pd.DataFrame(anomalies), width="stretch", hide_index=True)


def _render_episodes_tab(run: ExperimentRun, assets_dir: Path) -> None:
    if run.episodes:
        modes = sorted({ep.mode for ep in run.episodes})
        f1, f2, f3 = st.columns([2, 1, 1])
        selected_modes = f1.multiselect("Filter by Mode / Condition", modes, default=modes)
        outcome_filter = f2.selectbox(
            "Outcome Filter", ["All", "Success", "Recovered Only", "Failed", "Safe Aborted"]
        )
        only_alerts = f3.checkbox("Only Watchdog/Anomaly Episodes", value=False)

        filtered = []
        for ep in run.episodes:
            if ep.mode not in selected_modes:
                continue
            if outcome_filter == "Success" and not ep.success:
                continue
            if outcome_filter == "Recovered Only" and not ep.recovered_after_failure:
                continue
            if outcome_filter == "Failed" and ep.success:
                continue
            if outcome_filter == "Safe Aborted" and not ep.aborted_safe:
                continue
            if only_alerts and ep.watchdog_alerts == 0 and ep.first_anomaly_step is None:
                continue
            filtered.append(ep)

        st.caption(f"Showing {len(filtered)} of {len(run.episodes)} episodes")
        df_ep = pd.DataFrame(
            [
                {
                    "Mode": ep.mode,
                    "Ep": ep.episode_id,
                    "Success": ep.success,
                    "Recovered": ep.recovered_after_failure,
                    "Steps": ep.steps,
                    "Alerts": ep.watchdog_alerts,
                    "VLM": ep.vlm_calls,
                    "First Anomaly": ep.first_anomaly_step,
                    "Passive Fail": ep.passive_failure_mode.value,
                    "Policy ms": round(ep.mean_policy_latency_ms, 1),
                    "VLM ms": round(ep.total_vlm_latency_ms, 1),
                    "Task": ep.task,
                }
                for ep in filtered
            ]
        )
        st.dataframe(df_ep, width="stretch", hide_index=True)

        if filtered:
            st.subheader("Episode Clip Replay")
            ep_options = [
                f"[{ep.mode}] ep={ep.episode_id} · "
                f"{'OK' if ep.success else 'FAIL'} · {ep.task[:50]}"
                for ep in filtered
            ]
            chosen_idx = st.selectbox(
                "Inspect Episode",
                range(len(filtered)),
                format_func=lambda idx: ep_options[idx],
            )
            chosen_ep = filtered[chosen_idx]
            clip = match_clip_for_episode(run, chosen_ep)
            c_info, c_clip = st.columns([2, 3])
            with c_info:
                st.json(chosen_ep.model_dump())
            with c_clip:
                if clip is not None:
                    st.image(str(clip), caption=clip.name, width="stretch")
                else:
                    st.info("No per-episode GIF recorded for this specific episode.")
    else:
        st.info("No episodes.jsonl found in this run directory.")

    if run.clips:
        st.divider()
        st.subheader(f"All Recorded Clips in `{run.name}` ({len(run.clips)})")
        cols = st.columns(2)
        for idx, clip_path in enumerate(run.clips):
            with cols[idx % 2]:
                st.image(str(clip_path), caption=clip_path.name, width="stretch")

    asset_gifs = sorted(assets_dir.glob("*.gif")) if assets_dir.is_dir() else []
    if asset_gifs:
        st.divider()
        st.subheader("Portfolio Showcase GIF Gallery (`assets/`)")
        chosen_asset = st.selectbox(
            "Select Portfolio GIF",
            asset_gifs,
            format_func=lambda p: p.name,
        )
        st.image(str(chosen_asset), caption=chosen_asset.name, width="stretch")


def _render_vlm_inspector_tab(run: ExperimentRun) -> None:
    if not run.vlm_artifacts:
        st.info(
            "No slow-path VLM diagnosis artifacts were saved in this run. "
            "Select `libero_phase3_recovery` or `vlm_smoke_test` in the sidebar to inspect live "
            "`qwen3.8-omni-flash` 2x2 keyframe grids and structured JSON diagnoses."
        )
        return

    labels = [
        f"{rec.call_id} · {rec.diagnosis.failure_type.value} → "
        f"{rec.diagnosis.recovery_primitive.value} (conf={rec.diagnosis.confidence:.2f})"
        for rec in run.vlm_artifacts
    ]
    selected_idx = st.selectbox(
        "Select Slow-Path VLM Diagnosis Call",
        range(len(run.vlm_artifacts)),
        format_func=lambda i: labels[i],
    )
    record = run.vlm_artifacts[selected_idx]
    diag = record.diagnosis

    col_img, col_diag = st.columns([1, 1])
    with col_img:
        st.subheader("2x2 Multi-View Keyframe Grid Sent to VLM")
        if record.grid_image_path is not None and record.grid_image_path.is_file():
            st.image(
                str(record.grid_image_path),
                caption=f"{record.grid_image_path.name} (Start / Pre-Alert / Overview / Wrist)",
                width="stretch",
            )
        else:
            st.warning("Matching keyframe grid image not found.")

    with col_diag:
        st.subheader("Structured Pydantic Diagnosis Output")
        m1, m2, m3 = st.columns(3)
        m1.metric("Failure Type", diag.failure_type.value)
        m2.metric("Recovery Action", diag.recovery_primitive.value)
        m3.metric("Confidence / Latency", f"{diag.confidence:.2f} / {diag.latency_ms:.0f} ms")

        st.markdown("**Root Cause Analysis**")
        st.info(diag.root_cause)

        if diag.refined_prompt:
            st.markdown("**Refined Sub-Goal Prompt (`RE_PROMPT` / Retry)**")
            st.code(diag.refined_prompt, language="text")

        with st.expander("Raw Validated JSON Payload", expanded=True):
            st.code(json.dumps(diag.model_dump(), indent=2), language="json")


def _render_compare_tab(runs: list[ExperimentRun]) -> None:
    comparable = [r for r in runs if r.metrics]
    if len(comparable) < 1:
        st.info("No runs with aggregated metrics found to compare.")
        return

    st.subheader("Cross-Model & Cross-Environment Comparison")
    st.caption(
        "Compare OOD degradation and VLA-Guard closed-loop recovery across different policies "
        "(SmolVLA, ACT, Diffusion, Pi0, OpenVLA), simulation backends (LIBERO, ManiSkill3, "
        "SimplerEnv, Gymnasium, ROS2), and VLM reasoners."
    )

    default_indices = list(range(min(4, len(comparable))))
    chosen_indices = st.multiselect(
        "Select Runs to Compare",
        options=list(range(len(comparable))),
        default=default_indices,
        format_func=lambda i: _format_run_label(comparable[i]),
    )
    if not chosen_indices:
        st.warning("Select at least one run to visualize.")
        return

    selected_runs = [comparable[i] for i in chosen_indices]

    summary_rows: list[dict[str, object]] = []
    chart_rows: list[dict[str, object]] = []
    for r in selected_runs:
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
        summary_rows.append(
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
        run_short = f"{r.name} ({r.env_backend})"
        for m in r.metrics:
            chart_rows.append(
                {
                    "Run": run_short,
                    "Mode": m.mode,
                    "Success Rate (%)": round(m.success_rate * 100.0, 1),
                    "Recovery Rate (%)": round(m.recovery_success_rate * 100.0, 1),
                }
            )

    if chart_rows:
        df_chart = pd.DataFrame(chart_rows)
        fig = px.bar(
            df_chart,
            x="Mode",
            y="Success Rate (%)",
            color="Run",
            barmode="group",
            text="Success Rate (%)",
            template="plotly_dark",
        )
        fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig.update_layout(
            yaxis={"range": [0, 115], "title": "Success Rate (%)"},
            xaxis={"title": ""},
            height=400,
            margin={"l": 20, "r": 20, "t": 30, "b": 40},
            legend={"orientation": "h", "y": 1.12},
        )
        st.plotly_chart(fig, width="stretch")

    st.subheader("Cross-Run Summary Table")
    st.dataframe(pd.DataFrame(summary_rows), width="stretch", hide_index=True)


def main() -> None:
    st.set_page_config(
        page_title="VLA-Guard · Telemetry & Recovery Dashboard",
        page_icon="🛡️",
        layout="wide",
    )

    args = _parse_cli_args()
    st.title("🛡️ VLA-Guard · OOD Stress-Test & Closed-Loop Recovery Dashboard")
    st.caption(
        "Interactive replay, Failure Taxonomy analytics, and live slow-path VLM diagnosis "
        "inspector for Vision-Language-Action (VLA) robot policies."
    )

    with st.sidebar:
        st.header("Experiment Explorer")
        outputs_root = Path(st.text_input("Outputs Root Directory", value=args.outputs_dir))
        assets_dir = Path(args.assets_dir)
        runs = discover_runs(outputs_root)

        if not runs:
            st.error(f"No experiment runs found in `{outputs_root}`.")
            st.stop()

        selected_idx = st.selectbox(
            "Select Benchmark Run",
            range(len(runs)),
            format_func=lambda i: _format_run_label(runs[i]),
        )
        run = runs[selected_idx]

        st.divider()
        st.markdown(f"**Directory:** `{run.path}`")
        st.markdown(f"**Backend:** `{run.env_backend}`")
        st.markdown(f"**Policy:** `{run.policy_label}`")
        if run.vlm_label:
            st.markdown(f"**VLM Reasoner:** `{run.vlm_label}`")
        if run.manifest is not None:
            st.markdown(
                f"**Control:** `{run.manifest.control_mode}` (`{run.manifest.action_dim}`-DoF)"
            )
        st.markdown(f"**Modes / Conditions:** `{len(run.metrics)}`")
        st.markdown(f"**Episodes Logged:** `{len(run.episodes)}`")
        st.markdown(f"**Recorded GIF Clips:** `{len(run.clips)}`")
        st.markdown(f"**VLM Keyframe Calls:** `{len(run.vlm_artifacts)}`")
        st.divider()
        st.markdown(
            "[GitHub Repository](https://github.com/dmj2002/vla-guard) · "
            "[GitHub Pages Report](https://dmj2002.github.io/vla-guard/)"
        )

    tab_overview, tab_taxonomy, tab_episodes, tab_vlm, tab_compare = st.tabs(
        [
            "📊 Overview & Benchmarks",
            "🧩 Failure Taxonomy",
            "🎬 Episodes & GIF Replay",
            "🧠 VLM Diagnosis Inspector",
            "🔀 Multi-Model / Multi-Env Compare",
        ]
    )

    with tab_overview:
        _render_overview_tab(run)
    with tab_taxonomy:
        _render_taxonomy_tab(run)
    with tab_episodes:
        _render_episodes_tab(run, assets_dir=assets_dir)
    with tab_vlm:
        _render_vlm_inspector_tab(run)
    with tab_compare:
        _render_compare_tab(runs)


if __name__ == "__main__":
    main()
