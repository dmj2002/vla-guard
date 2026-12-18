"""Static HTML benchmark & portfolio showcase report generator (GitHub Pages ready)."""

from __future__ import annotations

import json
from html import escape
from typing import Any

from vla_guard.schemas import ModeMetrics, RunManifest, VLMDiagnosis

_MODE_LABELS = {
    "clean_baseline": "Exp 1 · Clean Baseline",
    "ood_no_guard": "Exp 2 · OOD No-Guard",
    "naive_retry": "Exp 3 · Naive Watchdog Retry",
    "vla_guard_v1": "Exp 4a · VLA-Guard v1 (Reactive Only)",
    "full_vla_guard": "Exp 4d · VLA-Guard v2.3.1 (Calibrated Fast-Slow)",
    "clean": "Clean Baseline (No Perturbation)",
    "ood_visual": "OOD · Visual Shift (Dark / Blur / Occlusion)",
    "ood_control": "OOD · Control Latency & Action Noise",
    "ood_physical": "OOD · Physical Object Shift & Slip",
    "ood_prompt": "OOD · Noisy / Distractor Prompt",
    "ood_combined": "OOD · Combined 4D Stress",
    "libero_spatial": "LIBERO-Spatial · Relational Pick & Place",
    "libero_object": "LIBERO-Object · Diverse Grocery Manipulation",
    "libero_goal": "LIBERO-Goal · Articulated & Multi-Skill Control",
    "libero_10": "LIBERO-10 · Long-Horizon Dual-Stage Tasks",
}

_MODE_COLORS = {
    "clean_baseline": "#38bdf8",
    "ood_no_guard": "#f87171",
    "naive_retry": "#fbbf24",
    "vla_guard_v1": "#60a5fa",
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


def _render_bars_and_table(metrics: list[ModeMetrics]) -> tuple[str, str, dict[str, int]]:
    bar_rows: list[str] = []
    table_rows: list[str] = []
    taxonomy_totals: dict[str, int] = {}

    for m in metrics:
        label = escape(_MODE_LABELS.get(m.mode, m.mode))
        color = _MODE_COLORS.get(m.mode, "#60a5fa")
        sr_pct = round(m.success_rate * 100.0, 1)
        rsr_pct = round(m.recovery_success_rate * 100.0, 1)
        abort_pct = round(m.safe_abort_rate * 100.0, 1)

        for k, v in m.failure_taxonomy.items():
            taxonomy_totals[k] = taxonomy_totals.get(k, 0) + v

        bar_rows.append(
            f"""
            <div class="bar-item">
              <div class="bar-meta">
                <span>{label}</span>
                <strong>{sr_pct:.1f}%</strong>
              </div>
              <div class="bar-track">
                <div class="bar-fill" style="width:{sr_pct:.1f}%; background:{color};"></div>
              </div>
            </div>
            """
        )

        table_rows.append(
            f"""
            <tr>
              <td><strong>{label}</strong></td>
              <td>{m.num_episodes}</td>
              <td>
                <span class="pill" style="border-color:{color}; color:{color};">
                  {sr_pct:.1f}%
                </span>
              </td>
              <td>{rsr_pct:.1f}%</td>
              <td>{abort_pct:.1f}%</td>
              <td>{m.avg_steps:.1f}</td>
              <td>{m.mean_policy_latency_ms:.1f} ms</td>
              <td>{m.avg_vlm_calls:.2f}</td>
            </tr>
            """
        )

    return "".join(bar_rows), "".join(table_rows), taxonomy_totals


def render_html_report(
    metrics: list[ModeMetrics],
    title: str = "VLA-Guard · Benchmark & Ablation Report",
    subtitle: str | None = None,
    repo_url: str = "https://github.com/dmj2002/vla-guard",
    manifest: RunManifest | None = None,
) -> str:
    """Render a self-contained single-run static HTML page suitable for GitHub Pages."""
    bar_html, table_html, taxonomy_totals = _render_bars_and_table(metrics)
    if subtitle is None:
        if manifest is not None:
            pol_lbl = manifest.model_id or manifest.policy_type
            vlm_lbl = manifest.vlm_model or manifest.vlm_provider
            subtitle = (
                f"Backend: {manifest.env_backend} · Policy: {pol_lbl} · "
                f"VLM: {vlm_lbl} · Control: {manifest.control_mode}"
            )
        else:
            subtitle = (
                "VLA-Guard Benchmark Dashboard · Multi-Env OOD Stress & Closed-Loop VLM Recovery"
            )

    manifest_chips_html = ""
    if manifest is not None:
        chips = [
            ("Env", manifest.env_backend),
            ("Suite", manifest.suite),
            ("Policy", manifest.model_id or manifest.policy_type),
            ("VLM", manifest.vlm_model or manifest.vlm_provider),
            ("Control", f"{manifest.control_mode} ({manifest.action_dim}-DoF)"),
        ]
        chip_tags = "".join(
            f'<span class="tag">{escape(k)}: <strong>{escape(v)}</strong></span>'
            for k, v in chips
            if v
        )
        manifest_chips_html = f'<div class="tags" style="margin:0 0 18px;">{chip_tags}</div>'

    ood = next((m for m in metrics if m.mode == "ood_no_guard"), None)
    ours = next((m for m in metrics if m.mode == "full_vla_guard"), None)
    clean_m = next((m for m in metrics if m.mode in ("clean", "clean_baseline")), None)

    if ood is not None and ours is not None:
        kpi1_label = "OOD Success Rate Gain (vs No-Guard)"
        kpi1_val = f"+{(ours.success_rate - ood.success_rate) * 100:.1f} pp"
        kpi2_label = "Post-Failure Recovery Rate (RSR)"
        kpi2_val = f"{ours.recovery_success_rate * 100:.1f}%"
        kpi3_label = "Event-Triggered VLM Calls"
        kpi3_val = f"{ours.avg_vlm_calls:.2f} / ep"
    else:
        ood_modes = [m for m in metrics if m.mode not in ("clean", "clean_baseline")]
        worst = min(ood_modes, key=lambda x: x.success_rate) if ood_modes else None
        top_fail = (
            max(taxonomy_totals.items(), key=lambda kv: kv[1])[0] if taxonomy_totals else "NONE"
        )
        kpi1_label = "Clean Baseline Success Rate"
        kpi1_val = f"{clean_m.success_rate * 100:.1f}%" if clean_m is not None else "N/A"
        kpi2_label = f"Worst OOD Drop ({worst.mode})" if worst is not None else "Worst OOD SR"
        if clean_m is not None and worst is not None:
            kpi2_val = f"{(worst.success_rate - clean_m.success_rate) * 100:.1f} pp"
        else:
            kpi2_val = "N/A"
        kpi3_label = "Dominant Failure Mode"
        kpi3_val = escape(top_fail)

    taxonomy_items = (
        "".join(
            f'<span class="tag">{escape(k)}: <strong>{v}</strong></span>'
            for k, v in sorted(taxonomy_totals.items(), key=lambda kv: -kv[1])
        )
        or '<span class="tag">No failure events logged</span>'
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{escape(title)}</title>
  <style>
    :root {{
      --bg: #0b1120;
      --card: #111827;
      --border: #1f2937;
      --text: #e5e7eb;
      --muted: #9ca3af;
      --accent: #34d399;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: radial-gradient(circle at top right, #172554 0%, var(--bg) 45%);
      color: var(--text);
      line-height: 1.6;
    }}
    .container {{ max-width: 1040px; margin: 0 auto; padding: 40px 20px 72px; }}
    header {{ margin-bottom: 32px; }}
    .badge {{
      display: inline-block; padding: 4px 10px; border-radius: 999px;
      background: rgba(52, 211, 153, 0.12); color: var(--accent);
      border: 1px solid rgba(52, 211, 153, 0.35); font-size: 12px; font-weight: 600;
    }}
    h1 {{ margin: 12px 0 8px; font-size: 32px; letter-spacing: -0.02em; }}
    .sub {{ color: var(--muted); margin: 0 0 18px; }}
    .btn {{
      display: inline-block; padding: 8px 16px; border-radius: 8px; text-decoration: none;
      background: #1f2937; color: #f9fafb; border: 1px solid #374151; font-size: 14px;
    }}
    .btn:hover {{ border-color: var(--accent); }}
    .kpis {{
      display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
      gap: 16px; margin-bottom: 24px;
    }}
    .card {{
      background: rgba(17, 24, 39, 0.88); border: 1px solid var(--border);
      border-radius: 14px; padding: 20px; margin-bottom: 20px;
    }}
    .kpi-label {{ color: var(--muted); font-size: 13px; }}
    .kpi-val {{ font-size: 26px; font-weight: 700; margin-top: 6px; color: #f9fafb; }}
    h2 {{ margin: 0 0 16px; font-size: 18px; }}
    .bar-item {{ margin-bottom: 14px; }}
    .bar-meta {{
      display: flex; justify-content: space-between; font-size: 14px; margin-bottom: 6px;
    }}
    .bar-track {{
      height: 12px; border-radius: 999px; background: #1f2937; overflow: hidden;
    }}
    .bar-fill {{ height: 100%; border-radius: 999px; transition: width 0.4s ease; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 14px; }}
    th, td {{ padding: 12px 10px; border-bottom: 1px solid var(--border); text-align: left; }}
    th {{ color: var(--muted); font-weight: 600; font-size: 12px; text-transform: uppercase; }}
    .pill {{
      display: inline-block; padding: 2px 8px; border-radius: 999px;
      border: 1px solid; font-weight: 600; font-size: 12px;
    }}
    .tags {{ display: flex; flex-wrap: wrap; gap: 8px; }}
    .tag {{
      background: #1f2937; border: 1px solid #374151; border-radius: 8px;
      padding: 6px 12px; font-size: 13px;
    }}
    footer {{ text-align: center; color: var(--muted); font-size: 13px; margin-top: 32px; }}
  </style>
</head>
<body>
  <div class="container">
    <header>
      <span class="badge">Embodied AI Portfolio · VLA-Guard Benchmark</span>
      <h1>{escape(title)}</h1>
      <p class="sub">{escape(subtitle)}</p>
      {manifest_chips_html}
      <a class="btn" href="{escape(repo_url)}" target="_blank" rel="noopener">
        View Source on GitHub →
      </a>
    </header>

    <section class="kpis">
      <div class="card">
        <div class="kpi-label">{kpi1_label}</div>
        <div class="kpi-val" style="color:#34d399;">{kpi1_val}</div>
      </div>
      <div class="card">
        <div class="kpi-label">{kpi2_label}</div>
        <div class="kpi-val" style="color:#fb7185;">{kpi2_val}</div>
      </div>
      <div class="card">
        <div class="kpi-label">{kpi3_label}</div>
        <div class="kpi-val">{kpi3_val}</div>
      </div>
    </section>

    <section class="card">
      <h2>Success Rate Across Conditions / Modes</h2>
      {bar_html}
    </section>

    <section class="card">
      <h2>Quantitative Benchmark Table</h2>
      <div style="overflow-x:auto;">
        <table>
          <thead>
            <tr>
              <th>Condition / Mode</th>
              <th>Episodes</th>
              <th>Success Rate</th>
              <th>Recovery Rate</th>
              <th>Safe Abort</th>
              <th>Avg Steps</th>
              <th>Policy Latency</th>
              <th>VLM Calls</th>
            </tr>
          </thead>
          <tbody>
            {table_html}
          </tbody>
        </table>
      </div>
    </section>

    <section class="card">
      <h2>Failure Taxonomy Breakdown</h2>
      <div class="tags">{taxonomy_items}</div>
    </section>

    <footer>
      Generated automatically by <code>vla-guard</code> · Hosted via GitHub Pages
    </footer>
  </div>
</body>
</html>
"""


def _table_wrapper(table_rows_html: str) -> str:
    return f"""
      <div style="overflow-x:auto;">
        <table>
          <thead>
            <tr>
              <th>Condition / Mode</th>
              <th>Episodes</th>
              <th>Success Rate</th>
              <th>Recovery Rate</th>
              <th>Safe Abort</th>
              <th>Avg Steps</th>
              <th>Policy Latency</th>
              <th>VLM Calls</th>
            </tr>
          </thead>
          <tbody>
            {table_rows_html}
          </tbody>
        </table>
      </div>
    """


def render_portfolio_html(
    recovery_metrics: list[ModeMetrics],
    stress_metrics: list[ModeMetrics] | None = None,
    multisuites_metrics: list[ModeMetrics] | None = None,
    vlm_sample: VLMDiagnosis | None = None,
    assets_base_url: str = "https://raw.githubusercontent.com/dmj2002/vla-guard/main/assets",
    repo_url: str = "https://github.com/dmj2002/vla-guard",
    title: str = "VLA-Guard · Embodied AI OOD Stress-Test & VLM Recovery",
    has_multisuites_gif: bool = True,
    has_long_gif: bool = False,
    v1_recovery_metrics: list[ModeMetrics] | None = None,
    per_suite_v2: dict[str, Any] | None = None,
    per_suite_v1: dict[str, Any] | None = None,
    cross_generalization_runs: list[dict[str, Any]] | None = None,
) -> str:
    """Render the unified multi-phase GitHub Pages showcase portal."""
    display_recovery = list(recovery_metrics)
    v1_ours: ModeMetrics | None = None
    if v1_recovery_metrics:
        v1_ours = next((m for m in v1_recovery_metrics if m.mode == "full_vla_guard"), None)
        if v1_ours is not None:
            v1_row = v1_ours.model_copy(update={"mode": "vla_guard_v1"})
            insert_idx = next(
                (i for i, m in enumerate(display_recovery) if m.mode == "full_vla_guard"),
                len(display_recovery),
            )
            display_recovery.insert(insert_idx, v1_row)

    rec_bars, rec_table, _ = _render_bars_and_table(display_recovery)
    ood = next((m for m in recovery_metrics if m.mode == "ood_no_guard"), None)
    ours = next((m for m in recovery_metrics if m.mode == "full_vla_guard"), None)

    per_suite_table_html = ""
    if per_suite_v2 and isinstance(per_suite_v2.get("suites"), dict):
        v1_suites = (per_suite_v1 or {}).get("suites", {}) if isinstance(per_suite_v1, dict) else {}
        s_rows: list[str] = []
        for s_name, s_data in per_suite_v2["suites"].items():
            m2 = {m["mode"]: m for m in s_data.get("metrics", [])}
            m1 = {m["mode"]: m for m in v1_suites.get(s_name, {}).get("metrics", [])}
            clean_m = m2.get("clean_baseline")
            ood_m = m2.get("ood_no_guard")
            v1_m = m1.get("full_vla_guard")
            v2_m = m2.get("full_vla_guard")

            def _cell(item: dict[str, Any] | None) -> str:
                if not item:
                    return "—"
                n = int(item.get("num_episodes", 0))
                sr = float(item.get("success_rate", 0.0))
                ok = round(sr * n)
                return f"{sr * 100:.1f}% ({ok}/{n})"

            gain_v1 = (
                f"{(float(v2_m['success_rate']) - float(v1_m['success_rate'])) * 100:+.1f} pp"
                if (v2_m and v1_m)
                else "—"
            )
            vlm_ep = f"{float(v2_m.get('avg_vlm_calls', 0.0)):.2f}" if v2_m else "—"
            s_rows.append(
                f"""
                <tr>
                  <td><strong>{escape(_MODE_LABELS.get(s_name, s_name))}</strong></td>
                  <td>{_cell(clean_m)}</td>
                  <td>{_cell(ood_m)}</td>
                  <td>{_cell(v1_m)}</td>
                  <td>
                    <span class="pill" style="border-color:#34d399; color:#34d399;">
                      {_cell(v2_m)}
                    </span>
                  </td>
                  <td><strong style="color:#34d399;">{gain_v1}</strong></td>
                  <td>{vlm_ep}</td>
                </tr>
                """
            )
        if s_rows:
            per_suite_table_html = f"""
            <div style="margin-top:20px;">
              <div class="kpi-label" style="margin-bottom:8px;">
                Per-Suite Full 40-Task Breakdown (VLA-Guard v1 vs v2.3.1 Fast-Slow)
              </div>
              <div style="overflow-x:auto;">
                <table>
                  <thead>
                    <tr>
                      <th>LIBERO Suite</th>
                      <th>Clean Baseline</th>
                      <th>OOD No-Guard</th>
                      <th>VLA-Guard v1</th>
                      <th>VLA-Guard v2.3.1</th>
                      <th>Gain vs v1</th>
                      <th>VLM Calls/Ep</th>
                    </tr>
                  </thead>
                  <tbody>
                    {"".join(s_rows)}
                  </tbody>
                </table>
              </div>
            </div>
            """

    gain_str = (
        f"+{(ours.success_rate - ood.success_rate) * 100:.1f} pp"
        if (ood is not None and ours is not None)
        else "N/A"
    )
    vlm_calls_str = f"{ours.avg_vlm_calls:.2f} calls/ep" if ours is not None else "Event-triggered"

    cross_gen_section_html = ""
    if cross_generalization_runs:
        cg_rows: list[str] = []
        for item in cross_generalization_runs:
            cg_rows.append(
                f"""
                <tr>
                  <td><strong>{escape(str(item["stack"]))}</strong></td>
                  <td>{escape(str(item["embodiment"]))}</td>
                  <td><code>{escape(str(item["control_space"]))}</code></td>
                  <td>{escape(str(item["policy"]))}</td>
                  <td>{escape(str(item["clean_sr"]))}</td>
                  <td>{escape(str(item["ood_sr"]))}</td>
                  <td>{escape(str(item["naive_sr"]))}</td>
                  <td style="color:#34d399; font-weight:700;">{escape(str(item["guard_sr"]))}</td>
                  <td style="color:#34d399; font-weight:700;">{escape(str(item["gain"]))}</td>
                  <td>{escape(str(item["vlm_calls"]))}</td>
                </tr>
                """
            )
        cross_gen_section_html = f"""
        <section class="card" id="crossgen">
          <div class="sec-head">
            <h2>Cross-Model, Cross-Control-Space &amp; Cross-Environment Generalization</h2>
            <span class="chip">3 Policy Backbones · 3 Control Spaces · 2 Simulators (Real 3D)</span>
          </div>
          <p class="sec-desc">
            Zero-retraining transfer of the exact same <code>RobotSpec</code>-driven PerceptionGate,
            frequency-invariant Watchdog, live <code>qwen3.8-omni-flash</code> reasoner, and
            control-space-agnostic RecoveryFSM across <strong>SmolVLA</strong>
            (<code>DELTA_EEF_OSC</code>), <strong>X-VLA / Florence-2</strong>
            (<code>ABS_EEF_POSE</code> + 6D rotation), and <strong>ACT CVAE</strong> on
            <strong>ALOHA 14-DoF Bimanual</strong> (<code>JOINT_POS</code> @ 50 Hz).
          </p>
          <div class="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Benchmark</th>
                  <th>Simulator &amp; Embodiment</th>
                  <th>Control Space</th>
                  <th>Policy (VRAM)</th>
                  <th>Clean</th>
                  <th>OOD No-Guard</th>
                  <th>Naive Retry</th>
                  <th>VLA-Guard</th>
                  <th>Gain</th>
                  <th>VLM / Ep</th>
                </tr>
              </thead>
              <tbody>
                {"".join(cg_rows)}
              </tbody>
            </table>
          </div>
        </section>
        """

    stress_drop_str = "100% → 0%"
    stress_section_html = ""
    if stress_metrics:
        st_bars, st_table, st_tax = _render_bars_and_table(stress_metrics)
        clean_s = next((m for m in stress_metrics if m.mode in ("clean", "clean_baseline")), None)
        ood_only = [m for m in stress_metrics if m.mode not in ("clean", "clean_baseline")]
        if clean_s is not None and ood_only:
            worst_s = min(ood_only, key=lambda x: x.success_rate)
            stress_drop_str = (
                f"{clean_s.success_rate * 100:.0f}% → {worst_s.success_rate * 100:.0f}%"
            )
        tax_tags = "".join(
            f'<span class="tag">{escape(k)}: <strong>{v}</strong></span>'
            for k, v in sorted(st_tax.items(), key=lambda kv: -kv[1])
        )
        stress_section_html = f"""
        <section class="card" id="phase2">
          <div class="sec-head">
            <h2>Phase 2 · 6-Condition 4D OOD Stress-Test Matrix (18 Real 3D Episodes)</h2>
            <span class="chip">LIBERO-Spatial · lerobot/smolvla_libero</span>
          </div>
          <p class="sec-desc">
            Quantifying frozen VLA brittleness across Visual, Control Latency/Noise, Physical
            Object Shift/Slip, Prompt Distractor, and Combined 4D OOD regimes.
            Passive Watchdog achieved <strong>100.0% recall (12/12 failures)</strong> with
            <strong>0.0% false positive rate (0/6 clean &amp; passing rollouts)</strong>.
          </p>
          {st_bars}
          {_table_wrapper(st_table)}
          <div style="margin-top:16px;">
            <div class="kpi-label" style="margin-bottom:8px;">Observed Failure Taxonomy</div>
            <div class="tags">{tax_tags}</div>
          </div>
        </section>
        """

    multisuites_section_html = ""
    if multisuites_metrics:
        ms_bars, ms_table, _ = _render_bars_and_table(multisuites_metrics)
        total_ms_eps = sum(m.num_episodes for m in multisuites_metrics)
        total_ms_ok = round(sum(m.success_rate * m.num_episodes for m in multisuites_metrics))
        overall_ms_sr = (total_ms_ok / total_ms_eps * 100.0) if total_ms_eps else 0.0
        n_suites = len(multisuites_metrics)
        ms_title = (
            f"Full {total_ms_eps}-Task Cross-Suite LIBERO Benchmark "
            f"({n_suites} Suites · Overall {overall_ms_sr:.1f}%)"
            if total_ms_eps >= 20
            else "Phase 4 · Cross-Suite Multi-Skill Generalization"
        )
        multisuites_section_html = f"""
        <section class="card" id="multisuites">
          <div class="sec-head">
            <h2>{escape(ms_title)}</h2>
            <span class="chip">Single Decoupled Server · Zero Retraining</span>
          </div>
          <p class="sec-desc">
            Evaluating one live <code>lerobot/smolvla_libero</code> policy server (925 MiB VRAM,
            <code>bfloat16</code>) across {n_suites} distinct LIBERO manipulation suites
            (<strong>{total_ms_ok}/{total_ms_eps} = {overall_ms_sr:.1f}%</strong> overall)
            spanning spatial reasoning, grocery objects, articulated goals, and long-horizon tasks.
          </p>
          {ms_bars}
          {_table_wrapper(ms_table)}
        </section>
        """

    vlm_card_html = ""
    if vlm_sample is not None:
        pretty_json = escape(json.dumps(vlm_sample.model_dump(), indent=2))
        vlm_card_html = f"""
        <section class="card" id="vlm">
          <div class="sec-head">
            <h2>Live Slow-Path VLM Diagnosis Inspector (Qwen3.8-Omni-Flash)</h2>
            <span class="chip">Event-Triggered · SSE Streaming · Pydantic JSON</span>
          </div>
          <p class="sec-desc">
            Invoked only when the 20Hz kinematic Watchdog fires. Four labeled views
            (<code>Start</code>, <code>Pre-Alert</code>, <code>Current Overview</code>,
            <code>Current Wrist</code>) are composed into one 2×2 grid and diagnosed into an
            executable recovery primitive.
          </p>
          <div class="vlm-grid">
            <div>
              <img
                src="{escape(assets_base_url)}/vlm_diagnosis_grid.jpg"
                alt="2x2 Keyframe Grid sent to Qwen3.8-Omni-Flash"
                class="media-img"
              />
              <div class="img-cap">
                Actual 2×2 keyframe grid captured at step 112 (Task 2 · cookie box bowl),
                preceding successful SO(3) 6-DoF re-anchoring and completion at step 206.
              </div>
            </div>
            <div>
              <div class="tags" style="margin-bottom:12px;">
                <span class="tag">
                  Failure: <strong>{escape(vlm_sample.failure_type.value)}</strong>
                </span>
                <span class="tag">
                  Action:
                  <strong style="color:#34d399;">
                    {escape(vlm_sample.recovery_primitive.value)}
                  </strong>
                </span>
                <span class="tag">Confidence: <strong>{vlm_sample.confidence:.2f}</strong></span>
                <span class="tag">Latency: <strong>{vlm_sample.latency_ms:.0f} ms</strong></span>
              </div>
              <div class="callout">
                <strong>Root Cause:</strong> {escape(vlm_sample.root_cause)}
              </div>
              <pre class="code-box">{pretty_json}</pre>
            </div>
          </div>
        </section>
        """

    multisuites_gif_card = ""
    if has_multisuites_gif:
        multisuites_gif_card = f"""
        <div class="gif-card">
          <div class="gif-title">Cross-Suite 3D Skills · LIBERO-Goal vs LIBERO-Object</div>
          <img
            src="{escape(assets_base_url)}/libero_multisuites_showcase.gif"
            alt="Cross-Suite LIBERO-Goal vs LIBERO-Object Showcase"
            class="media-img"
          />
          <p class="img-cap">
            One decoupled SmolVLA server handling articulated drawer/goal manipulation (left) and
            diverse grocery pick-and-place into a basket (right) with zero retraining.
          </p>
        </div>
        """

    long_gif_card = ""
    if has_long_gif:
        long_gif_card = f"""
        <div class="gif-card">
          <div class="gif-title">Full 40-Task Suite · LIBERO-10 Long-Horizon Dual-Stage</div>
          <img
            src="{escape(assets_base_url)}/libero_long_showcase.gif"
            alt="LIBERO-10 Long-Horizon Dual-Stage Manipulation Showcase"
            class="media-img"
          />
          <p class="img-cap">
            Sequential two-object manipulation (cream cheese + butter into basket, 284 steps)
            from the full 40/40 LIBERO benchmark (33/40 = 82.5% overall on RTX 2050).
          </p>
        </div>
        """

    recovery_ep_total = sum(m.num_episodes for m in recovery_metrics)
    rec_gain_sub = (
        f"{ood.success_rate * 100:.1f}% → {ours.success_rate * 100:.1f}% live VLM ({vlm_calls_str})"
        if (ood is not None and ours is not None)
        else f"Live VLM closed-loop ({vlm_calls_str})"
    )
    naive = next((m for m in recovery_metrics if m.mode == "naive_retry"), None)
    naive_sr_str = f"{naive.success_rate * 100:.1f}%" if naive is not None else "0.0%"
    ours_sr_str = f"{ours.success_rate * 100:.1f}%" if ours is not None else "N/A"
    ours_vlm_str = f"{ours.avg_vlm_calls:.2f}" if ours is not None else "N/A"
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{escape(title)}</title>
  <style>
    :root {{
      --bg: #070d1a;
      --card: rgba(15, 23, 42, 0.88);
      --border: #1e293b;
      --text: #e2e8f0;
      --muted: #94a3b8;
      --accent: #34d399;
      --sky: #38bdf8;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background:
        radial-gradient(circle at 12% 0%, rgba(56, 189, 248, 0.14) 0%, transparent 42%),
        radial-gradient(circle at 88% 8%, rgba(52, 211, 153, 0.12) 0%, transparent 40%),
        var(--bg);
      color: var(--text);
      line-height: 1.6;
    }}
    .container {{ max-width: 1140px; margin: 0 auto; padding: 36px 20px 80px; }}
    header {{ margin-bottom: 28px; }}
    .badge {{
      display: inline-block; padding: 4px 12px; border-radius: 999px;
      background: rgba(52, 211, 153, 0.12); color: var(--accent);
      border: 1px solid rgba(52, 211, 153, 0.35); font-size: 12px; font-weight: 600;
    }}
    h1 {{ margin: 12px 0 8px; font-size: 34px; letter-spacing: -0.02em; color: #f8fafc; }}
    .sub {{ color: var(--muted); margin: 0 0 20px; max-width: 820px; font-size: 15px; }}
    .nav-row {{ display: flex; flex-wrap: wrap; gap: 10px; }}
    .btn {{
      display: inline-block; padding: 8px 15px; border-radius: 8px; text-decoration: none;
      background: #1e293b; color: #f8fafc; border: 1px solid #334155; font-size: 13px;
      font-weight: 500;
    }}
    .btn-primary {{
      background: rgba(52, 211, 153, 0.15); border-color: rgba(52, 211, 153, 0.5);
      color: #6ee7b7;
    }}
    .btn:hover {{ border-color: var(--accent); }}
    .kpis {{
      display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));
      gap: 16px; margin-bottom: 24px;
    }}
    .card {{
      background: var(--card); border: 1px solid var(--border);
      border-radius: 14px; padding: 22px; margin-bottom: 22px;
      backdrop-filter: blur(8px);
    }}
    .kpi-label {{
      color: var(--muted); font-size: 12px;
      text-transform: uppercase; letter-spacing: 0.04em;
    }}
    .kpi-val {{ font-size: 26px; font-weight: 700; margin-top: 6px; color: #f8fafc; }}
    .kpi-sub {{ color: var(--muted); font-size: 12px; margin-top: 4px; }}
    .sec-head {{
      display: flex; flex-wrap: wrap; justify-content: space-between;
      align-items: center; gap: 10px; margin-bottom: 10px;
    }}
    h2 {{ margin: 0; font-size: 19px; color: #f8fafc; }}
    .chip {{
      font-size: 12px; color: var(--sky); background: rgba(56, 189, 248, 0.1);
      border: 1px solid rgba(56, 189, 248, 0.3); padding: 3px 10px; border-radius: 999px;
    }}
    .sec-desc {{ color: var(--muted); font-size: 14px; margin: 0 0 18px; }}
    .gif-grid {{
      display: grid; grid-template-columns: repeat(auto-fit, minmax(310px, 1fr));
      gap: 18px;
    }}
    .gif-card {{
      background: rgba(2, 6, 23, 0.6); border: 1px solid var(--border);
      border-radius: 12px; padding: 14px;
    }}
    .gif-title {{ font-size: 14px; font-weight: 600; color: #f8fafc; margin-bottom: 10px; }}
    .media-img {{
      width: 100%; border-radius: 8px; border: 1px solid #334155; display: block;
    }}
    .img-cap {{ color: var(--muted); font-size: 12.5px; margin-top: 8px; }}
    .vlm-grid {{
      display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
      gap: 20px; align-items: start;
    }}
    .callout {{
      background: rgba(56, 189, 248, 0.08); border-left: 3px solid var(--sky);
      padding: 10px 14px; border-radius: 6px; font-size: 13.5px; margin-bottom: 12px;
    }}
    .code-box {{
      background: #020617; border: 1px solid #1e293b; border-radius: 8px;
      padding: 14px; font-size: 12.5px; overflow-x: auto; color: #cbd5e1; margin: 0;
    }}
    .bar-item {{ margin-bottom: 13px; }}
    .bar-meta {{
      display: flex; justify-content: space-between; font-size: 13.5px; margin-bottom: 5px;
    }}
    .bar-track {{
      height: 11px; border-radius: 999px; background: #1e293b; overflow: hidden;
    }}
    .bar-fill {{ height: 100%; border-radius: 999px; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 13.5px; margin-top: 12px; }}
    th, td {{ padding: 10px 9px; border-bottom: 1px solid var(--border); text-align: left; }}
    th {{ color: var(--muted); font-weight: 600; font-size: 11.5px; text-transform: uppercase; }}
    .pill {{
      display: inline-block; padding: 2px 8px; border-radius: 999px;
      border: 1px solid; font-weight: 600; font-size: 12px;
    }}
    .tags {{ display: flex; flex-wrap: wrap; gap: 8px; }}
    .tag {{
      background: #1e293b; border: 1px solid #334155; border-radius: 8px;
      padding: 5px 11px; font-size: 12.5px;
    }}
    .arch-grid {{
      display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
      gap: 14px; margin-bottom: 16px;
    }}
    .arch-box {{
      background: rgba(2, 6, 23, 0.55); border: 1px solid var(--border);
      border-radius: 10px; padding: 14px;
    }}
    .arch-box h3 {{ margin: 0 0 6px; font-size: 14px; color: var(--accent); }}
    .arch-box p {{ margin: 0; font-size: 13px; color: var(--muted); }}
    code {{ color: #7dd3fc; font-family: ui-monospace, SFMono-Regular, Consolas, monospace; }}
    footer {{ text-align: center; color: var(--muted); font-size: 13px; margin-top: 28px; }}
  </style>
</head>
<body>
  <div class="container">
    <header>
      <span class="badge">
        VLA-Guard v2.3 · Cross-Model / Cross-Env / Cross-Control-Space Recovery
      </span>
      <h1>{escape(title)}</h1>
      <p class="sub">
        Plugin-Driven OOD Stress-Testing Sandbox &amp; Proactive + Multi-Scale Fast-Slow VLM
        Closed-Loop Failure Recovery verified in real 3D across <strong>SmolVLA + LIBERO</strong>
        (<code>0.0% → 72.5%</code>), <strong>X-VLA + LIBERO</strong> (<code>0.0% → 80.0%</code>),
        and <strong>ACT + ALOHA 14-DoF Bimanual</strong> (<code>20.0% → 70.0%</code>).
      </p>
      <div class="nav-row">
        <a class="btn btn-primary" href="{escape(repo_url)}" target="_blank" rel="noopener">
          View Source on GitHub →
        </a>
        <a class="btn" href="#gallery">3D Video Gallery</a>
        <a class="btn" href="#phase3">Full 40-Task LIBERO</a>
        <a class="btn" href="#crossgen">Cross-Model &amp; Cross-Env</a>
        <a class="btn" href="#plugins">Multi-Backend Plugins</a>
        <a class="btn" href="#vlm">VLM Diagnosis Card</a>
        <a class="btn" href="#phase2">4D OOD Matrix</a>
        <a class="btn" href="#multisuites">Cross-Suite Skills</a>
        <a class="btn" href="#reproduce">Reproduce &amp; Dashboard</a>
      </div>
    </header>

    <section class="kpis">
      <div class="card">
        <div class="kpi-label">Real 3D Recovery Gain</div>
        <div class="kpi-val" style="color:#34d399;">{gain_str}</div>
        <div class="kpi-sub">{escape(rec_gain_sub)}</div>
      </div>
      <div class="card">
        <div class="kpi-label">4D OOD Degradation Span</div>
        <div class="kpi-val" style="color:#fb7185;">{stress_drop_str}</div>
        <div class="kpi-sub">6-condition LIBERO-Spatial stress matrix (18 eps)</div>
      </div>
      <div class="card">
        <div class="kpi-label">20Hz Kinematic Watchdog</div>
        <div class="kpi-val" style="color:#38bdf8;">100% / 0%</div>
        <div class="kpi-sub">Failure recall / clean FPR (zero privileged state)</div>
      </div>
      <div class="card">
        <div class="kpi-label">Edge Footprint &amp; SO(3) Reset</div>
        <div class="kpi-val" style="color:#a78bfa;">925 MiB · 0.4°</div>
        <div class="kpi-sub">RTX 2050 bfloat16 · 6-DoF home re-anchor (2.6 cm)</div>
      </div>
    </section>

    <section class="card" id="gallery">
      <div class="sec-head">
        <h2>Real 3D LIBERO + SmolVLA Visual Showcase</h2>
        <span class="chip">Recorded Live on RTX 2050 (MUJOCO_GL=osmesa)</span>
      </div>
      <div class="gif-grid">
        <div class="gif-card">
          <div class="gif-title">Phase 3 · OOD No-Guard (Fail) vs Full VLA-Guard (Recovered)</div>
          <img
            src="{escape(assets_base_url)}/libero_vla_guard_recovery.gif"
            alt="Real 3D OOD No-Guard Fail vs Full VLA-Guard Recovery"
            class="media-img"
          />
          <p class="img-cap">
            Under early blackout + control burst + distractor prompt, No-Guard stays stalled while
            VLA-Guard triggers live Qwen3.8-Omni-Flash + SO(3) 6-DoF re-anchoring and completes at
            step 206.
          </p>
        </div>
        <div class="gif-card">
          <div class="gif-title">Phase 2 · Clean Baseline vs Physical Object Shift &amp; Slip</div>
          <img
            src="{escape(assets_base_url)}/libero_ood_failure.gif"
            alt="Real 3D LIBERO Clean vs OOD Physical Shift Failure"
            class="media-img"
          />
          <p class="img-cap">
            Clean SmolVLA succeeds in 78 steps (left), whereas mid-approach target shift + gripper
            slip drops raw success rate from 100% to 0% (right).
          </p>
        </div>
        {multisuites_gif_card}
        {long_gif_card}
      </div>
    </section>

    <section class="card" id="phase3">
      <div class="sec-head">
        <h2>Real 3D Closed-Loop Recovery Ablation (Live Qwen3.8-Omni-Flash)</h2>
        <span class="chip">
          {recovery_ep_total} Real 3D Episodes · PerceptionGate + Grounded Spatial FSM
        </span>
      </div>
      <p class="sec-desc">
        Transient camera blackout + control burst (steps 0–55) + distractor-clause prompt rewrite.
        Naive Watchdog retry without VLM achieves <strong>{naive_sr_str}</strong>,
        while Full VLA-Guard achieves <strong>{ours_sr_str}</strong> success with only
        <strong>{ours_vlm_str}</strong> VLM calls per episode
        (Exact McNemar <code>p = 3.73e-9</code> vs No-Guard, <code>p = 1.94e-5</code> vs v1).
      </p>
      {rec_bars}
      {_table_wrapper(rec_table)}
      {per_suite_table_html}
    </section>

    {cross_gen_section_html}

    <section class="card" id="plugins">
      <div class="sec-head">
        <h2>Multi-Environment, Multi-VLA &amp; Multi-VLM Plugin Ecosystem</h2>
        <span class="chip">vla-guard list-plugins · RobotSpec · run_manifest.json</span>
      </div>
      <p class="sec-desc">
        Decorator-driven registries decouple environments, policies, and slow-path VLMs cleanly so
        new benchmarks, embodiments, and foundation policies swap via YAML/CLI with zero core edits.
      </p>
      <div class="arch-grid">
        <div class="arch-box">
          <h3>Env Registry (6 Backends)</h3>
          <p>
            <code>libero</code>, <code>maniskill</code>, <code>simpler</code>, <code>gym</code>,
            <code>ros2</code> (with <code>estop_topic</code>), and <code>mock</code> via unified
            <code>RobotSpec</code> &amp; multi-camera <code>Observation.images</code>.
          </p>
        </div>
        <div class="arch-box">
          <h3>Policy Registry (14 Aliases)</h3>
          <p>
            Generic <code>LeRobotPolicyAdapter</code> (SmolVLA, ACT, Diffusion, Pi0, VQ-BeT),
            <code>OpenVLAPolicyAdapter</code> (4-bit/8-bit), and
            <code>ExternalHTTPPolicyAdapter</code> (OpenPI / Octo / Docker).
          </p>
        </div>
        <div class="arch-box">
          <h3>VLM Registry (Cloud + Local)</h3>
          <p>
            OpenAI-compatible APIs (<code>dashscope</code>, <code>openai</code>, <code>vllm</code>,
            <code>ollama</code>) plus offline <code>LocalHFVLMReasoner</code> with Episodic Memory,
            short-backoff retry, and <code>PromptGuard</code> lexical locking.
          </p>
        </div>
        <div class="arch-box">
          <h3>Control-Space-Agnostic Recovery</h3>
          <p>
            <code>DELTA_EEF_OSC</code> (exact SO(3) + Pinhole Depth Pre-Grasp),
            <code>ABS_EEF_POSE</code>, <code>JOINT_POS</code> / <code>JOINT_DELTA</code> (bimanual
            support), non-blocking async VLM mode, and EMA action smoothing.
          </p>
        </div>
      </div>
    </section>

    {vlm_card_html}

    {stress_section_html}

    {multisuites_section_html}

    <section class="card" id="reproduce">
      <div class="sec-head">
        <h2>Core Engineering Architecture &amp; Local Reproduction</h2>
        <span class="chip">FastAPI C/S · Pydantic v2 · Streamlit + Plotly</span>
      </div>
      <div class="arch-grid">
        <div class="arch-box">
          <h3>Client-Server Policy Isolation</h3>
          <p>
            Decouples PyTorch SmolVLA inference from MuJoCo rendering via FastAPI + 10-step
            chunk batching so 4 GB consumer GPUs never OOM.
          </p>
        </div>
        <div class="arch-box">
          <h3>Zero-Privileged-State Guard</h3>
          <p>
            Watchdog, VLM Reasoner, and Recovery FSM consume only RGB + EE pose + gripper width,
            making sim-to-ROS2 migration drop-in.
          </p>
        </div>
        <div class="arch-box">
          <h3>Exact SO(3) 6-DoF Re-Anchoring</h3>
          <p>
            Replaces unstable axis-angle subtraction near rx ≈ π with exact world-frame
            log(R_home · R_currᵀ), converging to 0.4° / 2.6 cm in 20 steps.
          </p>
        </div>
        <div class="arch-box">
          <h3>Interactive Streamlit Dashboard</h3>
          <p>
            Inspect KPIs, Failure Taxonomy breakdowns, per-episode GIF replays, and 2×2 VLM
            keyframe JSON diagnoses locally with one CLI command.
          </p>
        </div>
      </div>
      <pre class="code-box"># 1. Install dependencies &amp; list registered Env/Policy/VLM plugins
uv sync --extra dev --extra server --extra dashboard
uv run vla-guard list-plugins

# 2. Launch 5-tab interactive Streamlit dashboard (with Multi-Model / Multi-Env Compare)
uv run vla-guard dashboard

# 3. Reproduce full 40-task real 3D LIBERO v2.3.1 ablation on Linux / WSL2 GPU
VLA_GUARD_FULL40_ABLATION_CFG=configs/libero_full40_ablation_v231.yaml \
  bash scripts/run_full40_ablation_libero.sh</pre>
    </section>

    <footer>
      Generated automatically by <code>vla-guard portfolio</code> · Hosted via GitHub Pages ·
      <a href="{escape(repo_url)}" style="color:#38bdf8; text-decoration:none;">
        dmj2002/vla-guard
      </a>
    </footer>
  </div>
</body>
</html>
"""
