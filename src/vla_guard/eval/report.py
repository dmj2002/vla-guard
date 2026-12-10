"""Static HTML benchmark & portfolio showcase report generator (GitHub Pages ready)."""

from __future__ import annotations

from html import escape

from vla_guard.schemas import ModeMetrics

_MODE_LABELS = {
    "clean_baseline": "Exp 1 · Clean Baseline",
    "ood_no_guard": "Exp 2 · OOD No-Guard",
    "naive_retry": "Exp 3 · Naive Watchdog Retry",
    "full_vla_guard": "Exp 4 · Full VLA-Guard (Ours)",
    "clean": "Clean Baseline (No Perturbation)",
    "ood_visual": "OOD · Visual Shift (Dark / Blur / Occlusion)",
    "ood_control": "OOD · Control Latency & Action Noise",
    "ood_physical": "OOD · Physical Object Shift & Slip",
    "ood_prompt": "OOD · Noisy / Distractor Prompt",
    "ood_combined": "OOD · Combined 4D Stress",
}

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
}


def render_html_report(
    metrics: list[ModeMetrics],
    title: str = "VLA-Guard · Benchmark & Ablation Report",
    subtitle: str = (
        "Phase 0/1/2 Benchmark Dashboard · SmolVLA + LIBERO-Spatial OOD Stress & Recovery"
    ),
    repo_url: str = "https://github.com/dmj2002/vla-guard",
) -> str:
    """Render a self-contained static HTML page suitable for direct hosting on GitHub Pages."""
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
      {"".join(bar_rows)}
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
            {"".join(table_rows)}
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
