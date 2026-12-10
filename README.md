# VLA-Guard

**OOD Stress-Testing Sandbox & Hierarchical VLM Closed-Loop Failure Recovery for Vision-Language-Action (VLA) Robot Policies**

[English](README.md) | [中文](README_CN.md)

[![CI](https://github.com/dmj2002/vla-guard/actions/workflows/ci.yml/badge.svg)](https://github.com/dmj2002/vla-guard/actions/workflows/ci.yml)
[![Python 3.10-3.12](https://img.shields.io/badge/python-3.10%20--%203.12-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Portfolio Report](https://img.shields.io/badge/docs-GitHub%20Pages-34d399.svg)](https://dmj2002.github.io/vla-guard/)

---

## Live 3D Benchmark Showcase (`SmolVLA` + Full 40-Task `LIBERO`)

Verified end-to-end across **100+ real 3D episodes** via our decoupled Client-Server HTTP policy stack (10-step action-chunk batching) on a single laptop **NVIDIA RTX 2050 (4 GB VRAM)** under WSL2 (`MUJOCO_GL=osmesa`, `bfloat16` autocast, **925 MiB peak VRAM**):

### 1. Real 3D Closed-Loop Recovery Ablation (`LIBERO-Spatial` Full 10/10 Tasks × 4 Modes = 40 Episodes)

Under transient early camera blackout + control burst (steps 0–55) + distractor-clause prompt rewrite across **all 10 `LIBERO-Spatial` tasks** with live **`qwen3.8-omni-flash`** SSE streaming diagnosis:

| Ablation Mode | Episodes | Success Rate | Recovery Rate (RSR) | Avg Steps | VLM Calls / Ep |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Exp 1 · `clean_baseline`** (No perturbation) | 10 | **80.0% (8/10)** | — | 128.7 | 0.00 |
| **Exp 2 · `ood_no_guard`** (No monitoring / recovery) | 10 | **0.0% (0/10)** | 0.0% | 258.0 | 0.00 |
| **Exp 3 · `naive_retry`** (Watchdog + blind SO(3) retreat, no VLM) | 10 | **0.0% (0/10)** | 0.0% | 260.0 | 0.00 |
| **Exp 4 · `full_vla_guard`** (Watchdog + `qwen3.8-omni-flash` + SO(3) 6-DoF Re-anchor) | 10 | **30.0% (3/10)** | **30.0% (3/10)** | 247.6 | **1.10** |

> **Key Takeaway:** Blind retreat without VLM prompt cleanup (`naive_retry`) recovers **0/10 (0.0%)**, whereas **Full VLA-Guard** recovers **3/10 (+30.0 pp — 37.5% of clean-solvable tasks: Task 3 at step 206, Task 1 at step 232, Task 8 at step 218)** while invoking the VLM only **1.10 times per episode** (0.0% clean false-positive rate across all 8 passing clean episodes).

<p align="center">
  <img src="assets/libero_vla_guard_recovery.gif" alt="Real 3D OOD No-Guard Fail vs Full VLA-Guard Recovery" width="540" />
</p>
<p align="center"><em>Left: OOD No-Guard remains permanently trapped after transient blackout + control burst (0%) · Right: VLA-Guard triggers Qwen3.8-Omni-Flash diagnosis + SO(3) 6-DoF home-pose re-anchoring and completes the task at step 206.</em></p>

<details>
<summary><strong>Inspect Real Live Qwen3.8-Omni-Flash 2x2 Keyframe Grid &amp; JSON Diagnosis (Click to expand)</strong></summary>

<p align="center">
  <img src="assets/vlm_diagnosis_grid.jpg" alt="2x2 Keyframe Grid Sent to Qwen3.8-Omni-Flash" width="380" />
</p>

```json
{
  "failure_detected": true,
  "failure_type": "GRASP_MISS",
  "root_cause": "The robot arm stalled in mid-air above the workspace without reaching or grasping the target black bowl on the cookie box.",
  "recovery_primitive": "RETREAT_AND_RETRY",
  "refined_prompt": "pick up the black bowl on the cookie box and place it on the plate",
  "confidence": 0.95,
  "latency_ms": 2366.81
}
```
</details>

### 2. Full 40/40 Standard LIBERO Benchmark (All 4 Suites, Single Decoupled Server)

Using the exact same decoupled `lerobot/smolvla_libero` server (`925 MiB VRAM`, `bfloat16`, zero retraining), evaluated across **all 40 standard LIBERO tasks** (matching SmolVLA / OpenVLA / π0 suite coverage, completed in **31.0 min** on a single RTX 2050):

| LIBERO Suite | Task Scope | Success Rate | Avg Steps |
| :--- | :--- | ---: | ---: |
| **`libero_spatial`** | 10 spatial-relation bowl pick-and-place tasks | **70.0% (7/10)** | 151.7 |
| **`libero_object`** | 10 diverse grocery-to-basket tasks | **100.0% (10/10)** | 134.8 |
| **`libero_goal`** | 10 articulated / goal-conditioned skills (drawer, bottle, stove) | **90.0% (9/10)** | 130.0 |
| **`libero_10` (Long)** | 10 dual-stage long-horizon tasks (microwave, dual-object, stove+pot) | **70.0% (7/10)** | 309.2 |
| **Overall (40/40 Tasks)** | **All 4 standard LIBERO suites** | **82.5% (33/40)** | — |

<p align="center">
  <img src="assets/libero_multisuites_showcase.gif" alt="Cross-Suite LIBERO-Goal Open Drawer vs LIBERO-Object Ketchup Pick-and-Place" width="490" />
  <img src="assets/libero_long_showcase.gif" alt="LIBERO-10 Long-Horizon Dual-Stage Manipulation Showcase" width="245" />
</p>
<p align="center"><em>Left: <code>libero_goal</code> articulated drawer opening (150 steps) &amp; <code>libero_object</code> ketchup-to-basket (137 steps) · Right: <code>libero_10</code> dual-stage cream cheese + butter into basket (284 steps).</em></p>

### 3. Real 6-Condition 4D OOD Stress-Test Matrix (`LIBERO-Spatial`, 18 Real 3D Episodes)

| Stress Condition | Success Rate | Drop vs Clean | Avg Steps | Primary Failure Mode |
| :--- | ---: | ---: | ---: | :--- |
| **`clean`** (No perturbation) | **100.0% (3/3)** | — | 83.3 | `NONE` (0% watchdog FPR) |
| **`ood_prompt`** (Distractor clauses) | **66.7% (2/3)** | -33.3 pp | 129.7 | `INCOMPLETE_TIMEOUT` (1) |
| **`ood_visual`** (Dark / Blur / Occlusion) | **33.3% (1/3)** | -66.7 pp | 155.0 | `COLLISION_STUCK` (2) |
| **`ood_control`** (4-step delay + noise) | **0.0% (0/3)** | **-100.0 pp** | 200.0 | `COLLISION_STUCK` (3) |
| **`ood_physical`** (Target bowl shift + slip) | **0.0% (0/3)** | **-100.0 pp** | 200.0 | `SLIP_DROP` (3) |
| **`ood_combined`** (All 4D stacked) | **0.0% (0/3)** | **-100.0 pp** | 200.0 | `SLIP_DROP` (3) |

**Observed Real Failure Taxonomy (12 failed episodes):** `SLIP_DROP` **50.0%** (6) · `COLLISION_STUCK` **41.7%** (5) · `INCOMPLETE_TIMEOUT` **8.3%** (1).

<p align="center">
  <img src="assets/libero_ood_failure.gif" alt="Real 3D LIBERO Clean vs OOD Physical Shift Failure" width="540" />
</p>
<p align="center"><em>Left: Clean Baseline succeeds in 78 steps · Right: Mid-approach target bowl shift + slip causes raw SmolVLA to fail (recorded live on RTX 2050).</em></p>

---

## Motivation

Open-source Vision-Language-Action (VLA) models such as **SmolVLA**, **OpenVLA**, and **π0** achieve strong nominal success rates on clean benchmarks, yet frequently stall, oscillate, or execute empty grasps when exposed to real-world **out-of-distribution (OOD)** shifts — lighting drift, camera occlusion, actuator latency, mid-task physical disturbances, or paraphrased prompts.

Inspired by **REFLECT (CoRL 2023)**, **AHA (ICLR 2025)**, and **FailSafe (2025/2026)**, **VLA-Guard** pairs a decoupled policy evaluation sandbox with a **Fast-Slow closed-loop recovery system**:

1. **4D Procedural OOD Stress-Test Engine**: Composable perturbations across **Visual**, **Control Latency/Noise**, **Physical Object Shift / Gripper Slip**, and **Prompt Paraphrase**.
2. **20Hz Zero-Overhead Kinematic Watchdog (Fast Path)**: Uses pure proprioception (EE pose & gripper width, zero simulator privileged state) to detect `STAGNATION`, `OSCILLATION`, `GRIPPER_SLIP`, and `TIMEOUT`.
3. **Event-Triggered VLM Failure Reasoner (Slow Path)**: Invoked only upon watchdog alert; composes a labeled 2x2 keyframe strip (Start / Pre-Alert / Overview / Wrist) and outputs strict Pydantic-validated JSON root-cause diagnoses.
4. **Closed-Loop Recovery FSM**: Executes safe `+Z` retreat, **flushes stale VLA action-chunk queues**, refines ambiguous prompts (`RE_PROMPT`), or triggers `ABORT_SAFE` on unrecoverable workspace failures.

---

## System Architecture

```mermaid
flowchart LR
    subgraph Sim["Simulation & OOD Sandbox (Mock 3D / LIBERO)"]
        Env["Manipulation Environment"]
        Perturb["4D OOD Perturbation Pipeline"]
        Env <--> Perturb
    end

    subgraph PolicySvc["Decoupled Policy Service (SmolVLA / ACT / Mock)"]
        VLA["Chunking VLA Policy"]
        Queue["Action Chunk Queue"]
        VLA --> Queue
    end

    subgraph Guard["VLA-Guard Fast-Slow Recovery Core"]
        Fast["Fast Watchdog (20Hz Proprioception)"]
        Slow["Slow VLM Reasoner (Event-Triggered 2x2 Grid)"]
        FSM["Recovery FSM (Retreat / Re-Prompt / Safe Abort)"]
        Fast -->|"WatchdogAlert"| Slow
        Slow -->|"VLMDiagnosis JSON"| FSM
    end

    subgraph Ops["Evaluation & Portfolio Observability"]
        Runner["Config-Driven Ablation Runner"]
        Report["JSONL Telemetry + Static HTML Report (docs/)"]
        Runner --> Report
    end

    Perturb -->|"Perturbed RGB + State"| PolicySvc
    Queue -->|"Action"| Env
    Env -->|"EE Pose + Gripper"| Fast
    FSM -->|"Flush Chunk Queue + Refined Prompt"| PolicySvc
    FSM -->|"Safe Retreat Primitive"| Env
    Env --> Ops
    Guard --> Ops
```

---

## Quickstart

Requires [uv](https://docs.astral.sh/uv/) and Python `3.10–3.12`:

### 1. Local Zero-GPU Verification & Demo GIF

```bash
git clone https://github.com/dmj2002/vla-guard.git
cd vla-guard
uv sync --extra dev --extra server

# Run lint & unit/integration test suite
uv run ruff check .
uv run pytest -v

# Run 4-mode ablation demo, generate side-by-side GIF, and update GitHub Pages report
uv run vla-guard demo --episodes 12 --record-gif assets/vla_guard_demo.gif --html-out docs/index.html
```

![VLA-Guard Side-by-Side Comparison](assets/vla_guard_demo.gif)

### 2. Decoupled Client-Server Mode (Terminal 1 + Terminal 2)

```bash
# Terminal 1: Start Policy Inference Server (use --policy smolvla on GPU)
uv run vla-guard serve --policy mock --host 127.0.0.1 --port 8000

# Terminal 2: Run Evaluation Sandbox against the remote policy server
uv run vla-guard eval \
  --config configs/bench_ood_suite.yaml \
  --policy-url http://127.0.0.1:8000 \
  --guard-mode full_vla_guard \
  --episodes 5
```

### 3. Interactive Telemetry & VLM Diagnosis Dashboard

```bash
uv sync --extra dev --extra server --extra dashboard

# Launch interactive Streamlit + Plotly replay & VLM diagnosis dashboard
uv run vla-guard dashboard

# Regenerate the unified multi-phase GitHub Pages portal (docs/index.html)
uv run vla-guard portfolio
```

### 4. Linux / WSL2 / AutoDL GPU (`SmolVLA` + `LIBERO`)

```bash
bash scripts/setup_gpu_linux.sh
bash scripts/run_phase1_libero.sh          # Clean 3D baseline
bash scripts/run_phase2_ood_libero.sh      # Resumable 6-condition 4D OOD stress matrix
bash scripts/run_phase3_recovery_libero.sh # Live VLM closed-loop recovery ablation (10/10 tasks)
bash scripts/run_phase4_multisuites.sh     # Cross-suite LIBERO-Goal + Object showcase
bash scripts/run_phase5_full40_libero.sh   # Full 40/40 standard LIBERO benchmark (all 4 suites)
```

To enable live VLM diagnosis (Qwen-VL / Gemini / OpenAI / vLLM), copy `.env.example` to `.env` and configure `VLA_GUARD_VLM_*`.

---

## Key Engineering Design Trade-offs

| Design Choice | Why It Matters in Robotics Production |
| :--- | :--- |
| **Fast-Slow Watchdog + VLM Split** | Calling a VLM at 20Hz breaks real-time control and burns API budget; running a `<1ms` kinematic watchdog and triggering VLM only on anomalies keeps overhead near zero (~1–2 VLM calls/episode). |
| **Action-Chunk Queue Flushing on Recovery** | Chunking policies (SmolVLA / ACT) buffer K future actions conditioned on pre-failure states; flushing both policy chunks and control delay buffers prevents stale actions from re-colliding after retreat. |
| **Zero Privileged State in Guard Core** | `KinematicWatchdog`, `VLMReasoner`, and `RecoveryFSM` consume only RGB + EE pose + gripper width, allowing direct migration from LIBERO simulation to ROS2 real-robot hardware. |
| **Client-Server Policy Decoupling** | Separates PyTorch VLA inference from MuJoCo/EGL rendering to avoid low-VRAM OOMs and allow hot-swapping SmolVLA, ACT, and Diffusion Policy behind one protocol. |
| **Exact SO(3) Lie-Algebra Re-anchoring** | Naive axis-angle subtraction (`home_ori - curr_ori`) diverges on Yaw when a Franka gripper points downward (`rx ≈ π`, twisting the wrist 55°); using exact world-frame `log(R_home @ R_curr^T)` converges 6-DoF home re-anchoring to **0.4° / 2.6 cm** in 20 steps. |
| **Per-Attempt Relative Watchdog Clock** | Resetting both trajectory sliding windows and the per-attempt timeout counter after recovery prevents normal post-recovery retries from being prematurely interrupted. |

---

## Project Roadmap

- [x] **Phase 0**: Repository scaffolding, Pydantic contracts, 4D OOD perturbation engine, Fast-Slow Watchdog + VLM + Recovery FSM, unit/e2e tests, GitHub Actions CI, static HTML report (`docs/index.html`).
- [x] **Phase 1**: Decoupled FastAPI `policy_server` + `RemotePolicyClient`, `SmolVLAPolicyAdapter` (`LeRobot`), `LiberoSandboxEnv` (7-DoF OSC_POSE + MuJoCo shift hooks), HUD GIF recorder, and Linux/AutoDL GPU bootstrap scripts (`v0.1-mvp`).
- [x] **Phase 2**: Resumable 6-condition 4D OOD stress-test matrix (`vla-guard stress --resume`), 10-step chunk batching, passive Failure Taxonomy classifier, real `LIBERO-Spatial + SmolVLA` degradation benchmark (`100% -> 0%`), and side-by-side 3D failure GIF (`v0.2-ood-benchmark`).
- [x] **Phase 3**: Live `qwen3.8-omni-flash` SSE streaming VLM reasoner, exact SO(3) 6-DoF home-pose re-anchoring (`0.4°` accuracy), per-attempt Watchdog timeout clock, real 3D 4-mode recovery ablation (`0% -> 33.3%`), 2×2 keyframe diagnosis card, and side-by-side recovery GIF (`v0.3-vla-guard`).
- [x] **Phase 4**: Pure-Python artifact loader (`loader.py`), 4-tab Streamlit + Plotly interactive telemetry/GIF/VLM inspector (`vla-guard dashboard`), cross-suite real 3D LIBERO evaluation (`libero_spatial` 100%, `libero_goal` 100%, `libero_object` 66.7%) + cross-skill GIF, and unified multi-phase GitHub Pages portal (`vla-guard portfolio`, `v0.4-dashboard-multisuites`).
- [x] **Phase 5**: Full **40/40 standard LIBERO benchmark** (`33/40 = 82.5%` across all 4 suites including `libero_10` long-horizon), expanded **10/10-task (40-episode)** live `qwen3.8-omni-flash` recovery ablation (`0.0% -> 30.0%`, `1.10 VLM calls/ep`), unified GitHub Pages showcase (`docs/index.html`), and **`v1.0.0`** portfolio release.

---

## License

Released under the [MIT License](LICENSE).
