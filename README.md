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

### 1. Full 40-Task Real 3D Closed-Loop Recovery Ablation (All 4 LIBERO Suites = 240 Episodes across v1, v2.1 & v2.2)

Evaluated across **all 40 standard LIBERO tasks** (`libero_spatial`, `libero_object`, `libero_goal`, and long-horizon `libero_10`) under transient early camera blackout + control burst (steps 0–55) + distractor-clause prompt rewrite with live **`qwen3.8-omni-flash`** SSE streaming diagnosis (WSL2 + RTX 2060 Max-Q, `bfloat16`, `MUJOCO_GL=osmesa`, **0/36 API fallbacks in v2.2**):

| Ablation Mode (All 40 Tasks) | Episodes | Success Rate | Clean-Ceiling Retention | Mid-Ep RSR | Safe Abort | Avg Steps | Alerts / Ep | VLM Calls / Ep |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Exp 1 · `clean_baseline`** (No perturbation) | 40 | **77.5% (31/40)** | 100.0% | — | 0.0% | 213.0 | 0.00 | 0.00 |
| **Exp 2 · `ood_no_guard`** (No monitoring / recovery) | 40 | **0.0% (0/40)** | 0.0% | 0.0% | 0.0% | 415.0 | 0.00 | 0.00 |
| **Exp 3 · `naive_retry`** (Watchdog + blind SO(3) retreat, no VLM) | 40 | **2.5% (1/40)** | 3.2% | 2.5% | 15.0% | 391.2 | 2.20 | 0.00 |
| **Exp 4a · `VLA-Guard v1`** (Reactive Watchdog + VLM + SO(3) Reset) | 40 | **20.0% (8/40)** | 25.8% | 20.0% | 7.5% | 372.1 | 1.90 | 1.90 |
| **Exp 4b · `VLA-Guard v2.1`** *(PerceptionGate + Step-0 VLM Grounding + Action-Residual Watchdog + Spatial Pre-Grasp)* | 40 | **65.0% (26/40)** | 83.9% | 30.0% | 2.5% | 278.9 | **0.78** | **1.77** |
| **Exp 4c · `VLA-Guard v2.2`** *(+ Multi-Scale 52-Step Confinement Watchdog + Resilient VLM Normalizer + Grasp-Preserving Local Unstick + Guarded Safe-Abort)* | 40 | **72.5% (29/40)** | **93.5%** | **50.0%** | **2.5%** | **269.4** | 0.90 | 1.90 |

**Per-Suite Breakdown (10 tasks per suite):**

| LIBERO Suite | `clean_baseline` | `ood_no_guard` | `naive_retry` | `VLA-Guard v1` | `VLA-Guard v2.1` | **`VLA-Guard v2.2`** | Gain vs v1 | VLM Calls / Ep |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`libero_spatial`** | 70.0% (7/10) | 0.0% (0/10) | 10.0% (1/10) | 30.0% (3/10) | 70.0% (7/10) | **80.0% (8/10) ★** | **+50.0 pp** | 1.40 |
| **`libero_object`** | 80.0% (8/10) | 0.0% (0/10) | 0.0% (0/10) | 0.0% (0/10) | 70.0% (7/10) | **70.0% (7/10)** | **+70.0 pp** | 1.70 |
| **`libero_goal`** | 100.0% (10/10) | 0.0% (0/10) | 0.0% (0/10) | 20.0% (2/10) | 70.0% (7/10) | **70.0% (7/10)** | **+50.0 pp** | 2.00 |
| **`libero_10` (Long)** | 60.0% (6/10) | 0.0% (0/10) | 0.0% (0/10) | 30.0% (3/10) | 50.0% (5/10) | **70.0% (7/10) ★** | **+40.0 pp** | 2.50 |

> **Statistical Significance & Fast-Slow Mechanism Attribution (240 Real 3D Episodes):**
> * Under paired exact McNemar tests across all 40 tasks, **`VLA-Guard v2.2`** achieves overwhelming statistical significance over `ood_no_guard` (**29/40 vs 0/40, $p = 3.73 \times 10^{-9}$**), `naive_retry` (**29/40 vs 1/40, $p = 7.45 \times 10^{-9}$**), and `VLA-Guard v1` (**29/40 vs 8/40, 3.63× success rate, $p = 1.94 \times 10^{-5}$**), recovering **93.5%** of the clean baseline ceiling (`29/31`) — and **surpassing unperturbed `clean_baseline` by +10.0 pp on both `libero_spatial` (`80%` vs `70%`) and long-horizon `libero_10` (`70%` vs `60%`)**!
> * **Mid-Episode Closed-Loop Recovery Jump (`30.0% -> 50.0%` RSR)**: Among the 29 rescued tasks, **18** prevented drift proactively via `PerceptionGate` + Step-0 VLM Grounding, while **11/22 (`50.0%`)** mid-episode failures were rescued live by the upgraded fast-slow loop (including **4/7** dual-stage `libero_10` tasks).
> * **Zero Fallbacks & Grasp-Preserving Local Unstick**: Resilient JSON payload normalization + 2-retry backoff reduced mid-episode VLM fallbacks from **19.4% (6/31) -> 0.0% (0/36)**; `preserve_grasp` triggered on **18/36 (50%)** mid-episode calls to lift and clear obstacles without dropping held objects, while the 52-step confinement Watchdog caught slow hovering ~100 steps earlier than timeout.
> * **v2.3 Ceiling Refinements & 3-Run Stability (`67.5%–72.5%` across 120 Real 3D Episodes)**: v2.3 adds Visual-Kinematic Progress Watchdog (bounded trajectory efficiency + 48-step visual stagnation), `PLACE_AND_RELEASE` + 1st-attempt guard + anti-repeat escalation, and `PromptGuard` grammar sanity verification — cutting safe aborts to **0.0%** and VLM calls to **1.82/ep** while rescuing previously failing `butter`, `open middle drawer`, and dual-stage `libero_10` tasks.

### 2. Cross-Model, Cross-Control-Space & Cross-Environment Generalization Matrix (Real 3D)

To prove that VLA-Guard's `RobotSpec`-driven architecture transfers with **zero policy retraining and zero custom recovery controllers**, we ran full OOD closed-loop ablations across **3 distinct policy architectures**, **3 distinct control spaces**, and **2 completely different simulators & robot embodiments** (all on a single 6 GB **RTX 2060 Max-Q** with live `qwen3.8-omni-flash`):

| Benchmark Stack | Simulator & Embodiment | Control Space & Rate | Policy Backbone (Peak VRAM) | `clean_baseline` | `ood_no_guard` | `naive_retry` | **`VLA-Guard`** | Gain vs No-Guard | Clean Retained | VLM / Ep |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **LIBERO Full-40** *(4 suites × 10)* | MuJoCo / robosuite · 7-DoF Franka | `DELTA_EEF_OSC` · 20 Hz | **SmolVLA** *(SmolVLM2, 925 MiB)* | 77.5% (31/40) | 0.0% (0/40) | 2.5% (1/40) | **72.5% (29/40)** | **+72.5 pp** | **93.5%** | 1.90 |
| **LIBERO-Spatial** *(Cross-Model, 10/10)* | MuJoCo / robosuite · 7-DoF Franka | **`ABS_EEF_POSE`** *(6D rot)* · 20 Hz | **X-VLA** *(Florence-2, 4,950 MiB)* | 90.0% (9/10) | 0.0% (0/10) | 0.0% (0/10) | **80.0% (8/10)** | **+80.0 pp** | **88.9%** | **1.30** |
| **ALOHA TransferCube** *(Cross-Env, 10 seeds)* | dm_control / gym-aloha · **14-DoF Bimanual ViperX** | **`JOINT_POS`** *(14-DoF)* · **50 Hz** | **ACT** *(CVAE Transformer, 197 MiB)* | 100.0% (10/10) | 20.0% (2/10) | 0.0% (0/10) | **70.0% (7/10)** | **+50.0 pp** | **70.0%** | **0.40** |

> **Key Cross-Generalization Insights:**
> * **Cross-Model (`SmolVLA` -> `X-VLA` on LIBERO-Spatial)**: Swapping from relative `DELTA_EEF_OSC` (SmolVLM2) to absolute `ABS_EEF_POSE` with 6D rotation (`lerobot/xvla-libero`, Florence-2) still collapses to **0.0%** under OOD without guard, while VLA-Guard recovers **80.0% (8/10, +80.0 pp)** with only **1.30** VLM calls/ep and **0.0%** safe aborts.
> * **Cross-Environment & Cross-Embodiment (`LIBERO 7-DoF` -> `ALOHA 14-DoF Bimanual`)**: Moving to a 50 Hz dual-arm joint-space simulator (`gym_aloha/AlohaTransferCube-v0`) with a non-VLM CVAE policy (`lerobot/act_aloha_sim_transfer_cube_human`, **197.3 MiB VRAM**, 10 ms/step), VLA-Guard lifts OOD success from **20.0% -> 70.0% (+50.0 pp; +70.0 pp vs Naive Retry)** at just **0.40** VLM calls/ep.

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

1. **4D Procedural OOD Stress-Test Engine**: Composable multi-camera (`target_cameras`) and multi-arm (`RobotSpec.gripper_indices`) perturbations across **Visual**, **Control Latency/Noise**, **Physical Object Shift / Gripper Slip**, and domain-agnostic **Prompt Paraphrase**.
2. **Proactive PerceptionGate & Lexical PromptGuard (Front-End)**: `<1ms` camera health interlock (`HOLD_IN_PLACE` during severe blackout/occlusion + online gamma exposure restoration) paired with Step-0 VLM Instruction Grounding and a programmatic lexical guardrail verifier that prevents OOD noun hallucinations.
3. **Frequency-Aware Multi-Signal Watchdog (Fast Path)**: Uses pure proprioception (EE pose / joint `qpos` + gripper width + commanded action residual, zero simulator privileged state) at arbitrary control frequencies (5Hz–50Hz) to detect `STAGNATION`, `OSCILLATION`, `GRIPPER_SLIP`, `ACTION_MISMATCH`, `PERCEPTION_FAULT`, and `TIMEOUT`.
4. **Episodic Memory VLM Reasoner (Slow Path)**: Event-triggered multimodal diagnosis supporting OpenAI-compatible APIs (Qwen / Gemini / OpenAI / vLLM / Ollama) and **offline local HuggingFace VLMs** (`LocalHFVLMReasoner`); tracks prior failed attempts per episode to escalate recovery strategies.
5. **Control-Space-Agnostic Spatial Recovery FSM**: Supports `DELTA_EEF_OSC` (adaptive $SO(3)$ 6-DoF re-anchoring), `ABS_EEF_POSE`, and `JOINT_POS` / `JOINT_DELTA` (single & bimanual robots), executing `RETREAT_AND_RETRY`, persistent `MICRO_OFFSET_RETRY`, grounded `VISUAL_SERVO_PREGRASP`, multi-stage sub-goal local recovery, and hardware `ABORT_SAFE` (`emergency_stop()`).

---

## Multi-Environment, Multi-Model & Multi-VLM Plugin Architecture

VLA-Guard uses decorator-driven plugin registries (`vla-guard list-plugins`), a unified `RobotSpec` embodiment contract, and self-describing `run_manifest.json` artifacts so any simulator, policy, or VLM can be swapped via YAML/CLI with zero core code changes:

| Plugin Layer | Built-in Backends (`vla-guard list-plugins`) | Extensibility & Highlights |
| :--- | :--- | :--- |
| **Sandboxes (Env Registry)** | `libero`, `maniskill`, `simpler`, `gym`, `ros2`, `mock` | Multi-camera `Observation.images`, `RobotSpec` (`DELTA_EEF_OSC` / `ABS_EEF_POSE` / `JOINT_POS` / `JOINT_DELTA`), lazy imports, ROS2 `estop_topic` interlock (`@register_env`) |
| **Policies (Policy Registry)** | `smolvla`, `lerobot` (`act`, `diffusion`, `pi0`, `pi0fast`, `vqbet`, `tdmpc`), `openvla`, `external_http` (`openpi`), `remote`, `mock` | Auto `config.json` LeRobot type resolution, 4-bit/8-bit OpenVLA quantization, dynamic multi-camera & action-dim RPC (`@register_policy`) |
| **VLM Reasoners (Guard Registry)** | `openai_compatible`, `dashscope`, `openai`, `vllm`, `ollama`, `local_hf`, `mock_vlm` | Cloud SSE streaming + air-gapped local HF VLMs (`Qwen2.5-VL` / `SmolVLM2`), Episodic Memory, `PromptGuard` lexical projection (`@register_reasoner`) |

Ready-to-use YAML templates: [`configs/recovery_fsm.yaml`](configs/recovery_fsm.yaml), [`configs/libero_full40_ablation_v2.yaml`](configs/libero_full40_ablation_v2.yaml), [`configs/maniskill_lerobot.yaml`](configs/maniskill_lerobot.yaml), [`configs/simpler_openvla.yaml`](configs/simpler_openvla.yaml), [`configs/gym_metaworld_template.yaml`](configs/gym_metaworld_template.yaml), and [`configs/ros2_real_robot.yaml`](configs/ros2_real_robot.yaml).

---

## System Architecture

```mermaid
flowchart LR
    subgraph Sim["Multi-Env Sandbox (LIBERO / ManiSkill3 / SimplerEnv / Gym / ROS2)"]
        Env["RobotSpec Environment"]
        Perturb["4D Multi-Cam / Multi-Arm OOD Engine"]
        Env <--> Perturb
    end

    subgraph PolicySvc["Decoupled Policy Registry (LeRobot / SmolVLA / OpenVLA / OpenPI)"]
        VLA["Multi-Camera VLA / IL Policy"]
        Queue["Action Chunk Queue"]
        VLA --> Queue
    end

    subgraph Guard["VLA-Guard v2.1 Proactive + Fast-Slow Core"]
        Gate["PerceptionGate (Hold-in-Place + Auto-Exposure)"]
        Fast["Fast Watchdog (Kinematics + Action Residual)"]
        Slow["Slow VLM + Episodic Memory + PromptGuard"]
        FSM["Control-Space-Agnostic Recovery FSM (SO(3) / Joint / Pre-Grasp)"]
        Gate -->|"Restored Obs / Fault"| Fast
        Fast -->|"WatchdogAlert + History"| Slow
        Slow -->|"Verified VLMDiagnosis"| FSM
    end

    subgraph Ops["Evaluation & Multi-Run Observability"]
        Runner["Registry-Driven Runner + run_manifest.json"]
        Report["Streamlit 5-Tab Compare Dashboard + HTML Report"]
        Runner --> Report
    end

    Perturb -->|"Multi-Cam RGB + Proprio"| Gate
    Gate -->|"Healthy Obs"| PolicySvc
    Gate -->|"Safe Hold Action"| Env
    Queue -->|"Action"| Env
    Env -->|"EE / qpos / Gripper"| Fast
    FSM -->|"Flush Chunks + Grounded Prompt"| PolicySvc
    FSM -->|"Spatial Pre-Grasp / Retreat / E-Stop"| Env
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
# Inspect all registered env / policy / VLM plugins
uv run vla-guard list-plugins

# Terminal 1: Start Policy Inference Server (mock | smolvla | lerobot | act | pi0 | openvla)
uv run vla-guard serve --policy mock --host 127.0.0.1 --port 8000

# Terminal 2: Run Evaluation Sandbox against the remote policy server with guard YAML
uv run vla-guard eval \
  --config configs/bench_ood_suite.yaml \
  --guard-config configs/recovery_fsm.yaml \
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
bash scripts/run_full40_ablation_libero.sh # Full 40-task x 4-mode v1 ablation (160 episodes)
VLA_GUARD_FULL40_ABLATION_CFG=configs/libero_full40_ablation_v22.yaml \
  bash scripts/run_full40_ablation_libero.sh # Full 40-task VLA-Guard v2.2 ablation (72.5%)
```

Modular optional extras in `pyproject.toml`: `--extra policy-lerobot`, `--extra policy-openvla`, `--extra vlm-local`, `--extra sim-libero`, `--extra sim-gym`, `--extra sim-maniskill`, `--extra sim-simpler`, `--extra dashboard`.

To enable live VLM diagnosis (Qwen-VL / Gemini / OpenAI / vLLM / Ollama), copy `.env.example` to `.env` and configure `VLA_GUARD_VLM_*`, or use `--reasoner local_hf` for fully offline HuggingFace VLMs.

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
- [x] **Phase 5**: Full **40/40 standard LIBERO benchmark** (`33/40 = 82.5%` across all 4 suites including `libero_10` long-horizon), expanded **40-task (160-episode)** live `qwen3.8-omni-flash` recovery ablation (`v1`: `0.0% -> 20.0%`), unified GitHub Pages showcase (`docs/index.html`), and **`v1.0.0`** release.
- [x] **Phase 6 (Multi-Env / Multi-Model / Multi-VLM Generalization)**: Decorator plugin registries (`sandbox`, `policy_server`, `guard`), `RobotSpec` + multi-camera RPC protocol, `LeRobotPolicyAdapter` (SmolVLA/ACT/Diffusion/Pi0/VQ-BeT), `OpenVLAPolicyAdapter` (4-bit/8-bit), `ExternalHTTPPolicyAdapter`, `ManiSkill3` / `SimplerEnv` / `Gymnasium` / `ROS2` sandbox adapters, control-space-agnostic `RecoveryFSM` (`DELTA_EEF_OSC` / `ABS_EEF_POSE` / `JOINT_POS` / `JOINT_DELTA`), offline `LocalHFVLMReasoner`, `run_manifest.json`, and 5-tab Streamlit Multi-Run Compare dashboard.
- [x] **Phase 7 (Phase B Proactive + Grounded Spatial Recovery — `v2.1.0`)**: Proactive `PerceptionGate`, Step-0 VLM Instruction Grounding + `PromptGuard` lexical guardrail, calibrated `ACTION_MISMATCH` Watchdog, Episodic Memory, pinhole-depth `VISUAL_SERVO_PREGRASP`, non-blocking async VLM mode, and EMA smoothing — lifting full 40-task LIBERO recovery from **`20.0% -> 65.0% (26/40)`**.
- [x] **Phase 8 (Enhanced Fast-Slow Coordination — `v2.2.0`)**: Multi-Scale 52-step 3D workspace confinement Watchdog, resilient VLM payload normalizer + 2-retry backoff (**0/36 fallbacks**), gripper-state-aware `preserve_grasp` local unstick (**18/36 calls**), and guarded safe-abort downgrade — lifting full 40-task LIBERO OOD success to **`72.5% (29/40)`** (**93.5%** of clean ceiling, **50.0%** mid-episode RSR, surpassing `clean_baseline` on both `libero_spatial` `80%` and `libero_10` `70%`, $p = 3.73 \times 10^{-9}$ vs No-Guard).

---

## License

Released under the [MIT License](LICENSE).
