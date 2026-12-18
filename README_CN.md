# VLA-Guard

**面向具身视觉-语言-动作模型（VLA）的 OOD 压测沙盒与快慢双系统闭环自恢复框架**

[English](README.md) | [中文](README_CN.md)

[![CI](https://github.com/dmj2002/vla-guard/actions/workflows/ci.yml/badge.svg)](https://github.com/dmj2002/vla-guard/actions/workflows/ci.yml)
[![Python 3.10-3.12](https://img.shields.io/badge/python-3.10%20--%203.12-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![在线评测报告](https://img.shields.io/badge/docs-GitHub%20Pages-34d399.svg)](https://dmj2002.github.io/vla-guard/)

<p align="center">
  <img src="assets/benchmark_overview.svg" alt="VLA-Guard 真实 3D OOD 闭环自恢复与跨模型跨环境泛化评测总览" width="100%" />
</p>

<p align="center">
  <img src="assets/showcase_3d.png" alt="LIBERO 多套件与 ALOHA 14-DoF 双臂真实 3D 评测实景图" width="100%" />
</p>
<p align="center">
  <em>覆盖 LIBERO（7-DoF Franka · SmolVLA / X-VLA）与 ALOHA（14-DoF 双臂 ViperX · ACT）的真实 3D 仿真评测 — 完整交互式遥测与回合动态回放请访问 <a href="https://dmj2002.github.io/vla-guard/">GitHub Pages 在线门户</a> 或运行 <code>uv run vla-guard dashboard</code>。</em>
</p>

---

## 真实 3D 仿真实测结果

通过解耦式 Client-Server 策略服务（服务端 10 步 Action Chunk 批量返回），已在消费级笔记本 GPU（**RTX 2050 4 GB / RTX 2060 Max-Q 6 GB** + WSL2 Ubuntu 22.04、`MUJOCO_GL=osmesa`、`bfloat16`，SmolVLA **峰值显存仅 925 MiB**）上累计完成 **320+ 回合真实 3D 评测**：

### 1. 全量 40 任务跨 Suite 真实 3D 闭环自恢复消融（全部 4 大 LIBERO 套件）

在全部 **4 大标准 LIBERO 套件共 40 个任务**（`libero_spatial` / `libero_object` / `libero_goal` / `libero_10` 长程双阶段）上，统一注入瞬态镜头黑屏遮挡 + 控制冲击（第 0–55 步）+ 干扰从句指令改写，并接入实时 **`qwen3.8-omni-flash` / `qwen3.8-omni-flash-realtime`**（支持 HTTP SSE 与 WebSocket Realtime）：

| 消融实验组（全量 40 任务汇总） | 回合数 | 总成功率 | 相对 Clean 恢复率 | 中途闭环 RSR | 安全停机 | 平均步数 | 告警/回合 | VLM 调用/回合 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Exp 1 · `clean_baseline`**（无扰动基线） | 40 | **77.5% (31/40)** | 100.0% | — | 0.0% | 213.0 | 0.00 | 0.00 |
| **Exp 2 · `ood_no_guard`**（OOD 无监控恢复） | 40 | **0.0% (0/40)** | 0.0% | 0.0% | 0.0% | 415.0 | 0.00 | 0.00 |
| **Exp 3 · `naive_retry`**（仅 Watchdog 盲目 $SO(3)$ 复位，无 VLM） | 40 | **2.5% (1/40)** | 3.2% | 2.5% | 15.0% | 391.2 | 2.20 | 0.00 |
| **Exp 4a · `VLA-Guard v1`**（被动 Watchdog + VLM + $SO(3)$ 复位） | 40 | **20.0% (8/40)** | 25.8% | 20.0% | 7.5% | 372.1 | 1.90 | 1.90 |
| **Exp 4b · `VLA-Guard v2.1`** *（`PerceptionGate` + Step-0 VLM 指令接地 + 残差 Watchdog + 空间预抓取）* | 40 | **65.0% (26/40)** | 83.9% | 30.0% | 2.5% | 278.9 | 0.78 | 1.77 |
| **Exp 4c · `VLA-Guard v2.2`** *（+ 52 步多尺度禁锢 Watchdog + 强容错 VLM 归一化 + 保抓局部脱困）* | 40 | **72.5% (29/40)** | 93.5% | **50.0%** | 2.5% | 269.4 | 0.90 | 1.90 |
| **Exp 4d · `VLA-Guard v2.3.1`** *（+ 0.6 cm 标定 RGB 射线投影 + 100% 空间/数量词指令保真 + 平面盘沿 `PLACE_AND_RELEASE` + 首撞防误丢 + WS Realtime）* | 40 | **75.0% (30/40)** | **96.8%** | **50.0%** | **0.0%** | **267.6** | **0.75** | **1.75** |

**分 Suite 明细（每套件 10 任务）：**

| LIBERO 套件 | `clean_baseline` | `ood_no_guard` | `naive_retry` | `VLA-Guard v1` | `VLA-Guard v2.2` | **`VLA-Guard v2.3.1`** | 相比 v1 提升 | VLM 调用/回合 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`libero_spatial`**（空间关系） | 70.0% (7/10) | 0.0% (0/10) | 10.0% (1/10) | 30.0% (3/10) | 80.0% (8/10) | **70.0% (7/10)** | **+40.0 pp** | **1.50** |
| **`libero_object`**（杂物入篮） | 80.0% (8/10) | 0.0% (0/10) | 0.0% (0/10) | 0.0% (0/10) | 70.0% (7/10) | **80.0% (8/10) ★** | **+80.0 pp** | 1.90 |
| **`libero_goal`**（多技能/铰接） | 100.0% (10/10) | 0.0% (0/10) | 0.0% (0/10) | 20.0% (2/10) | 70.0% (7/10) | **70.0% (7/10)** | **+50.0 pp** | 1.80 |
| **`libero_10`**（长程双阶段） | 60.0% (6/10) | 0.0% (0/10) | 0.0% (0/10) | 30.0% (3/10) | 70.0% (7/10) | **80.0% (8/10) ★** | **+50.0 pp** | **1.80** |

> **统计显著性与快慢协同机制归因（320+ 真实 3D 回合）**：
> * 在配对 Exact McNemar 检验下，**`VLA-Guard v2.3.1`** 相对 `ood_no_guard`（30/40 vs 0/40，**$p = 1.86 \times 10^{-9}$**）与 `naive_retry`（30/40 vs 1/40，**$p = 3.73 \times 10^{-9}$**）均具压倒性统计显著性；全量 40 任务追回无扰动上限的 **96.8%**（30/31），其中在最难的长程双阶段 **`libero_10` 上达到 80.0%（反超无扰动 Clean 基线 60.0% 整整 +20.0 pp，平均 383.2 步快于 Clean 基线 392.9 步）**，并在 `libero_object` 上达到 **80.0%（中途恢复率 71.4% = 5/7）** 追平 Clean 上限。
> * **零安全停机 + 全历史最低开销**：`v2.3.1` 在保持 **50.0%** 中途闭环恢复率（10/20）的同时，将安全停机率压降至 **0.0%**、平均步数降至 **267.6 步**、平均告警降至 **0.75 次/回合**、平均 VLM 调用降至 **1.75 次/回合**。
> * **v2.3.1 核心工程精修**：(1) **零深度标定 RGB 射线-桌面平面投影**（仅靠静态相机内外参将 LIBERO 桌面 XY 投影误差压至 **0.6–5.0 cm**，彻底修复前置视角 X 轴反向）；(2) **100% 核心词/空间方位词 `PromptGuard` 保真**（保护 `both`/`left`/`right`/`top`/`middle`/`turn` 并默认关闭破坏微调 VLA 分布的子目标覆盖）；(3) **平面 XY 盘沿重复升级（`0.11 m`）** + **物理持物首撞防误丢（`guard_first_attempt_drop`）** + **`CLOSED_EMPTY_STALL`** 检测；(4) **原生 WebSocket Realtime VLM 传输**（支持 `qwen3.8-omni-flash-realtime`）。

<details>
<summary><strong>展开查看实时 Qwen3.8-Omni-Flash 的 2×2 关键帧诊断图与原始 JSON 输出</strong></summary>

<p align="center">
  <img src="assets/vlm_diagnosis_grid.jpg" alt="发送给 Qwen3.8-Omni-Flash 的 2x2 关键帧诊断图" width="448" />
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

### 2. 跨模型 · 跨控制空间 · 跨环境真实 3D 泛化实测矩阵

为验证 VLA-Guard 基于 `RobotSpec` 的插件化闭环自恢复架构在**零策略重训、零定制恢复控制器**前提下的泛化能力，我们在单卡 6 GB **RTX 2060 Max-Q** 上接入实时 `qwen3.8-omni-flash`，完成了 **3 种策略架构**、**3 种底层控制空间**、**2 套独立仿真器与机械臂构型** 的全量 OOD 消融对照：

| 评测矩阵 | 仿真器与机械臂构型 | 控制空间与频率 | 策略骨干（峰值显存） | `clean_baseline` | `ood_no_guard` | `naive_retry` | **`VLA-Guard`** | 相对无保护提升 | Clean 上限保留 | VLM / 回合 |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **LIBERO 全量 40 题** *（4 套件 × 10）* | MuJoCo / robosuite · 7-DoF Franka 单臂 | `DELTA_EEF_OSC` · 20 Hz | **SmolVLA** *（SmolVLM2，925 MiB）* | 77.5% (31/40) | 0.0% (0/40) | 2.5% (1/40) | **75.0% (30/40)** | **+75.0 pp** | **96.8%** | **1.75** |
| **LIBERO-Spatial** *（同环境跨模型，10 题）* | MuJoCo / robosuite · 7-DoF Franka 单臂 | **`ABS_EEF_POSE`** *（6D 旋转）* · 20 Hz | **X-VLA** *（Florence-2，4,950 MiB）* | 90.0% (9/10) | 0.0% (0/10) | 0.0% (0/10) | **80.0% (8/10)** | **+80.0 pp** | **88.9%** | **1.30** |
| **ALOHA 双臂交接** *（跨环境/构型，10 种子）* | dm_control / gym-aloha · **14-DoF ViperX 双臂** | **`JOINT_POS`** *（14 维关节）* · **50 Hz** | **ACT** *（CVAE Transformer，197 MiB）* | 100.0% (10/10) | 20.0% (2/10) | 0.0% (0/10) | **70.0% (7/10)** | **+50.0 pp** | **70.0%** | **0.40** |

> **跨模型 / 跨环境核心发现：**
> * **同环境跨模型（`SmolVLA` → `X-VLA`）**：在 LIBERO-Spatial 上将底层切换为绝对位姿 `ABS_EEF_POSE` 与 Florence-2 骨干（`lerobot/xvla-libero`）后，OOD 无保护同样跌至 **0.0%**，而 VLA-Guard 以仅 **1.30 次/回合** VLM 调用将成功率恢复至 **80.0%（8/10，+80.0 pp，保留 88.9% Clean 上限，0% 安全停机）**。
> * **跨环境跨构型（`LIBERO 7-DoF 单臂` → `ALOHA 14-DoF 双臂`）**：无缝迁移至 50 Hz 双臂关节位置控制环境（`gym_aloha/AlohaTransferCube-v0`）与非 VLM 架构的 CVAE 策略（`lerobot/act_aloha_sim_transfer_cube_human`，**仅 197.3 MiB 显存**、10 ms/步），VLA-Guard 将 OOD 成功率由 **20.0% 提升至 70.0%（+50.0 pp，对比盲目复位 +70.0 pp）**，平均每回合仅需 **0.40 次** VLM 调用。

### 3. 全量 40/40 标准 LIBERO 无扰动基准（同一解耦服务零重训）

复用同一套 `lerobot/smolvla_libero` 解耦策略服务（`925 MiB` 显存、`bfloat16`），在单卡 RTX 2050 上用时 **31.0 分钟** 跑完与 SmolVLA / OpenVLA / π0 论文同口径的 **全部 40 个标准 LIBERO 任务**：

| LIBERO 任务集 | 任务覆盖范围 | 成功率 | 平均步数 |
| :--- | :--- | ---: | ---: |
| **`libero_spatial`** | 10 项空间位置关系黑碗抓放 | **70.0% (7/10)** | 151.7 |
| **`libero_object`** | 10 项不同日用品抓取入篮 | **100.0% (10/10)** | 134.8 |
| **`libero_goal`** | 10 项多技能目标操作（抽屉、酒瓶、炉灶等） | **90.0% (9/10)** | 130.0 |
| **`libero_10`（长程）** | 10 项双阶段长程组合任务（微波炉开关门、双物体搬运等） | **70.0% (7/10)** | 309.2 |
| **全量总计（40/40）** | **全部 4 大标准 LIBERO Suite** | **82.5% (33/40)** | — |

### 4. 真实 6 工况 4D OOD 压测基准（`LIBERO-Spatial`，18 个真实 3D 回合）

| 压测工况 | 成功率 | 相比 Clean 衰减 | 平均步数 | 主要失败模式 |
| :--- | ---: | ---: | ---: | :--- |
| **`clean`**（无扰动基线） | **100.0% (3/3)** | — | 83.3 | `NONE`（Watchdog 0% 误报） |
| **`ood_prompt`**（干扰从句指令改写） | **66.7% (2/3)** | -33.3 pp | 129.7 | `INCOMPLETE_TIMEOUT` (1) |
| **`ood_visual`**（变暗/模糊/随机遮挡） | **33.3% (1/3)** | -66.7 pp | 155.0 | `COLLISION_STUCK` (2) |
| **`ood_control`**（4 步控制延迟 + 噪声） | **0.0% (0/3)** | **-100.0 pp** | 200.0 | `COLLISION_STUCK` (3) |
| **`ood_physical`**（目标黑碗位移 + 打滑） | **0.0% (0/3)** | **-100.0 pp** | 200.0 | `SLIP_DROP` (3) |
| **`ood_combined`**（四维扰动同时叠加） | **0.0% (0/3)** | **-100.0 pp** | 200.0 | `SLIP_DROP` (3) |

**真实失败模式统计（共 12 个失败回合）：** `SLIP_DROP` **50.0%** (6) · `COLLISION_STUCK` **41.7%** (5) · `INCOMPLETE_TIMEOUT` **8.3%** (1)。

---

## 项目背景与动机

当前主流开源 VLA 模型（如 **SmolVLA**、**OpenVLA**、**π0**）在标准干净测试集上表现亮眼，但一旦面临真实环境中的**分布外（OOD）扰动**——光照变化、镜头遮挡、控制延迟、物体被外力碰偏、夹爪打滑或口语化指令——策略极易陷入**原地停滞、高频震荡或反复空抓**。

受 **REFLECT (CoRL 2023)**、**AHA (ICLR 2025)** 与 **FailSafe (2025/2026)** 启发，**VLA-Guard** 将可配置压测沙盒与**“快慢双系统”闭环自恢复架构**结合：

1. **四维多相机/多臂 OOD 扰动压测引擎**：统一注入 **多相机定向视觉偏移（`target_cameras`）**、**多臂控制延迟与噪声（自动保护所有夹爪维度）**、**物理外力推撞/打滑** 与 **领域无关指令改写**。
2. **主动感知门控与词汇锁定（前端防护）**：`<1ms` 视觉健康检测（`PerceptionGate`：黑屏/重度遮挡自动 `HOLD_IN_PLACE` 冻结机械臂 + 低照度在线曝光恢复）配合 Step-0 轻量 VLM 指令接地与 `PromptGuard` 词汇锁定校验器，阻断前置漂移。
3. **频率自适应多信号 Watchdog（快路径）**：零仿真特权信息，自动适配 5Hz–50Hz 控制频率，基于末端位姿 / 关节角 `qpos` / 夹爪宽度、命令-位移跟踪残差与视觉帧差进度实时检测 `STAGNATION`、`OSCILLATION`、`GRIPPER_SLIP`、`ACTION_MISMATCH`、`PERCEPTION_FAULT` 与 `TIMEOUT`。
4. **跨重试情景记忆 VLM 诊断器（慢路径）**：支持 OpenAI 兼容 API（Qwen / Gemini / OpenAI / vLLM / Ollama）与**离线本地 HuggingFace VLM（`LocalHFVLMReasoner`）**；注入当前回合历史失败尝试记录，在二次失败时主动升级恢复策略。
5. **全控制空间闭环自恢复状态机（Recovery FSM）**：同时支持 `DELTA_EEF_OSC`（自适应 $SO(3)$ 6-DoF 复位）、`ABS_EEF_POSE` 以及 `JOINT_POS` / `JOINT_DELTA`（含双臂机器人），提供 `RETREAT_AND_RETRY`、持久偏移 `MICRO_OFFSET_RETRY`、视觉定位引导 `VISUAL_SERVO_PREGRASP`、`PLACE_AND_RELEASE`、长程子目标局部恢复以及硬件急停 `ABORT_SAFE`（`emergency_stop()`）。

---

## 系统架构

```mermaid
flowchart LR
    subgraph Sim["多环境仿真沙盒 (LIBERO / ManiSkill3 / SimplerEnv / Gym / ROS2)"]
        Env["RobotSpec 具身环境"]
        Perturb["4D 多相机 / 多臂 OOD 扰动引擎"]
        Env <--> Perturb
    end

    subgraph PolicySvc["解耦式策略注册中心 (LeRobot / SmolVLA / X-VLA / ACT / OpenVLA)"]
        VLA["多相机 VLA / 模仿学习策略"]
        Queue["Action Chunk 队列"]
        VLA --> Queue
    end

    subgraph Guard["VLA-Guard 快慢双系统核心"]
        Gate["PerceptionGate (Hold-in-Place + 自动曝光)"]
        Fast["快路径 Watchdog (运动学 + 残差 + 视觉进度)"]
        Slow["慢路径 VLM + 情景记忆 + PromptGuard"]
        FSM["全控制空间 Recovery FSM (SO(3) / Joint / Pre-Grasp / Place)"]
        Gate -->|"健康观测 / 故障告警"| Fast
        Fast -->|"WatchdogAlert + 历史"| Slow
        Slow -->|"校验后 VLMDiagnosis"| FSM
    end

    subgraph Ops["评测编排与多维可观测性"]
        Runner["插件化 Runner + run_manifest.json"]
        Report["Streamlit 5 页签对比看板 + HTML 报告"]
        Runner --> Report
    end

    Perturb -->|"多相机 RGB + 本体状态"| Gate
    Gate -->|"健康观测"| PolicySvc
    Gate -->|"安全保持动作"| Env
    Queue -->|"动作执行"| Env
    Env -->|"EE / qpos / 夹爪"| Fast
    FSM -->|"清空 Chunk + 指令重接地"| PolicySvc
    FSM -->|"预抓取 / 复位 / 硬件急停"| Env
    Env --> Ops
    Guard --> Ops
```

---

## 多环境 / 多模型 / 多 VLM 插件化架构

通过装饰器插件注册中心（`vla-guard list-plugins`）、统一的 `RobotSpec` 具身契约与 `run_manifest.json` 自描述元数据，无需修改核心代码即可通过 YAML/CLI 热插拔任意仿真器、策略与 VLM：

| 插件层级 | 内置后端（`vla-guard list-plugins`） | 扩展特性 |
| :--- | :--- | :--- |
| **仿真与真机环境（Env Registry）** | `libero`、`maniskill`、`simpler`、`gym`、`ros2`、`mock` | 多相机 `Observation.images`、`RobotSpec` 多控制空间、懒加载零强依赖、ROS2 `estop_topic` 急停互锁（`@register_env`） |
| **策略模型（Policy Registry）** | `smolvla`、`lerobot`（`act`/`diffusion`/`xvla`/`pi0`/`pi05`/`pi0fast`/`vqbet`/`tdmpc`）、`openvla`、`external_http`（`openpi`）、`remote`、`mock` | 自动读取 `config.json` 动态加载 LeRobot 全家桶、OpenVLA 4-bit/8-bit 量化、多相机与动态动作维度 HTTP RPC（`@register_policy`） |
| **慢路径 VLM（Guard Registry）** | `openai_compatible`、`dashscope`、`openai`、`vllm`、`ollama`、`local_hf`、`mock_vlm` | 云端流式 SSE + WebSocket Realtime（`*-realtime`）+ 离线本地 HF VLM（Qwen2.5-VL / SmolVLM2）、跨重试情景记忆、`PromptGuard` 100% 词汇保真（`@register_reasoner`） |

开箱即用的多环境配置模板：[`configs/recovery_fsm.yaml`](configs/recovery_fsm.yaml)、[`configs/libero_full40_ablation_v231.yaml`](configs/libero_full40_ablation_v231.yaml)、[`configs/libero_xvla_ablation.yaml`](configs/libero_xvla_ablation.yaml)、[`configs/aloha_act_ablation.yaml`](configs/aloha_act_ablation.yaml)、[`configs/maniskill_lerobot.yaml`](configs/maniskill_lerobot.yaml)、[`configs/simpler_openvla.yaml`](configs/simpler_openvla.yaml)、[`configs/gym_metaworld_template.yaml`](configs/gym_metaworld_template.yaml)、[`configs/ros2_real_robot.yaml`](configs/ros2_real_robot.yaml)。

---

## 快速开始

环境依赖：[uv](https://docs.astral.sh/uv/) 与 Python `3.10–3.12`：

### 1. 本地零显卡验证全链路与离线消融 Demo

```bash
git clone https://github.com/dmj2002/vla-guard.git
cd vla-guard
uv sync --extra dev --extra server

# 代码规范检查与单元/集成测试
uv run ruff check .
uv run pytest -v

# 运行四组离线消融 Demo 并导出本地汇总与静态 HTML 报告
uv run vla-guard demo \
  --episodes 12 \
  --record-gif outputs/demo_ablation/demo.gif \
  --html-out outputs/demo_ablation/report.html
```

### 2. Client-Server 进程解耦模式（双终端）

```bash
# 查看所有已注册的环境 / 策略 / VLM 插件
uv run vla-guard list-plugins

# 终端 1：启动独立策略推理服务（支持 mock | smolvla | lerobot | act | xvla | pi0 | openvla）
uv run vla-guard serve --policy mock --host 127.0.0.1 --port 8000

# 终端 2：运行仿真沙盒连接远程策略服务，并加载护栏 YAML 配置
uv run vla-guard eval \
  --config configs/bench_ood_suite.yaml \
  --guard-config configs/recovery_fsm.yaml \
  --policy-url http://127.0.0.1:8000 \
  --guard-mode full_vla_guard \
  --episodes 5
```

### 3. 交互式遥测与 VLM 诊断看板

```bash
uv sync --extra dev --extra server --extra dashboard

# 一键启动 Streamlit + Plotly 交互式看板（指标图表 + 回放 + VLM 2x2 诊断核验）
uv run vla-guard dashboard

# 从实测结果一键生成融合多阶段的 GitHub Pages 静态门户 (docs/index.html)
uv run vla-guard portfolio
```

### 4. Linux / WSL2 / AutoDL GPU 一键跑真实 `SmolVLA` + `LIBERO`

```bash
bash scripts/setup_gpu_linux.sh
bash scripts/run_phase1_libero.sh          # 跑干净 3D 基线
bash scripts/run_phase2_ood_libero.sh      # 跑 6 工况 4D OOD 压测矩阵（支持断点续跑）
bash scripts/run_phase3_recovery_libero.sh # 跑实时 VLM 闭环自恢复 4 组消融（10/10 任务）
bash scripts/run_phase4_multisuites.sh     # 跑跨 Suite（libero_goal + libero_object）多技能实测
bash scripts/run_phase5_full40_libero.sh   # 跑全量 40/40 标准 LIBERO Clean 基线（4 大 Suite 全覆盖）
bash scripts/run_full40_ablation_libero.sh # 跑全量 40 任务 × 4 模式 v1 消融（160 回合）
VLA_GUARD_FULL40_ABLATION_CFG=configs/libero_full40_ablation_v231.yaml \
  bash scripts/run_full40_ablation_libero.sh # 跑全量 40 任务 VLA-Guard v2.3.1 消融（75.0%）
```

`pyproject.toml` 已拆分为模块化可选依赖：`--extra policy-lerobot`、`--extra policy-openvla`、`--extra vlm-local`、`--extra sim-libero`、`--extra sim-gym`、`--extra sim-maniskill`、`--extra sim-simpler`、`--extra dashboard`。

如需接入真实 VLM API（Qwen-VL / Gemini / OpenAI / vLLM / Ollama），复制 `.env.example` 为 `.env` 并填写 `VLA_GUARD_VLM_*`；也支持 `--reasoner local_hf` 全离线本地部署。

---

## 核心工程设计权衡（Trade-offs）

| 设计决策 | 在具身机器人工程中的核心价值 |
| :--- | :--- |
| **快慢双路径架构** | 每帧（20Hz）调用 VLM 会破坏实时控制且成本过高；用 `<1ms` 运动学 Watchdog 做初筛，仅在异常时唤醒 VLM，将单回合平均 VLM 调用压至 1–2 次。 |
| **恢复时强制清空 Action Chunk 队列** | SmolVLA / ACT 一次预测未来 K 步动作块，若不清空残留队列与延迟缓冲，安全抬升后仍会被旧动作带偏甚至二次碰撞。 |
| **零特权信息设计** | `Watchdog`、`VLMReasoner`、`RecoveryFSM` 仅依赖视觉与本体状态，可平滑从 LIBERO 仿真迁移至 ROS2 真机。 |
| **C/S 策略服务解耦** | 分离 PyTorch 推理进程与 MuJoCo 仿真渲染进程，规避单卡低显存 OOM，并支持热插拔 SmolVLA / X-VLA / ACT / Diffusion Policy。 |
| **严格 $SO(3)$ 李群姿态重锚定** | 针对 Franka 夹爪朝下（`rx ≈ π`）时直接拿轴角相减导致 Yaw 轴发散（拧歪 55°）的问题，改为世界系旋转矩阵误差 `log(R_home @ R_curr^T)`，20 步内收敛至 **0.4° / 2.6 cm**。 |
| **按次计时的相对 Watchdog 超时时钟** | 每次恢复完成后同步重置滑动窗口与相对超时计时器，避免正常重抓中途被全局超时误打断。 |

---

## 项目进度路线图

- [x] **Phase 0**：工程骨架、Pydantic 契约、四维 OOD 扰动引擎、快慢双系统 Watchdog + VLM + Recovery FSM、单测与端到端测试、GitHub Actions CI、GitHub Pages 报告生成器。
- [x] **Phase 1**：解耦式 FastAPI `policy_server` + `RemotePolicyClient`、`SmolVLAPolicyAdapter`（`LeRobot`）、`LiberoSandboxEnv`（7-DoF 动作空间与 MuJoCo 外力注入钩子）、HUD 录制器及 Linux/AutoDL 一键部署脚本（`v0.1-mvp`）。
- [x] **Phase 2**：断点续跑 6 工况 4D OOD 压测矩阵（`vla-guard stress --resume`）、10 步 Chunk 批量服务端返回、被动式 Failure Taxonomy 分析器、真实 `LIBERO-Spatial + SmolVLA` 衰减基准（`100% -> 0%`）。
- [x] **Phase 3**：接入实时 `qwen3.8-omni-flash` 流式 VLM 诊断器、严格 $SO(3)$ 6-DoF 重锚定（`0.4°` 收敛）、相对超时时钟、真实 3D 4 组自恢复消融（`0% -> 33.3%`）及 2×2 诊断卡片。
- [x] **Phase 4**：纯 Python 遥测加载层（`loader.py`）、4 页签 Streamlit + Plotly 交互回放与 VLM 诊断看板（`vla-guard dashboard`）、跨 Suite 真实 3D 评测与统一版 GitHub Pages 展示门户（`vla-guard portfolio`）。
- [x] **Phase 5**：跑完 **全量 40/40 标准 LIBERO 基准**（4 大 Suite 总成功率 `33/40 = 82.5%`）、完成全量 40 任务 × 4 模式 v1 闭环自恢复消融（`0.0% -> 20.0%`）并发布 `v1.0.0`。
- [x] **Phase 6（多环境 / 多模型 / 多 VLM 插件化泛化）**：落地 Env / Policy / VLM 三大插件注册中心、`RobotSpec` + 多相机 RPC 协议、通用 `LeRobotPolicyAdapter` / `OpenVLAPolicyAdapter` / `ExternalHTTPPolicyAdapter`、`ManiSkill3` / `SimplerEnv` / `Gymnasium` / `ROS2` 环境适配器、全控制空间 `RecoveryFSM`、本地离线 `LocalHFVLMReasoner`、`run_manifest.json` 及 Streamlit 5 页签跨模型/跨环境对比看板。
- [x] **Phase 7（主动感知门控 + 空间闭环恢复 — `v2.1.0`）**：落地 `PerceptionGate`、Step-0 VLM 指令接地 + `PromptGuard` 词汇锁定、校准后 `ACTION_MISMATCH` 残差检测、跨重试情景记忆、针孔深度 `VISUAL_SERVO_PREGRASP`、非阻塞异步 VLM 与 EMA 动作平滑——将全量 40 任务恢复率提升至 **`65.0% (26/40)`**。
- [x] **Phase 8（快慢协同深度优化 — `v2.2.0`）**：新增 52 步多尺度三维包围盒禁锢检测、强容错 VLM JSON 归一化 + 2 次退避重试（**0/36 次回退**）、持物感知 `preserve_grasp` 闭爪局部脱困（**18/36 次触发**）与审慎安全中止降级——将全量 40 任务 LIBERO 恢复率推升至 **`72.5% (29/40)`**（恢复 Clean 上限 **93.5%**、中途 RSR **50.0%**，Exact McNemar $p = 3.73 \times 10^{-9}$ vs 无保护）。
- [x] **Phase 9（跨模型与跨环境泛化实证 — `v2.3.0`）**：新增视觉-运动学联合进度 Watchdog、`PLACE_AND_RELEASE` 引导放置与同位防重复升级、`PromptGuard` 动词语法护栏，并完成跨模型 **X-VLA（`ABS_EEF_POSE`，80.0%）** 与跨环境 **ALOHA 14-DoF 双臂 ACT（`JOINT_POS 50 Hz`，70.0%）** 真实 3D 泛化消融。
- [x] **Phase 10（零深度标定投影与指令保真突破 — `v2.3.1`）**：落地零深度标定 RGB 射线-桌面平面投影（**0.6–5.0 cm** 桌面精度）、100% 空间/数量词 `PromptGuard` 保真并默认禁用 OOD 子目标覆盖、平面 XY 盘沿重复升级（`0.11 m`）、物理持物首撞防误丢（`guard_first_attempt_drop`）、`CLOSED_EMPTY_STALL` 检测与原生 WebSocket Realtime VLM 客户端——全量 40 任务冲至历史新高 **`75.0% (30/40)`**（保留 **96.8%** Clean 上限、`libero_10` 与 `libero_object` 双 **80%**、**0.0%** 安全停机、**1.75** 次/局 VLM 调用，$p = 1.86 \times 10^{-9}$）。

---

## 开源协议

基于 [MIT License](LICENSE) 开源。
