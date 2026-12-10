# VLA-Guard

**面向具身视觉-语言-动作模型（VLA）的 OOD 压测沙盒与快慢双系统闭环自恢复框架**

[English](README.md) | [中文](README_CN.md)

[![CI](https://github.com/dmj2002/vla-guard/actions/workflows/ci.yml/badge.svg)](https://github.com/dmj2002/vla-guard/actions/workflows/ci.yml)
[![Python 3.10-3.12](https://img.shields.io/badge/python-3.10%20--%203.12-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![在线评测报告](https://img.shields.io/badge/docs-GitHub%20Pages-34d399.svg)](https://dmj2002.github.io/vla-guard/)

---

## 真实 3D 仿真实测展示（`SmolVLA` + `LIBERO-Spatial`）

通过本项目解耦式 Client-Server 策略服务（服务端 10 步 Action Chunk 批量返回），已在单卡笔记本 **NVIDIA RTX 2050（4 GB 显存）+ WSL2 Ubuntu 22.04** 上实测跑通完整 4D OOD 压测矩阵（`MUJOCO_GL=osmesa` + `bfloat16`，**峰值显存仅 925 MiB**）：

### Phase 3 · 真实 3D 闭环自恢复消融（`SmolVLA` + 实时 `qwen3.8-omni-flash`）

在 `LIBERO-Spatial` 上模拟**瞬态镜头遮挡 + 通信冲击（第 0–55 步）+ 干扰从句指令**的 4 组对照实验（3 任务 × 4 模式 = 12 个真实 3D 回合）：

| 消融实验组 | 成功率 | 失败后恢复率 | 平均步数 | VLM 调用/回合 |
| :--- | ---: | ---: | ---: | ---: |
| **Exp 1 · `clean_baseline`**（无扰动基线） | **100.0% (3/3)** | — | 85.0 | 0.00 |
| **Exp 2 · `ood_no_guard`**（无监控恢复） | **0.0% (0/3)** | 0.0% | 253.3 | 0.00 |
| **Exp 3 · `naive_retry`**（仅 Watchdog 盲目 $SO(3)$ 复位，无 VLM） | **0.0% (0/3)** | 0.0% | 260.0 | 0.00 |
| **Exp 4 · `full_vla_guard`**（Watchdog + `qwen3.8-omni-flash` + $SO(3)$ 6-DoF 复位） | **33.3% (1/3)** | **33.3%** | 242.0 | **1.33** |

<p align="center">
  <img src="assets/libero_vla_guard_recovery.gif" alt="OOD 无保护失败 vs VLA-Guard 实时闭环自恢复 真实 3D 对比" width="540" />
</p>
<p align="center"><em>左：OOD 无保护在瞬态遮挡与冲击后永久陷入失败（0%） · 右：VLA-Guard 触发 Qwen3.8-Omni-Flash 诊断 + SO(3) 6-DoF 复位并于第 206 步成功完成任务。</em></p>

<details>
<summary><strong>展开查看实时 Qwen3.8-Omni-Flash 的 2×2 关键帧诊断图与原始 JSON 输出</strong></summary>

<p align="center">
  <img src="assets/vlm_diagnosis_grid.jpg" alt="发送给 Qwen3.8-Omni-Flash 的 2x2 关键帧诊断图" width="380" />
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

### Phase 4 · 跨 LIBERO Suite 多技能真实 3D 泛化（同一解耦服务、零重训）

复用同一套 `lerobot/smolvla_libero` 解耦策略服务（`925 MiB` 显存、`bfloat16`），在空间关系、铰接/目标操作与多样物体抓取三大 Suite 上实测：

| LIBERO 任务集 | 代表技能 | 成功率 | 平均步数 |
| :--- | :--- | ---: | ---: |
| **`libero_spatial`** | 空间关系识别与黑碗抓放 | **100.0% (3/3)** | 109.0 |
| **`libero_goal`** | 拉开中层抽屉 · 红酒瓶放柜顶 · 打开炉灶开关 | **100.0% (3/3)** | 105.0 |
| **`libero_object`** | 字母汤罐头 · 番茄酱 · 牛奶盒抓取入篮 | **66.7% (2/3)** | 174.3 |

<p align="center">
  <img src="assets/libero_multisuites_showcase.gif" alt="跨 Suite 真实 3D 对比：拉开抽屉 vs 番茄酱入篮" width="540" />
</p>
<p align="center"><em>左：<code>libero_goal</code> 铰接拉开中层抽屉（150 步成功） · 右：<code>libero_object</code> 抓取番茄酱放入篮中（137 步成功），均由同一解耦 SmolVLA 服务驱动。</em></p>

### Phase 2 · 真实 6 工况 4D OOD 压测基准（`lerobot/smolvla_libero`，18 个真实 3D 回合）

| 压测工况 | 成功率 | 相比 Clean 衰减 | 平均步数 | 主要失败模式 |
| :--- | ---: | ---: | ---: | :--- |
| **`clean`**（无扰动基线） | **100.0% (3/3)** | — | 83.3 | `NONE`（Watchdog 0% 误报） |
| **`ood_prompt`**（干扰从句指令改写） | **66.7% (2/3)** | -33.3 pp | 129.7 | `INCOMPLETE_TIMEOUT` (1) |
| **`ood_visual`**（变暗/模糊/随机遮挡） | **33.3% (1/3)** | -66.7 pp | 155.0 | `COLLISION_STUCK` (2) |
| **`ood_control`**（4 步控制延迟 + 噪声） | **0.0% (0/3)** | **-100.0 pp** | 200.0 | `COLLISION_STUCK` (3) |
| **`ood_physical`**（目标黑碗位移 + 打滑） | **0.0% (0/3)** | **-100.0 pp** | 200.0 | `SLIP_DROP` (3) |
| **`ood_combined`**（四维扰动同时叠加） | **0.0% (0/3)** | **-100.0 pp** | 200.0 | `SLIP_DROP` (3) |

**真实失败模式统计（共 12 个失败回合）：** `SLIP_DROP` **50.0%** (6) · `COLLISION_STUCK` **41.7%** (5) · `INCOMPLETE_TIMEOUT` **8.3%** (1)。

<p align="center">
  <img src="assets/libero_ood_failure.gif" alt="LIBERO 干净成功 vs 物理扰动失败 真实 3D 对比" width="540" />
</p>
<p align="center"><em>左：无扰动基线 78 步顺利完成 · 右：抓取中途遭遇目标碗位移 + 打滑后原始 SmolVLA 崩溃（本机 RTX 2050 实录）。</em></p>

---

## 项目背景与动机

当前主流开源 VLA 模型（如 **SmolVLA**、**OpenVLA**、**π0**）在标准干净测试集上表现亮眼，但一旦面临真实环境中的**分布外（OOD）扰动**——光照变化、镜头遮挡、控制延迟、物体被外力碰偏、夹爪打滑或口语化指令——策略极易陷入**原地停滞、高频震荡或反复空抓**。

受 **REFLECT (CoRL 2023)**、**AHA (ICLR 2025)** 与 **FailSafe (2025/2026)** 启发，**VLA-Guard** 将可配置压测沙盒与**“快慢双系统”闭环自恢复架构**结合：

1. **四维 OOD 扰动压测引擎**：统一注入 **视觉偏移**、**控制延迟与噪声**、**物理外力推撞/打滑** 与 **指令改写**。
2. **20Hz 零开销运动学 Watchdog（快路径）**：仅依赖本体状态（末端位姿 + 夹爪宽度，零仿真特权信息），实时检测 `STAGNATION`（停滞）、`OSCILLATION`（震荡）、`GRIPPER_SLIP`（掉落/抓空）与 `TIMEOUT`。
3. **事件触发式 VLM 故障诊断器（慢路径）**：仅在 Watchdog 告警时触发；自动拼接带标注的 2×2 关键帧（初始帧 / 异常前帧 / 当前主视角 / 腕部视角），输出严格符合 Pydantic Schema 的结构化 JSON 归因。
4. **闭环自恢复状态机（Recovery FSM）**：执行安全 `+Z` 抬升回退、**清空过时的 VLA Action Chunk 队列**、重写模糊子指令（`RE_PROMPT`），并在物体掉落桌面等不可恢复场景触发 `ABORT_SAFE` 安全停机。

---

## 快速开始

环境依赖：[uv](https://docs.astral.sh/uv/) 与 Python `3.10–3.12`：

### 1. 本地零显卡验证全链路与对比 GIF

```bash
git clone https://github.com/dmj2002/vla-guard.git
cd vla-guard
uv sync --extra dev --extra server

# 代码规范检查与单元/集成测试
uv run ruff check .
uv run pytest -v

# 运行四组消融 Demo、生成对比动图与 GitHub Pages 静态评测页
uv run vla-guard demo --episodes 12 --record-gif assets/vla_guard_demo.gif --html-out docs/index.html
```

![VLA-Guard 对比演示](assets/vla_guard_demo.gif)

### 2. Client-Server 进程解耦模式（双终端）

```bash
# 终端 1：启动独立策略推理服务（GPU 环境可切换 --policy smolvla）
uv run vla-guard serve --policy mock --host 127.0.0.1 --port 8000

# 终端 2：运行仿真沙盒连接远程策略服务
uv run vla-guard eval \
  --config configs/bench_ood_suite.yaml \
  --policy-url http://127.0.0.1:8000 \
  --guard-mode full_vla_guard \
  --episodes 5
```

### 3. 交互式遥测与 VLM 诊断看板

```bash
uv sync --extra dev --extra server --extra dashboard

# 一键启动 Streamlit + Plotly 交互式看板（指标图表 + GIF 回放 + VLM 2x2 诊断核验）
uv run vla-guard dashboard

# 从实测结果一键生成融合多阶段的 GitHub Pages 静态门户 (docs/index.html)
uv run vla-guard portfolio
```

### 4. Linux / WSL2 / AutoDL GPU 一键跑真实 `SmolVLA` + `LIBERO`

```bash
bash scripts/setup_gpu_linux.sh
bash scripts/run_phase1_libero.sh          # 跑干净 3D 基线
bash scripts/run_phase2_ood_libero.sh      # 跑 6 工况 4D OOD 压测矩阵（支持断点续跑）
bash scripts/run_phase3_recovery_libero.sh # 跑实时 VLM 闭环自恢复 4 组消融
bash scripts/run_phase4_multisuites.sh     # 跑跨 Suite（libero_goal + libero_object）多技能实测
```

如需接入真实 VLM API（Qwen-VL / Gemini / OpenAI / 本地 vLLM），复制 `.env.example` 为 `.env` 并填写 `VLA_GUARD_VLM_*` 环境变量即可。

---

## 核心工程设计权衡（Trade-offs）

* **快慢双路径架构**：每帧（20Hz）调用 VLM 会破坏实时控制且成本过高；用 `<1ms` 运动学 Watchdog 做初筛，仅在异常时异步唤醒 VLM，将单回合平均 VLM 调用压至 1–2 次。
* **恢复时强制清空 Action Chunk 队列**：SmolVLA / ACT 一次预测未来 K 步动作块，若不清空残留队列与延迟缓冲，安全抬升后仍会被旧动作带偏甚至二次碰撞。
* **零特权信息设计**：`Watchdog`、`VLMReasoner`、`RecoveryFSM` 仅依赖视觉与本体状态，后续可平滑从 LIBERO 仿真迁移至 ROS2 真机。
* **C/S 策略服务解耦**：分离 PyTorch 推理进程与 MuJoCo 仿真渲染进程，规避单卡低显存 OOM，并支持热插拔 SmolVLA / ACT / Diffusion Policy。
* **严格 $SO(3)$ 李群姿态重锚定**：针对 Franka 夹爪朝下（`rx ≈ π`）时直接拿轴角相减会导致 Yaw 轴正反馈发散（拧歪 55°）的问题，改为世界系旋转矩阵误差 `log(R_home @ R_curr^T)`，20 步内将 6-DoF 复位精度收敛至 **0.4° / 2.6 cm**。
* **按次计时的相对 Watchdog 超时时钟**：每次恢复完成后同步重置滑动窗口与相对超时计时器，避免正常重抓中途被全局超时误打断。

---

## 项目进度路线图

- [x] **Phase 0**：工程骨架、Pydantic 契约、四维 OOD 扰动引擎、快慢双系统 Watchdog + VLM + Recovery FSM、单测与端到端测试、GitHub Actions CI、GitHub Pages 报告生成器。
- [x] **Phase 1**：解耦式 FastAPI `policy_server` + `RemotePolicyClient`、`SmolVLAPolicyAdapter`（`LeRobot`）、`LiberoSandboxEnv`（7-DoF 动作空间与 MuJoCo 外力注入钩子）、HUD 对比 GIF 录制器及 Linux/AutoDL 一键部署脚本（`v0.1-mvp`）。
- [x] **Phase 2**：断点续跑 6 工况 4D OOD 压测矩阵（`vla-guard stress --resume`）、10 步 Chunk 批量服务端返回、被动式 Failure Taxonomy 分析器、真实 `LIBERO-Spatial + SmolVLA` 衰减基准（`100% -> 0%`）及双屏 3D 失败对比动图（`v0.2-ood-benchmark`）。
- [x] **Phase 3**：接入实时 `qwen3.8-omni-flash` 流式 VLM 诊断器、严格 $SO(3)$ 6-DoF 重锚定（`0.4°` 收敛）、相对超时时钟、真实 3D 4 组自恢复消融（`0% -> 33.3%`）、2×2 诊断卡片与双屏恢复对比动图（`v0.3-vla-guard`）。
- [x] **Phase 4**：纯 Python 遥测加载层（`loader.py`）、4 页签 Streamlit + Plotly 交互回放与 VLM 诊断看板（`vla-guard dashboard`）、跨 Suite 真实 3D 评测（`libero_spatial` 100% / `libero_goal` 100% / `libero_object` 66.7%）与跨技能动图、融合多阶段结果的统一版 GitHub Pages 展示门户（`vla-guard portfolio`，`v0.4-dashboard-multisuites`）。
- [ ] **Phase 5**：最终文档润色、发布 `v1.0.0` 完整求职作品集，并输出具身智能简历 STAR 描述与面试高频深挖题库。

---

## 开源协议

基于 [MIT License](LICENSE) 开源。
