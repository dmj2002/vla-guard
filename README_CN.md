# VLA-Guard

**面向具身视觉-语言-动作模型（VLA）的 OOD 压测沙盒与快慢双系统闭环自恢复框架**

[English](README.md) | [中文](README_CN.md)

[![CI](https://github.com/dmj2002/vla-guard/actions/workflows/ci.yml/badge.svg)](https://github.com/dmj2002/vla-guard/actions/workflows/ci.yml)
[![Python 3.10-3.12](https://img.shields.io/badge/python-3.10%20--%203.12-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![在线评测报告](https://img.shields.io/badge/docs-GitHub%20Pages-34d399.svg)](https://dmj2002.github.io/vla-guard/)

---

## 真实 3D 仿真实测展示（`SmolVLA` + `LIBERO-Spatial`）

通过本项目解耦式 Client-Server 策略服务，已在单卡笔记本 **NVIDIA RTX 2050（4 GB 显存）+ WSL2 Ubuntu 22.04** 上实测跑通真实 3D 机械臂闭环（`MUJOCO_GL=osmesa` + `bfloat16`）：

| 实测指标 | 结果（`lerobot/smolvla_libero` · `libero_spatial` Task 0–2） |
| :--- | :--- |
| **干净基线成功率** | **100.0%（3 / 3 全部完成）**（平均 **109.0 步**） |
| **实测峰值显存** | **925 MiB**（4 GB 入门消费卡轻松承载） |
| **双进程 C/S 单步延迟** | **~81–86 ms / 步**（稳态 HTTP 往返 + GPU 推理） |

<p align="center">
  <img src="assets/libero_smolvla_baseline.gif" alt="LIBERO SmolVLA 真实 3D 仿真" width="280" />
</p>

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

### 3. Linux / AutoDL 云端 GPU 一键跑真实 `SmolVLA` + `LIBERO`

```bash
bash scripts/setup_gpu_linux.sh
bash scripts/run_phase1_libero.sh
```

如需接入真实 VLM API（Qwen-VL / Gemini / OpenAI / 本地 vLLM），复制 `.env.example` 为 `.env` 并填写 `VLA_GUARD_VLM_*` 环境变量即可。

---

## 核心工程设计权衡（Trade-offs）

* **快慢双路径架构**：每帧（20Hz）调用 VLM 会破坏实时控制且成本过高；用 `<1ms` 运动学 Watchdog 做初筛，仅在异常时异步唤醒 VLM，将单回合平均 VLM 调用压至 1–2 次。
* **恢复时强制清空 Action Chunk 队列**：SmolVLA / ACT 一次预测未来 K 步动作块，若不清空残留队列与延迟缓冲，安全抬升后仍会被旧动作带偏甚至二次碰撞。
* **零特权信息设计**：`Watchdog`、`VLMReasoner`、`RecoveryFSM` 仅依赖视觉与本体状态，后续可平滑从 LIBERO 仿真迁移至 ROS2 真机。
* **C/S 策略服务解耦**：分离 PyTorch 推理进程与 MuJoCo 仿真渲染进程，规避单卡低显存 OOM，并支持热插拔 SmolVLA / ACT / Diffusion Policy。

---

## 项目进度路线图

- [x] **Phase 0**：工程骨架、Pydantic 契约、四维 OOD 扰动引擎、快慢双系统 Watchdog + VLM + Recovery FSM、单测与端到端测试、GitHub Actions CI、GitHub Pages 报告生成器。
- [x] **Phase 1**：解耦式 FastAPI `policy_server` + `RemotePolicyClient`、`SmolVLAPolicyAdapter`（`LeRobot`）、`LiberoSandboxEnv`（7-DoF 动作空间与 MuJoCo 外力注入钩子）、HUD 对比 GIF 录制器及 Linux/AutoDL 一键部署脚本（`v0.1-mvp`）。
- [ ] **Phase 2**：完成 LIBERO 全量四维 OOD 压测与失败模式分类统计（`v0.2-ood-benchmark`）。
- [ ] **Phase 3**：真实 VLM 闭环自恢复联调与“失败→诊断→自恢复”对比 GIF 录制（`v0.3-vla-guard`）。
- [ ] **Phase 4**：全量 4 组消融实验 + 跨策略（ACT / Diffusion Policy）对比 + Streamlit 交互回放看板。
- [ ] **Phase 5**：启用 GitHub Pages 在线展示页 + 发布 `v1.0.0` 完整求职作品集。

---

## 开源协议

基于 [MIT License](LICENSE) 开源。
