#!/usr/bin/env bash
# One-click GPU environment bootstrap for Ubuntu / AutoDL (RTX 3090 / 4090 / A100).
set -euo pipefail

echo "==> [1/5] Checking NVIDIA GPU & system headless OpenGL libraries"
nvidia-smi || true
if command -v apt-get >/dev/null 2>&1; then
  sudo apt-get update -qq || apt-get update -qq
  sudo apt-get install -y -qq libegl1 libgl1 libosmesa6-dev libglfw3 ffmpeg git || \
    apt-get install -y -qq libegl1 libgl1 libosmesa6-dev libglfw3 ffmpeg git
fi

echo "==> [2/5] Installing uv (if missing)"
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

echo "==> [3/5] Syncing VLA-Guard Python 3.11 environment (server + sim + vla + dev)"
uv sync --python 3.11 --extra dev --extra server --extra sim --extra vla

echo "==> [4/5] Installing LIBERO benchmark into the managed venv"
mkdir -p third_party
if [ ! -d "third_party/LIBERO" ]; then
  git clone --depth 1 https://github.com/Lifelong-Robot-Learning/LIBERO.git third_party/LIBERO
fi
uv pip install --no-deps -e third_party/LIBERO
uv pip install robosuite bddl easydict cloudpickle gym

echo "==> [5/5] Verifying CUDA, MuJoCo EGL, LeRobot, and LIBERO imports"
export MUJOCO_GL=egl
uv run python -c "
import torch
print('CUDA available:', torch.cuda.is_available(), '| Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from libero.libero import benchmark
print('SmolVLAPolicy & LIBERO suites ready:', list(benchmark.get_benchmark_dict().keys())[:5])
"
echo "==> Setup complete! Run: bash scripts/run_phase1_libero.sh"
