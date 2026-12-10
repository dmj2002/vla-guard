#!/usr/bin/env bash
# One-click GPU environment bootstrap for Ubuntu / WSL2 / AutoDL (RTX 2050 / 3090 / 4090 / A100).
set -euo pipefail

echo "==> [1/6] Checking NVIDIA GPU & system headless OpenGL libraries"
nvidia-smi || true
if command -v apt-get >/dev/null 2>&1; then
  SUDO=""
  [ "$(id -u)" -ne 0 ] && command -v sudo >/dev/null 2>&1 && SUDO="sudo"
  $SUDO apt-get update -qq
  $SUDO DEBIAN_FRONTEND=noninteractive apt-get install -y -qq \
    libegl1 libgl1 libosmesa6-dev libglfw3 libglew-dev patchelf ffmpeg git curl build-essential
fi

echo "==> [2/6] Installing uv (if missing)"
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$PATH"

echo "==> [3/6] Syncing VLA-Guard Python 3.11 environment (dev + server + sim)"
uv sync --python 3.11 --extra dev --extra server --extra sim

echo "==> [4/6] Installing PyTorch CUDA + LeRobot[smolvla]"
uv pip install "lerobot[smolvla]"

echo "==> [5/6] Installing LIBERO benchmark + robosuite==1.4.1 (pinned compatible MuJoCo 3.2.x)"
mkdir -p third_party
if [ ! -d "third_party/LIBERO" ]; then
  git clone --depth 1 https://github.com/Lifelong-Robot-Learning/LIBERO.git third_party/LIBERO
fi
uv pip install "robosuite==1.4.1" "mujoco>=3.2.0,<3.4.0" bddl easydict cloudpickle gym h5py scipy matplotlib termcolor future
SITE_PKGS="$(.venv/bin/python -c 'import site; print(site.getsitepackages()[0])')"
echo "$(pwd)/third_party/LIBERO" > "${SITE_PKGS}/libero_local.pth"

LIBERO_ROOT="$(pwd)/third_party/LIBERO/libero/libero"
mkdir -p "$HOME/.libero"
cat > "$HOME/.libero/config.yaml" <<EOF
benchmark_root: ${LIBERO_ROOT}
bddl_files: ${LIBERO_ROOT}/bddl_files
init_states: ${LIBERO_ROOT}/init_files
datasets: $(pwd)/datasets/libero
assets: ${LIBERO_ROOT}/assets
EOF

echo "==> [6/6] Verifying CUDA, SmolVLA import, and LIBERO OffScreenRenderEnv"
export MUJOCO_GL="${MUJOCO_GL:-osmesa}"
.venv/bin/python -c "
import torch, mujoco
print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| MuJoCo:', mujoco.__version__)
if torch.cuda.is_available():
    print('GPU:', torch.cuda.get_device_name(0))
from vla_guard.policy_server.smolvla_adapter import _import_smolvla_cls
print('SmolVLAPolicy ready:', _import_smolvla_cls())
from vla_guard.sandbox.libero_wrapper import LiberoSandboxEnv
env = LiberoSandboxEnv(suite_name='libero_spatial', camera_resolution=128, settle_steps=2)
obs = env.reset('0', seed=0)
print('LIBERO 3D render OK! task:', obs.instruction, '| overview:', obs.rgb_overview.shape)
env.close()
"
echo "==> Setup complete! Run: bash scripts/run_phase1_libero.sh"
