#!/usr/bin/env bash
# Phase 1 end-to-end decoupled Client-Server LIBERO + SmolVLA baseline runner.
# Uses MUJOCO_GL=osmesa by default so MuJoCo rendering leaves 100% of GPU VRAM for SmolVLA.
set -euo pipefail

export MUJOCO_GL="${MUJOCO_GL:-osmesa}"
HOST="${VLA_GUARD_HOST:-127.0.0.1}"
PORT="${VLA_GUARD_PORT:-8000}"
MODEL_ID="${VLA_GUARD_MODEL_ID:-lerobot/smolvla_libero}"
EPISODES="${VLA_GUARD_EPISODES:-3}"

VLA_BIN=".venv/bin/vla-guard"
if [ ! -x "${VLA_BIN}" ]; then
  echo "ERROR: ${VLA_BIN} not found. Run scripts/setup_gpu_linux.sh first." >&2
  exit 1
fi

echo "==> Starting decoupled SmolVLA Policy Server (${MODEL_ID}) on http://${HOST}:${PORT}"
"${VLA_BIN}" serve \
  --policy smolvla \
  --model-id "${MODEL_ID}" \
  --device cuda \
  --dtype bfloat16 \
  --host "${HOST}" \
  --port "${PORT}" &
SERVER_PID=$!

cleanup() {
  echo "==> Shutting down policy server (PID=${SERVER_PID})"
  kill "${SERVER_PID}" 2>/dev/null || true
}
trap cleanup EXIT

echo "==> Waiting for policy server /health ..."
for _ in $(seq 1 90); do
  if curl -sf "http://${HOST}:${PORT}/health" >/dev/null; then
    echo "==> Policy server is healthy!"
    break
  fi
  sleep 2
done

echo "==> Running LIBERO spatial clean baseline evaluation (${EPISODES} episodes)"
"${VLA_BIN}" eval \
  --config configs/libero_smolvla_clean.yaml \
  --backend libero \
  --policy-url "http://${HOST}:${PORT}" \
  --guard-mode disabled \
  --episodes "${EPISODES}" \
  --record-gif assets/libero_smolvla_baseline.gif \
  --html-out docs/index.html

echo "==> Done! Artifacts saved under outputs/libero_spatial_smolvla_clean/ and assets/libero_smolvla_baseline.gif"
