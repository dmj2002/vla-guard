#!/usr/bin/env bash
# Phase 3 real 3D LIBERO + SmolVLA + live Qwen3.8-Omni-Flash closed-loop recovery ablation.
set -euo pipefail

export MUJOCO_GL="${MUJOCO_GL:-osmesa}"
HOST="${VLA_GUARD_HOST:-127.0.0.1}"
PORT="${VLA_GUARD_PORT:-8000}"
MODEL_ID="${VLA_GUARD_MODEL_ID:-lerobot/smolvla_libero}"
EPISODES="${VLA_GUARD_EPISODES:-10}"
REASONER="${VLA_GUARD_REASONER:-openai_compatible}"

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

echo "==> Running Phase 3 Real 3D Recovery Ablation (${EPISODES} eps/mode, reasoner=${REASONER})"
"${VLA_BIN}" stress \
  --config configs/libero_phase3_recovery.yaml \
  --backend libero \
  --policy-url "http://${HOST}:${PORT}" \
  --reasoner "${REASONER}" \
  --episodes "${EPISODES}" \
  --resume \
  --record-failures \
  --comparison-gif assets/libero_vla_guard_recovery.gif \
  --html-out docs/index.html

echo "==> Phase 3 recovery ablation complete!"
