#!/usr/bin/env bash
# Full 40-task LIBERO ablation across all 4 standard benchmark suites (40 tasks x 4 modes = 160 eps)
# with per-episode incremental JSONL checkpointing & automatic resume.
#
# Usage:
#   bash scripts/run_full40_ablation_libero.sh                      # All 4 suites (160 episodes)
#   VLA_GUARD_SUITES=libero_spatial bash scripts/run_full40_ablation_libero.sh
#   VLA_GUARD_DTYPE=float16 bash scripts/run_full40_ablation_libero.sh
set -euo pipefail

export MUJOCO_GL="${MUJOCO_GL:-osmesa}"
HOST="${VLA_GUARD_HOST:-127.0.0.1}"
PORT="${VLA_GUARD_PORT:-8000}"
MODEL_ID="${VLA_GUARD_MODEL_ID:-lerobot/smolvla_libero}"
DTYPE="${VLA_GUARD_DTYPE:-bfloat16}"
REASONER="${VLA_GUARD_REASONER:-openai_compatible}"
CONFIG_PATH="${VLA_GUARD_FULL40_ABLATION_CFG:-configs/libero_full40_ablation.yaml}"
SUITES_FILTER="${VLA_GUARD_SUITES:-}"

VLA_BIN=".venv/bin/vla-guard"
if [ ! -x "${VLA_BIN}" ]; then
  echo "ERROR: ${VLA_BIN} not found. Activate or set up the WSL2 venv first." >&2
  exit 1
fi

echo "==> Starting decoupled SmolVLA Policy Server (${MODEL_ID}, dtype=${DTYPE}) on http://${HOST}:${PORT}"
"${VLA_BIN}" serve \
  --policy smolvla \
  --model-id "${MODEL_ID}" \
  --device cuda \
  --dtype "${DTYPE}" \
  --host "${HOST}" \
  --port "${PORT}" &
SERVER_PID=$!

cleanup() {
  echo "==> Shutting down policy server (PID=${SERVER_PID})"
  kill "${SERVER_PID}" 2>/dev/null || true
}
trap cleanup EXIT

echo "==> Waiting for policy server /health ..."
SERVER_OK=0
for _ in $(seq 1 120); do
  if curl -sf "http://${HOST}:${PORT}/health" >/dev/null; then
    echo "==> Policy server is healthy!"
    SERVER_OK=1
    break
  fi
  if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
    echo "ERROR: Policy server exited prematurely!" >&2
    exit 1
  fi
  sleep 2
done

if [ "${SERVER_OK}" -ne 1 ]; then
  echo "ERROR: Policy server failed to become healthy within timeout." >&2
  exit 1
fi

CMD=(
  "${VLA_BIN}" ablation-all
  --config "${CONFIG_PATH}"
  --backend libero
  --policy-url "http://${HOST}:${PORT}"
  --reasoner "${REASONER}"
  --resume
  --record-clips
)
if [ -n "${SUITES_FILTER}" ]; then
  CMD+=(--suites "${SUITES_FILTER}")
fi

echo "==> Running Full 40-Task LIBERO Ablation (suites=${SUITES_FILTER:-ALL}, reasoner=${REASONER})"
"${CMD[@]}"
echo "==> Full 40-Task LIBERO Ablation run finished!"
