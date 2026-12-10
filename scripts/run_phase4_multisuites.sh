#!/usr/bin/env bash
# Phase 4 cross-suite real 3D LIBERO showcase (libero_goal + libero_object) using one
# decoupled SmolVLA policy server (zero retraining across LIBERO suites).
set -euo pipefail

export MUJOCO_GL="${MUJOCO_GL:-osmesa}"
HOST="${VLA_GUARD_HOST:-127.0.0.1}"
PORT="${VLA_GUARD_PORT:-8000}"
MODEL_ID="${VLA_GUARD_MODEL_ID:-lerobot/smolvla_libero}"
CONFIG_PATH="${VLA_GUARD_MULTISUITE_CFG:-configs/libero_multisuites_showcase.yaml}"

VLA_BIN=".venv/bin/vla-guard"
PY_BIN=".venv/bin/python"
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

echo "==> Running Cross-Suite Real 3D Showcase (${CONFIG_PATH})"
"${PY_BIN}" - "${CONFIG_PATH}" "http://${HOST}:${PORT}" <<'PY'
import json
import sys
from pathlib import Path

import yaml

from vla_guard.eval.recorder import EpisodeGifRecorder, save_side_by_side_gif
from vla_guard.eval.runner import EvaluationRunner, aggregate_metrics
from vla_guard.policy_server.client import RemotePolicyClient
from vla_guard.sandbox.libero_wrapper import LiberoSandboxEnv
from vla_guard.schemas import EpisodeSummary, PerturbationConfig

cfg_path = Path(sys.argv[1])
policy_url = sys.argv[2]
raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

seed = int(raw.get("seed", 42))
max_steps = int(raw.get("max_steps", 260))
cam_res = int(raw.get("camera_resolution", 256))
output_dir = Path(raw.get("output_dir", "outputs/libero_multisuites_showcase"))
showcase_gif = Path(raw.get("showcase_gif", "assets/libero_multisuites_showcase.gif"))
clips_dir = output_dir / "clips"
clips_dir.mkdir(parents=True, exist_ok=True)

all_episodes: list[EpisodeSummary] = []
all_metrics = []
best_recorders: dict[str, EpisodeGifRecorder] = {}

# Include existing libero_spatial clean baseline episodes if available for 3-suite table.
spatial_eps_path = Path("outputs/libero_spatial_smolvla_clean/episodes.jsonl")
if spatial_eps_path.is_file():
    spatial_eps = []
    for line in spatial_eps_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        ep = EpisodeSummary.model_validate_json(line)
        ep.mode = "libero_spatial"
        spatial_eps.append(ep)
    if spatial_eps:
        all_episodes.extend(spatial_eps)
        all_metrics.append(aggregate_metrics("libero_spatial", spatial_eps))
        print(
            f"[libero_spatial] loaded {len(spatial_eps)} baseline eps "
            f"(SR={all_metrics[-1].success_rate * 100:.1f}%)",
            flush=True,
        )

client = RemotePolicyClient(base_url=policy_url)
try:
    for suite_spec in raw.get("suites", []):
        suite_name = str(suite_spec["name"])
        tasks = [str(t) for t in suite_spec["tasks"]]
        env = LiberoSandboxEnv(
            suite_name=suite_name,
            camera_resolution=cam_res,
            max_steps=max_steps,
        )
        runner = EvaluationRunner(env=env, policy=client, max_steps=max_steps)
        suite_eps: list[EpisodeSummary] = []
        chosen_rec: EpisodeGifRecorder | None = None
        chosen_succeeded = False
        try:
            for idx, task_id in enumerate(tasks):
                rec = EpisodeGifRecorder(label=f"{suite_name}", frame_size=240)
                ep = runner.run_episode(
                    episode_id=idx,
                    task=task_id,
                    seed=seed + idx,
                    perturbation_cfg=PerturbationConfig(enabled=False),
                    guard_mode="disabled",
                    recorder=rec,
                )
                ep.mode = suite_name
                suite_eps.append(ep)
                tag = "ok" if ep.success else "fail"
                clip_path = clips_dir / f"{suite_name}_{tag}_ep{idx}.gif"
                rec.save_gif(clip_path, fps=12, stride=2, colors=128)
                print(
                    f"  [{suite_name}] ep={idx} | {'OK' if ep.success else 'FAIL'} | "
                    f"steps={ep.steps} | lat={ep.mean_policy_latency_ms:.1f}ms | {ep.task}",
                    flush=True,
                )
                if chosen_rec is None or (ep.success and not chosen_succeeded):
                    chosen_rec = rec
                    chosen_succeeded = ep.success
        finally:
            env.close()

        all_episodes.extend(suite_eps)
        m = aggregate_metrics(suite_name, suite_eps)
        all_metrics.append(m)
        if chosen_rec is not None:
            best_recorders[suite_name] = chosen_rec
        print(
            f"==> Suite {suite_name}: SR={m.success_rate * 100:.1f}% "
            f"({sum(e.success for e in suite_eps)}/{len(suite_eps)}), avg_steps={m.avg_steps:.1f}",
            flush=True,
        )
finally:
    client.close()

with (output_dir / "episodes.jsonl").open("w", encoding="utf-8") as f:
    for ep in all_episodes:
        f.write(ep.model_dump_json() + "\n")
with (output_dir / "summary.json").open("w", encoding="utf-8") as f:
    json.dump([m.model_dump() for m in all_metrics], f, indent=2)

if "libero_goal" in best_recorders and "libero_object" in best_recorders:
    save_side_by_side_gif(
        best_recorders["libero_goal"],
        best_recorders["libero_object"],
        showcase_gif,
        fps=12,
        stride=2,
        colors=128,
    )
    print(f"==> Saved cross-suite showcase GIF -> {showcase_gif}", flush=True)
PY

echo "==> Phase 4 cross-suite showcase complete!"
