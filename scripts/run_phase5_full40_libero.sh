#!/usr/bin/env bash
# Phase 5 full 40/40 standard LIBERO benchmark across all 4 suites
# (libero_spatial 10 + libero_object 10 + libero_goal 10 + libero_10 10)
# with incremental per-episode JSONL checkpointing & automatic resume.
set -euo pipefail

export MUJOCO_GL="${MUJOCO_GL:-osmesa}"
HOST="${VLA_GUARD_HOST:-127.0.0.1}"
PORT="${VLA_GUARD_PORT:-8000}"
MODEL_ID="${VLA_GUARD_MODEL_ID:-lerobot/smolvla_libero}"
CONFIG_PATH="${VLA_GUARD_FULL40_CFG:-configs/libero_full40_benchmark.yaml}"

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

echo "==> Running Full 40/40 LIBERO Benchmark (${CONFIG_PATH}, resumable)"
"${PY_BIN}" - "${CONFIG_PATH}" "http://${HOST}:${PORT}" <<'PY'
import json
import sys
import time
from pathlib import Path

import yaml

from vla_guard.eval.recorder import EpisodeGifRecorder
from vla_guard.eval.runner import EvaluationRunner, aggregate_metrics
from vla_guard.policy_server.client import RemotePolicyClient
from vla_guard.sandbox.libero_wrapper import LiberoSandboxEnv
from vla_guard.schemas import EpisodeSummary, PerturbationConfig

cfg_path = Path(sys.argv[1])
policy_url = sys.argv[2]
raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

seed = int(raw.get("seed", 42))
cam_res = int(raw.get("camera_resolution", 256))
output_dir = Path(raw.get("output_dir", "outputs/libero_full40_benchmark"))
long_gif_out = Path(raw.get("long_horizon_gif", "assets/libero_long_showcase.gif"))
clips_dir = output_dir / "clips"
clips_dir.mkdir(parents=True, exist_ok=True)
jsonl_path = output_dir / "episodes.jsonl"

completed: dict[tuple[str, int], EpisodeSummary] = {}
if jsonl_path.is_file():
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        ep = EpisodeSummary.model_validate_json(line)
        completed[(ep.mode, ep.episode_id)] = ep
    print(f"==> Resuming full-40 benchmark: {len(completed)}/40 tasks already cached", flush=True)

t_start = time.perf_counter()
client = RemotePolicyClient(base_url=policy_url)
saved_long_gif = long_gif_out.is_file()

try:
    with jsonl_path.open("a", encoding="utf-8") as log_f:
        for suite_spec in raw.get("suites", []):
            suite_name = str(suite_spec["name"])
            max_steps = int(suite_spec.get("max_steps", 280))
            tasks = [str(t) for t in suite_spec["tasks"]]

            env = LiberoSandboxEnv(
                suite_name=suite_name,
                camera_resolution=cam_res,
                max_steps=max_steps,
            )
            runner = EvaluationRunner(env=env, policy=client, max_steps=max_steps)
            try:
                for idx, task_id in enumerate(tasks):
                    key = (suite_name, idx)
                    if key in completed:
                        ep_cached = completed[key]
                        print(
                            f"  [{suite_name}] task={task_id} | CACHED "
                            f"({'OK' if ep_cached.success else 'FAIL'}, {ep_cached.steps} steps)",
                            flush=True,
                        )
                        continue

                    record_this = suite_name == "libero_10" and not saved_long_gif
                    rec = (
                        EpisodeGifRecorder(label=f"libero_10:t{task_id}", frame_size=240)
                        if record_this
                        else None
                    )
                    t_ep = time.perf_counter()
                    ep = runner.run_episode(
                        episode_id=idx,
                        task=task_id,
                        seed=seed + idx,
                        perturbation_cfg=PerturbationConfig(enabled=False),
                        guard_mode="disabled",
                        recorder=rec,
                    )
                    ep.mode = suite_name
                    completed[key] = ep
                    log_f.write(ep.model_dump_json() + "\n")
                    log_f.flush()
                    elapsed = time.perf_counter() - t_ep
                    print(
                        f"  [{suite_name}] task={task_id} | {'OK' if ep.success else 'FAIL'} | "
                        f"steps={ep.steps} | {elapsed:.1f}s | {ep.task}",
                        flush=True,
                    )

                    if rec is not None and ep.success and not saved_long_gif:
                        rec.save_gif(long_gif_out, fps=12, stride=3, colors=128)
                        rec.save_gif(
                            clips_dir / f"libero_10_ok_ep{idx}.gif",
                            fps=12,
                            stride=3,
                            colors=128,
                        )
                        saved_long_gif = True
                        print(f"  ==> Saved LIBERO-10 long-horizon GIF -> {long_gif_out}", flush=True)
            finally:
                env.close()

            suite_eps = [
                completed[(suite_name, i)]
                for i in range(len(tasks))
                if (suite_name, i) in completed
            ]
            m = aggregate_metrics(suite_name, suite_eps)
            print(
                f"==> Suite {suite_name}: {sum(e.success for e in suite_eps)}/{len(suite_eps)} "
                f"({m.success_rate * 100:.1f}%), avg_steps={m.avg_steps:.1f}",
                flush=True,
            )
finally:
    client.close()

metrics = []
total_ok = 0
total_n = 0
for suite_spec in raw.get("suites", []):
    suite_name = str(suite_spec["name"])
    n_tasks = len(suite_spec["tasks"])
    suite_eps = [
        completed[(suite_name, i)] for i in range(n_tasks) if (suite_name, i) in completed
    ]
    if suite_eps:
        metrics.append(aggregate_metrics(suite_name, suite_eps))
        total_ok += sum(e.success for e in suite_eps)
        total_n += len(suite_eps)

with (output_dir / "summary.json").open("w", encoding="utf-8") as f:
    json.dump([m.model_dump() for m in metrics], f, indent=2)

total_min = (time.perf_counter() - t_start) / 60.0
overall_sr = (total_ok / total_n * 100.0) if total_n else 0.0
print(
    f"==> FULL 40-TASK BENCHMARK DONE in {total_min:.1f} min: "
    f"{total_ok}/{total_n} ({overall_sr:.1f}%)",
    flush=True,
)
PY
