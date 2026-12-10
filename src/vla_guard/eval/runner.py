"""Config-driven benchmark runner executing Clean, OOD, Naive-Retry, and Full VLA-Guard modes."""

from __future__ import annotations

import json
from collections import Counter, deque
from pathlib import Path

from vla_guard.eval.failure_analyzer import PassiveFailureAnalyzer
from vla_guard.eval.recorder import EpisodeGifRecorder
from vla_guard.guard.recovery_fsm import RecoveryConfig, RecoveryFSM
from vla_guard.guard.vlm_reasoner import BaseVLMReasoner, RuleBasedMockReasoner
from vla_guard.guard.watchdog import KinematicWatchdog, WatchdogConfig
from vla_guard.policy_server.base import BasePolicy, MockVLAPolicy
from vla_guard.sandbox.base import BaseSandboxEnv, MockManipulationEnv
from vla_guard.sandbox.perturbations import PerturbationPipeline
from vla_guard.schemas import (
    EpisodeSummary,
    FailureType,
    FSMState,
    ModeMetrics,
    PerturbationConfig,
    RecoveryPrimitive,
    VLMDiagnosis,
)


def aggregate_metrics(mode: str, episodes: list[EpisodeSummary]) -> ModeMetrics:
    """Aggregate per-episode summaries into headline metrics for ablation tables & reports."""
    n = max(1, len(episodes))
    successes = sum(1 for ep in episodes if ep.success)
    safe_aborts = sum(1 for ep in episodes if ep.aborted_safe)
    recovery_attempts = [ep for ep in episodes if ep.recoveries_attempted > 0]
    recovered = sum(1 for ep in recovery_attempts if ep.recovered_after_failure)
    taxonomy: Counter[str] = Counter()
    for ep in episodes:
        if ep.failure_types:
            for ft in ep.failure_types:
                taxonomy[ft.value] += 1
        elif ep.passive_failure_mode != FailureType.NONE:
            taxonomy[ep.passive_failure_mode.value] += 1

    return ModeMetrics(
        mode=mode,
        num_episodes=len(episodes),
        success_rate=round(successes / n, 4),
        safe_abort_rate=round(safe_aborts / n, 4),
        recovery_success_rate=(
            round(recovered / len(recovery_attempts), 4) if recovery_attempts else 0.0
        ),
        avg_steps=round(sum(ep.steps for ep in episodes) / n, 2),
        avg_watchdog_alerts=round(sum(ep.watchdog_alerts for ep in episodes) / n, 2),
        avg_vlm_calls=round(sum(ep.vlm_calls for ep in episodes) / n, 2),
        mean_policy_latency_ms=round(sum(ep.mean_policy_latency_ms for ep in episodes) / n, 3),
        failure_taxonomy=dict(taxonomy),
    )


class EvaluationRunner:
    """Runs reproducible single-episode and multi-mode ablation evaluations."""

    def __init__(
        self,
        env: BaseSandboxEnv | None = None,
        policy: BasePolicy | None = None,
        reasoner: BaseVLMReasoner | None = None,
        watchdog_config: WatchdogConfig | None = None,
        recovery_config: RecoveryConfig | None = None,
        max_steps: int = 120,
    ) -> None:
        self.env = env or MockManipulationEnv(max_steps=max_steps)
        self.policy: BasePolicy = policy or MockVLAPolicy()
        self.reasoner = reasoner or RuleBasedMockReasoner()
        self.watchdog_config = watchdog_config or WatchdogConfig()
        base_rec = recovery_config or RecoveryConfig()
        self.recovery_config = base_rec.model_copy(
            update={
                "action_dim": self.env.action_dim,
                "gripper_open_cmd": self.env.gripper_open_cmd,
                "retreat_action_scale": self.env.retreat_action_scale,
                "reanchor_p_gain": self.env.reanchor_p_gain,
            }
        )
        self.max_steps = max_steps

    def run_episode(
        self,
        episode_id: int,
        task: str,
        seed: int,
        perturbation_cfg: PerturbationConfig,
        guard_mode: str = "full_vla_guard",
        recorder: EpisodeGifRecorder | None = None,
    ) -> EpisodeSummary:
        perturber = PerturbationPipeline(perturbation_cfg, seed=seed)
        perturber.reset(seed=seed)

        watchdog = KinematicWatchdog(self.watchdog_config, max_steps=self.max_steps)
        watchdog.reset(max_steps=self.max_steps)

        passive = PassiveFailureAnalyzer(self.watchdog_config, max_steps=self.max_steps)
        passive.reset(max_steps=self.max_steps)

        fsm = RecoveryFSM(self.recovery_config)
        self.policy.reset()

        obs = self.env.reset(task=task, seed=seed)
        resolved_instruction = obs.instruction or task
        initial_prompt = perturber.perturb_prompt(resolved_instruction)
        raw_state = obs.metadata.get("state")
        home_ori = (
            (float(raw_state[3]), float(raw_state[4]), float(raw_state[5]))
            if isinstance(raw_state, list) and len(raw_state) >= 6
            else None
        )
        fsm.reset(instruction=initial_prompt, home_ee_pos=obs.ee_pos, home_ee_ori=home_ori)

        start_frame = obs.rgb_overview
        frame_ring: deque = deque(maxlen=8)
        frame_ring.append(obs.rgb_overview)

        policy_latencies: list[float] = []
        vlm_latencies: list[float] = []
        failure_types: list[FailureType] = []
        watchdog_alerts = 0
        vlm_calls = 0
        recoveries_attempted = 0
        had_failure_event = False
        success = False
        aborted_safe = False
        banner = "Nominal policy execution"

        for _ in range(self.max_steps):
            phys_event = perturber.maybe_inject_physical(self.env, obs)
            if phys_event is not None:
                banner = f"Injected: {phys_event}"
            perturbed_obs = perturber.perturb_observation(obs)
            frame_ring.append(perturbed_obs.rgb_overview)
            passive.observe(perturbed_obs)

            frame_status = fsm.state.value
            if guard_mode in ("naive_retry", "full_vla_guard") and fsm.state == FSMState.NORMAL:
                alert = watchdog.update(perturbed_obs)
                if alert is not None:
                    watchdog_alerts += 1
                    had_failure_event = True
                    frame_status = "ALERT"
                    banner = f"Alert: {alert.trigger.value}"
                    if guard_mode == "naive_retry":
                        diagnosis = VLMDiagnosis(
                            failure_detected=True,
                            failure_type=FailureType.GRASP_MISS,
                            root_cause="Watchdog alert triggered blind retreat-and-retry.",
                            recovery_primitive=RecoveryPrimitive.RETREAT_AND_RETRY,
                            refined_prompt=None,
                            confidence=1.0,
                            latency_ms=0.0,
                        )
                    else:
                        vlm_calls += 1
                        pre_frame = frame_ring[0] if frame_ring else start_frame
                        keyframes = [
                            ("1. Start", start_frame),
                            ("2. Pre-Alert", pre_frame),
                            ("3. Current Overview", perturbed_obs.rgb_overview),
                            ("4. Current Wrist", perturbed_obs.rgb_wrist),
                        ]
                        diagnosis = self.reasoner.diagnose(
                            instruction=fsm.active_instruction,
                            alert=alert,
                            keyframes=keyframes,
                            current_obs=perturbed_obs,
                        )
                        vlm_latencies.append(diagnosis.latency_ms)
                        banner = (
                            f"VLM: {diagnosis.failure_type.value} -> "
                            f"{diagnosis.recovery_primitive.value}"
                        )

                    if diagnosis.failure_type != FailureType.NONE:
                        failure_types.append(diagnosis.failure_type)

                    new_state = fsm.handle_diagnosis(diagnosis, perturbed_obs)
                    if new_state == FSMState.RECOVERING:
                        recoveries_attempted += 1
                        frame_status = "RECOVERING"
                        if fsm.consume_flush_flag():
                            self.policy.flush_chunks()
                            perturber.flush_latency_buffer()
                    elif new_state == FSMState.ABORTED_SAFE:
                        aborted_safe = True
                        if recorder is not None:
                            recorder.add_frame(
                                perturbed_obs.rgb_overview,
                                step=obs.step,
                                status="ABORTED_SAFE",
                                banner="Safe abort triggered",
                            )
                        break

            if recorder is not None:
                recorder.add_frame(
                    perturbed_obs.rgb_overview,
                    step=obs.step,
                    status=frame_status,
                    banner=banner,
                )

            if fsm.state == FSMState.RECOVERING:
                recovery_action = fsm.pop_recovery_action(perturbed_obs)
                assert recovery_action is not None
                action = recovery_action
                if fsm.state == FSMState.NORMAL:
                    self.policy.flush_chunks()
                    perturber.flush_latency_buffer()
                    watchdog.clear_history(current_step=obs.step)
                    banner = "Re-anchored -> resuming VLA"
            else:
                raw_action, lat_ms = self.policy.act(perturbed_obs, fsm.active_instruction)
                if lat_ms > 0.0:
                    policy_latencies.append(lat_ms)
                action = perturber.perturb_action(raw_action)

            obs, done, info = self.env.step(action)
            if bool(info.get("success", False)):
                success = True
            if done:
                if recorder is not None:
                    recorder.add_frame(
                        obs.rgb_overview,
                        step=obs.step,
                        status="SUCCESS" if success else "ALERT",
                        banner="Task completed!" if success else "Max steps reached (failed)",
                    )
                break

        mean_policy_ms = sum(policy_latencies) / len(policy_latencies) if policy_latencies else 0.0
        passive_mode = passive.classify(success=success, perturbation_events=perturber.events)
        return EpisodeSummary(
            episode_id=episode_id,
            task=resolved_instruction,
            mode=guard_mode,
            success=success,
            aborted_safe=aborted_safe,
            steps=obs.step,
            watchdog_alerts=watchdog_alerts,
            vlm_calls=vlm_calls,
            recoveries_attempted=recoveries_attempted,
            recovered_after_failure=bool(success and had_failure_event),
            failure_types=failure_types,
            passive_failure_mode=passive_mode,
            first_anomaly_step=passive.first_anomaly_step,
            perturbation_events=list(perturber.events),
            mean_policy_latency_ms=round(mean_policy_ms, 3),
            total_vlm_latency_ms=round(sum(vlm_latencies), 2),
        )

    def run_ablation_suite(
        self,
        tasks: list[str],
        ood_config: PerturbationConfig,
        num_episodes_per_mode: int = 12,
        seed: int = 42,
        output_dir: Path | None = None,
    ) -> list[ModeMetrics]:
        """Run the 4 standard ablation modes and optionally write JSONL telemetry."""
        clean_cfg = PerturbationConfig(enabled=False)
        schedule = [
            ("clean_baseline", clean_cfg, "disabled"),
            ("ood_no_guard", ood_config, "disabled"),
            ("naive_retry", ood_config, "naive_retry"),
            ("full_vla_guard", ood_config, "full_vla_guard"),
        ]

        results: list[ModeMetrics] = []
        all_episodes: list[EpisodeSummary] = []

        for mode_label, pert_cfg, guard_mode in schedule:
            mode_episodes: list[EpisodeSummary] = []
            for ep_idx in range(num_episodes_per_mode):
                task = tasks[ep_idx % len(tasks)]
                summary = self.run_episode(
                    episode_id=ep_idx,
                    task=task,
                    seed=seed + ep_idx,
                    perturbation_cfg=pert_cfg,
                    guard_mode=guard_mode,
                )
                summary.mode = mode_label
                mode_episodes.append(summary)
                all_episodes.append(summary)
            results.append(aggregate_metrics(mode_label, mode_episodes))

        if output_dir is not None:
            output_dir.mkdir(parents=True, exist_ok=True)
            with (output_dir / "episodes.jsonl").open("w", encoding="utf-8") as f:
                for ep in all_episodes:
                    f.write(ep.model_dump_json() + "\n")
            with (output_dir / "summary.json").open("w", encoding="utf-8") as f:
                json.dump([r.model_dump() for r in results], f, indent=2)

        return results
