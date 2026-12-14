"""Config-driven benchmark runner executing Clean, OOD, Naive-Retry, and Full VLA-Guard modes."""

from __future__ import annotations

import inspect
import json
from collections import Counter, deque
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

from vla_guard.eval.failure_analyzer import PassiveFailureAnalyzer
from vla_guard.eval.recorder import EpisodeGifRecorder
from vla_guard.guard.perception_gate import PerceptionGate, PerceptionGateConfig
from vla_guard.guard.prompt_guard import (
    needs_instruction_grounding,
    sanitize_noisy_instruction,
)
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
    RecoveryAttemptRecord,
    RecoveryPrimitive,
    RunManifest,
    VLMDiagnosis,
    WatchdogAlert,
    WatchdogTrigger,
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
        perception_config: PerceptionGateConfig | None = None,
        enable_pre_prompt_sanitizer: bool = False,
        enable_vlm_instruction_grounding: bool = True,
        async_vlm_diagnosis: bool = False,
        action_ema_alpha: float = 1.0,
        max_steps: int = 120,
    ) -> None:
        self.env = env or MockManipulationEnv(max_steps=max_steps)
        self.policy: BasePolicy = policy or MockVLAPolicy()
        self.reasoner = reasoner or RuleBasedMockReasoner()
        spec = self.env.robot_spec
        base_wd = watchdog_config or WatchdogConfig()
        if "control_hz" not in base_wd.model_fields_set:
            base_wd = base_wd.model_copy(update={"control_hz": spec.control_hz})
        self.watchdog_config = base_wd
        self.recovery_config = RecoveryConfig.from_robot_spec(spec, base=recovery_config)
        self.perception_config = perception_config or PerceptionGateConfig()
        self.enable_pre_prompt_sanitizer = enable_pre_prompt_sanitizer
        self.enable_vlm_instruction_grounding = enable_vlm_instruction_grounding
        self.async_vlm_diagnosis = async_vlm_diagnosis
        self.action_ema_alpha = float(min(1.0, max(0.05, action_ema_alpha)))
        self.max_steps = max_steps

    def build_manifest(
        self,
        experiment_name: str,
        extra: dict[str, Any] | None = None,
    ) -> RunManifest:
        """Create a self-describing RunManifest reflecting env, policy, and VLM metadata."""
        spec = self.env.robot_spec
        env_backend = str(getattr(self.env, "backend_name", "unknown"))
        suite = str(getattr(self.env, "suite_name", ""))
        policy_type = str(getattr(self.policy, "policy_type", type(self.policy).__name__))
        model_id = str(
            getattr(self.policy, "model_id", "")
            or getattr(self.policy, "model_name", "")
            or policy_type
        )
        vlm_provider = type(self.reasoner).__name__
        vlm_model = str(getattr(self.reasoner, "model_name", vlm_provider))
        return RunManifest(
            experiment_name=experiment_name,
            env_backend=env_backend,
            suite=suite,
            policy_type=policy_type,
            model_id=model_id,
            vlm_provider=vlm_provider,
            vlm_model=vlm_model,
            control_mode=spec.control_mode.value,
            action_dim=spec.action_dim,
            arm_count=spec.arm_count,
            is_simulated_3d=env_backend not in ("", "mock"),
            extra=dict(extra or {}),
        )

    def run_episode(
        self,
        episode_id: int,
        task: str,
        seed: int,
        perturbation_cfg: PerturbationConfig,
        guard_mode: str = "full_vla_guard",
        recorder: EpisodeGifRecorder | None = None,
    ) -> EpisodeSummary:
        perturber = PerturbationPipeline(
            perturbation_cfg,
            seed=seed,
            robot_spec=self.env.robot_spec,
        )
        perturber.reset(seed=seed)

        watchdog = KinematicWatchdog(self.watchdog_config, max_steps=self.max_steps)
        watchdog.reset(max_steps=self.max_steps)

        passive = PassiveFailureAnalyzer(self.watchdog_config, max_steps=self.max_steps)
        passive.reset(max_steps=self.max_steps)

        fsm = RecoveryFSM(self.recovery_config)
        perception_gate = PerceptionGate(
            config=self.perception_config,
            robot_spec=self.env.robot_spec,
        )
        perception_gate.reset()
        self.policy.reset()

        obs = self.env.reset(task=task, seed=seed)
        resolved_instruction = obs.instruction or task
        initial_prompt = perturber.perturb_prompt(resolved_instruction)
        vlm_latencies: list[float] = []
        vlm_calls = 0
        grounding_calls = 0
        mid_episode_vlm_calls = 0
        had_failure_event = False
        if guard_mode == "full_vla_guard":
            if self.enable_pre_prompt_sanitizer:
                sanitized, was_noisy = sanitize_noisy_instruction(initial_prompt)
                if was_noisy:
                    initial_prompt = sanitized
            elif self.enable_vlm_instruction_grounding and needs_instruction_grounding(
                initial_prompt
            ):
                grounded, g_lat_ms = self.reasoner.ground_instruction(initial_prompt)
                vlm_calls += 1
                grounding_calls += 1
                if g_lat_ms > 0.0:
                    vlm_latencies.append(g_lat_ms)
                if grounded and grounded.lower() != initial_prompt.lower():
                    initial_prompt = grounded
                    had_failure_event = True
        home_ori = obs.ee_ori
        if home_ori is None:
            raw_state = obs.metadata.get("state")
            if isinstance(raw_state, list) and len(raw_state) >= 6:
                home_ori = (
                    float(raw_state[3]),
                    float(raw_state[4]),
                    float(raw_state[5]),
                )
        fsm.reset(
            instruction=initial_prompt,
            home_ee_pos=obs.ee_pos,
            home_ee_ori=home_ori,
            home_qpos=obs.qpos,
        )

        start_frame = obs.rgb_overview
        if start_frame is None:
            init_cams = obs.all_images()
            start_frame = next(iter(init_cams.values()), None)
        start_frame_clean = False
        frame_ring: deque = deque(maxlen=8)
        frame_ring.append(start_frame)

        policy_latencies: list[float] = []
        failure_types: list[FailureType] = []
        attempt_history: list[RecoveryAttemptRecord] = []
        last_policy_action: list[float] | None = None
        smoothed_action: list[float] | None = None
        gripper_idxs = self.env.robot_spec.resolved_gripper_indices()
        watchdog_alerts = 0
        recoveries_attempted = 0
        success = False
        aborted_safe = False
        banner = "Nominal policy execution"

        vlm_executor: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=1) if self.async_vlm_diagnosis else None
        )
        pending_diag_future: Future[VLMDiagnosis] | None = None
        pending_diag_alert: WatchdogAlert | None = None

        def _apply_diagnosis(
            diagnosis: VLMDiagnosis,
            alert_ref: WatchdogAlert,
            obs_ref: Any,
        ) -> tuple[str, bool]:
            nonlocal recoveries_attempted, aborted_safe, last_policy_action
            nonlocal smoothed_action, banner
            if diagnosis.latency_ms > 0.0:
                vlm_latencies.append(diagnosis.latency_ms)
            banner = f"VLM: {diagnosis.failure_type.value} -> {diagnosis.recovery_primitive.value}"
            if diagnosis.failure_type != FailureType.NONE:
                failure_types.append(diagnosis.failure_type)

            new_state = fsm.handle_diagnosis(diagnosis, obs_ref)
            if new_state == FSMState.RECOVERING:
                recoveries_attempted += 1
                attempt_history.append(
                    RecoveryAttemptRecord(
                        attempt=recoveries_attempted,
                        step=obs_ref.step,
                        trigger=alert_ref.trigger.value,
                        ee_pos=obs_ref.ee_pos,
                        primitive=diagnosis.recovery_primitive.value,
                        prompt_used=fsm.active_instruction,
                        spatial_offset_xyz=diagnosis.spatial_offset_xyz,
                        root_cause=diagnosis.root_cause,
                    )
                )
                last_policy_action = None
                smoothed_action = None
                if fsm.consume_flush_flag():
                    self.policy.flush_chunks()
                    perturber.flush_latency_buffer()
                return "RECOVERING", False
            if new_state == FSMState.ABORTED_SAFE:
                aborted_safe = True
                estop = getattr(self.env, "emergency_stop", None)
                if callable(estop):
                    estop()
                if recorder is not None:
                    recorder.add_frame(
                        obs_ref.rgb_overview,
                        step=obs_ref.step,
                        status="ABORTED_SAFE",
                        banner="Safe abort triggered",
                    )
                return "ABORTED_SAFE", True
            return fsm.state.value, False

        try:
            for _ in range(self.max_steps):
                phys_event = perturber.maybe_inject_physical(self.env, obs)
                if phys_event is not None:
                    banner = f"Injected: {phys_event}"
                perturbed_obs = perturber.perturb_observation(obs)
                passive.observe(perturbed_obs)

                # Poll non-blocking async VLM diagnosis future if in-flight (keeps real-time loop)
                if pending_diag_future is not None:
                    if not pending_diag_future.done():
                        hold_action = perception_gate.build_hold_action(obs)
                        if recorder is not None:
                            recorder.add_frame(
                                perturbed_obs.rgb_overview,
                                step=obs.step,
                                status="DIAGNOSING",
                                banner="Async VLM diagnosing (HOLD_IN_PLACE)",
                            )
                        obs, done, info = self.env.step(hold_action)
                        last_policy_action = None
                        if bool(info.get("success", False)):
                            success = True
                        if done:
                            break
                        continue
                    resolved_diag = pending_diag_future.result()
                    assert pending_diag_alert is not None
                    frame_status, should_break = _apply_diagnosis(
                        resolved_diag, pending_diag_alert, perturbed_obs
                    )
                    pending_diag_future = None
                    pending_diag_alert = None
                    if should_break:
                        break

                # Proactive Perception Health Gate (only active in full_vla_guard)
                active_obs = perturbed_obs
                perception_fault_alert: WatchdogAlert | None = None
                if guard_mode == "full_vla_guard" and self.perception_config.enabled:
                    p_status = perception_gate.inspect(perturbed_obs)
                    active_obs = p_status.restored_obs
                    if p_status.should_hold:
                        had_failure_event = True
                        hold_action = perception_gate.build_hold_action(obs)
                        if recorder is not None:
                            recorder.add_frame(
                                perturbed_obs.rgb_overview,
                                step=obs.step,
                                status="HOLD",
                                banner=f"PerceptionGate HOLD ({p_status.reason})",
                            )
                        obs, done, info = self.env.step(hold_action)
                        last_policy_action = None
                        smoothed_action = None
                        if bool(info.get("success", False)):
                            success = True
                        if done:
                            break
                        continue

                    if perception_gate.consume_recovery_edge():
                        self.policy.flush_chunks()
                        perturber.flush_latency_buffer()
                        watchdog.clear_history(current_step=obs.step)
                        last_policy_action = None
                        smoothed_action = None
                        banner = "Perception restored -> resuming VLA"

                    if p_status.healthy and not start_frame_clean:
                        first_clean = active_obs.rgb_overview
                        if first_clean is None:
                            clean_cams = active_obs.all_images()
                            first_clean = next(iter(clean_cams.values()), None)
                        if first_clean is not None:
                            start_frame = first_clean
                            start_frame_clean = True

                    if p_status.escalate_fault:
                        perception_fault_alert = WatchdogAlert(
                            step=obs.step,
                            trigger=WatchdogTrigger.PERCEPTION_FAULT,
                            score=1.0,
                            details=(
                                f"Persistent camera fault ({p_status.reason}) exceeded "
                                f"{self.perception_config.max_hold_steps} hold steps."
                            ),
                        )

                frame_ring.append(active_obs.rgb_overview)

                frame_status = fsm.state.value
                if guard_mode in ("naive_retry", "full_vla_guard") and fsm.state == FSMState.NORMAL:
                    alert = perception_fault_alert or watchdog.update(
                        active_obs, last_action=last_policy_action
                    )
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
                            frame_status, should_break = _apply_diagnosis(
                                diagnosis, alert, active_obs
                            )
                            if should_break:
                                break
                        else:
                            vlm_calls += 1
                            mid_episode_vlm_calls += 1
                            pre_frame = frame_ring[0] if frame_ring else start_frame
                            all_cams = active_obs.all_images()
                            primary_img = active_obs.rgb_overview
                            if primary_img is None and all_cams:
                                primary_img = next(iter(all_cams.values()))
                            secondary_label = "4. Current Wrist"
                            secondary_img = active_obs.rgb_wrist
                            if secondary_img is None:
                                for cam_name, cam_img in all_cams.items():
                                    if cam_name != "overview" and cam_img is not None:
                                        secondary_label = f"4. Current {cam_name}"
                                        secondary_img = cam_img
                                        break
                            keyframes = [
                                ("1. Start", start_frame),
                                ("2. Pre-Alert", pre_frame),
                                ("3. Current Overview", primary_img),
                                (secondary_label, secondary_img),
                            ]
                            diag_kwargs: dict[str, Any] = {
                                "instruction": fsm.active_instruction,
                                "alert": alert,
                                "keyframes": keyframes,
                                "current_obs": active_obs,
                            }
                            sig_params = inspect.signature(self.reasoner.diagnose).parameters
                            if "attempt_history" in sig_params or any(
                                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values()
                            ):
                                diag_kwargs["attempt_history"] = list(attempt_history) or None

                            if vlm_executor is not None:
                                fsm.state = FSMState.DIAGNOSING
                                pending_diag_alert = alert
                                pending_diag_future = vlm_executor.submit(
                                    self.reasoner.diagnose, **diag_kwargs
                                )
                                hold_action = perception_gate.build_hold_action(obs)
                                if recorder is not None:
                                    recorder.add_frame(
                                        active_obs.rgb_overview,
                                        step=obs.step,
                                        status="DIAGNOSING",
                                        banner=f"Async VLM dispatched ({alert.trigger.value})",
                                    )
                                obs, done, info = self.env.step(hold_action)
                                last_policy_action = None
                                if bool(info.get("success", False)):
                                    success = True
                                if done:
                                    break
                                continue

                            diagnosis = self.reasoner.diagnose(**diag_kwargs)
                            frame_status, should_break = _apply_diagnosis(
                                diagnosis, alert, active_obs
                            )
                            if should_break:
                                break

                if recorder is not None:
                    recorder.add_frame(
                        active_obs.rgb_overview,
                        step=obs.step,
                        status=frame_status,
                        banner=banner,
                    )

                if fsm.state == FSMState.RECOVERING:
                    recovery_action = fsm.pop_recovery_action(active_obs)
                    assert recovery_action is not None
                    action = recovery_action
                    last_policy_action = None
                    smoothed_action = None
                    if fsm.state == FSMState.NORMAL:
                        self.policy.flush_chunks()
                        perturber.flush_latency_buffer()
                        watchdog.clear_history(current_step=obs.step)
                        banner = "Re-anchored -> resuming VLA"
                else:
                    raw_action, lat_ms = self.policy.act(active_obs, fsm.active_instruction)
                    if lat_ms > 0.0:
                        policy_latencies.append(lat_ms)
                    action = perturber.perturb_action(raw_action)
                    if self.action_ema_alpha < 1.0:
                        if smoothed_action is None or len(smoothed_action) != len(action):
                            smoothed_action = list(action)
                        else:
                            a = self.action_ema_alpha
                            smoothed_action = [
                                (
                                    action[i]
                                    if i in gripper_idxs
                                    else a * action[i] + (1.0 - a) * smoothed_action[i]
                                )
                                for i in range(len(action))
                            ]
                        action = list(smoothed_action)
                    last_policy_action = list(action)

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
        finally:
            if vlm_executor is not None:
                vlm_executor.shutdown(wait=False, cancel_futures=True)

        mean_policy_ms = sum(policy_latencies) / len(policy_latencies) if policy_latencies else 0.0
        passive_mode = passive.classify(success=success, perturbation_events=perturber.events)
        policy_label = str(
            getattr(self.policy, "model_id", "")
            or getattr(self.policy, "model_name", "")
            or getattr(self.policy, "policy_type", "")
        )
        return EpisodeSummary(
            episode_id=episode_id,
            task=resolved_instruction,
            mode=guard_mode,
            success=success,
            aborted_safe=aborted_safe,
            steps=obs.step,
            watchdog_alerts=watchdog_alerts,
            vlm_calls=vlm_calls,
            grounding_calls=grounding_calls,
            mid_episode_vlm_calls=mid_episode_vlm_calls,
            perception_hold_steps=perception_gate.total_hold_steps,
            recoveries_attempted=recoveries_attempted,
            recovered_after_failure=bool(success and had_failure_event),
            failure_types=failure_types,
            passive_failure_mode=passive_mode,
            first_anomaly_step=passive.first_anomaly_step,
            perturbation_events=list(perturber.events),
            mean_policy_latency_ms=round(mean_policy_ms, 3),
            total_vlm_latency_ms=round(sum(vlm_latencies), 2),
            env_backend=str(getattr(self.env, "backend_name", "")),
            suite=str(getattr(self.env, "suite_name", "")),
            policy_name=policy_label,
            vlm_model=str(getattr(self.reasoner, "model_name", "")),
            seed=seed,
        )

    def run_ablation_suite(
        self,
        tasks: list[str],
        ood_config: PerturbationConfig,
        num_episodes_per_mode: int = 12,
        seed: int = 42,
        output_dir: Path | None = None,
        experiment_name: str | None = None,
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
            manifest = self.build_manifest(experiment_name or output_dir.name)
            (output_dir / "run_manifest.json").write_text(
                manifest.model_dump_json(indent=2),
                encoding="utf-8",
            )

        return results
