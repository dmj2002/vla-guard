"""Passive failure taxonomy analyzer for characterizing OOD VLA failures without intervention."""

from __future__ import annotations

from vla_guard.guard.watchdog import KinematicWatchdog, WatchdogConfig
from vla_guard.schemas import FailureType, Observation, WatchdogAlert, WatchdogTrigger


class PassiveFailureAnalyzer:
    """Observes proprioception during an episode and classifies root failure modes post-hoc.

    Used during Phase 2 OOD stress testing (when active recovery is disabled) to build a
    quantitative Failure Taxonomy and locate the earliest anomaly timestamp for failure clips.
    """

    def __init__(self, watchdog_config: WatchdogConfig | None = None, max_steps: int = 280) -> None:
        self._watchdog = KinematicWatchdog(watchdog_config, max_steps=max_steps)
        self._alerts: list[WatchdogAlert] = []
        self._ever_grasped: bool = False
        self._first_anomaly_step: int | None = None

    def reset(self, max_steps: int | None = None) -> None:
        self._watchdog.reset(max_steps=max_steps)
        self._alerts.clear()
        self._ever_grasped = False
        self._first_anomaly_step = None

    def observe(self, obs: Observation) -> WatchdogAlert | None:
        if 0.12 <= obs.gripper_width <= 0.82:
            self._ever_grasped = True
        alert = self._watchdog.update(obs)
        if alert is not None:
            self._alerts.append(alert)
            if self._first_anomaly_step is None:
                self._first_anomaly_step = alert.step
        return alert

    @property
    def first_anomaly_step(self) -> int | None:
        return self._first_anomaly_step

    def classify(self, success: bool, perturbation_events: list[str]) -> FailureType:
        """Assign a primary failure taxonomy category for a completed episode."""
        if success:
            return FailureType.NONE

        triggers = {a.trigger for a in self._alerts}
        if WatchdogTrigger.GRIPPER_SLIP in triggers or any(
            ev.startswith("GRIPPER_SLIP") for ev in perturbation_events
        ):
            return FailureType.SLIP_DROP
        if WatchdogTrigger.OSCILLATION in triggers:
            return FailureType.OSCILLATION_LOOP
        if WatchdogTrigger.STAGNATION in triggers:
            return FailureType.COLLISION_STUCK if self._ever_grasped else FailureType.GRASP_MISS
        if not self._ever_grasped:
            return FailureType.GRASP_MISS
        return FailureType.INCOMPLETE_TIMEOUT
