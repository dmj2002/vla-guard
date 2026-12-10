"""Unit tests for the fast-path kinematic watchdog."""

from __future__ import annotations

from vla_guard.guard.watchdog import KinematicWatchdog, WatchdogConfig
from vla_guard.schemas import Observation, WatchdogTrigger


def _obs(step: int, ee_pos: tuple[float, float, float], gripper: float = 1.0) -> Observation:
    return Observation(step=step, instruction="test", ee_pos=ee_pos, gripper_width=gripper)


def test_watchdog_detects_stagnation() -> None:
    wd = KinematicWatchdog(WatchdogConfig(window_size=6, stagnation_min_displacement=0.01))
    alerts = []
    for step in range(1, 10):
        alert = wd.update(_obs(step, (0.1, 0.1, 0.05)))
        if alert is not None:
            alerts.append(alert)
    assert len(alerts) == 1
    assert alerts[0].trigger == WatchdogTrigger.STAGNATION


def test_watchdog_detects_oscillation() -> None:
    wd = KinematicWatchdog(
        WatchdogConfig(
            window_size=6,
            oscillation_path_ratio=3.0,
            oscillation_min_path_length=0.10,
        )
    )
    alerts = []
    for step in range(1, 10):
        x = 0.04 if step % 2 == 0 else -0.04
        alert = wd.update(_obs(step, (x, 0.0, 0.15)))
        if alert is not None:
            alerts.append(alert)
    assert any(a.trigger == WatchdogTrigger.OSCILLATION for a in alerts)


def test_watchdog_detects_gripper_slip_during_lift() -> None:
    wd = KinematicWatchdog(WatchdogConfig(window_size=8, slip_gripper_threshold=0.08))
    assert wd.update(_obs(1, (0.2, 0.1, 0.05), gripper=0.35)) is None
    assert wd.update(_obs(2, (0.2, 0.1, 0.12), gripper=0.35)) is None
    alert = wd.update(_obs(3, (0.2, 0.1, 0.15), gripper=0.02))
    assert alert is not None
    assert alert.trigger == WatchdogTrigger.GRIPPER_SLIP


def test_watchdog_ignores_normal_descend_grasp_lift() -> None:
    """Single direction reversal during normal pick-and-lift must not false-trigger oscillation."""
    wd = KinematicWatchdog(WatchdogConfig(window_size=10))
    trajectory = [
        ((0.2, 0.1, 0.21), 1.0),
        ((0.2, 0.1, 0.17), 1.0),
        ((0.2, 0.1, 0.13), 1.0),
        ((0.2, 0.1, 0.09), 1.0),
        ((0.2, 0.1, 0.05), 1.0),
        ((0.2, 0.1, 0.02), 0.35),
        ((0.2, 0.1, 0.06), 0.35),
        ((0.2, 0.1, 0.10), 0.35),
        ((0.2, 0.1, 0.14), 0.35),
        ((0.2, 0.1, 0.18), 0.35),
    ]
    for step, (pos, grip) in enumerate(trajectory, start=1):
        assert wd.update(_obs(step, pos, gripper=grip)) is None


def test_watchdog_detects_mid_lift_pop_open_slip() -> None:
    """Mid-air sudden gripper pop-open during lift triggers immediate GRIPPER_SLIP."""
    wd = KinematicWatchdog(WatchdogConfig(window_size=8))
    assert wd.update(_obs(1, (0.2, 0.1, 0.94), gripper=0.30)) is None
    assert wd.update(_obs(2, (0.2, 0.1, 1.00), gripper=0.30)) is None
    alert = wd.update(_obs(3, (0.2, 0.1, 1.03), gripper=0.92))
    assert alert is not None
    assert alert.trigger == WatchdogTrigger.GRIPPER_SLIP


def test_watchdog_timeout_clock_resets_after_recovery() -> None:
    """After recovery clear_history(), timeout must count per-attempt elapsed steps."""
    wd = KinematicWatchdog(
        WatchdogConfig(window_size=4, cooldown_steps=4, max_step_timeout_ratio=0.5),
        max_steps=100,
    )
    wd.clear_history(current_step=60)
    # Episode step 70 > 50, yet only 10 steps elapsed since recovery -> must NOT re-trigger timeout
    for i, step in enumerate(range(65, 72)):
        assert wd.update(_obs(step, (0.05 * i, 0.0, 0.2), gripper=1.0)) is None
