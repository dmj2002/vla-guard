"""Abstract policy contract and mock chunking VLA policy for local verification."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from collections import deque

import numpy as np

from vla_guard.schemas import ActionChunk, Observation


class BasePolicy(ABC):
    """Protocol implemented by local adapters (LeRobot, OpenVLA, HTTP) and remote C/S clients."""

    policy_type: str = "generic"
    action_dim: int = 4
    control_mode: str = "delta_eef_osc"

    @abstractmethod
    def reset(self) -> None:
        """Reset internal policy state and flush queued action chunks."""

    def flush_chunks(self) -> None:
        """Flush buffered action chunks on recovery (defaults to full reset)."""
        self.reset()

    @abstractmethod
    def predict_chunk(self, obs: Observation, instruction: str) -> ActionChunk:
        """Predict an action chunk given the current observation and language instruction."""

    def act(self, obs: Observation, instruction: str) -> tuple[list[float], float]:
        """Return a single executable action and inference latency in milliseconds."""
        chunk = self.predict_chunk(obs, instruction)
        return chunk.actions[0], chunk.latency_ms


class MockVLAPolicy(BasePolicy):
    """Chunking mock VLA policy that exhibits realistic failure modes under OOD shifts.

    Under nominal conditions it executes pick -> lift -> transport -> release.
    When an object shifts mid-approach or prompt perturbation confuses it, it can lock into
    a stale target (stagnation / empty grasp) until reset or re-prompted by VLA-Guard.
    """

    def __init__(self, chunk_size: int = 5, seed: int = 0) -> None:
        self.chunk_size = chunk_size
        self._rng = np.random.default_rng(seed)
        self._queue: deque[list[float]] = deque()
        self._locked_obj_xy: np.ndarray | None = None
        self._phase: str = "APPROACH"

    def reset(self) -> None:
        self._queue.clear()
        self._locked_obj_xy = None
        self._phase = "APPROACH"

    def flush_chunks(self) -> None:
        """Flush buffered action chunks and unlock stale target estimate on recovery."""
        self._queue.clear()
        self._locked_obj_xy = None
        self._phase = "APPROACH"

    def act(self, obs: Observation, instruction: str) -> tuple[list[float], float]:
        """Return the next single-step action and inference latency (0ms when served from queue)."""
        if not self._queue:
            chunk = self.predict_chunk(obs, instruction)
            self._queue.extend(chunk.actions)
            return self._queue.popleft(), chunk.latency_ms
        return self._queue.popleft(), 0.0

    def predict_chunk(self, obs: Observation, instruction: str) -> ActionChunk:
        t0 = time.perf_counter()
        ee = np.array(obs.ee_pos, dtype=np.float64)
        obj = np.array(obs.metadata.get("obj_pos", [0.2, 0.1, 0.02]), dtype=np.float64)
        goal = np.array(obs.metadata.get("goal_pos", [-0.15, 0.15, 0.02]), dtype=np.float64)
        grasped = bool(obs.metadata.get("grasped", False))

        # Simulate stale belief: once locked, policy ignores sudden mid-episode shifts unless reset
        if self._locked_obj_xy is None:
            noisy_prompt = "right away" in instruction.lower()
            belief_bias = np.array([-0.07, 0.06]) if noisy_prompt else np.zeros(2)
            self._locked_obj_xy = obj[:2].copy() + belief_bias

        actions: list[list[float]] = []
        sim_ee = ee.copy()
        for _ in range(self.chunk_size):
            if not grasped:
                target = np.array([self._locked_obj_xy[0], self._locked_obj_xy[1], 0.025])
                xy_err = float(np.linalg.norm(sim_ee[:2] - target[:2]))
                if xy_err > 0.025:
                    step_vec = np.array([target[0] - sim_ee[0], target[1] - sim_ee[1], 0.0])
                    step_vec = np.clip(step_vec, -0.04, 0.04)
                    action = [float(step_vec[0]), float(step_vec[1]), float(step_vec[2]), 1.0]
                elif sim_ee[2] > 0.04:
                    action = [0.0, 0.0, -0.04, 1.0]
                else:
                    # Attempt grasp at believed location (gets stuck here if object shifted!)
                    action = [0.0, 0.0, 0.0, 0.0]
            else:
                goal_xy_err = float(np.linalg.norm(sim_ee[:2] - goal[:2]))
                if sim_ee[2] < 0.16 and goal_xy_err > 0.06:
                    action = [0.0, 0.0, 0.04, 0.0]
                elif goal_xy_err > 0.03:
                    step_vec = np.clip(goal[:2] - sim_ee[:2], -0.04, 0.04)
                    action = [float(step_vec[0]), float(step_vec[1]), 0.0, 0.0]
                elif sim_ee[2] > 0.045:
                    action = [0.0, 0.0, -0.04, 0.0]
                else:
                    action = [0.0, 0.0, 0.0, 1.0]
            sim_ee += np.array(action[:3], dtype=np.float64)
            actions.append(action)

        latency_ms = (time.perf_counter() - t0) * 1000.0 + 1.2
        return ActionChunk(actions=actions, latency_ms=latency_ms, model_name="mock_vla")
