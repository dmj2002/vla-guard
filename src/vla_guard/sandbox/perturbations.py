"""Four-dimensional OOD perturbation pipeline: visual, control, physical, and prompt."""

from __future__ import annotations

from collections import deque

import numpy as np

from vla_guard.sandbox.base import BaseSandboxEnv
from vla_guard.schemas import Observation, PerturbationConfig

_NOISY_PREFIXES = (
    "Hey robot, could you please ",
    "Quickly try to ",
    "Carefully ",
    "Ignoring any clutter nearby, ",
)


class PerturbationPipeline:
    """Composable OOD perturbation engine applied around environment observations & actions."""

    def __init__(self, config: PerturbationConfig, seed: int = 42) -> None:
        self.config = config
        self._rng = np.random.default_rng(seed)
        self._action_queue: deque[list[float]] = deque()
        self._last_frame_overview: np.ndarray | None = None
        self._physical_applied = False
        self._slip_applied = False

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._action_queue.clear()
        self._last_frame_overview = None
        self._physical_applied = False
        self._slip_applied = False

    def perturb_prompt(self, instruction: str) -> str:
        if not (self.config.enabled and self.config.prompt.enabled):
            return instruction
        clean = instruction.replace("_", " ").strip()
        prefix = str(self._rng.choice(_NOISY_PREFIXES))
        return f"{prefix}{clean} right away."

    def perturb_observation(self, obs: Observation) -> Observation:
        if not self.config.enabled:
            return obs

        overview = obs.rgb_overview
        wrist = obs.rgb_wrist

        if self.config.control.enabled and overview is not None:
            if (
                self._last_frame_overview is not None
                and self._rng.random() < self.config.control.frame_drop_prob
            ):
                overview = self._last_frame_overview.copy()
            else:
                self._last_frame_overview = overview.copy()

        if self.config.visual.enabled:
            if overview is not None:
                overview = self._apply_visual_shift(overview)
            if wrist is not None:
                wrist = self._apply_visual_shift(wrist)

        return obs.model_copy(
            update={
                "rgb_overview": overview,
                "rgb_wrist": wrist,
                "metadata": {
                    **obs.metadata,
                    "visual_perturbed": self.config.visual.enabled,
                },
            }
        )

    def perturb_action(self, action: list[float]) -> list[float]:
        if not (self.config.enabled and self.config.control.enabled):
            return list(action)

        arr = np.array(action, dtype=np.float64)
        noise_std = self.config.control.action_noise_std
        if noise_std > 0.0:
            arr[:-1] += self._rng.normal(0.0, noise_std, size=len(arr) - 1)

        delayed_action = arr.tolist()
        delay = self.config.control.action_delay_steps
        if delay <= 0:
            return delayed_action

        self._action_queue.append(delayed_action)
        if len(self._action_queue) <= delay:
            # Zero-motion hold while filling latency buffer
            return [0.0] * (len(action) - 1) + [action[-1]]
        return self._action_queue.popleft()

    def maybe_inject_physical(self, env: BaseSandboxEnv, obs: Observation) -> str | None:
        """Inject physical perturbations into the simulation state and return event tag if fired."""
        if not (self.config.enabled and self.config.physical.enabled):
            return None

        if not self._physical_applied and obs.step >= self.config.physical.trigger_step:
            env.apply_object_shift(self.config.physical.object_shift_xyz)
            self._physical_applied = True
            return "OBJECT_SHIFT"

        grasped = bool(obs.metadata.get("grasped", False))
        if (
            grasped
            and not self._slip_applied
            and obs.ee_pos[2] > 0.12
            and self._rng.random() < self.config.physical.gripper_slip_prob
        ):
            env.force_gripper_slip()
            self._slip_applied = True
            return "GRIPPER_SLIP"

        return None

    def flush_latency_buffer(self) -> None:
        """Clear queued stale actions upon recovery reset."""
        self._action_queue.clear()

    def _apply_visual_shift(self, image: np.ndarray) -> np.ndarray:
        img = image.astype(np.float32)
        if self.config.visual.brightness_delta != 0.0:
            img = img * (1.0 + self.config.visual.brightness_delta)
        if self.config.visual.gaussian_noise_std > 0.0:
            img += self._rng.normal(0.0, self.config.visual.gaussian_noise_std, size=img.shape)
        img = np.clip(img, 0.0, 255.0).astype(np.uint8)

        if self._rng.random() < self.config.visual.occlusion_prob:
            h, w = img.shape[:2]
            ph = max(2, int(h * self.config.visual.occlusion_patch_ratio))
            pw = max(2, int(w * self.config.visual.occlusion_patch_ratio))
            y0 = int(self._rng.integers(0, max(1, h - ph)))
            x0 = int(self._rng.integers(0, max(1, w - pw)))
            img[y0 : y0 + ph, x0 : x0 + pw] = 0
        return img
