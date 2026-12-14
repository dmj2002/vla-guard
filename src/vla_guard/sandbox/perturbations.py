"""Four-dimensional OOD perturbations: multi-camera visual, multi-arm control, physical, prompt."""

from __future__ import annotations

from collections import deque

import numpy as np
from PIL import Image, ImageFilter

from vla_guard.sandbox.base import BaseSandboxEnv
from vla_guard.schemas import Observation, PerturbationConfig, RobotSpec

_NOISY_PREFIXES = (
    "Hey robot, could you please ",
    "Quickly try to ",
    "Carefully ",
    "Ignoring any clutter nearby, ",
)

_DOMAIN_DISTRACTORS: dict[str, tuple[str, ...]] = {
    "generic": (
        "even though the lighting is dim and someone moved nearby items earlier, ",
        "without bumping into any surrounding fixtures on the workspace, ",
        "as smoothly as possible before the timer runs out, ",
    ),
    "kitchen": (
        "even though the kitchen lighting is dim and someone moved the dishes earlier, ",
        "without touching the stove or the wooden drawer on the right side, ",
        "as smoothly as possible before the timer runs out, ",
    ),
    "tabletop": (
        "even though the overhead camera flickered and extra objects are on the table, ",
        "avoiding any clutter near the edge of the mat, ",
        "as steadily as possible before the deadline expires, ",
    ),
    "industrial": (
        "despite slight conveyor vibration and ambient factory glare, ",
        "keeping clear of the fixture clamp on the side, ",
        "within the cycle time budget without colliding, ",
    ),
}


class PerturbationPipeline:
    """Composable OOD perturbation engine supporting arbitrary cameras and single/dual-arm specs."""

    def __init__(
        self,
        config: PerturbationConfig,
        seed: int = 42,
        robot_spec: RobotSpec | None = None,
    ) -> None:
        self.config = config
        self.robot_spec = robot_spec
        self._rng = np.random.default_rng(seed)
        self._action_queue: deque[list[float]] = deque()
        self._last_frames: dict[str, np.ndarray] = {}
        self._physical_applied = False
        self._slip_applied = False
        self._last_step = 0
        self.events: list[str] = []

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._action_queue.clear()
        self._last_frames.clear()
        self._physical_applied = False
        self._slip_applied = False
        self._last_step = 0
        self.events.clear()

    def perturb_prompt(self, instruction: str) -> str:
        if not (self.config.enabled and self.config.prompt.enabled):
            return instruction
        clean = instruction.replace("_", " ").strip()
        style = self.config.prompt.paraphrase_style
        prefixes = (
            tuple(self.config.prompt.custom_prefixes)
            if self.config.prompt.custom_prefixes
            else _NOISY_PREFIXES
        )
        prefix = str(self._rng.choice(prefixes))

        if style == "distractor_clauses":
            distractors = (
                tuple(self.config.prompt.custom_distractors)
                if self.config.prompt.custom_distractors
                else _DOMAIN_DISTRACTORS.get(
                    self.config.prompt.domain, _DOMAIN_DISTRACTORS["generic"]
                )
            )
            clause = str(self._rng.choice(distractors))
            rewritten = f"{prefix}{clause}{clean} right away."
        elif style == "verbose_ambiguous":
            rewritten = (
                f"Assistant request: first inspect the workspace carefully, then {clean}, "
                "and make sure everything stays neat right away."
            )
        else:
            rewritten = f"{prefix}{clean} right away."

        self.events.append(f"PROMPT_REWRITE({style})")
        return rewritten

    def perturb_observation(self, obs: Observation) -> Observation:
        self._last_step = obs.step
        if not self.config.enabled:
            return obs

        ctrl_active = self.config.control.enabled and (
            self.config.control.active_until_step is None
            or obs.step <= self.config.control.active_until_step
        )
        vis_active = self.config.visual.enabled and (
            self.config.visual.active_until_step is None
            or obs.step <= self.config.visual.active_until_step
        )

        target_cams = (
            set(self.config.visual.target_cameras)
            if self.config.visual.target_cameras is not None
            else None
        )

        new_images: dict[str, np.ndarray] = {}
        for cam_name, frame in obs.all_images().items():
            img = np.asarray(frame, dtype=np.uint8)
            if ctrl_active:
                if (
                    cam_name in self._last_frames
                    and self._rng.random() < self.config.control.frame_drop_prob
                ):
                    img = self._last_frames[cam_name].copy()
                else:
                    self._last_frames[cam_name] = img.copy()

            if vis_active and (target_cams is None or cam_name in target_cams):
                img = self._apply_visual_shift(img)
            new_images[cam_name] = img

        overview = new_images.get("overview", obs.rgb_overview)
        wrist = new_images.get("wrist", obs.rgb_wrist)

        return obs.model_copy(
            update={
                "rgb_overview": overview,
                "rgb_wrist": wrist,
                "images": new_images,
                "metadata": {
                    **obs.metadata,
                    "visual_perturbed": vis_active,
                },
            }
        )

    def perturb_action(self, action: list[float]) -> list[float]:
        ctrl_active = (
            self.config.enabled
            and self.config.control.enabled
            and (
                self.config.control.active_until_step is None
                or self._last_step <= self.config.control.active_until_step
            )
        )
        if not ctrl_active:
            return list(action)

        arr = np.array(action, dtype=np.float64)
        n = len(arr)
        gripper_idxs = (
            self.robot_spec.resolved_gripper_indices(n)
            if self.robot_spec is not None
            else ({n - 1} if n > 0 else set())
        )
        motion_idxs = [i for i in range(n) if i not in gripper_idxs]

        noise_std = self.config.control.action_noise_std
        if noise_std > 0.0 and motion_idxs:
            arr[motion_idxs] += self._rng.normal(0.0, noise_std, size=len(motion_idxs))

        delayed_action = arr.tolist()
        delay = self.config.control.action_delay_steps
        if delay <= 0:
            return delayed_action

        self._action_queue.append(delayed_action)
        if len(self._action_queue) <= delay:
            # Zero-motion hold on non-gripper dims while filling latency buffer
            hold = [0.0] * n
            for g_idx in gripper_idxs:
                hold[g_idx] = float(action[g_idx])
            return hold
        return self._action_queue.popleft()

    def maybe_inject_physical(self, env: BaseSandboxEnv, obs: Observation) -> str | None:
        """Inject physical perturbations into the simulation state if supported by the env."""
        if not (self.config.enabled and self.config.physical.enabled):
            return None

        spec = getattr(env, "robot_spec", None)
        can_shift = True if spec is None else bool(spec.supports_object_shift)
        can_slip = True if spec is None else bool(spec.supports_gripper_slip)

        if (
            can_shift
            and not self._physical_applied
            and obs.step >= self.config.physical.trigger_step
        ):
            env.apply_object_shift(self.config.physical.object_shift_xyz)
            self._physical_applied = True
            tag = f"OBJECT_SHIFT@step={obs.step}"
            self.events.append(tag)
            return tag

        grasped = bool(obs.metadata.get("grasped", False))
        if (
            can_slip
            and grasped
            and not self._slip_applied
            and obs.step > 15
            and self._rng.random() < self.config.physical.gripper_slip_prob
        ):
            env.force_gripper_slip()
            self._slip_applied = True
            tag = f"GRIPPER_SLIP@step={obs.step}"
            self.events.append(tag)
            return tag

        return None

    def flush_latency_buffer(self) -> None:
        """Clear queued stale actions upon recovery reset."""
        self._action_queue.clear()

    def _apply_visual_shift(self, image: np.ndarray) -> np.ndarray:
        arr = np.asarray(image, dtype=np.uint8)
        if self.config.visual.gaussian_blur_radius > 0.0:
            pil = Image.fromarray(arr).filter(
                ImageFilter.GaussianBlur(radius=self.config.visual.gaussian_blur_radius)
            )
            arr = np.asarray(pil, dtype=np.uint8)

        img = arr.astype(np.float32)
        if self.config.visual.brightness_delta != 0.0:
            img = img * (1.0 + self.config.visual.brightness_delta)
        cj = self.config.visual.color_jitter_rgb
        if any(c != 0.0 for c in cj):
            gains = np.array([1.0 + cj[0], 1.0 + cj[1], 1.0 + cj[2]], dtype=np.float32)
            img = img * gains.reshape(1, 1, 3)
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
