"""Generic Gymnasium, ManiSkill3 (SAPIEN), and SimplerEnv manipulation sandbox adapters."""

from __future__ import annotations

import contextlib
import math
from collections.abc import Callable
from typing import Any

import numpy as np

from vla_guard.sandbox.base import BaseSandboxEnv
from vla_guard.schemas import ControlMode, Observation, RobotSpec


def _to_numpy(val: Any) -> np.ndarray:
    """Convert torch.Tensor / list / scalar cleanly into a float/uint8 NumPy array."""
    arr = val.detach().cpu().numpy() if hasattr(val, "detach") else np.asarray(val)
    if arr.ndim > 1 and arr.shape[0] == 1 and arr.ndim in (2, 4):
        arr = arr[0]
    return arr


def _quat_wxyz_to_axis_angle(quat_wxyz: np.ndarray) -> np.ndarray:
    """Convert a [w, x, y, z] quaternion (ManiSkill/SAPIEN convention) to axis-angle."""
    q = np.asarray(quat_wxyz, dtype=np.float64).ravel()
    if q.size < 4:
        return np.zeros(3, dtype=np.float64)
    norm = float(np.linalg.norm(q[:4]))
    if norm < 1e-8:
        return np.zeros(3, dtype=np.float64)
    q = q[:4] / norm
    w = float(np.clip(q[0], -1.0, 1.0))
    den = math.sqrt(max(0.0, 1.0 - w * w))
    if den < 1e-6:
        return np.zeros(3, dtype=np.float64)
    return (q[1:4] / den) * (2.0 * math.acos(w))


class GymnasiumSandboxEnv(BaseSandboxEnv):
    """Generic adapter wrapping any Gymnasium / Meta-World / Gymnasium-Robotics environment.

    Supports both standard ``gymnasium.make(env_id, **env_kwargs)`` and custom ``env_factory``
    injection for offline CI tests or third-party benchmark suites.
    """

    backend_name: str = "gym"

    def __init__(
        self,
        env_id: str = "",
        suite_name: str = "",
        max_steps: int = 200,
        render_mode: str = "rgb_array",
        camera_resolution: int = 256,
        control_mode: ControlMode = ControlMode.DELTA_EEF_OSC,
        control_hz: float = 20.0,
        gripper_open_val: float = 1.0,
        gripper_close_val: float = -1.0,
        retreat_action_scale: float = 0.35,
        reanchor_p_gain: float = 4.0,
        env_kwargs: dict[str, Any] | None = None,
        env_factory: Callable[[str, int], Any] | None = None,
    ) -> None:
        self.env_id = env_id
        self.suite_name = suite_name or "gymnasium"
        self.max_steps = max_steps
        self.render_mode = render_mode
        self.camera_resolution = camera_resolution
        self._control_mode = control_mode
        self._control_hz = control_hz
        self._gripper_open_val = gripper_open_val
        self._gripper_close_val = gripper_close_val
        self._retreat_action_scale = retreat_action_scale
        self._reanchor_p_gain = reanchor_p_gain
        self.env_kwargs = dict(env_kwargs or {})
        self._env_factory = env_factory

        self._env: Any = None
        self._step = 0
        self._task = ""
        self._detected_action_dim = 4
        self._camera_names: list[str] = ["overview"]

        # Auto-configure embodiment defaults for well-known Gymnasium manipulation suites
        lower_id = (env_id or "").lower()
        if "aloha" in lower_id:
            self._detected_action_dim = 14
            self._control_mode = ControlMode.JOINT_POS
            self._control_hz = 50.0
            self._gripper_open_val = 1.0
            self._gripper_close_val = 0.0
            self._camera_names = ["top", "overview"]
        elif "pusht" in lower_id:
            self._detected_action_dim = 2
            self._control_mode = ControlMode.ABS_EEF_POSE
            self._control_hz = 10.0

    @property
    def action_dim(self) -> int:  # type: ignore[override]
        return self._detected_action_dim

    @property
    def gripper_open_cmd(self) -> float:  # type: ignore[override]
        return self._gripper_open_val

    @property
    def retreat_action_scale(self) -> float:  # type: ignore[override]
        return self._retreat_action_scale

    @property
    def reanchor_p_gain(self) -> float:  # type: ignore[override]
        return self._reanchor_p_gain

    @property
    def robot_spec(self) -> RobotSpec:
        return RobotSpec(
            name=f"{self.backend_name}_{self.suite_name}",
            control_mode=self._control_mode,
            control_hz=self._control_hz,
            action_dim=self._detected_action_dim,
            arm_count=2 if self._detected_action_dim >= 12 else 1,
            gripper_indices=[6, 13] if self._detected_action_dim == 14 else [-1],
            gripper_open_val=self._gripper_open_val,
            gripper_close_val=self._gripper_close_val,
            retreat_action_scale=self._retreat_action_scale,
            reanchor_p_gain=self._reanchor_p_gain,
            camera_names=list(self._camera_names),
            supports_object_shift=False,
            supports_gripper_slip=False,
        )

    def _build_env(self, task: str, seed: int) -> Any:
        if self._env_factory is not None:
            return self._env_factory(task, seed)
        try:
            import gymnasium as gym
        except ImportError as exc:
            raise RuntimeError(
                "gymnasium is required for GymnasiumSandboxEnv. "
                "Install with: uv sync --extra sim-gym"
            ) from exc

        target_id = self.env_id or task
        if target_id.startswith("gym_aloha/"):
            with contextlib.suppress(ImportError):
                import gym_aloha  # noqa: F401
        elif target_id.startswith("gym_pusht/"):
            with contextlib.suppress(ImportError):
                import gym_pusht  # noqa: F401
        kwargs = dict(self.env_kwargs)
        if target_id.startswith("gym_aloha/"):
            if "obs_type" not in kwargs:
                kwargs["obs_type"] = "pixels_agent_pos"
            if "max_episode_steps" not in kwargs and self.max_steps > 0:
                kwargs["max_episode_steps"] = self.max_steps
        if self.render_mode and "render_mode" not in kwargs:
            kwargs["render_mode"] = self.render_mode
        return gym.make(target_id, **kwargs)

    def _detect_action_dim(self, env: Any) -> int:
        space = getattr(env, "action_space", None)
        shape = getattr(space, "shape", None)
        if shape and len(shape) >= 1:
            return int(shape[-1])
        return self._detected_action_dim

    def reset(self, task: str, seed: int = 0) -> Observation:
        self.close()
        self._task = task
        self._step = 0
        self._env = self._build_env(task, seed)
        self._detected_action_dim = self._detect_action_dim(self._env)
        reset_out = self._env.reset(seed=seed)
        raw_obs = reset_out[0] if isinstance(reset_out, tuple) else reset_out
        return self._to_observation(raw_obs)

    def step(self, action: list[float]) -> tuple[Observation, bool, dict[str, object]]:
        if self._env is None:
            raise RuntimeError("Call reset() before step().")
        self._step += 1
        act = np.asarray(action, dtype=np.float32)
        if act.size < self._detected_action_dim:
            padded = np.zeros(self._detected_action_dim, dtype=np.float32)
            padded[: act.size] = act
            act = padded
        elif act.size > self._detected_action_dim:
            act = act[: self._detected_action_dim]

        step_out = self._env.step(act)
        if len(step_out) == 5:
            raw_obs, reward, terminated, truncated, raw_info = step_out
            env_done = bool(terminated or truncated)
        else:
            raw_obs, reward, env_done, raw_info = step_out
            env_done = bool(env_done)

        info_dict = dict(raw_info) if isinstance(raw_info, dict) else {}
        success = bool(
            info_dict.get("success", False)
            or info_dict.get("is_success", False)
            or info_dict.get("episode_success", False)
        )
        done = bool(success or env_done or self._step >= self.max_steps)
        info: dict[str, object] = {
            "success": success,
            "reward": float(_to_numpy(reward).ravel()[0]) if np.ndim(reward) else float(reward),
            "env_done": env_done,
        }
        return self._to_observation(raw_obs), done, info

    def _to_observation(self, raw_obs: Any) -> Observation:
        images: dict[str, np.ndarray] = {}
        ee_pos = (0.0, 0.0, 0.2)
        ee_ori: tuple[float, float, float] | None = None
        qpos: list[float] | None = None
        gripper_width = 1.0
        state_vec: list[float] = []

        if isinstance(raw_obs, dict):
            # Extract camera images if present in dict observation
            if isinstance(raw_obs.get("pixels"), dict):
                for cam_k, cam_v in raw_obs["pixels"].items():
                    if cam_v is not None:
                        images[str(cam_k)] = _to_numpy(cam_v).astype(np.uint8)
                if "overview" not in images:
                    if "top" in images:
                        images["overview"] = images["top"]
                    elif images:
                        images["overview"] = next(iter(images.values()))
            for key in ("rgb_overview", "overview", "image", "agentview_image", "pixels"):
                if "overview" in images:
                    break
                if (
                    key in raw_obs
                    and raw_obs[key] is not None
                    and not isinstance(raw_obs[key], dict)
                ):
                    images["overview"] = _to_numpy(raw_obs[key]).astype(np.uint8)
                    break
            for key in ("rgb_wrist", "wrist", "hand_image", "eye_in_hand_image"):
                if key in raw_obs and raw_obs[key] is not None:
                    images["wrist"] = _to_numpy(raw_obs[key]).astype(np.uint8)
                    break
            if isinstance(raw_obs.get("images"), dict):
                for cam_k, cam_v in raw_obs["images"].items():
                    if cam_v is not None:
                        images[str(cam_k)] = _to_numpy(cam_v).astype(np.uint8)

            # Extract proprioception
            if "agent_pos" in raw_obs and raw_obs["agent_pos"] is not None:
                arr = _to_numpy(raw_obs["agent_pos"]).ravel()
                qpos = arr.astype(float).tolist()
                state_vec = list(qpos)
                if arr.size >= 3:
                    ee_pos = (float(arr[0]), float(arr[1]), float(arr[2]))
                if arr.size == 14:
                    gripper_width = float(np.clip(0.5 * (arr[6] + arr[13]), 0.0, 1.0))
            if "ee_pos" in raw_obs:
                arr = _to_numpy(raw_obs["ee_pos"]).ravel()
                if arr.size >= 3:
                    ee_pos = (float(arr[0]), float(arr[1]), float(arr[2]))
            elif "observation" in raw_obs:
                arr = _to_numpy(raw_obs["observation"]).ravel()
                state_vec = arr.astype(float).tolist()
                if arr.size >= 3:
                    ee_pos = (float(arr[0]), float(arr[1]), float(arr[2]))
            if "qpos" in raw_obs:
                qpos = _to_numpy(raw_obs["qpos"]).ravel().astype(float).tolist()
            if "gripper_width" in raw_obs:
                gripper_width = float(np.clip(raw_obs["gripper_width"], 0.0, 1.0))
        else:
            arr = _to_numpy(raw_obs).ravel()
            state_vec = arr.astype(float).tolist()
            if arr.size >= 3:
                ee_pos = (float(arr[0]), float(arr[1]), float(arr[2]))
            if arr.size >= 4:
                gripper_width = float(np.clip(arr[3], 0.0, 1.0))

        if not images and self._env is not None and hasattr(self._env, "render"):
            try:
                frame = self._env.render()
                if frame is not None:
                    arr_img = _to_numpy(frame)
                    if arr_img.ndim == 3 and arr_img.shape[-1] in (3, 4):
                        images["overview"] = arr_img[..., :3].astype(np.uint8)
            except Exception:
                pass

        if images:
            self._camera_names = list(images.keys())

        return Observation(
            step=self._step,
            instruction=self._task,
            ee_pos=ee_pos,
            ee_ori=ee_ori,
            qpos=qpos,
            gripper_width=gripper_width,
            images=images,
            metadata={
                "state": state_vec or list(ee_pos),
                "suite_name": self.suite_name,
                "backend": self.backend_name,
            },
        )

    def close(self) -> None:
        if self._env is not None and hasattr(self._env, "close"):
            self._env.close()
        self._env = None


class ManiSkillSandboxEnv(GymnasiumSandboxEnv):
    """ManiSkill3 (SAPIEN) adapter supporting multi-camera RGB, OSC pose, and joint-pos control.

    Requires ``mani-skill`` (``uv sync --extra sim-maniskill``) when running real environments, or
    accepts ``env_factory`` for offline unit testing.
    """

    backend_name: str = "maniskill"

    def __init__(
        self,
        suite_name: str = "maniskill3",
        control_mode_str: str = "pd_ee_delta_pose",
        obs_mode: str = "rgbd",
        camera_resolution: int = 256,
        max_steps: int = 250,
        env_kwargs: dict[str, Any] | None = None,
        env_factory: Callable[[str, int], Any] | None = None,
    ) -> None:
        mapped_mode = (
            ControlMode.JOINT_POS
            if "joint_pos" in control_mode_str
            else (
                ControlMode.JOINT_DELTA
                if "joint_delta" in control_mode_str
                else (
                    ControlMode.ABS_EEF_POSE
                    if ("ee_pose" in control_mode_str and "delta" not in control_mode_str)
                    else ControlMode.DELTA_EEF_OSC
                )
            )
        )
        super().__init__(
            suite_name=suite_name,
            max_steps=max_steps,
            render_mode="rgb_array",
            camera_resolution=camera_resolution,
            control_mode=mapped_mode,
            control_hz=20.0,
            gripper_open_val=1.0,
            gripper_close_val=-1.0,
            retreat_action_scale=0.5,
            reanchor_p_gain=6.0,
            env_kwargs=env_kwargs,
            env_factory=env_factory,
        )
        self.control_mode_str = control_mode_str
        self.obs_mode = obs_mode
        self._detected_action_dim = 7

    def _build_env(self, task: str, seed: int) -> Any:
        if self._env_factory is not None:
            return self._env_factory(task, seed)
        try:
            import gymnasium as gym
            import mani_skill.envs  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "ManiSkill3 is not installed. Install with: uv sync --extra sim-maniskill"
            ) from exc

        kwargs = {
            "obs_mode": self.obs_mode,
            "control_mode": self.control_mode_str,
            "render_mode": "rgb_array",
            **self.env_kwargs,
        }
        return gym.make(task, **kwargs)

    def _to_observation(self, raw_obs: Any) -> Observation:
        if not isinstance(raw_obs, dict) or "sensor_data" not in raw_obs:
            return super()._to_observation(raw_obs)

        images: dict[str, np.ndarray] = {}
        sensor_data = raw_obs.get("sensor_data") or {}
        for cam_name, cam_dict in sensor_data.items():
            if isinstance(cam_dict, dict) and "rgb" in cam_dict:
                rgb = _to_numpy(cam_dict["rgb"])[..., :3].astype(np.uint8)
                norm_name = (
                    "overview"
                    if "base" in cam_name or "third" in cam_name
                    else ("wrist" if "hand" in cam_name or "wrist" in cam_name else str(cam_name))
                )
                images[norm_name] = rgb

        agent = raw_obs.get("agent") or {}
        extra = raw_obs.get("extra") or {}
        qpos_arr = _to_numpy(agent["qpos"]).ravel() if "qpos" in agent else np.zeros(9)
        qpos = qpos_arr.astype(float).tolist()

        ee_pos = (0.0, 0.0, 0.2)
        ee_ori: tuple[float, float, float] | None = None
        if "tcp_pose" in extra:
            tcp = _to_numpy(extra["tcp_pose"]).ravel()
            if tcp.size >= 3:
                ee_pos = (float(tcp[0]), float(tcp[1]), float(tcp[2]))
            if tcp.size >= 7:
                aa = _quat_wxyz_to_axis_angle(tcp[3:7])
                ee_ori = (float(aa[0]), float(aa[1]), float(aa[2]))

        # Panda fingers are the last 2 joints in ManiSkill (0..0.04m each)
        gripper_width = (
            float(np.clip((abs(qpos[-2]) + abs(qpos[-1])) / 0.08, 0.0, 1.0))
            if len(qpos) >= 2
            else 1.0
        )

        if images:
            self._camera_names = list(images.keys())
        state_vec = list(ee_pos) + list(ee_ori or (0.0, 0.0, 0.0)) + qpos[-2:]

        return Observation(
            step=self._step,
            instruction=self._task,
            ee_pos=ee_pos,
            ee_ori=ee_ori,
            qpos=qpos,
            gripper_width=gripper_width,
            images=images,
            metadata={
                "state": state_vec,
                "suite_name": self.suite_name,
                "backend": self.backend_name,
                "grasped": 0.12 <= gripper_width <= 0.85,
            },
        )


class SimplerEnvSandboxEnv(GymnasiumSandboxEnv):
    """SimplerEnv adapter for WidowX (BridgeData) and Google Robot real-to-sim benchmarks.

    Uses ``simpler_env.make(task)`` when installed (``uv sync --extra sim-simpler``), or accepts
    ``env_factory`` for offline CI verification.
    """

    backend_name: str = "simpler"

    def __init__(
        self,
        suite_name: str = "simpler_widowx",
        control_hz: float = 5.0,
        max_steps: int = 120,
        env_kwargs: dict[str, Any] | None = None,
        env_factory: Callable[[str, int], Any] | None = None,
    ) -> None:
        super().__init__(
            suite_name=suite_name,
            max_steps=max_steps,
            render_mode="rgb_array",
            control_mode=ControlMode.DELTA_EEF_OSC,
            control_hz=control_hz,
            gripper_open_val=1.0,
            gripper_close_val=-1.0,
            retreat_action_scale=0.25,
            reanchor_p_gain=4.0,
            env_kwargs=env_kwargs,
            env_factory=env_factory,
        )
        self._detected_action_dim = 7

    def _build_env(self, task: str, seed: int) -> Any:
        if self._env_factory is not None:
            return self._env_factory(task, seed)
        try:
            import simpler_env
        except ImportError as exc:
            raise RuntimeError(
                "SimplerEnv is not installed. Install simpler_env in an isolated sim venv "
                "or pass a custom env_factory."
            ) from exc

        return simpler_env.make(task, **self.env_kwargs)

    def _to_observation(self, raw_obs: Any) -> Observation:
        if not isinstance(raw_obs, dict) or "image" not in raw_obs:
            return super()._to_observation(raw_obs)

        images: dict[str, np.ndarray] = {}
        img_block = raw_obs.get("image")
        if isinstance(img_block, dict):
            for cam_name, cam_val in img_block.items():
                if isinstance(cam_val, dict) and "rgb" in cam_val:
                    rgb = _to_numpy(cam_val["rgb"])[..., :3].astype(np.uint8)
                    key = "overview" if not images else str(cam_name)
                    images[key] = rgb
        elif img_block is not None:
            images["overview"] = _to_numpy(img_block)[..., :3].astype(np.uint8)

        agent = raw_obs.get("agent") or {}
        eef_arr = _to_numpy(agent.get("eef_pos", [0.0, 0.0, 0.2, 0.0, 0.0, 0.0, 1.0])).ravel()
        ee_pos = (
            (float(eef_arr[0]), float(eef_arr[1]), float(eef_arr[2]))
            if eef_arr.size >= 3
            else (0.0, 0.0, 0.2)
        )
        ee_ori = (
            (float(eef_arr[3]), float(eef_arr[4]), float(eef_arr[5])) if eef_arr.size >= 6 else None
        )
        gripper_width = float(np.clip(eef_arr[-1], 0.0, 1.0)) if eef_arr.size >= 7 else 1.0
        qpos = _to_numpy(agent["qpos"]).ravel().astype(float).tolist() if "qpos" in agent else None

        # Resolve language instruction from SimplerEnv if available
        instruction = self._task
        if self._env is not None and hasattr(self._env, "get_language_instruction"):
            with contextlib.suppress(Exception):
                instruction = str(self._env.get_language_instruction())

        if images:
            self._camera_names = list(images.keys())
        return Observation(
            step=self._step,
            instruction=instruction,
            ee_pos=ee_pos,
            ee_ori=ee_ori,
            qpos=qpos,
            gripper_width=gripper_width,
            images=images,
            metadata={
                "state": eef_arr.astype(float).tolist(),
                "suite_name": self.suite_name,
                "backend": self.backend_name,
            },
        )
