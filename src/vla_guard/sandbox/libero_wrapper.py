"""LIBERO (MuJoCo/robosuite) manipulation sandbox wrapper with physical perturbation hooks."""

from __future__ import annotations

import math
import os
from collections.abc import Callable
from typing import Any

import numpy as np

from vla_guard.sandbox.base import BaseSandboxEnv
from vla_guard.schemas import ControlMode, Observation, RobotSpec


def quat_to_axis_angle(quat_xyzw: np.ndarray) -> np.ndarray:
    """Convert a quaternion [x, y, z, w] into a 3D axis-angle rotation vector."""
    q = np.asarray(quat_xyzw, dtype=np.float64)
    norm = float(np.linalg.norm(q))
    if norm < 1e-8:
        return np.zeros(3, dtype=np.float64)
    q = q / norm
    w = float(np.clip(q[3], -1.0, 1.0))
    den = math.sqrt(max(0.0, 1.0 - w * w))
    if den < 1e-6:
        return np.zeros(3, dtype=np.float64)
    angle = 2.0 * math.acos(w)
    return (q[:3] / den) * angle


def _rotmat_to_axis_angle_exact(rot_mat: np.ndarray) -> np.ndarray:
    """Sign-exact 3x3 rotation matrix -> 3D axis-angle (safe at theta == pi)."""
    m = np.asarray(rot_mat, dtype=np.float64).reshape(3, 3)
    tr = float(m[0, 0] + m[1, 1] + m[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        q = np.array(
            [(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, 0.25 * s]
        )
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        q = np.array(
            [0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s, (m[2, 1] - m[1, 2]) / s]
        )
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        q = np.array(
            [(m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s, (m[0, 2] - m[2, 0]) / s]
        )
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        q = np.array(
            [(m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s, (m[1, 0] - m[0, 1]) / s]
        )
    return quat_to_axis_angle(q)


def normalize_franka_gripper(gripper_qpos: np.ndarray) -> float:
    """Normalize Franka Emika Panda finger qpos into [0.0 (closed), 1.0 (open)]."""
    arr = np.asarray(gripper_qpos, dtype=np.float64).ravel()
    if arr.size >= 2:
        width = abs(float(arr[0])) + abs(float(arr[1]))
    elif arr.size == 1:
        width = abs(float(arr[0])) * 2.0
    else:
        return 0.0
    # Panda fingers travel ~0.04m each (0.08m total max span)
    return float(np.clip(width / 0.08, 0.0, 1.0))


class LiberoSandboxEnv(BaseSandboxEnv):
    """Wraps LIBERO OffScreenRenderEnv behind VLA-Guard's BaseSandboxEnv protocol.

    Action space: 7-DoF OSC_POSE [dx, dy, dz, droll, dpitch, dyaw, gripper] where
    gripper=-1.0 opens and gripper=+1.0 closes (standard robosuite Franka convention).
    """

    backend_name: str = "libero"
    action_dim: int = 7
    gripper_open_cmd: float = -1.0
    retreat_action_scale: float = 0.65
    reanchor_p_gain: float = 10.0

    @property
    def robot_spec(self) -> RobotSpec:
        is_abs = self._control_mode == ControlMode.ABS_EEF_POSE
        return RobotSpec(
            name="franka_panda_osc_pose",
            control_mode=self._control_mode,
            control_hz=20.0,
            action_dim=self.action_dim,
            arm_count=1,
            gripper_indices=[-1],
            gripper_open_val=self.gripper_open_cmd,
            gripper_close_val=1.0,
            retreat_action_scale=0.04 if is_abs else self.retreat_action_scale,
            reanchor_p_gain=1.0 if is_abs else self.reanchor_p_gain,
            ori_p_gain=2.5,
            ori_action_clip=0.5,
            camera_names=["overview", "wrist"],
            supports_object_shift=True,
            supports_gripper_slip=True,
        )

    def __init__(
        self,
        suite_name: str = "libero_spatial",
        camera_resolution: int = 256,
        max_steps: int = 300,
        rotate_180: bool = True,
        settle_steps: int = 10,
        control_mode: ControlMode | str = ControlMode.DELTA_EEF_OSC,
        env_factory: Callable[[str, int], tuple[Any, str]] | None = None,
    ) -> None:
        self.suite_name = suite_name
        self.camera_resolution = camera_resolution
        self.max_steps = max_steps
        self.rotate_180 = rotate_180
        self.settle_steps = settle_steps
        self._control_mode = (
            control_mode
            if isinstance(control_mode, ControlMode)
            else ControlMode(str(control_mode).strip().lower())
        )
        self._env_factory = env_factory

        self._env: Any = None
        self._task_language: str = ""
        self._step: int = 0
        self._slip_override_steps: int = 0
        self._table_z_est: float | None = None
        self._cached_cam_intrinsics: dict[str, float] | None = None
        self._cached_cam_extrinsics: dict[str, Any] | None = None
        self._last_raw_obs: dict[str, Any] = {}

    def _build_real_libero_env(self, task_selector: str, seed: int) -> tuple[Any, str]:
        try:
            from libero.libero import benchmark, get_libero_path
            from libero.libero.envs import OffScreenRenderEnv
        except ImportError as exc:
            raise RuntimeError(
                "LIBERO is not installed in this environment. "
                "Run scripts/setup_gpu_linux.sh on Ubuntu/AutoDL to install LIBERO + MuJoCo."
            ) from exc

        bench_dict = benchmark.get_benchmark_dict()
        if self.suite_name not in bench_dict:
            raise ValueError(f"Unknown LIBERO suite '{self.suite_name}'.")
        task_suite = bench_dict[self.suite_name]()

        task_id = 0
        if task_selector.isdigit():
            task_id = int(task_selector)
        else:
            norm_target = task_selector.replace("_", " ").strip().lower()
            for idx in range(task_suite.n_tasks):
                cand = task_suite.get_task(idx)
                if (
                    cand.name.lower() == task_selector.lower()
                    or cand.language.strip().lower() == norm_target
                ):
                    task_id = idx
                    break

        task = task_suite.get_task(task_id)
        bddl_file = os.path.join(
            get_libero_path("bddl_files"),
            task.problem_folder,
            task.bddl_file,
        )
        env = OffScreenRenderEnv(
            bddl_file_name=bddl_file,
            camera_heights=self.camera_resolution,
            camera_widths=self.camera_resolution,
        )
        env.seed(seed)
        init_states_path = os.path.join(
            get_libero_path("init_states"),
            task.problem_folder,
            task.init_states_file,
        )
        try:
            import torch

            init_states = torch.load(init_states_path, weights_only=False)
        except Exception:
            init_states = task_suite.get_task_init_states(task_id)
        env.reset()
        if len(init_states) > 0:
            env.set_init_state(init_states[seed % len(init_states)])
        return env, task.language

    def reset(self, task: str, seed: int = 0) -> Observation:
        self.close()
        if self._env_factory is not None:
            self._env, self._task_language = self._env_factory(task, seed)
            raw_obs = self._env.reset()
        else:
            self._env, self._task_language = self._build_real_libero_env(task, seed)
            # Let objects settle under gravity for a few zero-action steps
            dummy = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, self.gripper_open_cmd]
            raw_obs = {}
            for _ in range(self.settle_steps):
                raw_obs, _, _, _ = self._env.step(dummy)
            if self._control_mode == ControlMode.ABS_EEF_POSE:
                robots = getattr(self._env, "robots", None) or getattr(
                    getattr(self._env, "env", None), "robots", None
                )
                if robots:
                    for robot in robots:
                        if hasattr(robot, "controller"):
                            robot.controller.use_delta = False

        self._step = 0
        self._slip_override_steps = 0
        self._table_z_est = None
        self._cached_cam_intrinsics = None
        self._cached_cam_extrinsics = None
        self._last_raw_obs = raw_obs
        return self._to_observation(raw_obs)

    def step(self, action: list[float]) -> tuple[Observation, bool, dict[str, object]]:
        if self._env is None:
            raise RuntimeError("Call reset() before step().")
        self._step += 1

        cmd = list(action)
        if len(cmd) == 4:
            # Lift 4-DoF helper action into 7-DoF OSC_POSE
            cmd = [cmd[0], cmd[1], cmd[2], 0.0, 0.0, 0.0, cmd[3]]

        if self._slip_override_steps > 0:
            self._slip_override_steps -= 1
            cmd = [0.015, -0.015, 0.0, 0.0, 0.0, 0.0, self.gripper_open_cmd]

        raw_obs, reward, env_done, raw_info = self._env.step(cmd)
        self._last_raw_obs = raw_obs

        success = bool(
            (hasattr(self._env, "check_success") and self._env.check_success())
            or reward >= 1.0
            or (isinstance(raw_info, dict) and raw_info.get("success", False))
        )
        done = bool(success or env_done or self._step >= self.max_steps)
        info: dict[str, object] = {
            "success": success,
            "reward": float(reward),
            "env_done": bool(env_done),
        }
        return self._to_observation(raw_obs), done, info

    def apply_object_shift(self, delta_xyz: tuple[float, float, float]) -> None:
        """Shift the primary manipulated free-joint object in MuJoCo state mid-episode."""
        if self._env is None or not hasattr(self._env, "sim"):
            return
        sim = self._env.sim
        model = sim.model
        data = sim.data
        joint_names = getattr(model, "joint_names", ())

        candidates: list[tuple[str, int]] = []
        for jname in joint_names:
            lower = str(jname).lower()
            if any(skip in lower for skip in ("robot", "gripper", "panda", "table", "cabinet")):
                continue
            qpos_addr = model.get_joint_qpos_addr(jname)
            if isinstance(qpos_addr, tuple) and (qpos_addr[1] - qpos_addr[0]) == 7:
                candidates.append((str(jname), qpos_addr[0]))

        if not candidates:
            return

        # Prefer a free-joint object whose name matches keywords in the task instruction
        lang_tokens = {
            tok.strip(".,") for tok in self._task_language.lower().split() if len(tok) > 2
        }
        chosen_start = candidates[0][1]
        for jname, start in candidates:
            j_lower = jname.lower()
            if any(tok in j_lower for tok in lang_tokens):
                chosen_start = start
                break

        data.qpos[chosen_start : chosen_start + 3] += np.asarray(delta_xyz, dtype=np.float64)
        sim.forward()

    def force_gripper_slip(self) -> None:
        """Trigger a 2-step open-gripper slip override during the next environment steps."""
        self._slip_override_steps = 2

    def close(self) -> None:
        if self._env is not None and hasattr(self._env, "close"):
            self._env.close()
        self._env = None

    def _orient_image(self, img: np.ndarray | None) -> np.ndarray | None:
        if img is None:
            return None
        arr = np.asarray(img, dtype=np.uint8)
        return arr[::-1, ::-1].copy() if self.rotate_180 else arr.copy()

    def _to_observation(self, raw: dict[str, Any]) -> Observation:
        ee_pos_arr = np.asarray(raw.get("robot0_eef_pos", [0.0, 0.0, 0.2]), dtype=np.float64)
        ee_quat = np.asarray(raw.get("robot0_eef_quat", [0.0, 0.0, 0.0, 1.0]), dtype=np.float64)
        gripper_qpos = np.asarray(raw.get("robot0_gripper_qpos", [0.04, -0.04]), dtype=np.float64)

        axis_angle = quat_to_axis_angle(ee_quat)
        state_8d = np.concatenate([ee_pos_arr[:3], axis_angle[:3], gripper_qpos[:2]]).tolist()
        gripper_width = normalize_franka_gripper(gripper_qpos)

        overview = self._orient_image(raw.get("agentview_image"))
        wrist = self._orient_image(raw.get("robot0_eye_in_hand_image"))

        images: dict[str, Any] = {}
        if overview is not None:
            images["overview"] = overview
        if wrist is not None:
            images["wrist"] = wrist

        ee_ori_mat = None
        robots = getattr(self._env, "robots", None) or getattr(
            getattr(self._env, "env", None), "robots", None
        )
        if robots and hasattr(robots[0], "controller"):
            mat = getattr(robots[0].controller, "ee_ori_mat", None)
            if mat is not None:
                ee_ori_mat = np.asarray(mat, dtype=np.float64).tolist()

        # In ABS_EEF_POSE mode, express ee_ori in the exact controller.ee_ori_mat frame used by
        # robosuite OSC_POSE(use_delta=False) so PerceptionGate hold & RecoveryFSM match 1:1.
        if self._control_mode == ControlMode.ABS_EEF_POSE and ee_ori_mat is not None:
            ee_ori_vec = _rotmat_to_axis_angle_exact(np.asarray(ee_ori_mat, dtype=np.float64))
        else:
            ee_ori_vec = axis_angle

        if self._table_z_est is None:
            self._table_z_est = float(ee_pos_arr[2]) - 0.26
        cam_intr, cam_extr = self._get_overview_camera_calibration()

        return Observation(
            step=self._step,
            instruction=self._task_language,
            ee_pos=(float(ee_pos_arr[0]), float(ee_pos_arr[1]), float(ee_pos_arr[2])),
            ee_ori=(float(ee_ori_vec[0]), float(ee_ori_vec[1]), float(ee_ori_vec[2])),
            gripper_width=gripper_width,
            rgb_overview=overview,
            rgb_wrist=wrist,
            camera_intrinsics=cam_intr,
            camera_extrinsics=cam_extr,
            images=images,
            metadata={
                "state": state_8d,
                "ee_ori_mat": ee_ori_mat,
                "suite_name": self.suite_name,
                "grasped": 0.12 <= gripper_width <= 0.82,
            },
        )

    def _get_overview_camera_calibration(
        self,
    ) -> tuple[dict[str, float] | None, dict[str, Any] | None]:
        """Return static pinhole intrinsics & extrinsics of the fixed agentview camera."""
        if self._cached_cam_intrinsics is not None and self._cached_cam_extrinsics is not None:
            return self._cached_cam_intrinsics, self._cached_cam_extrinsics
        sim = getattr(self._env, "sim", None)
        if sim is None:
            return None, None
        try:
            cid = sim.model.camera_name2id("agentview")
            cam_pos = np.asarray(sim.data.cam_xpos[cid], dtype=np.float64)
            cam_mat = np.asarray(sim.data.cam_xmat[cid], dtype=np.float64).reshape(3, 3)
            fovy = float(sim.model.cam_fovy[cid])
        except Exception:
            return None, None

        res = float(self.camera_resolution)
        f = 0.5 * res / max(math.tan(math.radians(fovy) * 0.5), 1e-6)
        intr = {"fx": f, "fy": f, "cx": 0.5 * res, "cy": 0.5 * res, "width": res, "height": res}
        # MuJoCo cam_xmat cols = [right, up, back] in OpenGL bottom-up convention.
        # rotate_180 (arr[::-1, ::-1]) maps pixel +u -> -right, +v -> -up, forward -> -back.
        if self.rotate_180:
            r_world_cam = -cam_mat
        else:
            r_world_cam = np.column_stack([cam_mat[:, 0], cam_mat[:, 1], -cam_mat[:, 2]])
        extr: dict[str, Any] = {
            "R_world_cam": r_world_cam.tolist(),
            "t_world_cam": cam_pos.tolist(),
            "table_z": float(self._table_z_est) if self._table_z_est is not None else 0.90,
        }
        self._cached_cam_intrinsics = intr
        self._cached_cam_extrinsics = extr
        return intr, extr
