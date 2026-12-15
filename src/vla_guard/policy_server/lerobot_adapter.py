"""Generic Hugging Face LeRobot policy adapter (SmolVLA, ACT, Diffusion, Pi0, VQ-BeT, etc.)."""

from __future__ import annotations

import json
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

from vla_guard.guard.recovery_fsm import _axis_angle_to_rotmat
from vla_guard.policy_server.base import BasePolicy
from vla_guard.schemas import ActionChunk, Observation

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


def _rotmat_to_quat_xyzw(R: np.ndarray) -> np.ndarray:
    """Sign-exact rotation matrix -> unit quaternion [x, y, z, w] (safe at theta == pi)."""
    m = np.asarray(R, dtype=np.float64)
    tr = float(m[0, 0] + m[1, 1] + m[2, 2])
    if tr > 0.0:
        s = np.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    q = np.array([x, y, z, w], dtype=np.float64)
    return q / max(float(np.linalg.norm(q)), 1e-12)


def _rot6d_to_axis_angle(rot6d: np.ndarray) -> np.ndarray:
    """Gram-Schmidt orthonormalize 6D rotation [col1(3), col2(3)] -> sign-exact 3D axis-angle."""
    a1 = np.asarray(rot6d[:3], dtype=np.float64)
    a2 = np.asarray(rot6d[3:6], dtype=np.float64)
    b1 = a1 / (float(np.linalg.norm(a1)) + 1e-6)
    b2_orth = a2 - float(np.dot(b1, a2)) * b1
    b2 = b2_orth / (float(np.linalg.norm(b2_orth)) + 1e-6)
    b3 = np.cross(b1, b2)
    rot_mat = np.stack([b1, b2, b3], axis=1)
    q = _rotmat_to_quat_xyzw(rot_mat)
    w = float(np.clip(q[3], -1.0, 1.0))
    den = float(np.sqrt(max(0.0, 1.0 - w * w)))
    if den < 1e-6:
        return np.zeros(3, dtype=np.float64)
    return (q[:3] / den) * (2.0 * float(np.arccos(w)))


def _resolve_lerobot_policy_cls(policy_type: str | None, model_id: str) -> tuple[Any, str]:
    """Dynamically resolve any LeRobot PreTrainedPolicy class from policy_type or config.json."""
    resolved_type = (policy_type or "").strip().lower()

    if not resolved_type or resolved_type == "auto":
        # Try inspecting local config.json or HF Hub config.json for the `type` field
        local_cfg = Path(model_id) / "config.json"
        if local_cfg.is_file():
            try:
                resolved_type = str(
                    json.loads(local_cfg.read_text(encoding="utf-8")).get("type", "")
                )
            except Exception:
                resolved_type = ""
        else:
            try:
                from huggingface_hub import hf_hub_download

                cfg_file = Path(hf_hub_download(repo_id=model_id, filename="config.json"))
                resolved_type = str(
                    json.loads(cfg_file.read_text(encoding="utf-8")).get("type", "")
                )
            except Exception:
                resolved_type = ""

    if not resolved_type:
        lower_id = model_id.lower()
        for cand in (
            "smolvla",
            "xvla",
            "pi05",
            "pi0fast",
            "pi0",
            "act",
            "diffusion",
            "vqbet",
            "tdmpc",
        ):
            if cand in lower_id:
                resolved_type = cand
                break
        else:
            resolved_type = "smolvla"

    # Prefer official LeRobot factory when available
    try:
        from lerobot.policies.factory import get_policy_class

        return get_policy_class(resolved_type), resolved_type
    except Exception:
        pass

    # Legacy module layout fallback for older LeRobot versions
    module_map = {
        "smolvla": ("smolvla", "SmolVLAPolicy"),
        "act": ("act", "ACTPolicy"),
        "diffusion": ("diffusion", "DiffusionPolicy"),
        "pi0": ("pi0", "PI0Policy"),
        "vqbet": ("vqbet", "VQBeTPolicy"),
        "tdmpc": ("tdmpc", "TDMPCPolicy"),
    }
    submod, cls_name = module_map.get(resolved_type, ("smolvla", "SmolVLAPolicy"))
    for prefix in ("lerobot.policies", "lerobot.common.policies"):
        try:
            mod = __import__(f"{prefix}.{submod}.modeling_{submod}", fromlist=[cls_name])
            return getattr(mod, cls_name), resolved_type
        except ImportError:
            continue

    raise ImportError(
        f"Could not import LeRobot policy class for type='{resolved_type}'. "
        "Install with: uv sync --extra policy-lerobot"
    )


def _load_pre_post_processors(policy_config: Any, model_id: str, device: str) -> tuple[Any, Any]:
    """Load official LeRobot pre/post processors if available in the installed version."""
    try:
        from lerobot.policies.factory import make_pre_post_processors

        return make_pre_post_processors(
            policy_config,
            model_id,
            preprocessor_overrides={"device_processor": {"device": device}},
        )
    except Exception:
        return None, None


class LeRobotPolicyAdapter(BasePolicy):
    """Unified adapter serving any LeRobot policy (SmolVLA, ACT, Diffusion, Pi0, VQ-BeT).

    Automatically discovers camera keys, state keys, and output action dimensions from
    ``policy.config.input_features`` / ``output_features`` so diverse embodiments and multi-camera
    setups work without manual code edits.
    """

    def __init__(
        self,
        model_id: str = "lerobot/smolvla_libero",
        policy_type: str = "auto",
        device: str = "cuda",
        dtype: str = "bfloat16",
        chunk_return_steps: int | None = None,
        camera_key_map: dict[str, str] | None = None,
        injected_policy: Any | None = None,
        injected_torch: Any | None = None,
    ) -> None:
        self.model_id = model_id
        self.policy_type = policy_type
        self.device = device
        self.dtype = dtype
        self.chunk_return_steps = chunk_return_steps
        self.camera_key_map = dict(camera_key_map or {})
        self._policy = injected_policy
        self._torch = injected_torch
        self._preprocess: Any = None
        self._postprocess: Any = None
        self._image_keys: list[str] = []
        self._state_key: str = "observation.state"
        self._is_xvla_ee6d: bool = False
        self.action_dim: int = 7
        self._action_queue: deque[list[float]] = deque()

        if self._policy is not None:
            self._discover_feature_keys()

    def load(self) -> None:
        """Eagerly load pretrained weights onto target device (used by policy server startup)."""
        self._ensure_loaded()

    def _ensure_loaded(self) -> None:
        if self._policy is not None:
            return
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError(
                "PyTorch and LeRobot are required for LeRobotPolicyAdapter. "
                "Install with: uv sync --extra policy-lerobot"
            ) from exc

        self._torch = torch
        resolved_device = (
            self.device if (self.device == "cpu" or torch.cuda.is_available()) else "cpu"
        )
        self.device = resolved_device

        policy_cls, resolved_type = _resolve_lerobot_policy_cls(self.policy_type, self.model_id)
        self.policy_type = resolved_type
        self._policy = policy_cls.from_pretrained(self.model_id).to(resolved_device).eval()
        self._preprocess, self._postprocess = _load_pre_post_processors(
            self._policy.config, self.model_id, resolved_device
        )
        self._discover_feature_keys()

    def _discover_feature_keys(self) -> None:
        """Inspect policy input/output features to infer camera keys, state key, and action_dim."""
        cfg = getattr(self._policy, "config", None)
        input_features = getattr(cfg, "input_features", None)
        if isinstance(input_features, dict):
            img_keys = [k for k in input_features if "image" in k or "camera" in k]
            self._image_keys = img_keys or ["observation.images.image", "observation.images.image2"]
            state_keys = [k for k in input_features if "state" in k]
            if state_keys:
                self._state_key = state_keys[0]
        else:
            self._image_keys = ["observation.images.image", "observation.images.image2"]
            self._state_key = "observation.state"

        output_features = getattr(cfg, "output_features", None)
        if isinstance(output_features, dict):
            act_feat = output_features.get("action")
            shape = getattr(act_feat, "shape", None) if act_feat is not None else None
            if shape and len(shape) >= 1:
                self.action_dim = int(shape[-1])
        self._is_xvla_ee6d = (
            self.policy_type == "xvla" and getattr(cfg, "action_mode", "") == "ee6d"
        )
        if self._is_xvla_ee6d:
            self.action_dim = 7
            self.control_mode = "abs_eef_pose"

    def reset(self) -> None:
        self._action_queue.clear()
        if self._policy is not None and hasattr(self._policy, "reset"):
            self._policy.reset()

    def flush_chunks(self) -> None:
        """Flush both adapter buffer and policy internal action-chunk queue on recovery."""
        self.reset()

    def act(self, obs: Observation, instruction: str) -> tuple[list[float], float]:
        """Serve buffered actions from the latest chunk before querying GPU again."""
        if not self._action_queue:
            chunk = self.predict_chunk(obs, instruction)
            self._action_queue.extend(chunk.actions)
            return self._action_queue.popleft(), chunk.latency_ms
        return self._action_queue.popleft(), 0.0

    def build_policy_batch(self, obs: Observation, instruction: str) -> dict[str, Any]:
        """Convert a multi-camera Observation into a LeRobot-compatible observation dictionary."""
        torch = self._torch
        batch: dict[str, Any] = {"task": [instruction]}
        available_images = obs.all_images()

        def _img_to_tensor(arr: np.ndarray | None, normalize_imagenet: bool = False) -> Any:
            target_hw = (224, 224) if self._is_xvla_ee6d else None
            if arr is None:
                h, w = target_hw or (256, 256)
                arr = np.zeros((h, w, 3), dtype=np.uint8)
            elif target_hw is not None and (arr.shape[0], arr.shape[1]) != target_hw:
                from PIL import Image

                arr = np.asarray(
                    Image.fromarray(np.asarray(arr, dtype=np.uint8)).resize(
                        (target_hw[1], target_hw[0]), Image.Resampling.BILINEAR
                    ),
                    dtype=np.uint8,
                )
            rgb = np.asarray(arr, dtype=np.float32) / 255.0
            chw = np.transpose(rgb, (2, 0, 1))[None, ...]  # (1, C, H, W)
            if normalize_imagenet:
                chw = (chw - _IMAGENET_MEAN) / _IMAGENET_STD
            if torch is not None:
                return torch.from_numpy(chw).to(self.device)
            return chw

        # 1. Apply explicit camera_key_map (obs_cam_name -> policy_input_key)
        assigned_policy_keys: set[str] = set()
        for obs_cam, pol_key in self.camera_key_map.items():
            frame = available_images.get(obs_cam)
            if frame is None and obs_cam == "overview":
                frame = obs.rgb_overview
            elif frame is None and obs_cam == "wrist":
                frame = obs.rgb_wrist
            batch[pol_key] = _img_to_tensor(frame)
            assigned_policy_keys.add(pol_key)

        # 2. Auto-map any remaining policy image keys from available observation cameras
        ordered_obs_frames: list[np.ndarray | None] = []
        if obs.rgb_overview is not None:
            ordered_obs_frames.append(obs.rgb_overview)
        if obs.rgb_wrist is not None:
            ordered_obs_frames.append(obs.rgb_wrist)
        for cam_name, frame in available_images.items():
            if cam_name not in ("overview", "wrist"):
                ordered_obs_frames.append(frame)

        for idx, pol_key in enumerate(self._image_keys):
            if pol_key in assigned_policy_keys:
                continue
            # Preserve explicit empty_camera slots as zeros (required by XVLA / Pi0.5 / SmolVLA+)
            if "empty_camera" in pol_key:
                batch[pol_key] = _img_to_tensor(None, normalize_imagenet=self._is_xvla_ee6d)
                continue
            # Match by suffix name if present in obs.images (e.g. observation.images.top)
            suffix = pol_key.split(".")[-1]
            if suffix in available_images:
                frame = available_images[suffix]
            elif idx < len(ordered_obs_frames):
                frame = ordered_obs_frames[idx]
            elif ordered_obs_frames:
                frame = ordered_obs_frames[0]
            else:
                frame = None
            if self._is_xvla_ee6d and frame is not None and pol_key.endswith("image2"):
                # XVLA LiberoProcessorStep flips only overview (image), leaving wrist unflipped;
                # LiberoSandboxEnv pre-flips both cameras 180 deg, so unflip image2 for XVLA.
                frame = np.asarray(frame)[::-1, ::-1].copy()
            batch[pol_key] = _img_to_tensor(frame, normalize_imagenet=self._is_xvla_ee6d)

        # 3. Map proprioception state (XVLA ee6d 20D, metadata["state"], qpos, or EE fallback)
        if self._is_xvla_ee6d:
            raw_mat = obs.metadata.get("ee_ori_mat")
            if raw_mat is not None:
                rot_mat = np.asarray(raw_mat, dtype=np.float64).reshape(3, 3)
            else:
                ori = np.asarray(obs.ee_ori or (0.0, 0.0, 0.0), dtype=np.float64)
                rot_mat = _axis_angle_to_rotmat(ori)
            rot6d = np.concatenate([rot_mat[:, 0], rot_mat[:, 1]], axis=0)
            proprio10 = np.concatenate(
                [np.asarray(obs.ee_pos, dtype=np.float64), rot6d, np.array([0.0])], axis=0
            )
            raw_state = np.concatenate([proprio10, np.zeros(10, dtype=np.float64)], axis=0).tolist()
        else:
            raw_state = obs.metadata.get("state")
        if raw_state is None and obs.qpos is not None:
            raw_state = obs.qpos
        if raw_state is None:
            ori = obs.ee_ori or (0.0, 0.0, 0.0)
            raw_state = [
                obs.ee_pos[0],
                obs.ee_pos[1],
                obs.ee_pos[2],
                ori[0],
                ori[1],
                ori[2],
                obs.gripper_width,
                -obs.gripper_width,
            ]
        state_arr = np.asarray(raw_state, dtype=np.float32)[None, ...]
        batch[self._state_key] = (
            torch.from_numpy(state_arr).to(self.device) if torch is not None else state_arr
        )
        return batch

    def _resolve_chunk_steps(self) -> int:
        if self.chunk_return_steps is not None:
            return max(1, self.chunk_return_steps)
        n_steps = getattr(getattr(self._policy, "config", None), "n_action_steps", None)
        if isinstance(n_steps, int) and n_steps >= 1:
            return n_steps
        return 1

    def predict_chunk(self, obs: Observation, instruction: str) -> ActionChunk:
        self._ensure_loaded()
        t0 = time.perf_counter()
        batch = self.build_policy_batch(obs, instruction)
        if self._preprocess is not None:
            batch = self._preprocess(batch)

        n_steps = self._resolve_chunk_steps()
        torch = self._torch
        actions: list[list[float]] = []

        for _ in range(n_steps):
            if torch is not None:
                use_amp = self.device.startswith("cuda") and self.dtype in ("bfloat16", "float16")
                amp_dtype = torch.bfloat16 if self.dtype == "bfloat16" else torch.float16
                with torch.inference_mode():
                    if use_amp:
                        with torch.amp.autocast("cuda", dtype=amp_dtype):
                            raw_action = self._policy.select_action(batch)
                    else:
                        raw_action = self._policy.select_action(batch)
            else:
                raw_action = self._policy.select_action(batch)

            if self._postprocess is not None:
                raw_action = self._postprocess(raw_action)

            action_np = (
                raw_action.detach().cpu().numpy()
                if hasattr(raw_action, "detach")
                else np.asarray(raw_action)
            )
            if action_np.ndim > 1:
                action_np = action_np[0]
            if self._is_xvla_ee6d and action_np.size >= 10:
                target_xyz = action_np[:3].astype(np.float64)
                target_aa = _rot6d_to_axis_angle(action_np[3:9])
                grip = 1.0 if float(action_np[9]) > 0.5 else -1.0
                actions.append(
                    [
                        float(target_xyz[0]),
                        float(target_xyz[1]),
                        float(target_xyz[2]),
                        float(target_aa[0]),
                        float(target_aa[1]),
                        float(target_aa[2]),
                        grip,
                    ]
                )
            else:
                actions.append(action_np.astype(float).tolist())

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return ActionChunk(
            actions=actions,
            latency_ms=round(latency_ms, 3),
            model_name=self.model_id,
        )
