"""ROS2 Sim-to-Real Bridge adapter enabling zero-privileged-state deployment on real robots."""

from __future__ import annotations

import time
from typing import Any, Protocol

import numpy as np
from pydantic import BaseModel, Field

from vla_guard.sandbox.base import BaseSandboxEnv
from vla_guard.schemas import ControlMode, Observation, RobotSpec


class ROS2TopicConfig(BaseModel):
    """Topic names and control-rate settings for a ROS2 robot deployment."""

    node_name: str = "vla_guard_bridge"
    camera_topics: dict[str, str] = Field(
        default_factory=lambda: {
            "overview": "/camera/overview/image_raw",
            "wrist": "/camera/wrist/image_raw",
        }
    )
    ee_pose_topic: str = "/robot/ee_pose"
    joint_state_topic: str = "/joint_states"
    action_topic: str = "/vla_guard/action_cmd"
    estop_topic: str = "/vla_guard/estop"
    control_hz: float = Field(default=20.0, gt=0.0)


class ROS2Transport(Protocol):
    """Abstract transport layer decoupling ROS2SandboxEnv from live rclpy for CI testability."""

    def start(self) -> None: ...

    def get_latest_state(self) -> dict[str, Any]: ...

    def publish_action(self, action: list[float]) -> None: ...

    def publish_estop(self) -> None: ...

    def shutdown(self) -> None: ...


class InMemoryROS2Transport:
    """Deterministic in-memory ROS2 transport for offline unit tests and dry-run verification."""

    def __init__(self, initial_qpos: list[float] | None = None, action_dim: int = 7) -> None:
        self.started = False
        self.estopped = False
        self.published_actions: list[list[float]] = []
        self._ee_pos = np.array([0.0, 0.0, 0.30], dtype=np.float64)
        self._ee_ori = np.array([3.14, 0.0, 0.0], dtype=np.float64)
        self._qpos = list(initial_qpos or [0.0] * action_dim)
        self._gripper_width = 1.0

    def start(self) -> None:
        self.started = True
        self.estopped = False

    def get_latest_state(self) -> dict[str, Any]:
        frame = np.full((64, 64, 3), 128, dtype=np.uint8)
        return {
            "images": {"overview": frame, "wrist": frame.copy()},
            "ee_pos": tuple(self._ee_pos.tolist()),
            "ee_ori": tuple(self._ee_ori.tolist()),
            "qpos": list(self._qpos),
            "gripper_width": self._gripper_width,
            "success": False,
        }

    def publish_action(self, action: list[float]) -> None:
        self.published_actions.append(list(action))
        if len(action) >= 3:
            self._ee_pos += np.clip(np.asarray(action[:3], dtype=np.float64), -0.05, 0.05)
        if len(self._qpos) == len(action):
            self._qpos = [float(x) for x in action]

    def publish_estop(self) -> None:
        self.estopped = True

    def shutdown(self) -> None:
        self.started = False


class RclpyROS2Transport:
    """Live ROS2 rclpy transport (lazy-imported so non-ROS machines have zero rclpy dependency)."""

    def __init__(self, topics: ROS2TopicConfig) -> None:
        self.topics = topics
        self._node: Any = None
        self._action_pub: Any = None
        self._estop_pub: Any = None
        self._latest: dict[str, Any] = {
            "images": {},
            "ee_pos": (0.0, 0.0, 0.25),
            "ee_ori": (0.0, 0.0, 0.0),
            "qpos": [],
            "gripper_width": 1.0,
            "success": False,
        }

    def start(self) -> None:
        try:
            import rclpy
            from geometry_msgs.msg import PoseStamped
            from sensor_msgs.msg import Image as RosImage
            from sensor_msgs.msg import JointState
            from std_msgs.msg import Bool, Float64MultiArray
        except ImportError as exc:
            raise RuntimeError(
                "ROS2 Python packages (rclpy, sensor_msgs, geometry_msgs, std_msgs) are required "
                "for RclpyROS2Transport. Source your ROS2 setup.bash before launching VLA-Guard."
            ) from exc

        if not rclpy.ok():
            rclpy.init()
        self._node = rclpy.create_node(self.topics.node_name)
        self._action_pub = self._node.create_publisher(
            Float64MultiArray, self.topics.action_topic, 10
        )
        self._estop_pub = self._node.create_publisher(Bool, self.topics.estop_topic, 10)

        for cam_name, topic in self.topics.camera_topics.items():

            def _make_img_cb(name: str):  # type: ignore[no-untyped-def]
                def _cb(msg: Any) -> None:
                    arr = np.frombuffer(msg.data, dtype=np.uint8)
                    if msg.height > 0 and msg.width > 0:
                        channels = max(1, arr.size // (msg.height * msg.width))
                        arr = arr.reshape((msg.height, msg.width, channels))[..., :3]
                        self._latest["images"][name] = arr.copy()

                return _cb

            self._node.create_subscription(RosImage, topic, _make_img_cb(cam_name), 10)

        def _pose_cb(msg: Any) -> None:
            p = msg.pose.position
            self._latest["ee_pos"] = (float(p.x), float(p.y), float(p.z))

        def _joint_cb(msg: Any) -> None:
            self._latest["qpos"] = [float(x) for x in msg.position]

        self._node.create_subscription(PoseStamped, self.topics.ee_pose_topic, _pose_cb, 10)
        self._node.create_subscription(JointState, self.topics.joint_state_topic, _joint_cb, 10)

    def get_latest_state(self) -> dict[str, Any]:
        import rclpy

        if self._node is not None:
            rclpy.spin_once(self._node, timeout_sec=0.02)
        return self._latest

    def publish_action(self, action: list[float]) -> None:
        from std_msgs.msg import Float64MultiArray

        if self._action_pub is not None:
            msg = Float64MultiArray()
            msg.data = [float(x) for x in action]
            self._action_pub.publish(msg)

    def publish_estop(self) -> None:
        from std_msgs.msg import Bool

        if self._estop_pub is not None:
            msg = Bool()
            msg.data = True
            self._estop_pub.publish(msg)

    def shutdown(self) -> None:
        if self._node is not None:
            self.publish_estop()
            self._node.destroy_node()
            self._node = None


class ROS2SandboxEnv(BaseSandboxEnv):
    """Real-robot ROS2 sandbox exposing the exact same BaseSandboxEnv contract as simulators."""

    backend_name: str = "ros2"

    def __init__(
        self,
        topics: ROS2TopicConfig | None = None,
        robot_spec: RobotSpec | None = None,
        max_steps: int = 300,
        sleep_to_rate: bool = False,
        transport: ROS2Transport | None = None,
    ) -> None:
        self.topics = topics or ROS2TopicConfig()
        self._spec = robot_spec or RobotSpec(
            name="ros2_real_robot",
            control_mode=ControlMode.DELTA_EEF_OSC,
            control_hz=self.topics.control_hz,
            action_dim=7,
            arm_count=1,
            gripper_indices=[-1],
            gripper_open_val=1.0,
            gripper_close_val=0.0,
            retreat_action_scale=0.05,
            reanchor_p_gain=1.5,
            camera_names=list(self.topics.camera_topics.keys()),
            supports_object_shift=False,
            supports_gripper_slip=False,
        )
        self.max_steps = max_steps
        self.sleep_to_rate = sleep_to_rate
        self.transport: ROS2Transport = transport or RclpyROS2Transport(self.topics)
        self._task = ""
        self._step = 0

    @property
    def action_dim(self) -> int:  # type: ignore[override]
        return self._spec.action_dim

    @property
    def gripper_open_cmd(self) -> float:  # type: ignore[override]
        return self._spec.gripper_open_val

    @property
    def retreat_action_scale(self) -> float:  # type: ignore[override]
        return self._spec.retreat_action_scale

    @property
    def reanchor_p_gain(self) -> float:  # type: ignore[override]
        return self._spec.reanchor_p_gain

    @property
    def robot_spec(self) -> RobotSpec:
        return self._spec

    def reset(self, task: str, seed: int = 0) -> Observation:
        _ = seed
        self._task = task
        self._step = 0
        self.transport.start()
        return self._read_obs()

    def step(self, action: list[float]) -> tuple[Observation, bool, dict[str, object]]:
        self._step += 1
        self.transport.publish_action(action)
        if self.sleep_to_rate and self._spec.control_hz > 0:
            time.sleep(1.0 / self._spec.control_hz)
        obs = self._read_obs()
        success = bool(obs.metadata.get("success", False))
        done = bool(success or self._step >= self.max_steps)
        return obs, done, {"success": success, "env_done": False}

    def emergency_stop(self) -> None:
        """Broadcast hardware E-STOP when RecoveryFSM enters ABORTED_SAFE."""
        self.transport.publish_estop()

    def close(self) -> None:
        self.transport.shutdown()

    def _read_obs(self) -> Observation:
        raw = self.transport.get_latest_state()
        images = dict(raw.get("images") or {})
        ee_pos_raw = raw.get("ee_pos", (0.0, 0.0, 0.25))
        ee_ori_raw = raw.get("ee_ori")
        qpos_raw = raw.get("qpos")
        return Observation(
            step=self._step,
            instruction=self._task,
            ee_pos=(float(ee_pos_raw[0]), float(ee_pos_raw[1]), float(ee_pos_raw[2])),
            ee_ori=(
                (float(ee_ori_raw[0]), float(ee_ori_raw[1]), float(ee_ori_raw[2]))
                if ee_ori_raw is not None and len(ee_ori_raw) >= 3
                else None
            ),
            qpos=[float(x) for x in qpos_raw] if qpos_raw else None,
            gripper_width=float(np.clip(raw.get("gripper_width", 1.0), 0.0, 1.0)),
            images=images,
            metadata={
                "success": bool(raw.get("success", False)),
                "backend": self.backend_name,
            },
        )
