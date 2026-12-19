"""MuJoCo-backed Sim-Only RobotBackend with grasp attachment, dynamic ACM, and UDP streaming."""

from __future__ import annotations

import json
import math
import socket
import threading
import time
from typing import Any

import mujoco
import numpy as np

from lerua.core.types import AttachedPayload, ControlMode, JointTrajectory, RobotState
from lerua.sim.ik_solver import euler_xyz_to_rotmat, rotmat_to_quat_wxyz
from lerua.sim.mujoco_shadow import MuJoCoShadowSim
from lerua.sim.scene_inspector import (
    SceneObjectSpec,
    discover_freejoint_objects,
    extract_table_bounds,
)

DEFAULT_VIEWER_UDP_HOST = "127.0.0.1"
DEFAULT_VIEWER_UDP_PORT = 19876


class MockSimRobotBackend:
    """Sim-Only RobotBackend synchronized with a MuJoCoShadowSim scene.

    Dynamically discovers all movable `<freejoint>` objects and tabletop height from
    the loaded MJCF model, supports full SE(3) kinematic object attachment, and streams
    world `qpos` over localhost UDP so `scripts/live_viewer.py` (or UE5) renders live motion.
    """

    def __init__(
        self,
        shadow_sim: MuJoCoShadowSim,
        enable_viewer: bool = False,
        udp_host: str = DEFAULT_VIEWER_UDP_HOST,
        udp_port: int = DEFAULT_VIEWER_UDP_PORT,
        scene_cfg: dict[str, Any] | None = None,
    ) -> None:
        self._shadow = shadow_sim
        self._model = shadow_sim.model
        self._data = mujoco.MjData(self._model)
        self._connected = False
        self._estopped = False
        self._estop_reason = ""

        self._enable_viewer = enable_viewer
        self._udp_addr = (udp_host, udp_port)
        self._udp_sock: socket.socket | None = None
        self._state_lock = threading.Lock()

        # Dynamically discover manipulable freejoint objects and tabletop height from MJCF
        self._table_surface_z, _ = extract_table_bounds(self._model)
        discovered = discover_freejoint_objects(self._model, scene_cfg=scene_cfg)
        self._graspable: dict[str, SceneObjectSpec] = {
            spec.body_name: spec for spec in discovered
        }

        self._attached_body_name: str | None = None
        self._attached_payload: AttachedPayload | None = None
        self._attach_local_pos = np.zeros(3, dtype=np.float64)
        self._attach_local_rot = np.eye(3, dtype=np.float64)

        self._joints = list(shadow_sim._current_joints)
        self._gripper_ratio = shadow_sim._current_gripper_ratio
        self._sync_data()

    @property
    def is_estopped(self) -> bool:
        return self._estopped

    @property
    def attached_object(self) -> str | None:
        return self._attached_body_name

    @property
    def mj_data(self) -> mujoco.MjData:
        """Expose live simulated MuJoCo state for SimPerceptionPipeline."""
        return self._data

    def _broadcast_udp(self) -> None:
        if not self._enable_viewer or self._udp_sock is None:
            return
        payload = json.dumps(
            {
                "type": "state",
                "joints": self._joints,
                "gripper_width_ratio": self._gripper_ratio,
                "qpos": self._data.qpos.tolist(),
                "attached_object": self._attached_body_name,
                "timestamp": time.time(),
            }
        ).encode("utf-8")
        try:
            self._udp_sock.sendto(payload, self._udp_addr)
        except OSError:
            pass

    def emit_event(self, event: dict[str, object]) -> None:
        """Broadcast a structured LLM command / Shadow-Sim event to live_viewer.py over UDP."""
        if not self._enable_viewer or self._udp_sock is None:
            return
        payload = json.dumps({"type": "event", **event}, ensure_ascii=False).encode("utf-8")
        try:
            self._udp_sock.sendto(payload, self._udp_addr)
        except OSError:
            pass

    def _sync_data(self) -> None:
        with self._state_lock:
            self._data.qpos[self._shadow.ik.qpos_adrs] = self._joints
            g_min, g_max = self._shadow._gripper_range
            g_val = g_min + float(np.clip(self._gripper_ratio, 0.0, 1.0)) * (g_max - g_min)
            self._data.qpos[self._shadow._gripper_qpos_adr] = g_val
            self._data.qpos[self._shadow._gripper_left_adr] = g_val
            self._data.qpos[self._shadow._gripper_right_adr] = g_val
            mujoco.mj_forward(self._model, self._data)

            # Carry attached object smoothly with TCP in full SE(3) (position + quaternion)
            # Note: mid-air Z is NOT artificially clamped so kinematics match Shadow-Sim 1:1.
            if self._attached_body_name is not None and self._attached_body_name in self._graspable:
                qadr = self._graspable[self._attached_body_name].qpos_adr
                tcp_pos = self._data.site_xpos[self._shadow.ik.tcp_site_id]
                tcp_rot = self._data.site_xmat[self._shadow.ik.tcp_site_id].reshape(3, 3)
                new_pos = tcp_pos + tcp_rot @ self._attach_local_pos
                new_rot = tcp_rot @ self._attach_local_rot
                self._data.qpos[qadr : qadr + 3] = new_pos
                self._data.qpos[qadr + 3 : qadr + 7] = rotmat_to_quat_wxyz(new_rot)
                mujoco.mj_forward(self._model, self._data)

            self._broadcast_udp()

    def _try_attach_object(self) -> str | None:
        """Attach nearest graspable object within gripper capture zone (exposed via RobotState)."""
        tcp_pos = self._data.site_xpos[self._shadow.ik.tcp_site_id]
        tcp_rot = self._data.site_xmat[self._shadow.ik.tcp_site_id].reshape(3, 3)
        best_name: str | None = None
        best_dist = float("inf")

        for body_name, spec in self._graspable.items():
            obj_pos = self._data.xpos[spec.body_id]
            d_xy = float(np.linalg.norm(obj_pos[:2] - tcp_pos[:2]))
            d_z = abs(float(obj_pos[2] - tcp_pos[2]))
            if d_xy < 0.045 and d_z < 0.045:
                dist = float(np.linalg.norm(obj_pos - tcp_pos))
                if dist < best_dist:
                    best_dist = dist
                    best_name = body_name

        if best_name is not None:
            spec = self._graspable[best_name]
            obj_pos = self._data.xpos[spec.body_id]
            obj_rot = self._data.xmat[spec.body_id].reshape(3, 3)
            self._attached_body_name = best_name
            self._attach_local_pos = (tcp_rot.T @ (obj_pos - tcp_pos)).copy()
            self._attach_local_rot = (tcp_rot.T @ obj_rot).copy()
            loc_quat = rotmat_to_quat_wxyz(self._attach_local_rot)
            self._attached_payload = AttachedPayload(
                body_name=best_name,
                local_pos=(
                    float(self._attach_local_pos[0]),
                    float(self._attach_local_pos[1]),
                    float(self._attach_local_pos[2]),
                ),
                local_quat_wxyz=(
                    float(loc_quat[0]),
                    float(loc_quat[1]),
                    float(loc_quat[2]),
                    float(loc_quat[3]),
                ),
                half_extents_m=spec.half_extents_m,
            )
        return best_name

    def _compute_support_z(self, body_name: str, x: float, y: float) -> float:
        """Return tabletop height or top Z of any underlying object at (x, y) for clean stacking."""
        support_z = self._table_surface_z
        for other_name, spec in self._graspable.items():
            if other_name == body_name:
                continue
            other_pos = self._data.xpos[spec.body_id]
            # Check XY overlap (within ~4.5cm center-to-center distance)
            if abs(float(other_pos[0]) - x) < 0.045 and abs(float(other_pos[1]) - y) < 0.045:
                other_top = float(other_pos[2]) + spec.half_height_m
                support_z = max(support_z, other_top)
        return support_z

    def _release_attached_object(self) -> None:
        """Release grasped object flat onto the tabletop/stack while preserving planar yaw."""
        if self._attached_body_name is None:
            return
        body_name = self._attached_body_name
        if body_name in self._graspable:
            spec = self._graspable[body_name]
            qadr = spec.qpos_adr
            obj_x = float(self._data.qpos[qadr])
            obj_y = float(self._data.qpos[qadr + 1])
            support_z = self._compute_support_z(body_name, obj_x, obj_y)
            self._data.qpos[qadr + 2] = support_z + spec.half_height_m

            # Project orientation to flat tabletop rest preserving the object's planar yaw
            obj_rot = self._data.xmat[spec.body_id].reshape(3, 3)
            planar_yaw = math.atan2(float(obj_rot[1, 0]), float(obj_rot[0, 0]))
            flat_rot = euler_xyz_to_rotmat(0.0, 0.0, planar_yaw)
            self._data.qpos[qadr + 3 : qadr + 7] = rotmat_to_quat_wxyz(flat_rot)

        self._attached_body_name = None
        self._attached_payload = None
        self._attach_local_pos = np.zeros(3, dtype=np.float64)
        self._attach_local_rot = np.eye(3, dtype=np.float64)

    def connect(self) -> None:
        self._connected = True
        self._estopped = False
        self._estop_reason = ""
        if self._enable_viewer and self._udp_sock is None:
            self._udp_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sync_data()

    def disconnect(self) -> None:
        self._connected = False
        if self._udp_sock is not None:
            try:
                self._udp_sock.close()
            except OSError:
                pass
            self._udp_sock = None

    def clear_estop(self) -> None:
        self._estopped = False
        self._estop_reason = ""

    def get_state(self) -> RobotState:
        with self._state_lock:
            joints_copy = list(self._joints)
            gripper_copy = self._gripper_ratio
            payload_copy = (
                self._attached_payload.model_copy() if self._attached_payload is not None else None
            )
        ee_pose = self._shadow.ik.forward_kinematics(joints_copy)
        return RobotState(
            timestamp=time.time(),
            joint_positions=joints_copy,
            joint_velocities=[0.0] * len(joints_copy),
            ee_pose=ee_pose,
            gripper_width_ratio=gripper_copy,
            mode=ControlMode.SIM_ONLY,
            is_moving=False,
            attached_payload=payload_copy,
        )

    def execute_trajectory(self, trajectory: JointTrajectory) -> RobotState:
        """Execute a Shadow-Sim verified trajectory in the simulated backend."""
        if self._estopped:
            raise RuntimeError(f"Robot is in E-STOP state: {self._estop_reason}")
        if not trajectory.positions:
            return self.get_state()

        step_dt = 1.0 / max(1.0, trajectory.control_hz)

        for q in trajectory.positions:
            if self._estopped:
                break
            self._joints = list(q)
            self._sync_data()
            if self._enable_viewer:
                time.sleep(step_dt)

        return self.get_state()

    def set_gripper(self, width_ratio: float, max_effort: float = 0.6) -> RobotState:
        if self._estopped:
            raise RuntimeError(f"Robot is in E-STOP state: {self._estop_reason}")
        _ = max_effort
        target = float(np.clip(width_ratio, 0.0, 1.0))

        if self._enable_viewer:
            start = self._gripper_ratio
            steps = 20
            for i in range(1, steps + 1):
                if self._estopped:
                    break
                self._gripper_ratio = start + (target - start) * (i / steps)
                self._sync_data()
                time.sleep(0.015)
        else:
            self._gripper_ratio = target
            self._sync_data()

        # Update grasp attachment & Shadow-Sim ACM after gripper reaches target width
        if target < 0.65 and self._attached_body_name is None:
            self._try_attach_object()
            self._sync_data()
        elif target >= 0.70 and self._attached_body_name is not None:
            self._release_attached_object()
            self._sync_data()

        return self.get_state()

    def emergency_stop(self, reason: str) -> None:
        self._estopped = True
        self._estop_reason = reason
