"""MuJoCo-based Shadow-Sim safety verifier for B601-RS / LeRobot arms.

Implements the authoritative pre-execution safety guardrail:
every RUA-generated trajectory is dry-run in an isolated MuJoCo digital twin
before any command is allowed to reach physical RobStride actuators.
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import yaml

from lerua.core.types import (
    AttachedPayload,
    CollisionDetail,
    ControlMode,
    JointTrajectory,
    OrientationMode,
    PerceptionObject,
    Pose3D,
    RobotState,
    SimCheckResult,
)
from lerua.sim.ik_solver import (
    MuJoCoIKSolver,
    euler_xyz_to_rotmat,
    interpolate_min_jerk,
    quat_wxyz_to_rotmat,
    rotmat_to_quat_wxyz,
)
from lerua.sim.scene_inspector import (
    body_collision_geoms,
    discover_freejoint_objects,
    extract_body_half_extents,
    extract_table_bounds,
    geom_local_half_extents,
)


class MuJoCoShadowSim:
    """Authoritative MuJoCo digital twin implementing the `ShadowSimulator` protocol."""

    def __init__(self, config_path: str | Path) -> None:
        self.config_path = Path(config_path).resolve()
        with self.config_path.open("r", encoding="utf-8") as f:
            self.cfg: dict[str, Any] = yaml.safe_load(f)

        # Resolve MJCF path relative to repo root (parent of configs/)
        repo_root = self.config_path.parent.parent
        mjcf_rel = self.cfg["robot"]["mjcf_scene"]
        self.mjcf_path = (repo_root / mjcf_rel).resolve()
        if not self.mjcf_path.exists():
            raise FileNotFoundError(f"MuJoCo scene not found: {self.mjcf_path}")

        self.model = mujoco.MjModel.from_xml_path(str(self.mjcf_path))
        self.data = mujoco.MjData(self.model)  # Isolated dry-run state

        self.arm_joint_names: list[str] = list(self.cfg["robot"]["arm_joints"])
        self.gripper_joint_name: str = self.cfg["robot"]["gripper_joint"]
        self.tcp_site_name: str = self.cfg["robot"].get("tcp_site", "tcp")
        sim_cfg = self.cfg["shadow_sim"]
        self.control_hz: float = float(sim_cfg.get("control_hz", 125.0))
        self.min_clearance_m: float = float(sim_cfg.get("min_clearance_m", 0.005))
        self.enforce_clearance_hard: bool = bool(sim_cfg.get("enforce_clearance_hard", False))
        self.penetration_tol_m: float = float(sim_cfg.get("penetration_tol_m", 0.0005))
        self.liftoff_grace_penetration_m: float = float(
            sim_cfg.get("liftoff_grace_penetration_m", 0.003)
        )
        self.check_payload_fence: bool = bool(sim_cfg.get("check_payload_fence", True))
        self.check_torque_limits: bool = bool(sim_cfg.get("check_torque_limits", True))
        self.workspace_fence: dict[str, list[float]] = sim_cfg["workspace_fence_m"]

        torque_cfg: dict[str, Any] = self.cfg["robot"].get("torque_limits_nm", {})
        self.torque_limits_nm = np.array(
            [float(torque_cfg.get(name, float("inf"))) for name in self.arm_joint_names],
            dtype=np.float64,
        )

        ik_cfg = self.cfg.get("ik", {})
        self.top_down_min_pitch_rad: float = float(ik_cfg.get("top_down_min_pitch_rad", 0.87))
        self.default_orientation_mode = OrientationMode(
            ik_cfg.get("default_orientation_mode", OrientationMode.POSITION_ONLY.value)
        )

        self.ik = MuJoCoIKSolver(
            model=self.model,
            arm_joint_names=self.arm_joint_names,
            tcp_site_name=self.tcp_site_name,
            pos_tol_m=float(ik_cfg.get("pos_tol_m", 0.005)),
            rot_tol_rad=float(ik_cfg.get("rot_tol_rad", 0.06)),
            max_iters=int(ik_cfg.get("max_iters", 240)),
            orientation_weight=float(ik_cfg.get("orientation_weight", 0.45)),
        )

        self._gripper_qpos_adr = int(
            self.model.jnt_qposadr[
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, self.gripper_joint_name)
            ]
        )
        self._gripper_left_adr = int(
            self.model.jnt_qposadr[
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "joint_left")
            ]
        )
        self._gripper_right_adr = int(
            self.model.jnt_qposadr[
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "joint_right")
            ]
        )
        self._gripper_range = tuple(self.cfg["robot"]["gripper_range_m"])

        # Identify all body IDs belonging to the robot subtree (rooted at base_link)
        self._base_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
        self._gripper_end_body_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "gripper_end"
        )
        self._robot_body_ids = self._collect_robot_body_ids("base_link")
        self._gripper_body_ids = self._collect_named_body_ids(
            ["gripper_end", "gripper_left", "gripper_right"]
        )

        # Index movable freejoint bodies (for sync_scene_objects) and collision geoms (for clearance)
        self._free_body_index = self._index_freejoint_bodies()
        self._robot_collision_geoms, self._env_collision_geoms = self._index_collision_geoms()
        self._table_top_z, self._table_xy_bounds = extract_table_bounds(self.model)

        self._attached_body_id: int | None = None
        self._attached_body_name: str | None = None
        self._attached_qpos_adr: int | None = None
        self._attached_local_pos: np.ndarray | None = None
        self._attached_local_rot: np.ndarray | None = None
        self._attached_payload: AttachedPayload | None = None
        self._payload_synced_from_state: bool = False

        self._current_joints = self._default_home_joints()
        self._current_gripper_ratio = 0.6
        self._sync_internal_qpos(self._current_joints, self._current_gripper_ratio)

    def _collect_named_body_ids(self, names: list[str]) -> set[int]:
        ids: set[int] = set()
        for name in names:
            bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
            if bid >= 0:
                ids.add(bid)
        return ids

    def _index_freejoint_bodies(self) -> dict[str, tuple[int, int]]:
        """Map normalized body names & labels to (body_id, freejoint qpos start adr)."""
        index: dict[str, tuple[int, int]] = {}
        scene_cfg = self.cfg.get("scene", {})
        for spec in discover_freejoint_objects(self.model, scene_cfg=scene_cfg):
            norm_name = spec.body_name.strip().lower()
            norm_label = spec.label.strip().lower()
            index[norm_name] = (spec.body_id, spec.qpos_adr)
            index[norm_name.replace("_", " ")] = (spec.body_id, spec.qpos_adr)
            index[norm_label] = (spec.body_id, spec.qpos_adr)
        return index

    def _index_collision_geoms(self) -> tuple[list[int], list[int]]:
        """Partition active collision geoms into robot-link geoms (excluding base) & env geoms."""
        robot_geoms: list[int] = []
        env_geoms: list[int] = []
        floor_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        for gid in range(self.model.ngeom):
            if self.model.geom_contype[gid] == 0 and self.model.geom_conaffinity[gid] == 0:
                continue
            bid = int(self.model.geom_bodyid[gid])
            if bid in self._robot_body_ids:
                if bid != self._base_body_id:
                    robot_geoms.append(gid)
            elif gid != floor_gid:
                env_geoms.append(gid)
        return robot_geoms, env_geoms

    def _body_collision_geoms(self, body_id: int) -> list[int]:
        return body_collision_geoms(self.model, body_id)

    def _extract_body_half_extents(self, body_id: int) -> tuple[float, float, float]:
        return extract_body_half_extents(self.model, body_id)

    def _compute_payload_world_aabb(self) -> tuple[np.ndarray, np.ndarray] | None:
        """Compute exact world-frame AABB of the rotated carried payload via |R_geom| @ half_extents."""
        if self._attached_body_id is None:
            return None
        gids = self._body_collision_geoms(self._attached_body_id)
        if not gids:
            return None
        mins: list[np.ndarray] = []
        maxs: list[np.ndarray] = []
        for gid in gids:
            pos = self.data.geom_xpos[gid]
            rot = self.data.geom_xmat[gid].reshape(3, 3)
            half = geom_local_half_extents(self.model, gid)
            world_r = np.abs(rot) @ half
            mins.append(pos - world_r)
            maxs.append(pos + world_r)
        return np.min(mins, axis=0), np.max(maxs, axis=0)

    def attach_payload(
        self,
        body_name: str,
        local_pos: tuple[float, float, float] | None = None,
        local_quat_wxyz: tuple[float, float, float, float] | None = None,
    ) -> AttachedPayload | None:
        """Attach a grasped scene body to the TCP, auto-deriving relative SE(3) if omitted."""
        bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        if bid < 0:
            self.detach_payload()
            return None

        mujoco.mj_forward(self.model, self.data)
        tcp_pos = self.data.site_xpos[self.ik.tcp_site_id]
        tcp_rot = self.data.site_xmat[self.ik.tcp_site_id].reshape(3, 3)
        obj_pos = self.data.xpos[bid]
        obj_rot = self.data.xmat[bid].reshape(3, 3)

        if local_pos is None:
            loc_p = (tcp_rot.T @ (obj_pos - tcp_pos)).astype(np.float64)
        else:
            loc_p = np.asarray(local_pos, dtype=np.float64).copy()

        if local_quat_wxyz is None:
            loc_r = (tcp_rot.T @ obj_rot).astype(np.float64)
            loc_q = rotmat_to_quat_wxyz(loc_r)
        else:
            loc_q = np.asarray(local_quat_wxyz, dtype=np.float64).copy()
            loc_r = quat_wxyz_to_rotmat(loc_q)

        qadr: int | None = None
        if self.model.body_jntnum[bid] > 0:
            jid = int(self.model.body_jntadr[bid])
            if int(self.model.jnt_type[jid]) == int(mujoco.mjtJoint.mjJNT_FREE):
                qadr = int(self.model.jnt_qposadr[jid])

        half_ext = self._extract_body_half_extents(bid)
        payload = AttachedPayload(
            body_name=body_name,
            local_pos=(float(loc_p[0]), float(loc_p[1]), float(loc_p[2])),
            local_quat_wxyz=(float(loc_q[0]), float(loc_q[1]), float(loc_q[2]), float(loc_q[3])),
            half_extents_m=half_ext,
        )
        self._attached_body_id = bid
        self._attached_body_name = body_name
        self._attached_qpos_adr = qadr
        self._attached_local_pos = loc_p
        self._attached_local_rot = loc_r
        self._attached_payload = payload
        self._payload_synced_from_state = False
        return payload

    def detach_payload(self) -> None:
        """Detach currently carried payload and restore strict collision checking."""
        self._attached_body_id = None
        self._attached_body_name = None
        self._attached_qpos_adr = None
        self._attached_local_pos = None
        self._attached_local_rot = None
        self._attached_payload = None
        self._payload_synced_from_state = False

    def set_attached_body(
        self,
        body_name: str | None,
        local_pos_offset: np.ndarray | None = None,
        local_rot_mat: np.ndarray | None = None,
    ) -> None:
        """Backward-compatible wrapper around attach_payload / detach_payload."""
        if body_name is None:
            self.detach_payload()
            return
        loc_pos = (
            (float(local_pos_offset[0]), float(local_pos_offset[1]), float(local_pos_offset[2]))
            if local_pos_offset is not None
            else None
        )
        loc_quat = None
        if local_rot_mat is not None:
            q = rotmat_to_quat_wxyz(np.asarray(local_rot_mat, dtype=np.float64))
            loc_quat = (float(q[0]), float(q[1]), float(q[2]), float(q[3]))
        self.attach_payload(body_name, local_pos=loc_pos, local_quat_wxyz=loc_quat)

    def sync_scene_objects(self, objects: list[PerceptionObject]) -> None:
        """Synchronize perceived scene object poses into MuJoCo digital twin (Sim2Real ready)."""
        updated = False
        for obj in objects:
            key = obj.label.strip().lower()
            entry = self._free_body_index.get(key) or self._free_body_index.get(
                key.replace(" ", "_")
            )
            if entry is None:
                continue
            bid, qadr = entry
            if self._attached_body_id is not None and bid == self._attached_body_id:
                continue  # Carried payload pose is driven by TCP SE(3) attachment
            self.data.qpos[qadr : qadr + 3] = obj.center_base
            rot = euler_xyz_to_rotmat(0.0, 0.0, obj.yaw_rad)
            self.data.qpos[qadr + 3 : qadr + 7] = rotmat_to_quat_wxyz(rot)
            updated = True
        if updated:
            mujoco.mj_forward(self.model, self.data)

    def sync_world_qpos(self, full_qpos: np.ndarray) -> None:
        """Synchronize non-robot world objects (e.g. moved cubes) into Shadow-Sim."""
        if full_qpos.shape[0] == self.model.nq:
            self.data.qpos[:] = full_qpos
            mujoco.mj_forward(self.model, self.data)

    def _collect_robot_body_ids(self, root_body_name: str) -> set[int]:
        root_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, root_body_name)
        if root_id < 0:
            raise ValueError(f"Root body '{root_body_name}' not found in MuJoCo model.")
        robot_bodies = {root_id}
        for body_id in range(1, self.model.nbody):
            parent = body_id
            while parent > 0:
                if parent == root_id:
                    robot_bodies.add(body_id)
                    break
                parent = int(self.model.body_parentid[parent])
        return robot_bodies

    def _default_home_joints(self) -> list[float]:
        """Safe tabletop ready pose for B601-RS (TCP ~0.34m forward, ~0.32m high)."""
        return [0.0, 1.8, 1.1, 0.6, 0.0, 0.0]

    def _sync_internal_qpos(
        self,
        arm_joints: list[float],
        gripper_ratio: float,
        update_attached: bool = False,
    ) -> None:
        self.data.qpos[self.ik.qpos_adrs] = arm_joints
        g_min, g_max = self._gripper_range
        g_val = g_min + np.clip(gripper_ratio, 0.0, 1.0) * (g_max - g_min)
        self.data.qpos[self._gripper_qpos_adr] = g_val
        self.data.qpos[self._gripper_left_adr] = g_val
        self.data.qpos[self._gripper_right_adr] = g_val
        mujoco.mj_forward(self.model, self.data)

        if (
            update_attached
            and self._attached_qpos_adr is not None
            and self._attached_local_pos is not None
            and self._attached_local_rot is not None
        ):
            tcp_pos = self.data.site_xpos[self.ik.tcp_site_id]
            tcp_rot = self.data.site_xmat[self.ik.tcp_site_id].reshape(3, 3)
            obj_pos = tcp_pos + tcp_rot @ self._attached_local_pos
            obj_rot = tcp_rot @ self._attached_local_rot
            qadr = self._attached_qpos_adr
            self.data.qpos[qadr : qadr + 3] = obj_pos
            self.data.qpos[qadr + 3 : qadr + 7] = rotmat_to_quat_wxyz(obj_rot)
            mujoco.mj_forward(self.model, self.data)

    def get_current_state(self) -> RobotState:
        ee_pose = self.ik.forward_kinematics(self._current_joints)
        return RobotState(
            timestamp=time.time(),
            joint_positions=list(self._current_joints),
            joint_velocities=[0.0] * len(self._current_joints),
            ee_pose=ee_pose,
            gripper_width_ratio=self._current_gripper_ratio,
            mode=ControlMode.SIM_ONLY,
            is_moving=False,
            attached_payload=self._attached_payload,
        )

    def sync_state(self, state: RobotState) -> None:
        """Synchronize shadow twin joints and attached payload to the latest robot state."""
        self._current_joints = list(state.joint_positions)
        self._current_gripper_ratio = state.gripper_width_ratio

        if state.attached_payload is not None:
            p = state.attached_payload
            self.attach_payload(
                p.body_name,
                local_pos=p.local_pos,
                local_quat_wxyz=p.local_quat_wxyz,
            )
            self._payload_synced_from_state = True
        elif self._payload_synced_from_state:
            self.detach_payload()

        self._sync_internal_qpos(
            self._current_joints,
            self._current_gripper_ratio,
            update_attached=True,
        )

    def _solve_waypoint_ik(
        self,
        target_pose: Pose3D,
        seed_joints: list[float],
        orientation_mode: OrientationMode,
    ) -> list[float] | None:
        """Route IK solving according to OrientationMode (3-DoF / Top-Down / Full 6-DoF)."""
        if orientation_mode == OrientationMode.POSITION_ONLY:
            return self.ik.solve(target_pose, seed_joints=seed_joints, match_orientation=False)

        if orientation_mode == OrientationMode.FULL_6D:
            return self.ik.solve(target_pose, seed_joints=seed_joints, match_orientation=True)

        # OrientationMode.TOP_DOWN:
        # 1) Try strict vertical downward (pitch = +pi/2, jaw rotated by target_pose.yaw).
        # 2) If far reach exceeds B601-RS joint4 limits, tilt smoothly outward along the arm's
        #    radial plane while keeping parallel jaws aligned to target_pose.yaw.
        strict_rot = euler_xyz_to_rotmat(0.0, math.pi / 2.0, target_pose.yaw)
        q_sol = self.ik.solve(
            target_pose,
            seed_joints=seed_joints,
            match_orientation=True,
            target_rot_override=strict_rot,
        )
        if q_sol is not None:
            return q_sol

        phi_radial = math.atan2(target_pose.y, target_pose.x)
        fallback_pitches = [
            p
            for p in (1.40, 1.22, 1.05, 0.87)
            if p >= self.top_down_min_pitch_rad - 1e-6
        ]
        # Ensure minimum pitch is always included as final candidate
        if not fallback_pitches or fallback_pitches[-1] > self.top_down_min_pitch_rad + 1e-4:
            fallback_pitches.append(self.top_down_min_pitch_rad)

        for pitch_cand in fallback_pitches:
            # R = Rz(phi_radial) @ Ry(pitch_cand) @ Rx(phi_radial - target.yaw)
            # Tilts gripper naturally in arm's radial vertical plane while aligning jaw yaw.
            tilted_rot = euler_xyz_to_rotmat(
                phi_radial - target_pose.yaw, pitch_cand, phi_radial
            )
            q_sol = self.ik.solve(
                target_pose,
                seed_joints=seed_joints,
                match_orientation=True,
                target_rot_override=tilted_rot,
            )
            if q_sol is not None:
                return q_sol
        return None

    def solve_ik(
        self,
        target_pose: Pose3D,
        seed_joints: list[float] | None = None,
        orientation_mode: OrientationMode = OrientationMode.POSITION_ONLY,
    ) -> list[float] | None:
        seed = seed_joints if seed_joints is not None else self._current_joints
        return self._solve_waypoint_ik(target_pose, seed, orientation_mode)

    def plan_trajectory(
        self,
        current_joints: list[float],
        waypoints: list[Pose3D],
        speed_scale: float = 0.5,
        orientation_mode: OrientationMode = OrientationMode.POSITION_ONLY,
    ) -> tuple[JointTrajectory | None, SimCheckResult]:
        """Solve IK for every Cartesian waypoint, interpolate, and run Shadow-Sim verification."""
        t0 = time.perf_counter()
        q_waypoints: list[list[float]] = [list(current_joints)]
        prev_q = list(current_joints)

        for idx, wp in enumerate(waypoints):
            q_sol = self._solve_waypoint_ik(wp, prev_q, orientation_mode)
            if q_sol is None:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                if orientation_mode != OrientationMode.POSITION_ONLY:
                    pos_only_sol = self.ik.solve(wp, seed_joints=prev_q, match_orientation=False)
                    if pos_only_sol is not None:
                        radius = math.hypot(wp.x, wp.y)
                        hint_action = (
                            "Try lowering hover height, moving closer to base, or using "
                            "orientation_mode='position_only'."
                            if orientation_mode == OrientationMode.TOP_DOWN
                            else (
                                "Use orientation_mode='top_down' (auto-tilts pitch in far zones), "
                                "reduce pitch toward ~1.20 rad, or use orientation_mode='position_only'."
                            )
                        )
                        return None, SimCheckResult(
                            passed=False,
                            failure_reason="ik_orientation_unreachable",
                            suggestion=(
                                f"Waypoint #{idx} ({wp.x:.3f}, {wp.y:.3f}, {wp.z:.3f}, r={radius:.3f}m) "
                                f"is position-reachable in 3-DoF, but requested orientation "
                                f"(mode={orientation_mode.value}, roll={wp.roll:.2f}, pitch={wp.pitch:.2f}, "
                                f"yaw={wp.yaw:.2f}) exceeds B601-RS wrist limits at this reach. "
                                f"{hint_action}"
                            ),
                            sim_duration_ms=round(elapsed_ms, 2),
                        )
                return None, SimCheckResult(
                    passed=False,
                    failure_reason="ik_unreachable",
                    suggestion=(
                        f"Waypoint #{idx} ({wp.x:.3f}, {wp.y:.3f}, {wp.z:.3f}) is outside B601-RS "
                        f"reachable workspace (~0.75m radius). Move target closer to robot base."
                    ),
                    sim_duration_ms=round(elapsed_ms, 2),
                )
            q_waypoints.append(q_sol)
            prev_q = q_sol

        traj = interpolate_min_jerk(
            joint_names=self.arm_joint_names,
            q_waypoints=q_waypoints,
            control_hz=self.control_hz,
            speed_scale=speed_scale,
        )
        verdict = self.verify_trajectory(traj)
        verdict.sim_duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return (traj if verdict.passed else None), verdict

    def _compute_min_clearance(self) -> float | None:
        """Compute minimum surface distance between (robot + carried payload) and environment geoms."""
        payload_geoms = (
            set(self._body_collision_geoms(self._attached_body_id))
            if self._attached_body_id is not None
            else set()
        )
        active_robot_geoms = list(self._robot_collision_geoms) + list(payload_geoms)
        active_env_geoms = [g for g in self._env_collision_geoms if g not in payload_geoms]
        if not active_robot_geoms or not active_env_geoms:
            return None

        distmax = 0.25
        min_dist = distmax
        fromto = np.zeros(6, dtype=np.float64)
        for g_r in active_robot_geoms:
            for g_e in active_env_geoms:
                d = float(mujoco.mj_geomDistance(self.model, self.data, g_r, g_e, distmax, fromto))
                if d < min_dist:
                    min_dist = d
        return min_dist

    def _capture_initial_payload_resting_contacts(self) -> dict[tuple[int, int], float]:
        """Record small initial resting contacts (<= liftoff grace) of carried payload at step 0."""
        resting: dict[tuple[int, int], float] = {}
        if self._attached_body_id is None:
            return resting
        for i in range(self.data.ncon):
            con = self.data.contact[i]
            if con.dist >= -self.penetration_tol_m:
                continue
            pen = float(-con.dist)
            if pen > self.liftoff_grace_penetration_m:
                continue
            b1 = int(self.model.geom_bodyid[con.geom1])
            b2 = int(self.model.geom_bodyid[con.geom2])
            if (b1 == self._attached_body_id and b2 not in self._robot_body_ids) or (
                b2 == self._attached_body_id and b1 not in self._robot_body_ids
            ):
                pair = (min(int(con.geom1), int(con.geom2)), max(int(con.geom1), int(con.geom2)))
                resting[pair] = max(resting.get(pair, 0.0), pen)
        return resting

    def _compute_trajectory_derivatives(
        self, trajectory: JointTrajectory
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute finite-difference joint velocities and accelerations along a trajectory."""
        q_mat = np.asarray(trajectory.positions, dtype=np.float64)
        n_steps, n_dof = q_mat.shape
        if n_steps < 2:
            return np.zeros((n_steps, n_dof)), np.zeros((n_steps, n_dof))
        t_arr = np.asarray(trajectory.timestamps, dtype=np.float64)
        # Guard against non-increasing timestamps
        if n_steps >= 3 and np.all(np.diff(t_arr) > 1e-6):
            qvel = np.gradient(q_mat, t_arr, axis=0)
            qacc = np.gradient(qvel, t_arr, axis=0)
        else:
            dt = max(1e-3, 1.0 / max(1.0, trajectory.control_hz))
            qvel = np.gradient(q_mat, dt, axis=0) if n_steps >= 3 else np.zeros_like(q_mat)
            qacc = np.gradient(qvel, dt, axis=0) if n_steps >= 3 else np.zeros_like(q_mat)
        return qvel, qacc

    def _compute_inverse_torques(
        self, qvel_arm: np.ndarray, qacc_arm: np.ndarray
    ) -> np.ndarray:
        """Compute rigid-body inverse-dynamics torques via RNE + damping + payload gravity load."""
        self.data.qvel[:] = 0.0
        self.data.qacc[:] = 0.0
        self.data.qvel[self.ik.dof_adrs] = qvel_arm
        self.data.qacc[self.ik.dof_adrs] = qacc_arm
        mujoco.mj_comVel(self.model, self.data)
        rne = np.zeros(self.model.nv, dtype=np.float64)
        mujoco.mj_rne(self.model, self.data, 1, rne)
        # Add passive viscous joint damping opposing velocity
        torques = rne[self.ik.dof_adrs] + self.model.dof_damping[self.ik.dof_adrs] * qvel_arm

        # Add carried payload gravity load via exact virtual-work Jacobian J_p^T * (-m*g)
        if self._attached_body_id is not None and self._gripper_end_body_id >= 0:
            payload_mass = float(self.model.body_mass[self._attached_body_id])
            if payload_mass > 0.0:
                jacp = np.zeros((3, self.model.nv), dtype=np.float64)
                jacr = np.zeros((3, self.model.nv), dtype=np.float64)
                obj_com = self.data.xipos[self._attached_body_id]
                mujoco.mj_jac(self.model, self.data, jacp, jacr, obj_com, self._gripper_end_body_id)
                f_grav = payload_mass * self.model.opt.gravity
                torques = torques - (jacp[:, self.ik.dof_adrs].T @ f_grav)

        return torques

    def verify_trajectory(self, trajectory: JointTrajectory) -> SimCheckResult:
        """Dry-run a joint trajectory and check limits, torques, collisions, OBB fence, and clearance."""
        t0 = time.perf_counter()
        saved_qpos = self.data.qpos.copy()
        saved_qvel = self.data.qvel.copy()
        saved_qacc = self.data.qacc.copy()

        try:
            fx = self.workspace_fence["x"]
            fy = self.workspace_fence["y"]
            fz = self.workspace_fence["z"]
            n_steps = len(trajectory.positions)
            initial_resting_pairs: dict[tuple[int, int], float] = {}
            min_clearance_seen: float | None = None
            peak_torques = np.zeros(len(self.arm_joint_names), dtype=np.float64)
            qvel_traj, qacc_traj = (
                self._compute_trajectory_derivatives(trajectory)
                if self.check_torque_limits and n_steps > 0
                else (np.zeros((n_steps, len(self.arm_joint_names))), np.zeros((n_steps, len(self.arm_joint_names))))
            )

            for step_idx, (t_sec, q) in enumerate(zip(trajectory.timestamps, trajectory.positions)):
                q_arr = np.asarray(q, dtype=float)

                # 1. Joint limit check
                violated = [
                    name
                    for name, val, lo, hi in zip(
                        self.arm_joint_names, q_arr, self.ik.q_min, self.ik.q_max
                    )
                    if val < lo - 1e-4 or val > hi + 1e-4
                ]
                if violated:
                    return SimCheckResult(
                        passed=False,
                        failure_reason="joint_limit",
                        violated_joints=violated,
                        suggestion=f"Joint(s) {violated} exceeded hardware limits at t={t_sec:.2f}s.",
                        sim_duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    )

                # 2. Forward kinematics + MuJoCo collision check (including carried object SE(3))
                self._sync_internal_qpos(q, self._current_gripper_ratio, update_attached=True)
                if step_idx == 0:
                    initial_resting_pairs = self._capture_initial_payload_resting_contacts()

                robot_collisions = self._inspect_robot_collisions(
                    step_idx, t_sec, initial_resting_pairs
                )
                if robot_collisions:
                    first = robot_collisions[0]
                    reason, hint = self._classify_collision_and_hint(first, t_sec)
                    return SimCheckResult(
                        passed=False,
                        failure_reason=reason,
                        min_clearance_m=0.0,
                        collisions=robot_collisions,
                        suggestion=hint,
                        sim_duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    )

                # 3. Virtual workspace safety fence check on TCP
                tcp_pos = self.data.site_xpos[self.ik.tcp_site_id]
                if not (
                    fx[0] <= tcp_pos[0] <= fx[1]
                    and fy[0] <= tcp_pos[1] <= fy[1]
                    and fz[0] <= tcp_pos[2] <= fz[1]
                ):
                    return SimCheckResult(
                        passed=False,
                        failure_reason="workspace_fence",
                        suggestion=(
                            f"TCP ({tcp_pos[0]:.3f}, {tcp_pos[1]:.3f}, {tcp_pos[2]:.3f}) breached "
                            f"safety fence X={fx}, Y={fy}, Z={fz} at t={t_sec:.2f}s. "
                            f"Keep Z >= {fz[0]:.3f}m above tabletop."
                        ),
                        sim_duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    )

                # 3b. Payload OBB workspace fence check (prevents grasped object overhanging boundaries)
                if self.check_payload_fence and self._attached_body_id is not None:
                    aabb = self._compute_payload_world_aabb()
                    if aabb is not None:
                        p_min, p_max = aabb
                        cx, cy = 0.5 * (p_min[0] + p_max[0]), 0.5 * (p_min[1] + p_max[1])
                        over_table = (
                            self._table_xy_bounds is not None
                            and self._table_xy_bounds[0] <= cx <= self._table_xy_bounds[1]
                            and self._table_xy_bounds[2] <= cy <= self._table_xy_bounds[3]
                        )
                        z_floor = (
                            self._table_top_z - self.liftoff_grace_penetration_m
                            if over_table
                            else self._table_top_z
                        )
                        if (
                            p_min[0] < fx[0]
                            or p_max[0] > fx[1]
                            or p_min[1] < fy[0]
                            or p_max[1] > fy[1]
                            or p_min[2] < z_floor
                            or p_max[2] > fz[1]
                        ):
                            return SimCheckResult(
                                passed=False,
                                failure_reason="workspace_fence",
                                suggestion=(
                                    f"Carried payload '{self._attached_body_name}' AABB "
                                    f"X=[{p_min[0]:.3f},{p_max[0]:.3f}], Y=[{p_min[1]:.3f},{p_max[1]:.3f}], "
                                    f"Z=[{p_min[2]:.3f},{p_max[2]:.3f}] breached safety fence "
                                    f"X={fx}, Y={fy}, Z=[{z_floor:.3f},{fz[1]}] at t={t_sec:.2f}s. "
                                    f"Pull target inward or raise Z to keep the grasped object inside bounds."
                                ),
                                sim_duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                            )

                # 4. Sampled inverse-dynamics torque limit check & surface clearance check
                if step_idx == 0 or step_idx == n_steps - 1 or step_idx % 4 == 0:
                    if self.check_torque_limits:
                        torques = self._compute_inverse_torques(
                            qvel_traj[step_idx], qacc_traj[step_idx]
                        )
                        abs_torques = np.abs(torques)
                        peak_torques = np.maximum(peak_torques, abs_torques)
                        overloaded = [
                            name
                            for name, tau, lim in zip(
                                self.arm_joint_names, abs_torques, self.torque_limits_nm
                            )
                            if tau > lim
                        ]
                        if overloaded:
                            peak_dict = {
                                name: round(float(val), 2)
                                for name, val in zip(self.arm_joint_names, peak_torques)
                            }
                            return SimCheckResult(
                                passed=False,
                                failure_reason="torque_limit",
                                violated_joints=overloaded,
                                peak_torques_nm=peak_dict,
                                suggestion=(
                                    f"Joint(s) {overloaded} exceeded actuator torque limits at "
                                    f"t={t_sec:.2f}s (peak={peak_dict} N*m). Reduce speed_scale, "
                                    f"shorten reach radius, or lighten carried payload."
                                ),
                                sim_duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                            )

                    step_clr = self._compute_min_clearance()
                    if step_clr is not None and (
                        min_clearance_seen is None or step_clr < min_clearance_seen
                    ):
                        min_clearance_seen = step_clr

            reported_clearance = (
                round(max(0.0, min_clearance_seen), 5) if min_clearance_seen is not None else None
            )
            peak_dict = (
                {
                    name: round(float(val), 2)
                    for name, val in zip(self.arm_joint_names, peak_torques)
                }
                if self.check_torque_limits and n_steps > 0
                else {}
            )
            if (
                self.enforce_clearance_hard
                and reported_clearance is not None
                and reported_clearance < self.min_clearance_m
            ):
                return SimCheckResult(
                    passed=False,
                    failure_reason="payload_collision"
                    if self._attached_body_id is not None
                    else "env_collision",
                    min_clearance_m=reported_clearance,
                    peak_torques_nm=peak_dict,
                    suggestion=(
                        f"Minimum surface clearance ({reported_clearance*1000:.1f}mm) fell below "
                        f"required safety margin ({self.min_clearance_m*1000:.1f}mm). "
                        f"Increase hover clearance or adjust waypoint."
                    ),
                    sim_duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                )

            summary_hint = "Trajectory verified safe in Shadow-Sim."
            if reported_clearance is not None and reported_clearance < self.min_clearance_m:
                summary_hint = (
                    f"Trajectory verified safe in Shadow-Sim "
                    f"(tight clearance={reported_clearance*1000:.1f}mm < "
                    f"{self.min_clearance_m*1000:.1f}mm threshold)."
                )
            return SimCheckResult(
                passed=True,
                failure_reason="none",
                min_clearance_m=reported_clearance,
                peak_torques_nm=peak_dict,
                suggestion=summary_hint,
                sim_duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )
        finally:
            self.data.qpos[:] = saved_qpos
            self.data.qvel[:] = saved_qvel
            self.data.qacc[:] = saved_qacc
            mujoco.mj_forward(self.model, self.data)

    def _is_robot_geom(self, geom_name: str) -> bool:
        gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, geom_name)
        if gid < 0:
            return False
        return int(self.model.geom_bodyid[gid]) in self._robot_body_ids

    def _is_payload_geom(self, geom_name: str) -> bool:
        if self._attached_body_id is None:
            return False
        gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, geom_name)
        if gid < 0:
            return False
        return int(self.model.geom_bodyid[gid]) == self._attached_body_id

    def _classify_collision_and_hint(
        self, first: CollisionDetail, t_sec: float
    ) -> tuple[str, str]:
        """Classify collision into self_collision / payload_collision / env_collision with RUA hint."""
        a_robot = self._is_robot_geom(first.geom_a)
        b_robot = self._is_robot_geom(first.geom_b)
        a_payload = self._is_payload_geom(first.geom_a)
        b_payload = self._is_payload_geom(first.geom_b)

        if (a_robot and b_robot) or (a_payload and b_robot) or (b_payload and a_robot):
            if a_payload or b_payload:
                payload_geom = first.geom_a if a_payload else first.geom_b
                robot_geom = first.geom_b if a_payload else first.geom_a
                return (
                    "self_collision",
                    f"Carried payload '{self._attached_body_name}' ('{payload_geom}') collided "
                    f"with robot link '{robot_geom}' at t={t_sec:.2f}s "
                    f"(penetration={first.penetration_m*1000:.1f}mm). "
                    f"Adjust target pitch/yaw or reduce wrist rotation.",
                )
            return (
                "self_collision",
                f"Detected self_collision at t={t_sec:.2f}s between '{first.geom_a}' and "
                f"'{first.geom_b}' (penetration={first.penetration_m*1000:.1f}mm). "
                f"Insert an intermediate clearance waypoint to avoid self-collision.",
            )

        if a_payload or b_payload:
            payload_geom = first.geom_a if a_payload else first.geom_b
            other_geom = first.geom_b if a_payload else first.geom_a
            tcp_z = float(self.data.site_xpos[self.ik.tcp_site_id][2])
            aabb = self._compute_payload_world_aabb()
            drop_z = max(0.0, tcp_z - float(aabb[0][2])) if aabb is not None else 0.025
            if "table" in other_geom or "floor" in other_geom:
                min_safe_z = self._table_top_z + drop_z + 0.005
                return (
                    "payload_collision",
                    f"Carried payload '{self._attached_body_name}' ('{payload_geom}') collided "
                    f"with '{other_geom}' at t={t_sec:.2f}s "
                    f"(penetration={first.penetration_m*1000:.1f}mm). The grasped object extends "
                    f"~{drop_z:.3f}m below TCP; keep target Z >= {min_safe_z:.3f}m or increase "
                    f"approach_offset_z.",
                )
            return (
                "payload_collision",
                f"Carried payload '{self._attached_body_name}' ('{payload_geom}') collided "
                f"with '{other_geom}' at t={t_sec:.2f}s "
                f"(penetration={first.penetration_m*1000:.1f}mm). The grasped object extends "
                f"~{drop_z:.3f}m below TCP; raise hover height by at least "
                f"+{max(0.05, drop_z + 0.03):.3f}m to clear obstacle.",
            )

        hint = (
            f"Detected env_collision at t={t_sec:.2f}s between '{first.geom_a}' and "
            f"'{first.geom_b}' (penetration={first.penetration_m*1000:.1f}mm). "
        )
        if "table" in first.geom_a or "table" in first.geom_b or "floor" in first.geom_b:
            hint += "Raise target Z by at least +0.05m or add a hover approach waypoint."
        else:
            hint += "Insert an intermediate clearance waypoint to avoid obstacle."
        return "env_collision", hint

    def _inspect_robot_collisions(
        self,
        step_idx: int,
        t_sec: float,
        initial_resting_pairs: dict[tuple[int, int], float] | None = None,
    ) -> list[CollisionDetail]:
        """Return contacts involving robot links or carried payload (with liftoff separation filter)."""
        details: list[CollisionDetail] = []
        active_resting_keys: set[tuple[int, int]] = set()

        for i in range(self.data.ncon):
            con = self.data.contact[i]
            # Only treat actual penetration (dist < -penetration_tol_m) as collision
            if con.dist >= -self.penetration_tol_m:
                continue
            b1 = int(self.model.geom_bodyid[con.geom1])
            b2 = int(self.model.geom_bodyid[con.geom2])
            in_robot_1 = b1 in self._robot_body_ids or (
                self._attached_body_id is not None and b1 == self._attached_body_id
            )
            in_robot_2 = b2 in self._robot_body_ids or (
                self._attached_body_id is not None and b2 == self._attached_body_id
            )
            if not (in_robot_1 or in_robot_2):
                continue  # Ignore cube-on-table resting contacts

            # Ignore stationary base_link bolted to floor/world
            if (b1 == self._base_body_id and b2 == 0) or (b2 == self._base_body_id and b1 == 0):
                continue

            # Dynamic ACM: allow gripper links to contact the currently grasped object
            if self._attached_body_id is not None and (
                (b1 == self._attached_body_id and b2 in self._gripper_body_ids)
                or (b2 == self._attached_body_id and b1 in self._gripper_body_ids)
            ):
                continue

            # Lift-off separation filter: allow monotonically separating initial resting contacts
            pair = (min(int(con.geom1), int(con.geom2)), max(int(con.geom1), int(con.geom2)))
            pen = float(-con.dist)
            if initial_resting_pairs is not None and pair in initial_resting_pairs:
                if pen <= initial_resting_pairs[pair] + 0.0002:
                    initial_resting_pairs[pair] = min(initial_resting_pairs[pair], pen)
                    active_resting_keys.add(pair)
                    continue

            name1 = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, con.geom1) or f"geom_{con.geom1}"
            name2 = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, con.geom2) or f"geom_{con.geom2}"
            details.append(
                CollisionDetail(
                    step_index=step_idx,
                    time_sec=round(t_sec, 4),
                    geom_a=name1,
                    geom_b=name2,
                    penetration_m=round(pen, 5),
                    contact_point=(
                        round(float(con.pos[0]), 4),
                        round(float(con.pos[1]), 4),
                        round(float(con.pos[2]), 4),
                    ),
                )
            )

        # Once a resting pair separates, stop exempting it so any later re-contact is caught
        if initial_resting_pairs is not None:
            for stale_key in list(initial_resting_pairs.keys()):
                if stale_key not in active_resting_keys:
                    del initial_resting_pairs[stale_key]

        return details
