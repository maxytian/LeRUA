"""MuJoCo-based Shadow-Sim safety verifier for B601-RS / LeRobot arms.

Implements the authoritative pre-execution safety guardrail:
every RUA-generated trajectory is dry-run in an isolated MuJoCo digital twin
before any command is allowed to reach physical RobStride actuators.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import yaml

from lerua.core.types import (
    CollisionDetail,
    ControlMode,
    JointTrajectory,
    Pose3D,
    RobotState,
    SimCheckResult,
)
from lerua.sim.ik_solver import MuJoCoIKSolver, interpolate_min_jerk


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
        self.control_hz: float = float(self.cfg["shadow_sim"].get("control_hz", 125.0))
        self.workspace_fence: dict[str, list[float]] = self.cfg["shadow_sim"]["workspace_fence_m"]

        self.ik = MuJoCoIKSolver(
            model=self.model,
            arm_joint_names=self.arm_joint_names,
            tcp_site_name=self.tcp_site_name,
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
        self._robot_body_ids = self._collect_robot_body_ids("base_link")
        self._gripper_body_ids = self._collect_named_body_ids(
            ["gripper_end", "gripper_left", "gripper_right"]
        )
        self._attached_body_id: int | None = None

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

    def set_attached_body(self, body_name: str | None) -> None:
        """Update dynamic ACM: allow gripper fingers to contact the currently grasped object."""
        if body_name is None:
            self._attached_body_id = None
            return
        bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        self._attached_body_id = bid if bid >= 0 else None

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

    def _sync_internal_qpos(self, arm_joints: list[float], gripper_ratio: float) -> None:
        self.data.qpos[self.ik.qpos_adrs] = arm_joints
        g_min, g_max = self._gripper_range
        g_val = g_min + np.clip(gripper_ratio, 0.0, 1.0) * (g_max - g_min)
        self.data.qpos[self._gripper_qpos_adr] = g_val
        self.data.qpos[self._gripper_left_adr] = g_val
        self.data.qpos[self._gripper_right_adr] = g_val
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
        )

    def sync_state(self, state: RobotState) -> None:
        """Synchronize shadow twin to the latest robot state."""
        self._current_joints = list(state.joint_positions)
        self._current_gripper_ratio = state.gripper_width_ratio
        self._sync_internal_qpos(self._current_joints, self._current_gripper_ratio)

    def solve_ik(
        self,
        target_pose: Pose3D,
        seed_joints: list[float] | None = None,
    ) -> list[float] | None:
        seed = seed_joints if seed_joints is not None else self._current_joints
        return self.ik.solve(target_pose, seed_joints=seed, match_orientation=False)

    def plan_trajectory(
        self,
        current_joints: list[float],
        waypoints: list[Pose3D],
        speed_scale: float = 0.5,
    ) -> tuple[JointTrajectory | None, SimCheckResult]:
        """Solve IK for every Cartesian waypoint, interpolate, and run Shadow-Sim verification."""
        t0 = time.perf_counter()
        q_waypoints: list[list[float]] = [list(current_joints)]
        prev_q = list(current_joints)

        for idx, wp in enumerate(waypoints):
            q_sol = self.ik.solve(wp, seed_joints=prev_q, match_orientation=False)
            if q_sol is None:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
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

    def verify_trajectory(self, trajectory: JointTrajectory) -> SimCheckResult:
        """Dry-run a joint trajectory and check limits, collisions, and workspace fence."""
        t0 = time.perf_counter()
        saved_qpos = self.data.qpos.copy()

        try:
            fx = self.workspace_fence["x"]
            fy = self.workspace_fence["y"]
            fz = self.workspace_fence["z"]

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

                # 2. Forward kinematics + MuJoCo collision check
                self._sync_internal_qpos(q, self._current_gripper_ratio)
                robot_collisions = self._inspect_robot_collisions(step_idx, t_sec)
                if robot_collisions:
                    first = robot_collisions[0]
                    is_self = self._is_robot_geom(first.geom_a) and self._is_robot_geom(first.geom_b)
                    reason = "self_collision" if is_self else "env_collision"
                    hint = (
                        f"Detected {reason} at t={t_sec:.2f}s between '{first.geom_a}' and "
                        f"'{first.geom_b}' (penetration={first.penetration_m*1000:.1f}mm). "
                    )
                    if "table" in first.geom_a or "table" in first.geom_b or "floor" in first.geom_b:
                        hint += "Raise target Z by at least +0.05m or add a hover approach waypoint."
                    else:
                        hint += "Insert an intermediate clearance waypoint to avoid obstacle."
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

            return SimCheckResult(
                passed=True,
                failure_reason="none",
                suggestion="Trajectory verified safe in Shadow-Sim.",
                sim_duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )
        finally:
            self.data.qpos[:] = saved_qpos
            mujoco.mj_forward(self.model, self.data)

    def _is_robot_geom(self, geom_name: str) -> bool:
        gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, geom_name)
        if gid < 0:
            return False
        return int(self.model.geom_bodyid[gid]) in self._robot_body_ids

    def _inspect_robot_collisions(self, step_idx: int, t_sec: float) -> list[CollisionDetail]:
        """Return contacts involving at least one robot link (ignoring base_link on floor)."""
        details: list[CollisionDetail] = []
        base_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "base_link")

        for i in range(self.data.ncon):
            con = self.data.contact[i]
            # Only treat actual penetration (dist < -0.5mm) as collision
            if con.dist >= -0.0005:
                continue
            b1 = int(self.model.geom_bodyid[con.geom1])
            b2 = int(self.model.geom_bodyid[con.geom2])
            in_robot_1 = b1 in self._robot_body_ids
            in_robot_2 = b2 in self._robot_body_ids
            if not (in_robot_1 or in_robot_2):
                continue  # Ignore cube-on-table resting contacts

            # Ignore stationary base_link bolted to floor/world
            if (b1 == base_body_id and b2 == 0) or (b2 == base_body_id and b1 == 0):
                continue

            # Dynamic ACM: allow gripper links to contact the currently grasped object
            if self._attached_body_id is not None:
                if (b1 == self._attached_body_id and b2 in self._gripper_body_ids) or (
                    b2 == self._attached_body_id and b1 in self._gripper_body_ids
                ):
                    continue

            name1 = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, con.geom1) or f"geom_{con.geom1}"
            name2 = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, con.geom2) or f"geom_{con.geom2}"
            details.append(
                CollisionDetail(
                    step_index=step_idx,
                    time_sec=round(t_sec, 4),
                    geom_a=name1,
                    geom_b=name2,
                    penetration_m=round(float(-con.dist), 5),
                    contact_point=(
                        round(float(con.pos[0]), 4),
                        round(float(con.pos[1]), 4),
                        round(float(con.pos[2]), 4),
                    ),
                )
            )
        return details
