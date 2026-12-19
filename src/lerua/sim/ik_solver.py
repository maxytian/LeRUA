"""Damped Least-Squares IK solver and minimum-jerk trajectory generator for MuJoCo arms."""

from __future__ import annotations

import math

import mujoco
import numpy as np

from lerua.core.types import JointTrajectory, Pose3D


def euler_xyz_to_rotmat(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Convert XYZ Euler angles (radians) to a 3x3 rotation matrix."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)

    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    return rz @ ry @ rx


def rotmat_to_euler_xyz(rot: np.ndarray) -> tuple[float, float, float]:
    """Convert a 3x3 rotation matrix to XYZ Euler angles (radians)."""
    sy = math.sqrt(rot[0, 0] ** 2 + rot[1, 0] ** 2)
    singular = sy < 1e-6
    if not singular:
        roll = math.atan2(rot[2, 1], rot[2, 2])
        pitch = math.atan2(-rot[2, 0], sy)
        yaw = math.atan2(rot[1, 0], rot[0, 0])
    else:
        roll = math.atan2(-rot[1, 2], rot[1, 1])
        pitch = math.atan2(-rot[2, 0], sy)
        yaw = 0.0
    return roll, pitch, yaw


def rotmat_to_quat_wxyz(rot: np.ndarray) -> np.ndarray:
    """Convert a 3x3 rotation matrix to a unit quaternion [w, x, y, z]."""
    quat = np.zeros(4, dtype=np.float64)
    mat_flat = np.ascontiguousarray(rot, dtype=np.float64).ravel()
    mujoco.mju_mat2Quat(quat, mat_flat)
    return quat


def quat_wxyz_to_rotmat(quat: np.ndarray) -> np.ndarray:
    """Convert a unit quaternion [w, x, y, z] to a 3x3 rotation matrix."""
    mat_flat = np.zeros(9, dtype=np.float64)
    q_arr = np.ascontiguousarray(quat, dtype=np.float64).ravel()
    mujoco.mju_quat2Mat(mat_flat, q_arr)
    return mat_flat.reshape(3, 3)


def so3_error_world(target_rot: np.ndarray, curr_rot: np.ndarray) -> tuple[np.ndarray, float]:
    """Exact SO(3) axis-angle error vector in world frame (norm = geodesic angle in [0, pi])."""
    q_tgt = rotmat_to_quat_wxyz(target_rot)
    q_cur = rotmat_to_quat_wxyz(curr_rot)
    if float(np.dot(q_tgt, q_cur)) < 0.0:
        q_tgt = -q_tgt
    vel_local = np.zeros(3, dtype=np.float64)
    mujoco.mju_subQuat(vel_local, q_tgt, q_cur)
    err_world = curr_rot @ vel_local
    return err_world, float(np.linalg.norm(err_world))


def _wrap_angle_pi(angle: float) -> float:
    """Wrap an angle in radians to [-pi, pi]."""
    return math.atan2(math.sin(angle), math.cos(angle))


class MuJoCoIKSolver:
    """Iterative Damped Least-Squares (DLS) IK solver using MuJoCo analytic Jacobians."""

    def __init__(
        self,
        model: mujoco.MjModel,
        arm_joint_names: list[str],
        tcp_site_name: str = "tcp",
        pos_tol_m: float = 0.005,
        rot_tol_rad: float = 0.06,
        damping: float = 1e-2,
        max_iters: int = 240,
        orientation_weight: float = 0.45,
    ) -> None:
        self.model = model
        self.arm_joint_names = arm_joint_names
        self.tcp_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, tcp_site_name)
        if self.tcp_site_id < 0:
            raise ValueError(f"TCP site '{tcp_site_name}' not found in MuJoCo model.")

        self.joint_ids = [
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in arm_joint_names
        ]
        if any(jid < 0 for jid in self.joint_ids):
            missing = [n for n, jid in zip(arm_joint_names, self.joint_ids) if jid < 0]
            raise ValueError(f"Joint(s) not found in MuJoCo model: {missing}")

        self.qpos_adrs = np.array([model.jnt_qposadr[jid] for jid in self.joint_ids], dtype=int)
        self.dof_adrs = np.array([model.jnt_dofadr[jid] for jid in self.joint_ids], dtype=int)
        self.q_min = np.array([model.jnt_range[jid, 0] for jid in self.joint_ids], dtype=float)
        self.q_max = np.array([model.jnt_range[jid, 1] for jid in self.joint_ids], dtype=float)

        self.pos_tol_m = pos_tol_m
        self.rot_tol_rad = rot_tol_rad
        self.damping = damping
        self.max_iters = max_iters
        self.orientation_weight = orientation_weight
        self._data = mujoco.MjData(model)

    def forward_kinematics_matrix(self, joints: list[float] | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Compute TCP position (3,) and 3x3 rotation matrix in base/world frame."""
        self._data.qpos[self.qpos_adrs] = joints
        mujoco.mj_kinematics(self.model, self._data)
        pos = self._data.site_xpos[self.tcp_site_id].copy()
        rot = self._data.site_xmat[self.tcp_site_id].reshape(3, 3).copy()
        return pos, rot

    def forward_kinematics(self, joints: list[float] | np.ndarray) -> Pose3D:
        """Compute TCP Pose3D in robot base/world frame for given arm joint angles."""
        pos, rot = self.forward_kinematics_matrix(joints)
        roll, pitch, yaw = rotmat_to_euler_xyz(rot)
        return Pose3D(
            x=float(pos[0]),
            y=float(pos[1]),
            z=float(pos[2]),
            roll=roll,
            pitch=pitch,
            yaw=yaw,
        )

    def _build_seeds(
        self,
        target_pose: Pose3D,
        seed_joints: list[float] | np.ndarray | None,
        match_orientation: bool,
    ) -> list[np.ndarray]:
        """Construct ordered initial joint seeds including radial Top-Down configurations."""
        seeds: list[np.ndarray] = []
        if seed_joints is not None:
            seeds.append(np.asarray(seed_joints, dtype=float).copy())

        # B601-RS joint1 has axis (0, 0, -1), so facing (x, y) corresponds to q1 ~ -atan2(y, x)
        alpha = float(np.clip(-math.atan2(target_pose.y, target_pose.x), self.q_min[0], self.q_max[0]))
        q6_td = _wrap_angle_pi(alpha + target_pose.yaw)

        if len(self.q_min) == 6:
            if match_orientation:
                # Near/mid tabletop Top-Down seed & far-zone tilted downward seed
                seeds.append(
                    np.clip(np.array([alpha, 1.95, 1.90, -1.45, 0.0, q6_td]), self.q_min, self.q_max)
                )
                seeds.append(
                    np.clip(np.array([alpha, 2.20, 2.15, -1.15, 0.0, q6_td]), self.q_min, self.q_max)
                )
            seeds.append(
                np.clip(np.array([alpha, 1.40, 1.10, 0.30, 0.0, 0.0]), self.q_min, self.q_max)
            )
            seeds.append(
                np.clip(np.array([0.0, 1.2, 1.4, 0.5, 0.0, 0.0]), self.q_min, self.q_max)
            )

        mid_seed = 0.5 * (self.q_min + self.q_max)
        seeds.append(mid_seed)
        return seeds

    def solve(
        self,
        target_pose: Pose3D,
        seed_joints: list[float] | np.ndarray | None = None,
        match_orientation: bool = False,
        target_rot_override: np.ndarray | None = None,
    ) -> list[float] | None:
        """Solve 3-DoF or exact SO(3) 6-DoF IK. Returns joint list or None if unreachable."""
        target_pos = np.array([target_pose.x, target_pose.y, target_pose.z], dtype=float)
        target_rot = (
            np.asarray(target_rot_override, dtype=np.float64)
            if target_rot_override is not None
            else euler_xyz_to_rotmat(target_pose.roll, target_pose.pitch, target_pose.yaw)
        )

        ref_seed = np.asarray(seed_joints, dtype=float) if seed_joints is not None else None
        seeds = self._build_seeds(target_pose, seed_joints, match_orientation)

        jacp = np.zeros((3, self.model.nv), dtype=float)
        jacr = np.zeros((3, self.model.nv), dtype=float)
        w_rot = self.orientation_weight

        candidates: list[tuple[float, np.ndarray]] = []

        for seed_idx, seed in enumerate(seeds):
            q = np.clip(seed.copy(), self.q_min, self.q_max)
            converged = False

            for _ in range(self.max_iters):
                self._data.qpos[self.qpos_adrs] = q
                mujoco.mj_kinematics(self.model, self._data)
                mujoco.mj_comPos(self.model, self._data)

                curr_pos = self._data.site_xpos[self.tcp_site_id]
                pos_err = target_pos - curr_pos
                pos_norm = float(np.linalg.norm(pos_err))

                if match_orientation:
                    curr_rot = self._data.site_xmat[self.tcp_site_id].reshape(3, 3)
                    rot_err, rot_norm = so3_error_world(target_rot, curr_rot)
                    if pos_norm < self.pos_tol_m and rot_norm < self.rot_tol_rad:
                        converged = True
                        break
                    # Cap per-iteration angular error magnitude for smooth convergence on 180-deg flips
                    if rot_norm > 0.8:
                        rot_err = rot_err * (0.8 / rot_norm)
                    err_vec = np.concatenate([pos_err, w_rot * rot_err])
                else:
                    if pos_norm < self.pos_tol_m:
                        converged = True
                        break
                    err_vec = pos_err

                mujoco.mj_jacSite(self.model, self._data, jacp, jacr, self.tcp_site_id)
                if match_orientation:
                    j_arm = np.vstack([jacp[:, self.dof_adrs], w_rot * jacr[:, self.dof_adrs]])
                else:
                    j_arm = jacp[:, self.dof_adrs]

                # Weighted Damped Least-Squares: dq = J^T (J J^T + lambda^2 I)^-1 e
                jjt = j_arm @ j_arm.T + (self.damping**2) * np.eye(j_arm.shape[0])
                dq = j_arm.T @ np.linalg.solve(jjt, err_vec)

                # Clamp step size for numerical stability
                max_step = float(np.max(np.abs(dq)))
                if max_step > 0.25:
                    dq *= 0.25 / max_step

                q = np.clip(q + dq, self.q_min, self.q_max)

            if not converged:
                # Re-verify final iterate after last update (strictly enforcing both pos & rot!)
                self._data.qpos[self.qpos_adrs] = q
                mujoco.mj_kinematics(self.model, self._data)
                pos_norm = float(np.linalg.norm(target_pos - self._data.site_xpos[self.tcp_site_id]))
                if match_orientation:
                    curr_rot = self._data.site_xmat[self.tcp_site_id].reshape(3, 3)
                    _, rot_norm = so3_error_world(target_rot, curr_rot)
                    converged = pos_norm < self.pos_tol_m and rot_norm < self.rot_tol_rad
                else:
                    converged = pos_norm < self.pos_tol_m

            if converged:
                dist_cost = float(np.linalg.norm(q - ref_seed)) if ref_seed is not None else pos_norm
                # Fast path: if the live seed converged with small displacement, return immediately
                if seed_idx == 0 and ref_seed is not None and dist_cost < 1.5:
                    return q.tolist()
                candidates.append((dist_cost, q.copy()))

        if not candidates:
            return None
        candidates.sort(key=lambda item: item[0])
        return candidates[0][1].tolist()


def interpolate_min_jerk(
    joint_names: list[str],
    q_waypoints: list[list[float]],
    control_hz: float = 125.0,
    speed_scale: float = 0.5,
    max_joint_vel_rad_s: float = 1.5,
) -> JointTrajectory:
    """Generate a smooth minimum-jerk (quintic) joint trajectory across waypoints."""
    if len(q_waypoints) < 2:
        return JointTrajectory(
            joint_names=joint_names,
            timestamps=[0.0],
            positions=[list(q_waypoints[0])],
            control_hz=control_hz,
        )

    eff_vel = max(0.1, max_joint_vel_rad_s * speed_scale)
    dt = 1.0 / control_hz

    all_t: list[float] = []
    all_q: list[list[float]] = []
    t_offset = 0.0

    for seg_idx in range(len(q_waypoints) - 1):
        q0 = np.asarray(q_waypoints[seg_idx], dtype=float)
        q1 = np.asarray(q_waypoints[seg_idx + 1], dtype=float)
        delta = q1 - q0
        max_disp = float(np.max(np.abs(delta)))
        duration = max(0.25, (1.875 * max_disp) / eff_vel)
        n_steps = max(2, int(math.ceil(duration / dt)))

        for step in range(n_steps + (1 if seg_idx == len(q_waypoints) - 2 else 0)):
            tau = min(1.0, step / n_steps)
            # Quintic minimum-jerk profile: zero vel & acc at endpoints
            s = 10.0 * (tau**3) - 15.0 * (tau**4) + 6.0 * (tau**5)
            q_interp = q0 + s * delta
            all_t.append(round(t_offset + tau * duration, 6))
            all_q.append(q_interp.tolist())

        t_offset += duration

    return JointTrajectory(
        joint_names=joint_names,
        timestamps=all_t,
        positions=all_q,
        control_hz=control_hz,
    )
