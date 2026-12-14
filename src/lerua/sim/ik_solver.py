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


class MuJoCoIKSolver:
    """Iterative Damped Least-Squares (DLS) IK solver using MuJoCo analytic Jacobians."""

    def __init__(
        self,
        model: mujoco.MjModel,
        arm_joint_names: list[str],
        tcp_site_name: str = "tcp",
        pos_tol_m: float = 0.005,
        rot_tol_rad: float = 0.08,
        damping: float = 1e-2,
        max_iters: int = 200,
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
        self._data = mujoco.MjData(model)

    def forward_kinematics(self, joints: list[float] | np.ndarray) -> Pose3D:
        """Compute TCP Pose3D in robot base/world frame for given arm joint angles."""
        self._data.qpos[self.qpos_adrs] = joints
        mujoco.mj_kinematics(self.model, self._data)
        pos = self._data.site_xpos[self.tcp_site_id]
        rot = self._data.site_xmat[self.tcp_site_id].reshape(3, 3)
        roll, pitch, yaw = rotmat_to_euler_xyz(rot)
        return Pose3D(
            x=float(pos[0]),
            y=float(pos[1]),
            z=float(pos[2]),
            roll=roll,
            pitch=pitch,
            yaw=yaw,
        )

    def solve(
        self,
        target_pose: Pose3D,
        seed_joints: list[float] | np.ndarray | None = None,
        match_orientation: bool = False,
    ) -> list[float] | None:
        """Solve IK for target_pose. Returns joint list or None if unreachable."""
        target_pos = np.array([target_pose.x, target_pose.y, target_pose.z], dtype=float)
        target_rot = euler_xyz_to_rotmat(target_pose.roll, target_pose.pitch, target_pose.yaw)

        seeds: list[np.ndarray] = []
        if seed_joints is not None:
            seeds.append(np.asarray(seed_joints, dtype=float).copy())
        # Add neutral mid-range seed and a couple of canonical tabletop seeds for robustness
        mid_seed = 0.5 * (self.q_min + self.q_max)
        seeds.append(mid_seed)
        seeds.append(np.clip(np.array([0.0, 1.2, 1.4, 0.5, 0.0, 0.0]), self.q_min, self.q_max))

        best_q: np.ndarray | None = None
        best_err = float("inf")

        jacp = np.zeros((3, self.model.nv), dtype=float)
        jacr = np.zeros((3, self.model.nv), dtype=float)

        for seed in seeds:
            q = np.clip(seed.copy(), self.q_min, self.q_max)
            for _ in range(self.max_iters):
                self._data.qpos[self.qpos_adrs] = q
                mujoco.mj_kinematics(self.model, self._data)
                mujoco.mj_comPos(self.model, self._data)

                curr_pos = self._data.site_xpos[self.tcp_site_id]
                pos_err = target_pos - curr_pos
                pos_norm = float(np.linalg.norm(pos_err))

                if match_orientation:
                    curr_rot = self._data.site_xmat[self.tcp_site_id].reshape(3, 3)
                    rot_err_mat = target_rot @ curr_rot.T
                    rot_err = 0.5 * np.array(
                        [
                            rot_err_mat[2, 1] - rot_err_mat[1, 2],
                            rot_err_mat[0, 2] - rot_err_mat[2, 0],
                            rot_err_mat[1, 0] - rot_err_mat[0, 1],
                        ]
                    )
                    rot_norm = float(np.linalg.norm(rot_err))
                    if pos_norm < self.pos_tol_m and rot_norm < self.rot_tol_rad:
                        return q.tolist()
                    err_vec = np.concatenate([pos_err, 0.4 * rot_err])
                else:
                    if pos_norm < self.pos_tol_m:
                        return q.tolist()
                    err_vec = pos_err

                mujoco.mj_jacSite(self.model, self._data, jacp, jacr, self.tcp_site_id)
                if match_orientation:
                    j_arm = np.vstack([jacp[:, self.dof_adrs], jacr[:, self.dof_adrs]])
                else:
                    j_arm = jacp[:, self.dof_adrs]

                # Damped Least-Squares update: dq = J^T (J J^T + lambda^2 I)^-1 e
                jjt = j_arm @ j_arm.T + (self.damping**2) * np.eye(j_arm.shape[0])
                dq = j_arm.T @ np.linalg.solve(jjt, err_vec)

                # Clamp step size for numerical stability
                max_step = float(np.max(np.abs(dq)))
                if max_step > 0.25:
                    dq *= 0.25 / max_step

                q = np.clip(q + dq, self.q_min, self.q_max)

            if pos_norm < best_err:
                best_err = pos_norm
                best_q = q

        if best_q is not None and best_err < self.pos_tol_m:
            return best_q.tolist()
        return None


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
