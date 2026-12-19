"""Strongly-typed data models shared across Shadow-Sim, Hardware, Perception, and MCP Tools."""

from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field


class ControlMode(str, Enum):
    """Operating mode of the LeRUA runtime."""

    SIM_ONLY = "sim_only"  # Windows / dev rig without physical robot
    REAL_WITH_SHADOW = "real_with_shadow"  # Physical B601RS guarded by Shadow-Sim


class OrientationMode(str, Enum):
    """End-effector orientation constraint mode during IK & trajectory planning."""

    POSITION_ONLY = "position_only"  # 3-DoF xyz only (free wrist, backward-compatible)
    TOP_DOWN = "top_down"  # Downward grasp using target.yaw with far-reach pitch fallback
    FULL_6D = "full_6d"  # Strictly track full 6-DoF Pose3D (x, y, z, roll, pitch, yaw)


class Pose3D(BaseModel):
    """End-effector 6-DoF pose in the robot base frame (meters & radians, XYZ-Euler)."""

    x: float = Field(..., description="X position in robot base frame (meters)")
    y: float = Field(..., description="Y position in robot base frame (meters)")
    z: float = Field(..., description="Z position in robot base frame (meters)")
    roll: float = Field(0.0, description="Roll angle in radians")
    pitch: float = Field(0.0, description="Pitch angle in radians")
    yaw: float = Field(0.0, description="Yaw angle in radians")


class AttachedPayload(BaseModel):
    """Rigidly grasped object carried by the end-effector."""

    body_name: str = Field(..., description="Scene / MuJoCo body name of the grasped object")
    local_pos: tuple[float, float, float] = Field(
        ..., description="Object center offset in TCP local frame (meters)"
    )
    local_quat_wxyz: tuple[float, float, float, float] = Field(
        default=(1.0, 0.0, 0.0, 0.0),
        description="Object orientation quaternion (w, x, y, z) in TCP local frame",
    )
    half_extents_m: tuple[float, float, float] = Field(
        default=(0.025, 0.025, 0.025),
        description="Local bounding-box half-extents (hx, hy, hz) in meters",
    )


class RobotState(BaseModel):
    """Snapshot of robot joint and end-effector state."""

    timestamp: float = Field(..., description="Unix timestamp in seconds")
    joint_positions: list[float] = Field(..., description="Joint angles in radians")
    joint_velocities: list[float] = Field(default_factory=list, description="Joint velocities (rad/s)")
    ee_pose: Pose3D = Field(..., description="Current end-effector pose in base frame")
    gripper_width_ratio: float = Field(..., ge=0.0, le=1.0, description="0.0=closed, 1.0=fully open")
    mode: ControlMode = ControlMode.SIM_ONLY
    is_moving: bool = False
    attached_payload: AttachedPayload | None = Field(
        default=None, description="Currently grasped payload rigidly attached to the TCP"
    )


class JointTrajectory(BaseModel):
    """Time-parameterized joint-space trajectory ready for Shadow-Sim verification."""

    joint_names: list[str]
    timestamps: list[float] = Field(..., description="Monotonically increasing timestamps (s)")
    positions: list[list[float]] = Field(..., description="Shape [T, num_joints] in radians")
    control_hz: float = Field(50.0, gt=0.0)


class CollisionDetail(BaseModel):
    """Structured collision diagnostic returned by Shadow-Sim for RUA self-correction."""

    step_index: int = Field(..., description="Trajectory index where violation first occurred")
    time_sec: float = Field(..., description="Timestamp along trajectory (s)")
    geom_a: str = Field(..., description="First colliding geometry/link name")
    geom_b: str = Field(..., description="Second colliding geometry/obstacle name")
    penetration_m: float = Field(..., ge=0.0, description="Penetration depth in meters")
    contact_point: tuple[float, float, float] | None = Field(
        default=None, description="Approximate 3D contact coordinate in base frame"
    )


class SimCheckResult(BaseModel):
    """Authoritative safety verdict from Shadow-Sim before hardware execution."""

    passed: bool = Field(..., description="True iff trajectory is safe to execute on hardware")
    failure_reason: Literal[
        "none",
        "ik_unreachable",
        "ik_orientation_unreachable",
        "joint_limit",
        "torque_limit",
        "workspace_fence",
        "self_collision",
        "env_collision",
        "payload_collision",
        "velocity_limit",
    ] = "none"
    min_clearance_m: float | None = Field(
        default=None, description="Minimum clearance to obstacles along the entire trajectory (m)"
    )
    collisions: list[CollisionDetail] = Field(default_factory=list)
    violated_joints: list[str] = Field(default_factory=list)
    peak_torques_nm: dict[str, float] = Field(
        default_factory=dict,
        description="Peak absolute inverse-dynamics joint torques along trajectory (N*m)",
    )
    suggestion: str = Field(
        default="",
        description="Actionable hint for the RUA Coding Agent to repair its waypoints or script",
    )
    sim_duration_ms: float = Field(0.0, description="Wall-clock time spent in Shadow-Sim dry-run")


class ExecutionResult(BaseModel):
    """Result of executing a verified motion command."""

    success: bool
    sim_check: SimCheckResult
    executed_on_hardware: bool = False
    final_state: RobotState | None = None
    message: str = ""


class PerceptionObject(BaseModel):
    """3D grounded object in robot base frame."""

    label: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    center_base: tuple[float, float, float] = Field(..., description="(x, y, z) in robot base frame (m)")
    bbox_size_m: tuple[float, float, float] = Field(..., description="(dx, dy, dz) size in meters")
    yaw_rad: float = Field(
        default=0.0,
        description="Object planar yaw angle around robot base +Z axis (radians)",
    )
    pixel_bbox: tuple[int, int, int, int] | None = Field(
        default=None, description="(x1, y1, x2, y2) in RGB image"
    )


class SceneObservation(BaseModel):
    """Observation bundle returned to RUA (supports Perception-as-File-I/O)."""

    timestamp: float
    rgb_image_path: str | None = None
    annotated_image_path: str | None = None
    depth_npy_path: str | None = None
    objects: list[PerceptionObject] = Field(default_factory=list)
    robot_state: RobotState


class SkillExecutionResult(BaseModel):
    """Outcome of invoking a System 1 learned LeRobot policy (ACT / Diffusion / SmolVLA)."""

    skill_name: str
    success: bool
    steps_executed: int
    duration_sec: float
    termination_reason: Literal["completed", "timeout", "safety_intercepted", "error"]
    message: str = ""
