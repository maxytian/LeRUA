"""Pure-Pydantic tool input contracts and declarative toolset interface for LeRUA.

Lives in `lerua.core` so the central orchestrator and external agent adapters
(MCP server, CLI workspace, etc.) share one schema source with zero upward dependencies.
"""

from __future__ import annotations

from typing import ClassVar, Literal

from pydantic import BaseModel, Field

from lerua.core.types import (
    ExecutionResult,
    OrientationMode,
    Pose3D,
    RobotState,
    SceneObservation,
    SimCheckResult,
    SkillExecutionResult,
)


class ObserveSceneInput(BaseModel):
    """Inputs for `observe_scene`."""

    query: str | None = Field(
        default=None,
        description="Optional comma-separated open-vocabulary targets, e.g. 'red cube, blue bowl'.",
    )
    save_image: bool = Field(
        default=True,
        description="Save RGB & annotated image paths to workspace for OpenRUA file-I/O inspection.",
    )


class DryRunTrajectoryInput(BaseModel):
    """Inputs for `dry_run_trajectory` (pure Shadow-Sim check, never moves real hardware)."""

    waypoints: list[Pose3D] = Field(
        ..., min_length=1, description="Ordered 6-DoF Cartesian waypoints in robot base frame."
    )
    speed_scale: float = Field(
        default=0.5, ge=0.05, le=1.0, description="Relative speed scale (0.05=very slow, 1.0=max)."
    )
    orientation_mode: OrientationMode = Field(
        default=OrientationMode.POSITION_ONLY,
        description=(
            "End-effector orientation constraint: 'position_only' (3-DoF xyz, free wrist), "
            "'top_down' (downward grasp using target yaw with far-reach tilt fallback), "
            "or 'full_6d' (strictly track roll, pitch, yaw)."
        ),
    )


class MoveToPoseInput(BaseModel):
    """Inputs for `move_to_pose` (mandatory Shadow-Sim gate before hardware execution)."""

    target: Pose3D = Field(..., description="Target 6-DoF end-effector pose in robot base frame.")
    approach_offset_z: float = Field(
        default=0.0,
        ge=0.0,
        le=0.25,
        description="Optional vertical pre-grasp hover offset in meters before descending.",
    )
    speed_scale: float = Field(default=0.5, ge=0.05, le=1.0)
    force_dry_run: bool = Field(
        default=False,
        description="If True, only verify in Shadow-Sim without committing to hardware.",
    )
    orientation_mode: OrientationMode = Field(
        default=OrientationMode.POSITION_ONLY,
        description=(
            "End-effector orientation constraint: 'position_only' (3-DoF xyz, free wrist), "
            "'top_down' (downward grasp using target yaw with far-reach tilt fallback), "
            "or 'full_6d' (strictly track roll, pitch, yaw)."
        ),
    )


class SetGripperInput(BaseModel):
    """Inputs for `set_gripper`."""

    width_ratio: float = Field(..., ge=0.0, le=1.0, description="0.0=closed, 1.0=fully open.")
    max_effort: float = Field(default=0.6, ge=0.1, le=1.0, description="Normalized effort cap.")


class EmergencyStopInput(BaseModel):
    """Inputs for `emergency_stop`."""

    reason: str = Field(..., description="Why the agent or supervisor triggered E-Stop.")


class RunLearnedSkillInput(BaseModel):
    """Inputs for `run_learned_skill` (System 2 -> System 1 handoff)."""

    skill_name: str = Field(..., description="Registered LeRobot policy name, e.g. 'act_pick_cube'.")
    instruction: str = Field(default="", description="Language instruction for VLA policies.")
    timeout_sec: float = Field(default=15.0, ge=1.0, le=120.0)


class RecordingControlInput(BaseModel):
    """Inputs for `recording_control` (Data Flywheel -> LeRobotDataset)."""

    action: Literal["start", "save_success", "discard"]
    task_description: str = Field(
        default="", description="Required when action='start'; stored in LeRobotDataset metadata."
    )


class LeRUAToolset:
    """Declarative specification of all 8 core LeRUA MCP / RUA tools."""

    TOOL_DESCRIPTIONS: ClassVar[dict[str, str]] = {
        "get_robot_state": (
            "Read current joint angles, end-effector Pose3D (base frame), gripper width, and mode."
        ),
        "observe_scene": (
            "Capture RGB-D observation, optionally detect 3D object coordinates in robot base frame, "
            "and save image files for visual inspection."
        ),
        "dry_run_trajectory": (
            "Simulate a multi-waypoint Cartesian path in Shadow-Sim (MuJoCo) without moving hardware. "
            "Returns collision diagnostics and repair hints if unsafe."
        ),
        "move_to_pose": (
            "Plan, verify via Shadow-Sim guardrail, and execute a safe motion to target Pose3D. "
            "Automatically blocked if any collision or joint limit violation is detected."
        ),
        "set_gripper": "Open or close the gripper to a normalized width ratio [0.0, 1.0].",
        "emergency_stop": "Immediately halt robot motion and lock safe damping state.",
        "run_learned_skill": (
            "Invoke a trained LeRobot System-1 policy (ACT / Diffusion / SmolVLA) for fast closed-loop "
            "execution, returning control to RUA on completion or timeout."
        ),
        "recording_control": (
            "Start, commit (save_success), or discard a LeRobotDataset episode for automatic "
            "System-2 to System-1 policy distillation."
        ),
    }

    def get_robot_state(self) -> RobotState:
        raise NotImplementedError

    def observe_scene(self, params: ObserveSceneInput) -> SceneObservation:
        raise NotImplementedError

    def dry_run_trajectory(self, params: DryRunTrajectoryInput) -> SimCheckResult:
        raise NotImplementedError

    def move_to_pose(self, params: MoveToPoseInput) -> ExecutionResult:
        raise NotImplementedError

    def set_gripper(self, params: SetGripperInput) -> RobotState:
        raise NotImplementedError

    def emergency_stop(self, params: EmergencyStopInput) -> dict[str, str]:
        raise NotImplementedError

    def run_learned_skill(self, params: RunLearnedSkillInput) -> SkillExecutionResult:
        raise NotImplementedError

    def recording_control(self, params: RecordingControlInput) -> dict[str, str]:
        raise NotImplementedError
