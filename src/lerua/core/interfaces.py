"""Abstract runtime protocols decoupling RUA tools from hardware, simulator, and policies."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from lerua.core.types import (
    AttachedPayload,
    JointTrajectory,
    OrientationMode,
    PerceptionObject,
    Pose3D,
    RobotState,
    SceneObservation,
    SimCheckResult,
    SkillExecutionResult,
)


@runtime_checkable
class RobotBackend(Protocol):
    """Hardware or Sim-Only robot execution backend."""

    def connect(self) -> None: ...

    def disconnect(self) -> None: ...

    def get_state(self) -> RobotState: ...

    def execute_trajectory(self, trajectory: JointTrajectory) -> RobotState:
        """Execute a Shadow-Sim verified joint trajectory and return final state."""
        ...

    def set_gripper(self, width_ratio: float, max_effort: float = 0.6) -> RobotState: ...

    def emergency_stop(self, reason: str) -> None: ...


@runtime_checkable
class ShadowSimulator(Protocol):
    """Authoritative digital twin (MuJoCo / Isaac Lab) for pre-execution safety checks."""

    def sync_state(self, state: RobotState) -> None:
        """Synchronize simulator joints and attached payload to the latest robot state."""
        ...

    def attach_payload(
        self,
        body_name: str,
        local_pos: tuple[float, float, float] | None = None,
        local_quat_wxyz: tuple[float, float, float, float] | None = None,
    ) -> AttachedPayload | None:
        """Attach a grasped scene body to the TCP (auto-deriving SE(3) if omitted)."""
        ...

    def detach_payload(self) -> None:
        """Detach the currently carried payload and restore strict collision checking."""
        ...

    def sync_scene_objects(self, objects: list[PerceptionObject]) -> None:
        """Synchronize perceived scene object poses into the digital twin."""
        ...

    def solve_ik(
        self,
        target_pose: Pose3D,
        seed_joints: list[float] | None = None,
        orientation_mode: OrientationMode = OrientationMode.POSITION_ONLY,
    ) -> list[float] | None:
        """Solve inverse kinematics; returns None if unreachable."""
        ...

    def plan_trajectory(
        self,
        current_joints: list[float],
        waypoints: list[Pose3D],
        speed_scale: float = 0.5,
        orientation_mode: OrientationMode = OrientationMode.POSITION_ONLY,
    ) -> tuple[JointTrajectory | None, SimCheckResult]:
        """Generate smooth trajectory through Cartesian waypoints and run full safety check."""
        ...

    def verify_trajectory(self, trajectory: JointTrajectory) -> SimCheckResult:
        """Dry-run a joint trajectory and check collisions, joint limits, and workspace fence."""
        ...


@runtime_checkable
class PerceptionPipeline(Protocol):
    """RGB-D capture and 3D object grounding in the robot base frame."""

    def observe(
        self,
        robot_state: RobotState,
        query: str | None = None,
        save_artifacts: bool = True,
    ) -> SceneObservation: ...


@runtime_checkable
class PolicyRunner(Protocol):
    """System 1 local neural policy runner (LeRobot ACT / Diffusion / SmolVLA)."""

    def list_skills(self) -> list[str]: ...

    def run_skill(
        self,
        skill_name: str,
        instruction: str,
        timeout_sec: float = 15.0,
    ) -> SkillExecutionResult: ...


@runtime_checkable
class DatasetRecorder(Protocol):
    """Records verified RUA / teleop episodes in Hugging Face LeRobotDataset format."""

    def start_episode(self, task_description: str) -> str:
        """Start recording a new episode and return its episode ID."""
        ...

    def record_step(self, observation: SceneObservation, action_joints: list[float]) -> None: ...

    def finish_episode(self, save: bool) -> str | None:
        """Commit episode to disk if save=True, otherwise discard. Returns saved path or None."""
        ...
