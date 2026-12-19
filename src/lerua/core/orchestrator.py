"""Central Control Harness orchestrator with Shadow-Sim gating and live command observability."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from lerua.core.interfaces import (
    DatasetRecorder,
    PerceptionPipeline,
    PolicyRunner,
    RobotBackend,
    ShadowSimulator,
)
from lerua.core.tool_schemas import (
    DryRunTrajectoryInput,
    EmergencyStopInput,
    LeRUAToolset,
    MoveToPoseInput,
    ObserveSceneInput,
    RecordingControlInput,
    RunLearnedSkillInput,
    SetGripperInput,
)
from lerua.core.types import (
    ExecutionResult,
    Pose3D,
    RobotState,
    SceneObservation,
    SimCheckResult,
    SkillExecutionResult,
)


class LeRUAOrchestrator(LeRUAToolset):
    """Single authoritative entry point enforcing Shadow-Sim safety before every motion."""

    def __init__(
        self,
        shadow_sim: ShadowSimulator,
        backend: RobotBackend,
        perception: PerceptionPipeline,
        policy_runner: PolicyRunner | None = None,
        recorder: DatasetRecorder | None = None,
        log_dir: str | Path | None = None,
    ) -> None:
        self.shadow_sim = shadow_sim
        self.backend = backend
        self.perception = perception
        self.policy_runner: PolicyRunner | None = policy_runner
        self.recorder = recorder

        self._active_episode_id: str | None = None
        self._active_episode_task: str = ""
        self._recorded_steps: int = 0

        self._cmd_seq = 0
        self._trace_path: Path | None = (
            Path(log_dir) / f"trace_{int(time.time())}.jsonl" if log_dir is not None else None
        )

        self.backend.connect()
        self.shadow_sim.sync_state(self.backend.get_state())

    @property
    def trace_path(self) -> Path | None:
        return self._trace_path

    def _emit_trace(
        self,
        tool: str,
        args: dict[str, Any],
        status: str,
        summary: str,
        target_pose: Pose3D | None = None,
        passed: bool | None = None,
    ) -> None:
        """Persist command trace to JSONL and broadcast live event to 3D viewer."""
        self._cmd_seq += 1
        event: dict[str, Any] = {
            "seq": self._cmd_seq,
            "timestamp": time.time(),
            "tool": tool,
            "args": args,
            "status": status,
            "summary": summary,
            "passed": passed,
            "target_pose": (
                [round(target_pose.x, 4), round(target_pose.y, 4), round(target_pose.z, 4)]
                if target_pose is not None
                else None
            ),
            "target_rpy": (
                [round(target_pose.roll, 3), round(target_pose.pitch, 3), round(target_pose.yaw, 3)]
                if target_pose is not None
                else None
            ),
        }

        if self._trace_path is not None:
            try:
                self._trace_path.parent.mkdir(parents=True, exist_ok=True)
                with self._trace_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(event, ensure_ascii=False) + "\n")
            except OSError:
                pass

        emit_fn = getattr(self.backend, "emit_event", None)
        if callable(emit_fn):
            emit_fn(event)

    @classmethod
    def from_sim_config(
        cls,
        config_path: str | Path,
        artifact_dir: str | Path | None = None,
        enable_viewer: bool = False,
        log_dir: str | Path | None = None,
    ) -> LeRUAOrchestrator:
        """Convenience factory delegating lazily to `lerua.runtime.build_sim_orchestrator`."""
        from lerua.runtime import build_sim_orchestrator

        return build_sim_orchestrator(
            config_path=config_path,
            artifact_dir=artifact_dir,
            enable_viewer=enable_viewer,
            log_dir=log_dir,
        )

    def get_robot_state(self) -> RobotState:
        state = self.backend.get_state()
        self.shadow_sim.sync_state(state)
        return state

    def observe_scene(self, params: ObserveSceneInput) -> SceneObservation:
        state = self.get_robot_state()
        obs = self.perception.observe(
            robot_state=state,
            query=params.query,
            save_artifacts=params.save_image,
        )
        # Synchronize perceived scene object poses into Shadow-Sim digital twin (Sim2Real ready)
        self.shadow_sim.sync_scene_objects(obs.objects)
        self._emit_trace(
            tool="observe_scene",
            args={"query": params.query, "save_image": params.save_image},
            status="ok",
            summary=f"detected {len(obs.objects)} object(s)",
            passed=True,
        )
        return obs

    def dry_run_trajectory(self, params: DryRunTrajectoryInput) -> SimCheckResult:
        state = self.get_robot_state()
        _, verdict = self.shadow_sim.plan_trajectory(
            current_joints=state.joint_positions,
            waypoints=params.waypoints,
            speed_scale=params.speed_scale,
            orientation_mode=params.orientation_mode,
        )
        clr_info = (
            f", clr={verdict.min_clearance_m*1000:.1f}mm"
            if verdict.min_clearance_m is not None
            else ""
        )
        self._emit_trace(
            tool="dry_run_trajectory",
            args={
                "waypoints": len(params.waypoints),
                "speed_scale": params.speed_scale,
                "mode": params.orientation_mode.value,
            },
            status="pass" if verdict.passed else "blocked",
            summary=f"{verdict.failure_reason} ({verdict.sim_duration_ms:.1f}ms{clr_info})",
            target_pose=params.waypoints[-1] if params.waypoints else None,
            passed=verdict.passed,
        )
        return verdict

    def move_to_pose(self, params: MoveToPoseInput) -> ExecutionResult:
        state = self.get_robot_state()

        waypoints: list[Pose3D] = []
        if params.approach_offset_z > 0.0:
            waypoints.append(
                Pose3D(
                    x=params.target.x,
                    y=params.target.y,
                    z=params.target.z + params.approach_offset_z,
                    roll=params.target.roll,
                    pitch=params.target.pitch,
                    yaw=params.target.yaw,
                )
            )
        waypoints.append(params.target)

        traj, verdict = self.shadow_sim.plan_trajectory(
            current_joints=state.joint_positions,
            waypoints=waypoints,
            speed_scale=params.speed_scale,
            orientation_mode=params.orientation_mode,
        )
        move_args = {
            "x": round(params.target.x, 3),
            "y": round(params.target.y, 3),
            "z": round(params.target.z, 3),
            "hover_z": round(params.approach_offset_z, 3),
            "mode": params.orientation_mode.value,
        }
        if params.orientation_mode.value != "position_only":
            move_args["yaw"] = round(params.target.yaw, 2)

        # Mandatory Shadow-Sim gate: NEVER execute unverified trajectories
        if not verdict.passed or traj is None:
            self._emit_trace(
                tool="move_to_pose",
                args=move_args,
                status="blocked",
                summary=f"BLOCKED ({verdict.failure_reason}, {verdict.sim_duration_ms:.1f}ms): {verdict.suggestion}",
                target_pose=params.target,
                passed=False,
            )
            return ExecutionResult(
                success=False,
                sim_check=verdict,
                executed_on_hardware=False,
                final_state=state,
                message=f"Blocked by Shadow-Sim ({verdict.failure_reason}): {verdict.suggestion}",
            )

        if params.force_dry_run:
            self._emit_trace(
                tool="move_to_pose",
                args={**move_args, "force_dry_run": True},
                status="dry_run",
                summary=f"PASS dry-run ({verdict.sim_duration_ms:.1f}ms)",
                target_pose=params.target,
                passed=True,
            )
            return ExecutionResult(
                success=True,
                sim_check=verdict,
                executed_on_hardware=False,
                final_state=state,
                message="Dry-run verified safe; hardware execution skipped (force_dry_run=True).",
            )

        # Show green approved target sphere right BEFORE executing trajectory!
        clr_info = (
            f", clr={verdict.min_clearance_m*1000:.1f}mm"
            if verdict.min_clearance_m is not None
            else ""
        )
        self._emit_trace(
            tool="move_to_pose",
            args=move_args,
            status="pass",
            summary=f"PASS ({verdict.sim_duration_ms:.1f}ms, {len(traj.positions)} steps{clr_info})",
            target_pose=params.target,
            passed=True,
        )

        try:
            final_state = self.backend.execute_trajectory(traj)
            self.shadow_sim.sync_state(final_state)
            if self._active_episode_id is not None:
                self._recorded_steps += len(traj.positions)
            return ExecutionResult(
                success=True,
                sim_check=verdict,
                executed_on_hardware=True,
                final_state=final_state,
                message=f"Executed {len(traj.positions)}-step verified trajectory safely.",
            )
        except Exception as exc:
            self._emit_trace(
                tool="move_to_pose",
                args=move_args,
                status="error",
                summary=f"backend error: {exc}",
                target_pose=params.target,
                passed=False,
            )
            return ExecutionResult(
                success=False,
                sim_check=verdict,
                executed_on_hardware=False,
                final_state=self.backend.get_state(),
                message=f"Backend execution error: {exc}",
            )

    def set_gripper(self, params: SetGripperInput) -> RobotState:
        prev_payload = self.backend.get_state().attached_payload
        final_state = self.backend.set_gripper(
            width_ratio=params.width_ratio,
            max_effort=params.max_effort,
        )
        self.shadow_sim.sync_state(final_state)

        # After releasing an object, sync its settled resting pose into Shadow-Sim digital twin
        if prev_payload is not None and final_state.attached_payload is None:
            obs = self.perception.observe(
                robot_state=final_state,
                query=None,
                save_artifacts=False,
            )
            self.shadow_sim.sync_scene_objects(obs.objects)

        if self._active_episode_id is not None:
            self._recorded_steps += 1
        attached = (
            final_state.attached_payload.body_name
            if final_state.attached_payload is not None
            else getattr(self.backend, "attached_object", None)
        )
        extra = f" | ATTACHED={attached}" if attached else ""
        self._emit_trace(
            tool="set_gripper",
            args={"width_ratio": round(params.width_ratio, 2)},
            status="ok",
            summary=f"width={final_state.gripper_width_ratio:.2f}{extra}",
            passed=True,
        )
        return final_state

    def emergency_stop(self, params: EmergencyStopInput) -> dict[str, str]:
        self.backend.emergency_stop(params.reason)
        self._emit_trace(
            tool="emergency_stop",
            args={"reason": params.reason},
            status="estop",
            summary=f"E-STOP triggered: {params.reason}",
            passed=False,
        )
        return {
            "status": "estopped",
            "reason": params.reason,
        }

    def run_learned_skill(self, params: RunLearnedSkillInput) -> SkillExecutionResult:
        if self.policy_runner is None:
            result = SkillExecutionResult(
                skill_name=params.skill_name,
                success=False,
                steps_executed=0,
                duration_sec=0.0,
                termination_reason="error",
                message="No PolicyRunner is configured on this LeRUAOrchestrator instance.",
            )
            self._emit_trace(
                tool="run_learned_skill",
                args={"skill_name": params.skill_name, "instruction": params.instruction},
                status="error",
                summary=result.message,
                passed=False,
            )
            return result
        result = self.policy_runner.run_skill(
            skill_name=params.skill_name,
            instruction=params.instruction,
            timeout_sec=params.timeout_sec,
        )
        self.shadow_sim.sync_state(self.backend.get_state())
        self._emit_trace(
            tool="run_learned_skill",
            args={"skill_name": params.skill_name, "instruction": params.instruction},
            status="pass" if result.success else "error",
            summary=result.message,
            passed=result.success,
        )
        return result

    def recording_control(self, params: RecordingControlInput) -> dict[str, str]:
        if params.action == "start":
            ep_id = (
                self.recorder.start_episode(params.task_description)
                if self.recorder is not None
                else f"ep_{int(time.time())}"
            )
            self._active_episode_id = ep_id
            self._active_episode_task = params.task_description
            self._recorded_steps = 0
            self._emit_trace(
                tool="recording_control",
                args={"action": "start", "task": params.task_description},
                status="ok",
                summary=f"recording started ({ep_id})",
                passed=True,
            )
            return {
                "status": "recording",
                "episode_id": ep_id,
                "task": params.task_description,
            }

        if self._active_episode_id is None:
            return {"status": "idle", "message": "No active recording episode."}

        save = params.action == "save_success"
        saved_path = self.recorder.finish_episode(save=save) if self.recorder is not None else None
        ep_id = self._active_episode_id
        steps = self._recorded_steps
        self._active_episode_id = None
        self._recorded_steps = 0
        self._emit_trace(
            tool="recording_control",
            args={"action": params.action},
            status="ok",
            summary=f"{'saved' if save else 'discarded'} {ep_id} ({steps} steps)",
            passed=True,
        )
        return {
            "status": "saved" if save else "discarded",
            "episode_id": ep_id,
            "steps": str(steps),
            "path": saved_path or "(in-memory stub; LeRobotDataset writer scheduled for v0.3)",
        }
