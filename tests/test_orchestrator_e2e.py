"""End-to-end tests for MVP v0.2: Orchestrator, SimPerception, MockBackend, and MCP Server."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from lerua.agent.mcp_server import build_mcp_server
from lerua.agent.mcp_tools import (
    EmergencyStopInput,
    MoveToPoseInput,
    ObserveSceneInput,
    RecordingControlInput,
    RunLearnedSkillInput,
    SetGripperInput,
)
from lerua.core.orchestrator import LeRUAOrchestrator
from lerua.core.types import Pose3D

REPO_ROOT = Path(__file__).resolve().parent.parent
SIM_CONFIG = REPO_ROOT / "configs" / "b601rs_sim.yaml"


@pytest.fixture()
def orchestrator(tmp_path: Path) -> LeRUAOrchestrator:
    return LeRUAOrchestrator.from_sim_config(
        SIM_CONFIG,
        artifact_dir=tmp_path / "obs",
        log_dir=tmp_path / "logs",
    )


def test_observe_scene_returns_objects_and_query_filter(orchestrator: LeRUAOrchestrator) -> None:
    obs_all = orchestrator.observe_scene(ObserveSceneInput(query=None, save_image=True))
    labels = {o.label for o in obs_all.objects}
    assert {"red cube", "blue block", "yellow cylinder", "blue zone"}.issubset(labels)
    if obs_all.rgb_image_path is not None:
        img_file = Path(obs_all.rgb_image_path)
        assert img_file.exists() and img_file.stat().st_size > 100

    obs_blue = orchestrator.observe_scene(ObserveSceneInput(query="blue block", save_image=False))
    assert len(obs_blue.objects) == 1
    assert obs_blue.objects[0].label == "blue block"
    assert obs_blue.objects[0].center_base[0] == pytest.approx(0.34, abs=0.01)


def test_unsafe_move_blocked_and_safe_move_executes(orchestrator: LeRUAOrchestrator) -> None:
    initial_state = orchestrator.get_robot_state()

    # 1. Unsafe command plunging into table/block must be blocked without moving robot
    bad_res = orchestrator.move_to_pose(
        MoveToPoseInput(target=Pose3D(x=0.34, y=0.06, z=0.04))
    )
    assert bad_res.success is False
    assert bad_res.executed_on_hardware is False
    assert orchestrator.get_robot_state().joint_positions == initial_state.joint_positions

    # 2. Safe command with hover approach_offset_z must pass and update live state
    target = Pose3D(x=0.34, y=0.06, z=0.22)
    good_res = orchestrator.move_to_pose(
        MoveToPoseInput(target=target, approach_offset_z=0.08, speed_scale=0.6)
    )
    assert good_res.success is True, f"Expected safe move to pass, got: {good_res}"
    assert good_res.executed_on_hardware is True
    assert good_res.final_state is not None

    tcp = orchestrator.get_robot_state().ee_pose
    err = ((tcp.x - target.x) ** 2 + (tcp.y - target.y) ** 2 + (tcp.z - target.z) ** 2) ** 0.5
    assert err < 0.006

    # 3. Verify JSONL trace log recorded both blocked and passed commands
    assert orchestrator.trace_path is not None and orchestrator.trace_path.exists()
    lines = orchestrator.trace_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    assert '"status": "blocked"' in lines[0]
    assert '"status": "pass"' in lines[1]


def test_gripper_skill_recording_and_estop(orchestrator: LeRUAOrchestrator) -> None:
    # Gripper control
    g_state = orchestrator.set_gripper(SetGripperInput(width_ratio=0.15))
    assert g_state.gripper_width_ratio == pytest.approx(0.15)

    # Recording lifecycle
    rec_start = orchestrator.recording_control(
        RecordingControlInput(action="start", task_description="pick blue block")
    )
    assert rec_start["status"] == "recording"

    # System-1 skill handoff
    skill_ok = orchestrator.run_learned_skill(
        RunLearnedSkillInput(skill_name="smolvla_pick_place", instruction="pick blue block")
    )
    assert skill_ok.success is True
    skill_bad = orchestrator.run_learned_skill(
        RunLearnedSkillInput(skill_name="nonexistent_skill")
    )
    assert skill_bad.success is False

    rec_end = orchestrator.recording_control(RecordingControlInput(action="save_success"))
    assert rec_end["status"] == "saved"

    # Emergency stop blocks subsequent execution
    estop = orchestrator.emergency_stop(EmergencyStopInput(reason="unit test estop"))
    assert estop["status"] == "estopped"
    blocked_after_estop = orchestrator.move_to_pose(
        MoveToPoseInput(target=Pose3D(x=0.34, y=0.06, z=0.28))
    )
    assert blocked_after_estop.success is False
    assert "E-STOP" in blocked_after_estop.message


def test_mcp_server_registers_all_eight_tools(orchestrator: LeRUAOrchestrator) -> None:
    mcp = build_mcp_server(orchestrator)
    tools = asyncio.run(mcp.list_tools())
    tool_names = {t.name for t in tools}
    expected = {
        "get_robot_state",
        "observe_scene",
        "dry_run_trajectory",
        "move_to_pose",
        "set_gripper",
        "emergency_stop",
        "run_learned_skill",
        "recording_control",
    }
    assert expected == tool_names


def test_pick_and_place_red_cube_with_acm(orchestrator: LeRUAOrchestrator) -> None:
    """Full pick-and-place verifying dynamic ACM allows lifting grasped red_cube to red_zone."""
    # 1. Hover above red cube & open gripper
    assert orchestrator.move_to_pose(
        MoveToPoseInput(target=Pose3D(x=0.24, y=-0.30, z=0.225), approach_offset_z=0.05)
    ).success
    orchestrator.set_gripper(SetGripperInput(width_ratio=1.0))

    # 2. Descend to red cube & close gripper (attaches red_cube + activates dynamic ACM)
    assert orchestrator.move_to_pose(
        MoveToPoseInput(target=Pose3D(x=0.24, y=-0.30, z=0.125))
    ).success
    orchestrator.set_gripper(SetGripperInput(width_ratio=0.35))

    # 3. Lift up (previously blocked by ISSUE-001!) -> now passes via ACM
    lift_res = orchestrator.move_to_pose(
        MoveToPoseInput(target=Pose3D(x=0.24, y=-0.30, z=0.24))
    )
    assert lift_res.success is True, f"Lift after grasp failed: {lift_res}"

    # 4. Move to red zone (0.49, -0.16) & release gripper
    place_res = orchestrator.move_to_pose(
        MoveToPoseInput(target=Pose3D(x=0.49, y=-0.16, z=0.13), approach_offset_z=0.09)
    )
    assert place_res.success is True, f"Place at red zone failed: {place_res}"
    orchestrator.set_gripper(SetGripperInput(width_ratio=1.0))

    # 5. Rise above red zone and verify red_cube actually moved into red_zone!
    assert orchestrator.move_to_pose(
        MoveToPoseInput(target=Pose3D(x=0.49, y=-0.16, z=0.225))
    ).success

    obs = orchestrator.observe_scene(ObserveSceneInput(query="red cube", save_image=False))
    assert len(obs.objects) == 1
    rx, ry, rz = obs.objects[0].center_base
    assert rx == pytest.approx(0.49, abs=0.02)
    assert ry == pytest.approx(-0.16, abs=0.02)
    assert rz == pytest.approx(0.1225, abs=0.005)

