"""Tests for MVP v0.2.3: Shadow-Sim carried payload sync, liftoff filter, OBB fence, and clearance."""

from __future__ import annotations

import math
from pathlib import Path

import mujoco
import pytest

from lerua.agent.mcp_tools import MoveToPoseInput, ObserveSceneInput, SetGripperInput
from lerua.core.orchestrator import LeRUAOrchestrator
from lerua.core.types import OrientationMode, PerceptionObject, Pose3D
from lerua.sim.mujoco_shadow import MuJoCoShadowSim

REPO_ROOT = Path(__file__).resolve().parent.parent
SIM_CONFIG = REPO_ROOT / "configs" / "b601rs_sim.yaml"


@pytest.fixture()
def shadow_sim() -> MuJoCoShadowSim:
    return MuJoCoShadowSim(SIM_CONFIG)


@pytest.fixture()
def orchestrator(tmp_path: Path) -> LeRUAOrchestrator:
    return LeRUAOrchestrator.from_sim_config(
        SIM_CONFIG,
        artifact_dir=tmp_path / "obs",
        log_dir=tmp_path / "logs",
    )


def test_single_arg_attach_payload_auto_computes_se3_offset(shadow_sim: MuJoCoShadowSim) -> None:
    """Calling attach_payload('red_cube') with no offset auto-derives SE(3) and moves payload."""
    # Move Shadow-Sim directly to grasp pose above red_cube (0.24, -0.30, 0.125)
    q_grasp = shadow_sim.solve_ik(
        Pose3D(x=0.24, y=-0.30, z=0.125, yaw=0.0),
        orientation_mode=OrientationMode.TOP_DOWN,
    )
    assert q_grasp is not None
    state = shadow_sim.get_current_state()
    state.joint_positions = q_grasp
    state.gripper_width_ratio = 0.35
    shadow_sim.sync_state(state)

    # Single-argument attach_payload must auto-derive local_pos and local_quat_wxyz
    payload = shadow_sim.attach_payload("red_cube")
    assert payload is not None
    assert payload.body_name == "red_cube"
    assert abs(payload.local_pos[0]) < 0.02

    # Moving to hover via sync_state must carry red_cube up with TCP in shadow_sim.data!
    q_hover = shadow_sim.solve_ik(
        Pose3D(x=0.24, y=-0.30, z=0.210, yaw=0.0),
        seed_joints=q_grasp,
        orientation_mode=OrientationMode.TOP_DOWN,
    )
    assert q_hover is not None
    hover_state = shadow_sim.get_current_state()
    hover_state.joint_positions = q_hover
    shadow_sim.sync_state(hover_state)

    bid = mujoco.mj_name2id(shadow_sim.model, mujoco.mjtObj.mjOBJ_BODY, "red_cube")
    assert shadow_sim.data.xpos[bid][2] > 0.19

    # Plunging carried red_cube into tabletop (TCP at z=0.110, inside TCP fence) must be blocked
    _, verdict = shadow_sim.plan_trajectory(
        current_joints=q_hover,
        waypoints=[Pose3D(x=0.24, y=-0.30, z=0.110, yaw=0.0)],
        orientation_mode=OrientationMode.TOP_DOWN,
    )
    assert verdict.passed is False
    assert verdict.failure_reason == "payload_collision"
    assert "below tcp" in verdict.suggestion.lower()


def test_payload_sweeping_into_other_block_returns_payload_collision(
    orchestrator: LeRUAOrchestrator,
) -> None:
    """Carrying red_cube low horizontally into blue_block must trigger payload_collision."""
    orchestrator.set_gripper(SetGripperInput(width_ratio=1.0))
    assert orchestrator.move_to_pose(
        MoveToPoseInput(
            target=Pose3D(x=0.24, y=-0.30, z=0.125, yaw=0.0),
            approach_offset_z=0.08,
            orientation_mode=OrientationMode.TOP_DOWN,
        )
    ).success
    orchestrator.set_gripper(SetGripperInput(width_ratio=0.35))
    assert orchestrator.get_robot_state().attached_payload is not None
    assert orchestrator.get_robot_state().attached_payload.body_name == "red_cube"

    # Lift only slightly (z=0.140 -> red_cube spans z=[0.115, 0.160], overlapping blue_block top=0.138)
    assert orchestrator.move_to_pose(
        MoveToPoseInput(
            target=Pose3D(x=0.24, y=-0.30, z=0.140, yaw=0.0),
            orientation_mode=OrientationMode.TOP_DOWN,
        )
    ).success

    # Sweep straight through blue_block at (0.34, 0.06, 0.140) without hover clearance
    sweep_res = orchestrator.move_to_pose(
        MoveToPoseInput(
            target=Pose3D(x=0.34, y=0.06, z=0.140, yaw=0.0),
            orientation_mode=OrientationMode.TOP_DOWN,
        )
    )
    assert sweep_res.success is False
    assert sweep_res.executed_on_hardware is False
    assert sweep_res.sim_check.failure_reason == "payload_collision"
    geoms = {g for c in sweep_res.sim_check.collisions for g in (c.geom_a, c.geom_b)}
    assert "red_cube_geom" in geoms
    # yellow_cylinder sits between red_cube (0.24,-0.30) and blue_block (0.34,0.06)
    assert geoms & {"yellow_cylinder_geom", "blue_block_geom"}


def test_stack_and_unstack_red_cube_on_blue_block_liftoff_filter(
    orchestrator: LeRUAOrchestrator,
) -> None:
    """Stack red_cube on blue_block, then re-grasp and unstack (tests liftoff separation filter)."""
    # 1. Pick red_cube
    orchestrator.set_gripper(SetGripperInput(width_ratio=1.0))
    assert orchestrator.move_to_pose(
        MoveToPoseInput(
            target=Pose3D(x=0.24, y=-0.30, z=0.125, yaw=0.0),
            approach_offset_z=0.08,
            orientation_mode=OrientationMode.TOP_DOWN,
        )
    ).success
    orchestrator.set_gripper(SetGripperInput(width_ratio=0.35))

    # 2. Lift high and place onto blue_block (0.34, 0.06), blue_block top = 0.138, red_cube center ~ 0.1605
    assert orchestrator.move_to_pose(
        MoveToPoseInput(
            target=Pose3D(x=0.24, y=-0.30, z=0.220, yaw=0.0),
            orientation_mode=OrientationMode.TOP_DOWN,
        )
    ).success
    place_res = orchestrator.move_to_pose(
        MoveToPoseInput(
            target=Pose3D(x=0.34, y=0.06, z=0.170, yaw=0.0),
            approach_offset_z=0.06,
            orientation_mode=OrientationMode.TOP_DOWN,
        )
    )
    assert place_res.success is True, f"Stack placement failed: {place_res}"

    # Release -> MockSimRobotBackend settles red_cube onto blue_block top (0.138 + 0.0225 = 0.1605)
    orchestrator.set_gripper(SetGripperInput(width_ratio=1.0))
    obs_stacked = orchestrator.observe_scene(ObserveSceneInput(query="red cube", save_image=False))
    assert obs_stacked.objects[0].center_base[2] == pytest.approx(0.1605, abs=0.005)

    # 3. Re-grasp stacked red_cube slightly snug (inducing ~1mm resting contact with blue_block)
    #    and verify liftoff separation filter allows lifting straight up!
    assert orchestrator.move_to_pose(
        MoveToPoseInput(
            target=Pose3D(x=0.34, y=0.06, z=0.160, yaw=0.0),
            orientation_mode=OrientationMode.TOP_DOWN,
        )
    ).success
    orchestrator.set_gripper(SetGripperInput(width_ratio=0.35))
    assert orchestrator.get_robot_state().attached_payload is not None

    # Inject a 1.2mm initial resting penetration into Shadow-Sim to rigorously exercise liftoff filter
    shadow = orchestrator.shadow_sim
    assert isinstance(shadow, MuJoCoShadowSim)
    assert shadow._attached_local_pos is not None
    # Push slightly downward along TCP local +X (which points world -Z in TOP_DOWN)
    shadow._attached_local_pos = shadow._attached_local_pos + [0.0012, 0.0, 0.0]

    # Lifting straight up (separating from blue_block) must PASS via liftoff filter
    lift_q0 = orchestrator.get_robot_state().joint_positions
    _, lift_verdict = shadow.plan_trajectory(
        current_joints=lift_q0,
        waypoints=[Pose3D(x=0.34, y=0.06, z=0.220, yaw=0.0)],
        orientation_mode=OrientationMode.TOP_DOWN,
    )
    assert lift_verdict.passed is True, f"Liftoff separation should pass: {lift_verdict}"

    # Pushing downward from the same initial resting contact (increasing penetration) must FAIL
    _, push_verdict = shadow.plan_trajectory(
        current_joints=lift_q0,
        waypoints=[Pose3D(x=0.34, y=0.06, z=0.150, yaw=0.0)],
        orientation_mode=OrientationMode.TOP_DOWN,
    )
    assert push_verdict.passed is False
    assert push_verdict.failure_reason == "payload_collision"


def test_payload_protruding_outside_workspace_fence_is_blocked(
    shadow_sim: MuJoCoShadowSim,
) -> None:
    """TCP inside X<=0.72 fence while carried payload protrudes beyond X=0.72 must be blocked."""
    # Position arm near yellow_cylinder (0.33, -0.20, 0.126), attach it, then move to X=0.705
    # in horizontal orientation (default roll=0, pitch=0, yaw=0) where payload extends beyond X=0.72.
    q_grasp = shadow_sim.solve_ik(
        Pose3D(x=0.33, y=-0.20, z=0.126, yaw=0.0),
        orientation_mode=OrientationMode.TOP_DOWN,
    )
    assert q_grasp is not None
    st = shadow_sim.get_current_state()
    st.joint_positions = q_grasp
    st.gripper_width_ratio = 0.30
    shadow_sim.sync_state(st)

    payload = shadow_sim.attach_payload("yellow_cylinder")
    assert payload is not None

    # Move high first, then target X=0.705 (TCP inside [0.05, 0.72], but yellow_cylinder radius=0.020
    # / half-height=0.026 pushes payload AABB max X > 0.72!)
    q_high = shadow_sim.solve_ik(
        Pose3D(x=0.50, y=0.0, z=0.28),
        seed_joints=q_grasp,
        orientation_mode=OrientationMode.POSITION_ONLY,
    )
    assert q_high is not None
    st_high = shadow_sim.get_current_state()
    st_high.joint_positions = q_high
    shadow_sim.sync_state(st_high)

    _, verdict = shadow_sim.plan_trajectory(
        current_joints=q_high,
        waypoints=[Pose3D(x=0.708, y=0.0, z=0.28)],
        orientation_mode=OrientationMode.POSITION_ONLY,
    )
    assert verdict.passed is False
    assert verdict.failure_reason == "workspace_fence"
    assert "yellow_cylinder" in verdict.suggestion


def test_sync_scene_objects_and_min_clearance_reporting(shadow_sim: MuJoCoShadowSim) -> None:
    """sync_scene_objects updates digital twin obstacles and verify_trajectory reports min_clearance_m."""
    # Move blue_block to a new perceived location (0.40, -0.10, 0.119) via sync_scene_objects
    moved_block = PerceptionObject(
        label="blue block",
        confidence=0.98,
        center_base=(0.40, -0.10, 0.119),
        bbox_size_m=(0.052, 0.032, 0.038),
        yaw_rad=math.pi / 4,
    )
    shadow_sim.sync_scene_objects([moved_block])

    bid = mujoco.mj_name2id(shadow_sim.model, mujoco.mjtObj.mjOBJ_BODY, "blue_block")
    assert shadow_sim.data.xpos[bid][0] == pytest.approx(0.40, abs=1e-4)
    assert shadow_sim.data.xpos[bid][1] == pytest.approx(-0.10, abs=1e-4)

    # Safe high hover must pass AND report a concrete positive min_clearance_m (not None)
    state = shadow_sim.get_current_state()
    _, safe_verdict = shadow_sim.plan_trajectory(
        current_joints=state.joint_positions,
        waypoints=[Pose3D(x=0.40, y=-0.10, z=0.260)],
        orientation_mode=OrientationMode.POSITION_ONLY,
    )
    assert safe_verdict.passed is True
    assert safe_verdict.min_clearance_m is not None
    assert safe_verdict.min_clearance_m > 0.02

    # Descending straight onto the newly synced obstacle position with closed gripper must be blocked
    state.gripper_width_ratio = 0.1
    shadow_sim.sync_state(state)
    _, hit_verdict = shadow_sim.plan_trajectory(
        current_joints=state.joint_positions,
        waypoints=[Pose3D(x=0.40, y=-0.10, z=0.115, yaw=0.0)],
        orientation_mode=OrientationMode.TOP_DOWN,
    )
    assert hit_verdict.passed is False
    assert hit_verdict.failure_reason == "env_collision"
    geoms = {g for c in hit_verdict.collisions for g in (c.geom_a, c.geom_b)}
    assert "blue_block_geom" in geoms
