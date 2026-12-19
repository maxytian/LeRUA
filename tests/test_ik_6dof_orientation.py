"""Unit & E2E tests for MVP v0.2.2: 6-DoF orientation IK, Top-Down mode, and SE(3) grasp."""

from __future__ import annotations

import asyncio
import math
from pathlib import Path

import numpy as np
import pytest

from lerua.agent.mcp_server import build_mcp_server
from lerua.agent.mcp_tools import MoveToPoseInput, ObserveSceneInput, SetGripperInput
from lerua.core.orchestrator import LeRUAOrchestrator
from lerua.core.types import OrientationMode, Pose3D
from lerua.sim.ik_solver import euler_xyz_to_rotmat, so3_error_world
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


def _angle_diff(a: float, b: float) -> float:
    """Smallest signed angular difference wrapped to [-pi, pi]."""
    return math.atan2(math.sin(a - b), math.cos(a - b))


def test_so3_ik_180_degree_flip_no_false_convergence(shadow_sim: MuJoCoShadowSim) -> None:
    """180-deg target flip must NOT falsely converge at step 0 (fixes skew-symmetric bug)."""
    # Direct SO(3) error check at exact 180 deg
    r0 = euler_xyz_to_rotmat(0.1, 0.3, -0.4)
    r180 = euler_xyz_to_rotmat(0.0, 0.0, math.pi) @ r0
    _, err_rad = so3_error_world(r180, r0)
    assert err_rad == pytest.approx(math.pi, abs=1e-4)

    # 1. Reachable 180-deg jaw flip in strict Top-Down pose above blue_block
    pose_0 = Pose3D(x=0.34, y=0.06, z=0.14, roll=0.0, pitch=math.pi / 2, yaw=0.0)
    q0 = shadow_sim.solve_ik(pose_0, orientation_mode=OrientationMode.FULL_6D)
    assert q0 is not None

    pose_180 = Pose3D(x=0.34, y=0.06, z=0.14, roll=0.0, pitch=math.pi / 2, yaw=math.pi)
    q180 = shadow_sim.solve_ik(pose_180, seed_joints=q0, orientation_mode=OrientationMode.FULL_6D)
    assert q180 is not None

    pos_act, rot_act = shadow_sim.ik.forward_kinematics_matrix(q180)
    rot_tgt = euler_xyz_to_rotmat(0.0, math.pi / 2, math.pi)
    _, rot_err = so3_error_world(rot_tgt, rot_act)
    pos_err = float(np.linalg.norm(pos_act - np.array([0.34, 0.06, 0.14])))
    assert pos_err < 0.005
    assert rot_err < 0.06

    # 2. Home position flipped 180 deg around Z must NEVER return a 180-deg wrong solution
    home_fk = shadow_sim.ik.forward_kinematics(shadow_sim._current_joints)
    flipped_home = Pose3D(
        x=home_fk.x,
        y=home_fk.y,
        z=home_fk.z,
        roll=0.0,
        pitch=home_fk.pitch,
        yaw=math.pi,
    )
    q_flip = shadow_sim.solve_ik(
        flipped_home,
        seed_joints=shadow_sim._current_joints,
        orientation_mode=OrientationMode.FULL_6D,
    )
    if q_flip is not None:
        _, r_flip = shadow_sim.ik.forward_kinematics_matrix(q_flip)
        r_tgt = euler_xyz_to_rotmat(0.0, home_fk.pitch, math.pi)
        _, flip_err = so3_error_world(r_tgt, r_flip)
        assert flip_err < 0.06


def test_top_down_strict_vertical_at_grasp_objects(shadow_sim: MuJoCoShadowSim) -> None:
    """Near/mid grasp objects must achieve strict vertical downward orientation (< 4 deg)."""
    cases = [
        ("red_cube", Pose3D(x=0.24, y=-0.30, z=0.125, yaw=0.0)),
        ("blue_block_0", Pose3D(x=0.34, y=0.06, z=0.125, yaw=0.0)),
        ("blue_block_90", Pose3D(x=0.34, y=0.06, z=0.125, yaw=math.pi / 2)),
        ("yellow_cylinder", Pose3D(x=0.33, y=-0.20, z=0.126, yaw=-math.pi / 4)),
    ]
    down_vec = np.array([0.0, 0.0, -1.0])

    for name, pose in cases:
        q = shadow_sim.solve_ik(pose, orientation_mode=OrientationMode.TOP_DOWN)
        assert q is not None, f"Top-Down IK failed for {name}"
        pos_act, rot_act = shadow_sim.ik.forward_kinematics_matrix(q)

        pos_err = float(np.linalg.norm(pos_act - np.array([pose.x, pose.y, pose.z])))
        assert pos_err < 0.005, f"{name} pos_err={pos_err:.4f}m"

        # TCP local +X must point straight down (-Z)
        approach_dir = rot_act[:, 0]
        down_angle_deg = math.degrees(math.acos(float(np.clip(np.dot(approach_dir, down_vec), -1.0, 1.0))))
        assert down_angle_deg < 4.0, f"{name} approach tilt={down_angle_deg:.2f}deg"

        # TCP local +Y (jaw opening axis) must align with [-sin(yaw), cos(yaw), 0]
        expected_jaw = np.array([-math.sin(pose.yaw), math.cos(pose.yaw), 0.0])
        jaw_angle_deg = math.degrees(
            math.acos(float(np.clip(np.dot(rot_act[:, 1], expected_jaw), -1.0, 1.0)))
        )
        assert jaw_angle_deg < 4.0, f"{name} jaw alignment error={jaw_angle_deg:.2f}deg"


def test_full_6d_far_zone_reports_orientation_unreachable(shadow_sim: MuJoCoShadowSim) -> None:
    """Strict 90-deg FULL_6D at far red_zone must diagnose ik_orientation_unreachable; TOP_DOWN adapts."""
    state = shadow_sim.get_current_state()
    far_target = Pose3D(x=0.49, y=-0.16, z=0.130, roll=0.0, pitch=math.pi / 2, yaw=0.0)

    traj_strict, verdict_strict = shadow_sim.plan_trajectory(
        current_joints=state.joint_positions,
        waypoints=[far_target],
        speed_scale=0.6,
        orientation_mode=OrientationMode.FULL_6D,
    )
    assert traj_strict is None
    assert verdict_strict.passed is False
    assert verdict_strict.failure_reason == "ik_orientation_unreachable"
    assert "top_down" in verdict_strict.suggestion.lower()

    # Switching to TOP_DOWN automatically tilts along radial plane and passes cleanly
    traj_td, verdict_td = shadow_sim.plan_trajectory(
        current_joints=state.joint_positions,
        waypoints=[Pose3D(x=0.49, y=-0.16, z=0.220, yaw=0.0), far_target],
        speed_scale=0.6,
        orientation_mode=OrientationMode.TOP_DOWN,
    )
    assert verdict_td.passed is True, f"Expected adaptive top_down to pass: {verdict_td}"
    assert traj_td is not None


def test_rotated_grasp_and_place_blue_block_updates_object_yaw(
    orchestrator: LeRUAOrchestrator,
) -> None:
    """Pick blue_block in TOP_DOWN yaw=0, rotate wrist to yaw=+pi/2, place in blue_zone."""
    obs_before = orchestrator.observe_scene(ObserveSceneInput(query="blue block", save_image=False))
    assert len(obs_before.objects) == 1
    assert obs_before.objects[0].yaw_rad == pytest.approx(0.0, abs=0.05)

    # 1. Open gripper & approach blue_block top-down (yaw=0)
    orchestrator.set_gripper(SetGripperInput(width_ratio=1.0))
    res_descend = orchestrator.move_to_pose(
        MoveToPoseInput(
            target=Pose3D(x=0.34, y=0.06, z=0.122, yaw=0.0),
            approach_offset_z=0.10,
            orientation_mode=OrientationMode.TOP_DOWN,
        )
    )
    assert res_descend.success is True, f"Descend failed: {res_descend}"

    # 2. Close gripper to grasp blue_block (3.2cm width along Y)
    orchestrator.set_gripper(SetGripperInput(width_ratio=0.25))
    assert orchestrator.backend.attached_object == "blue_block"

    # 3. Lift up & rotate wrist by +90 deg while moving to blue_zone (0.49, 0.00)
    res_lift = orchestrator.move_to_pose(
        MoveToPoseInput(
            target=Pose3D(x=0.34, y=0.06, z=0.230, yaw=0.0),
            orientation_mode=OrientationMode.TOP_DOWN,
        )
    )
    assert res_lift.success is True, f"Lift failed: {res_lift}"

    res_place = orchestrator.move_to_pose(
        MoveToPoseInput(
            target=Pose3D(x=0.49, y=0.00, z=0.135, yaw=math.pi / 2),
            approach_offset_z=0.09,
            orientation_mode=OrientationMode.TOP_DOWN,
        )
    )
    assert res_place.success is True, f"Rotated place failed: {res_place}"

    # 4. Release & retreat
    orchestrator.set_gripper(SetGripperInput(width_ratio=1.0))
    assert orchestrator.backend.attached_object is None
    res_retreat = orchestrator.move_to_pose(
        MoveToPoseInput(
            target=Pose3D(x=0.49, y=0.00, z=0.230, yaw=math.pi / 2),
            orientation_mode=OrientationMode.TOP_DOWN,
        )
    )
    assert res_retreat.success is True

    # 5. Verify blue_block moved to blue_zone AND rotated ~90 deg!
    obs_after = orchestrator.observe_scene(ObserveSceneInput(query="blue block", save_image=False))
    assert len(obs_after.objects) == 1
    obj = obs_after.objects[0]
    assert obj.center_base[0] == pytest.approx(0.49, abs=0.025)
    assert obj.center_base[1] == pytest.approx(0.00, abs=0.025)
    assert obj.center_base[2] == pytest.approx(0.119, abs=0.005)
    assert abs(_angle_diff(obj.yaw_rad, math.pi / 2)) < 0.15


def test_carried_object_collision_blocked_by_shadow_sim(
    orchestrator: LeRUAOrchestrator,
) -> None:
    """Shadow-Sim dry-run must sync attached object SE(3) and block carried-object table collision."""
    # Grasp red_cube (half-height 0.0225m, tabletop at z=0.10m)
    orchestrator.set_gripper(SetGripperInput(width_ratio=1.0))
    assert orchestrator.move_to_pose(
        MoveToPoseInput(
            target=Pose3D(x=0.24, y=-0.30, z=0.125, yaw=0.0),
            approach_offset_z=0.08,
            orientation_mode=OrientationMode.TOP_DOWN,
        )
    ).success
    orchestrator.set_gripper(SetGripperInput(width_ratio=0.35))
    assert orchestrator.backend.attached_object == "red_cube"

    # Lift slightly then command TCP to z=0.110 (inside z>=0.105 TCP fence,
    # but pushes the 4.5cm-tall carried red_cube ~1.2cm deep into the tabletop!)
    assert orchestrator.move_to_pose(
        MoveToPoseInput(
            target=Pose3D(x=0.24, y=-0.30, z=0.200, yaw=0.0),
            orientation_mode=OrientationMode.TOP_DOWN,
        )
    ).success

    crash_res = orchestrator.move_to_pose(
        MoveToPoseInput(
            target=Pose3D(x=0.24, y=-0.30, z=0.110, yaw=0.0),
            orientation_mode=OrientationMode.TOP_DOWN,
        )
    )
    assert crash_res.success is False
    assert crash_res.executed_on_hardware is False
    assert crash_res.sim_check.failure_reason == "payload_collision"
    involved_geoms = {
        g for c in crash_res.sim_check.collisions for g in (c.geom_a, c.geom_b)
    }
    assert "red_cube_geom" in involved_geoms


def test_mcp_tools_expose_orientation_mode_schema(orchestrator: LeRUAOrchestrator) -> None:
    """MCP server tool schemas for move_to_pose & dry_run_trajectory must expose orientation_mode."""
    mcp = build_mcp_server(orchestrator)
    tools = {t.name: t for t in asyncio.run(mcp.list_tools())}
    for tool_name in ("move_to_pose", "dry_run_trajectory"):
        props = tools[tool_name].input_schema["properties"]
        assert "orientation_mode" in props
