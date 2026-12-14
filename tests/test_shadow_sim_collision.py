"""Automated Shadow-Sim safety verification tests on official B601-RS model."""

from __future__ import annotations

from pathlib import Path

import pytest

from lerua.core.types import Pose3D
from lerua.sim.mujoco_shadow import MuJoCoShadowSim

REPO_ROOT = Path(__file__).resolve().parent.parent
SIM_CONFIG = REPO_ROOT / "configs" / "b601rs_sim.yaml"


@pytest.fixture(scope="module")
def shadow_sim() -> MuJoCoShadowSim:
    return MuJoCoShadowSim(SIM_CONFIG)


def test_safe_hover_above_blue_block_passes(shadow_sim: MuJoCoShadowSim) -> None:
    """Moving to a safe hover pose above the blue block (0.34, 0.06, 0.28) must pass."""
    state = shadow_sim.get_current_state()
    target = Pose3D(x=0.34, y=0.06, z=0.28)

    traj, verdict = shadow_sim.plan_trajectory(
        current_joints=state.joint_positions,
        waypoints=[target],
        speed_scale=0.6,
    )

    assert verdict.passed is True, f"Expected safe hover to pass, got: {verdict}"
    assert traj is not None
    assert len(traj.positions) > 10

    # Verify final FK reaches within 6mm of target
    final_pose = shadow_sim.ik.forward_kinematics(traj.positions[-1])
    err = (
        (final_pose.x - target.x) ** 2
        + (final_pose.y - target.y) ** 2
        + (final_pose.z - target.z) ** 2
    ) ** 0.5
    assert err < 0.006, f"IK position error too large: {err:.4f}m"


def test_table_crash_trajectory_is_blocked(shadow_sim: MuJoCoShadowSim) -> None:
    """A dangerous trajectory plunging into the tabletop (z=0.04m) must be intercepted."""
    state = shadow_sim.get_current_state()
    # Tabletop surface is at z=0.10m; commanding z=0.04m drives the gripper into the table
    dangerous_target = Pose3D(x=0.34, y=0.06, z=0.04)

    traj, verdict = shadow_sim.plan_trajectory(
        current_joints=state.joint_positions,
        waypoints=[dangerous_target],
        speed_scale=0.5,
    )

    assert verdict.passed is False
    assert traj is None
    assert verdict.failure_reason in {"env_collision", "workspace_fence"}
    assert len(verdict.suggestion) > 0


def test_unreachable_target_is_blocked(shadow_sim: MuJoCoShadowSim) -> None:
    """A target 2.0m away (beyond ~0.75m reach) must fail with ik_unreachable."""
    state = shadow_sim.get_current_state()
    far_target = Pose3D(x=2.0, y=0.0, z=0.30)

    traj, verdict = shadow_sim.plan_trajectory(
        current_joints=state.joint_positions,
        waypoints=[far_target],
        speed_scale=0.5,
    )

    assert verdict.passed is False
    assert traj is None
    assert verdict.failure_reason == "ik_unreachable"
    assert "outside" in verdict.suggestion.lower()
