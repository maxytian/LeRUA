"""Tests for MVP v0.2.4: core decoupling, mj_inverse torque limits, dynamic MJCF discovery, MCP compat."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import mujoco
import pytest

from lerua.agent.mcp_server import _run_mcp_server
from lerua.core.types import OrientationMode, Pose3D
from lerua.sim.mujoco_shadow import MuJoCoShadowSim
from lerua.sim.scene_inspector import (
    discover_freejoint_objects,
    discover_placement_zones,
    extract_table_bounds,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
SIM_CONFIG = REPO_ROOT / "configs" / "b601rs_sim.yaml"


def test_core_has_zero_upward_or_heavy_imports() -> None:
    """Importing `lerua.core` and `lerua.core.orchestrator` must NOT pull in mujoco, mcp, or upper layers."""
    probe = (
        "import json, sys; "
        "import lerua.core, lerua.core.orchestrator, lerua.core.tool_schemas; "
        "loaded = sorted(m for m in sys.modules if m == 'mujoco' or m == 'mcp' "
        "or m.startswith(('lerua.sim', 'lerua.hardware', 'lerua.perception', 'lerua.policy', 'lerua.agent', 'lerua.runtime'))); "
        "print(json.dumps(loaded))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    forbidden_loaded = json.loads(proc.stdout.strip())
    assert forbidden_loaded == [], f"lerua.core leaked upward/heavy imports: {forbidden_loaded}"


def test_inverse_dynamics_torque_reporting_and_overload_block() -> None:
    """Shadow-Sim reports peak inverse-dynamics torques and blocks trajectories exceeding torque_limits_nm."""
    sim = MuJoCoShadowSim(SIM_CONFIG)
    state = sim.get_current_state()

    # 1. Normal light hover trajectory passes and reports realistic peak torques
    _, safe_verdict = sim.plan_trajectory(
        current_joints=state.joint_positions,
        waypoints=[Pose3D(x=0.34, y=0.06, z=0.25)],
        speed_scale=0.5,
    )
    assert safe_verdict.passed is True
    assert set(safe_verdict.peak_torques_nm.keys()) == set(sim.arm_joint_names)
    assert safe_verdict.peak_torques_nm["joint2"] > 1.0
    assert safe_verdict.peak_torques_nm["joint2"] < 36.0
    assert safe_verdict.peak_torques_nm["joint4"] < 14.0

    # 2. Carrying an artificially heavy 6.0 kg payload at extended reach overloads joint4 (> 14 N*m)
    q_grasp = sim.solve_ik(
        Pose3D(x=0.24, y=-0.30, z=0.125, yaw=0.0),
        orientation_mode=OrientationMode.TOP_DOWN,
    )
    assert q_grasp is not None
    st = sim.get_current_state()
    st.joint_positions = q_grasp
    sim.sync_state(st)
    assert sim.attach_payload("red_cube") is not None

    # Lift clear of tabletop obstacles first, then evaluate heavy payload torque at extended reach
    q_hover = sim.solve_ik(
        Pose3D(x=0.34, y=0.0, z=0.26),
        seed_joints=q_grasp,
        orientation_mode=OrientationMode.POSITION_ONLY,
    )
    assert q_hover is not None
    st_hover = sim.get_current_state()
    st_hover.joint_positions = q_hover
    sim.sync_state(st_hover)

    bid = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_BODY, "red_cube")
    orig_mass = float(sim.model.body_mass[bid])
    try:
        sim.model.body_mass[bid] = 6.0
        _, overload_verdict = sim.plan_trajectory(
            current_joints=q_hover,
            waypoints=[Pose3D(x=0.52, y=0.0, z=0.26)],
            speed_scale=0.5,
            orientation_mode=OrientationMode.POSITION_ONLY,
        )
        assert overload_verdict.passed is False
        assert overload_verdict.failure_reason == "torque_limit"
        assert len(overload_verdict.violated_joints) >= 1
        limit_map = dict(zip(sim.arm_joint_names, sim.torque_limits_nm))
        for jname in overload_verdict.violated_joints:
            assert overload_verdict.peak_torques_nm[jname] > limit_map[jname]
    finally:
        sim.model.body_mass[bid] = orig_mass
        sim.detach_payload()


def test_dynamic_mjcf_scene_discovery_and_yaml_overrides() -> None:
    """Scene inspector dynamically discovers all objects, placement zones, table height, and honors overrides."""
    sim = MuJoCoShadowSim(SIM_CONFIG)

    top_z, xy = extract_table_bounds(sim.model)
    assert top_z == pytest.approx(0.10, abs=1e-4)
    assert xy is not None
    assert xy[0] == pytest.approx(0.13, abs=1e-4)
    assert xy[1] == pytest.approx(0.63, abs=1e-4)

    objects = discover_freejoint_objects(sim.model)
    by_name = {o.body_name: o for o in objects}
    assert {"red_cube", "blue_block", "yellow_cylinder"}.issubset(by_name.keys())
    assert by_name["red_cube"].label == "red cube"
    assert by_name["blue_block"].bbox_size_m == pytest.approx((0.052, 0.032, 0.038), abs=1e-4)
    assert by_name["yellow_cylinder"].half_height_m == pytest.approx(0.026, abs=1e-4)

    zones = {z.label: z for z in discover_placement_zones(sim.model, sim.data)}
    assert {"red zone", "blue zone", "yellow zone"}.issubset(zones.keys())
    assert zones["red zone"].center_base[:2] == pytest.approx((0.49, -0.16), abs=1e-3)
    assert zones["red zone"].bbox_size_m[:2] == pytest.approx((0.08, 0.08), abs=1e-3)

    # Verify optional YAML overrides for custom labels and extra zones
    custom_cfg = {
        "object_labels": {"red_cube": "crimson block"},
        "zones": [{"label": "drop bin", "center_base": [0.40, 0.25, 0.102], "bbox_size_m": [0.1, 0.1, 0.002]}],
    }
    custom_objs = {o.body_name: o.label for o in discover_freejoint_objects(sim.model, custom_cfg)}
    assert custom_objs["red_cube"] == "crimson block"
    custom_zones = {z.label: z for z in discover_placement_zones(sim.model, sim.data, custom_cfg)}
    assert "drop bin" in custom_zones


def test_mcp_server_dual_version_run_adapter() -> None:
    """_run_mcp_server supports both mcp 2.x (run takes host/port) and mcp 1.x (settings.host/port)."""
    v2_calls: list[dict[str, object]] = []

    class FakeMCPv2:
        def run(self, transport: str = "stdio", host: str = "127.0.0.1", port: int = 8000) -> None:
            v2_calls.append({"transport": transport, "host": host, "port": port})

    _run_mcp_server(FakeMCPv2(), transport="streamable-http", host="0.0.0.0", port=9001)
    assert v2_calls == [{"transport": "streamable-http", "host": "0.0.0.0", "port": 9001}]

    v1_calls: list[str] = []

    class FakeFastMCPv1:
        def __init__(self) -> None:
            self.settings = SimpleNamespace(host="127.0.0.1", port=8000)

        def run(self, transport: str = "stdio") -> None:
            v1_calls.append(transport)

    fake_v1 = FakeFastMCPv1()
    _run_mcp_server(fake_v1, transport="streamable-http", host="0.0.0.0", port=9002)
    assert fake_v1.settings.host == "0.0.0.0"
    assert fake_v1.settings.port == 9002
    assert v1_calls == ["streamable-http"]
