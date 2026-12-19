"""Standard MCP Server exposing LeRUA Control Harness tools to Antigravity / Claude / Codex.

Supports both:
  - `stdio` transport (local Antigravity / Claude Code via mcp_config.json)
  - `streamable-http` transport (remote 5090 Linux server over Tailscale)
"""

from __future__ import annotations

import argparse
import inspect
from pathlib import Path
from typing import Any, Literal

try:
    from mcp.server.mcpserver import MCPServer as _MCPServerCls

    _MCP_API_VERSION = 2
except ImportError:  # pragma: no cover - fallback for mcp 1.x environments
    from mcp.server.fastmcp import FastMCP as _MCPServerCls  # type: ignore[assignment]

    _MCP_API_VERSION = 1

from lerua.agent.mcp_tools import (
    DryRunTrajectoryInput,
    EmergencyStopInput,
    MoveToPoseInput,
    ObserveSceneInput,
    RecordingControlInput,
    RunLearnedSkillInput,
    SetGripperInput,
)
from lerua.core.orchestrator import LeRUAOrchestrator
from lerua.core.types import OrientationMode, Pose3D

DEFAULT_CONFIG = Path(__file__).resolve().parents[3] / "configs" / "b601rs_sim.yaml"


def build_mcp_server(orchestrator: LeRUAOrchestrator) -> Any:
    """Create and register all 8 LeRUA tools on an MCP Server (supports mcp 2.x and 1.x)."""
    mcp = _MCPServerCls(
        name="lerua",
        instructions=(
            "LeRUA Robot-Use Agent Control Harness for Seeed reBot Arm B601-RS. "
            "Always call observe_scene first to inspect object 3D coordinates and planar yaw_rad in the robot base frame. "
            "For tabletop grasping and rotated placement, pass orientation_mode='top_down' and set yaw to align jaws "
            "(or use orientation_mode='full_6d' with explicit roll/pitch/yaw). "
            "All motion commands are guarded by MuJoCo Shadow-Sim; if a command is blocked, read "
            "`sim_check.suggestion` and adjust waypoints or orientation_mode before retrying."
        ),
    )

    @mcp.tool()
    def get_robot_state() -> dict[str, Any]:
        """Read current 6-DoF joint angles, end-effector Pose3D (base frame), gripper width, and mode."""
        return orchestrator.get_robot_state().model_dump()

    @mcp.tool()
    def observe_scene(query: str | None = None, save_image: bool = True) -> dict[str, Any]:
        """Capture camera observation, save PNG image path, and return 3D object poses in base frame."""
        obs = orchestrator.observe_scene(ObserveSceneInput(query=query, save_image=save_image))
        return obs.model_dump()

    @mcp.tool()
    def dry_run_trajectory(
        waypoints: list[dict[str, float]],
        speed_scale: float = 0.5,
        orientation_mode: Literal["position_only", "top_down", "full_6d"] = "position_only",
    ) -> dict[str, Any]:
        """Simulate a Cartesian waypoint path in Shadow-Sim without moving hardware."""
        poses = [Pose3D(**wp) for wp in waypoints]
        verdict = orchestrator.dry_run_trajectory(
            DryRunTrajectoryInput(
                waypoints=poses,
                speed_scale=speed_scale,
                orientation_mode=OrientationMode(orientation_mode),
            )
        )
        return verdict.model_dump()

    @mcp.tool()
    def move_to_pose(
        x: float,
        y: float,
        z: float,
        roll: float = 0.0,
        pitch: float = 0.0,
        yaw: float = 0.0,
        approach_offset_z: float = 0.0,
        speed_scale: float = 0.5,
        force_dry_run: bool = False,
        orientation_mode: Literal["position_only", "top_down", "full_6d"] = "position_only",
    ) -> dict[str, Any]:
        """Plan, verify via Shadow-Sim guardrail, and execute a safe motion to target Pose3D."""
        result = orchestrator.move_to_pose(
            MoveToPoseInput(
                target=Pose3D(x=x, y=y, z=z, roll=roll, pitch=pitch, yaw=yaw),
                approach_offset_z=approach_offset_z,
                speed_scale=speed_scale,
                force_dry_run=force_dry_run,
                orientation_mode=OrientationMode(orientation_mode),
            )
        )
        return result.model_dump()

    @mcp.tool()
    def set_gripper(width_ratio: float, max_effort: float = 0.6) -> dict[str, Any]:
        """Open or close the parallel gripper (0.0=closed, 1.0=fully open)."""
        return orchestrator.set_gripper(
            SetGripperInput(width_ratio=width_ratio, max_effort=max_effort)
        ).model_dump()

    @mcp.tool()
    def emergency_stop(reason: str) -> dict[str, str]:
        """Immediately trigger software E-Stop and lock robot motion."""
        return orchestrator.emergency_stop(EmergencyStopInput(reason=reason))

    @mcp.tool()
    def run_learned_skill(
        skill_name: str,
        instruction: str = "",
        timeout_sec: float = 15.0,
    ) -> dict[str, Any]:
        """Invoke a System-1 learned policy (ACT / Diffusion / SmolVLA) for fast closed-loop execution."""
        return orchestrator.run_learned_skill(
            RunLearnedSkillInput(
                skill_name=skill_name,
                instruction=instruction,
                timeout_sec=timeout_sec,
            )
        ).model_dump()

    @mcp.tool()
    def recording_control(
        action: Literal["start", "save_success", "discard"],
        task_description: str = "",
    ) -> dict[str, str]:
        """Control LeRobotDataset episode recording for System-2 -> System-1 data flywheel."""
        return orchestrator.recording_control(
            RecordingControlInput(action=action, task_description=task_description)
        )

    return mcp


def _run_mcp_server(mcp: Any, transport: str, host: str, port: int) -> None:
    """Run MCP server compatibly across mcp 2.x (MCPServer) and 1.x (FastMCP)."""
    if transport != "streamable-http":
        mcp.run(transport="stdio")
        return

    run_params = inspect.signature(mcp.run).parameters
    if "host" in run_params and "port" in run_params:
        mcp.run(transport="streamable-http", host=host, port=port)
    else:
        settings = getattr(mcp, "settings", None)
        if settings is not None:
            settings.host = host
            settings.port = port
        mcp.run(transport="streamable-http")


def main() -> None:
    from lerua.runtime import build_sim_orchestrator

    parser = argparse.ArgumentParser(description="Run LeRUA MCP Server")
    parser.add_argument("--config", type=str, default=str(DEFAULT_CONFIG), help="Path to YAML config")
    parser.add_argument(
        "--transport",
        type=str,
        choices=["stdio", "streamable-http"],
        default="stdio",
        help="MCP transport ('stdio' for local Antigravity, 'streamable-http' for remote 5090)",
    )
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--viewer",
        action="store_true",
        help="Launch a live MuJoCo 3D window to watch Antigravity / RUA move the robot in real time",
    )
    args = parser.parse_args()

    orchestrator = build_sim_orchestrator(args.config, enable_viewer=args.viewer)
    mcp = build_mcp_server(orchestrator)
    _run_mcp_server(mcp, transport=args.transport, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
