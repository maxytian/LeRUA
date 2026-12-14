"""Foreground MuJoCo 3D Live Viewer with real-time LLM command stream & 3D target marker.

Run this in a PowerShell terminal BEFORE/WHILE sending commands in Antigravity:
    & 'C:\\Users\\yejo\\miniconda3\\envs\\lerua\\python.exe' scripts/live_viewer.py
"""

from __future__ import annotations

import argparse
import datetime
import json
import socket
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

from lerua.hardware.mock_backend import DEFAULT_VIEWER_UDP_HOST, DEFAULT_VIEWER_UDP_PORT
from lerua.sim.mujoco_shadow import MuJoCoShadowSim

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = REPO_ROOT / "configs" / "b601rs_sim.yaml"

# ANSI colors for Windows Terminal / pwsh
C_RESET = "\033[0m"
C_DIM = "\033[90m"
C_CYAN = "\033[96m"
C_GREEN = "\033[92m"
C_RED = "\033[91m"
C_YELLOW = "\033[93m"


def _format_event_line(msg: dict) -> str:
    ts = datetime.datetime.fromtimestamp(float(msg.get("timestamp", time.time()))).strftime(
        "%H:%M:%S"
    )
    seq = msg.get("seq", "?")
    tool = msg.get("tool", "unknown")
    args = msg.get("args", {})
    status = str(msg.get("status", "ok")).lower()
    summary = msg.get("summary", "")

    arg_str = ", ".join(f"{k}={v}" for k, v in args.items() if v is not None)
    if status in {"blocked", "estop", "error"}:
        badge = f"{C_RED}[{status.upper()}]{C_RESET}"
    elif status in {"pass", "dry_run"}:
        badge = f"{C_GREEN}[{status.upper()}]{C_RESET}"
    else:
        badge = f"{C_CYAN}[{status.upper()}]{C_RESET}"

    return f"{C_DIM}[{ts}]{C_RESET} {C_YELLOW}#{seq:<3}{C_RESET} {tool}({arg_str}) -> {badge} {summary}"


def main() -> None:
    parser = argparse.ArgumentParser(description="LeRUA Live MuJoCo 3D Viewer + Command Monitor")
    parser.add_argument("--config", type=str, default=str(DEFAULT_CONFIG))
    parser.add_argument("--host", type=str, default=DEFAULT_VIEWER_UDP_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_VIEWER_UDP_PORT)
    args = parser.parse_args()

    shadow = MuJoCoShadowSim(args.config)
    vis_data = mujoco.MjData(shadow.model)

    # Locate built-in `ik_target` mocap marker in official rs_grasp_scene.xml
    target_body_id = mujoco.mj_name2id(shadow.model, mujoco.mjtObj.mjOBJ_BODY, "ik_target")
    target_mocap_id = int(shadow.model.body_mocapid[target_body_id]) if target_body_id >= 0 else -1
    target_geom_id = mujoco.mj_name2id(shadow.model, mujoco.mjtObj.mjOBJ_GEOM, "ik_target_sphere")

    def _apply_state(joints: list[float], gripper_ratio: float) -> None:
        vis_data.qpos[shadow.ik.qpos_adrs] = joints
        g_min, g_max = shadow._gripper_range
        g_val = g_min + float(np.clip(gripper_ratio, 0.0, 1.0)) * (g_max - g_min)
        vis_data.qpos[shadow._gripper_qpos_adr] = g_val
        vis_data.qpos[shadow._gripper_left_adr] = g_val
        vis_data.qpos[shadow._gripper_right_adr] = g_val
        mujoco.mj_forward(shadow.model, vis_data)

    def _update_target_sphere(target_xyz: list[float], passed: bool | None) -> None:
        if target_mocap_id < 0 or target_geom_id < 0:
            return
        vis_data.mocap_pos[target_mocap_id] = target_xyz
        if passed is False:
            # Bright red sphere for Shadow-Sim BLOCKED target
            shadow.model.geom_rgba[target_geom_id] = [0.98, 0.18, 0.18, 0.85]
        else:
            # Bright green sphere for Shadow-Sim APPROVED target
            shadow.model.geom_rgba[target_geom_id] = [0.15, 0.92, 0.35, 0.72]
        mujoco.mj_forward(shadow.model, vis_data)

    _apply_state(shadow._current_joints, shadow._current_gripper_ratio)

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind((args.host, args.port))
    sock.setblocking(False)

    print(f"[LeRUA LiveViewer] Listening on UDP {args.host}:{args.port}")
    print("[LeRUA LiveViewer] 3D Target Marker: GREEN = Shadow-Sim PASS | RED = Shadow-Sim BLOCKED")
    print("[LeRUA LiveViewer] Tip: Press '[' or ']' to switch cameras (Free / overhead_rgb / wrist_rgb).")
    print("-" * 88)

    state_packets = 0
    try:
        with mujoco.viewer.launch_passive(shadow.model, vis_data) as viewer:
            while viewer.is_running():
                latest_state_msg = None
                events: list[dict] = []

                while True:
                    try:
                        raw, _ = sock.recvfrom(65536)
                        msg = json.loads(raw.decode("utf-8"))
                        if msg.get("type") == "event":
                            events.append(msg)
                        else:
                            latest_state_msg = msg
                    except BlockingIOError:
                        break
                    except Exception:
                        break

                # Print every LLM command event and move 3D target sphere
                for ev in events:
                    print(_format_event_line(ev), flush=True)
                    t_pose = ev.get("target_pose")
                    if t_pose is not None and len(t_pose) == 3:
                        with viewer.lock():
                            _update_target_sphere(t_pose, ev.get("passed"))

                # Apply newest world qpos state
                if latest_state_msg is not None:
                    full_qpos = latest_state_msg.get("qpos")
                    with viewer.lock():
                        if full_qpos is not None and len(full_qpos) == shadow.model.nq:
                            vis_data.qpos[:] = full_qpos
                            mujoco.mj_forward(shadow.model, vis_data)
                        else:
                            joints = latest_state_msg["joints"]
                            gripper = float(latest_state_msg.get("gripper_width_ratio", 0.6))
                            _apply_state(joints, gripper)
                    state_packets += 1
                    if state_packets == 1:
                        print(f"{C_GREEN}[LeRUA LiveViewer] Connected to LeRUA MCP stream!{C_RESET}", flush=True)

                viewer.sync()
                time.sleep(1.0 / 60.0)
    finally:
        sock.close()


if __name__ == "__main__":
    main()
