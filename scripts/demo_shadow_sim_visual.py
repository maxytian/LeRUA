"""Interactive 3D demo of LeRUA Shadow-Sim safety interception + auto-repair on B601-RS.

Run from LeRUA/ root:
    python scripts/demo_shadow_sim_visual.py
"""

from __future__ import annotations

import time
from pathlib import Path

import mujoco
import mujoco.viewer

from lerua.core.types import Pose3D
from lerua.sim.mujoco_shadow import MuJoCoShadowSim

REPO_ROOT = Path(__file__).resolve().parent.parent
SIM_CONFIG = REPO_ROOT / "configs" / "b601rs_sim.yaml"


def main() -> None:
    shadow = MuJoCoShadowSim(SIM_CONFIG)
    state = shadow.get_current_state()
    print(f"[LeRUA] Loaded official B601-RS model. Initial TCP: {state.ee_pose}")

    # Step 1: Simulate an unsafe RUA command plunging into the table
    unsafe_target = Pose3D(x=0.34, y=0.06, z=0.04)
    print(f"\n[Step 1] Testing UNSAFE RUA command -> {unsafe_target}")
    _, bad_verdict = shadow.plan_trajectory(state.joint_positions, [unsafe_target])
    print(f"  [BLOCKED] passed={bad_verdict.passed}, reason={bad_verdict.failure_reason}")
    print(f"  [SUGGESTION] {bad_verdict.suggestion}")
    print(f"  [LATENCY] Shadow-Sim dry-run took {bad_verdict.sim_duration_ms:.2f} ms")

    # Step 2: Simulate RUA self-correcting based on Shadow-Sim feedback (raise Z & add approach)
    repaired_waypoints = [
        Pose3D(x=0.34, y=0.06, z=0.28),  # Safe hover above blue block
        Pose3D(x=0.28, y=-0.22, z=0.26),  # Safe transit toward red/yellow side
        Pose3D(x=0.34, y=0.06, z=0.22),  # Return to pre-grasp pose above blue block
    ]
    print("\n[Step 2] Testing REPAIRED multi-waypoint trajectory...")
    traj, good_verdict = shadow.plan_trajectory(
        state.joint_positions, repaired_waypoints, speed_scale=0.55
    )
    print(f"  [VERDICT] passed={good_verdict.passed}, latency={good_verdict.sim_duration_ms:.2f} ms")
    if not good_verdict.passed or traj is None:
        print(f"  Unexpected failure: {good_verdict}")
        return

    # Step 3: Launch interactive MuJoCo 3D viewer and play back the verified trajectory
    print("\n[Step 3] Launching MuJoCo 3D viewer to play back Shadow-Sim verified trajectory...")
    print("  Tip: Press '[' or ']' to switch between Free / overhead_rgb / wrist_rgb cameras.")

    vis_data = mujoco.MjData(shadow.model)
    with mujoco.viewer.launch_passive(shadow.model, vis_data) as viewer:
        while viewer.is_running():
            for q in traj.positions:
                if not viewer.is_running():
                    break
                vis_data.qpos[shadow.ik.qpos_adrs] = q
                vis_data.qpos[shadow._gripper_qpos_adr] = 0.035
                vis_data.qpos[shadow._gripper_left_adr] = 0.035
                vis_data.qpos[shadow._gripper_right_adr] = 0.035
                mujoco.mj_forward(shadow.model, vis_data)
                viewer.sync()
                time.sleep(1.0 / traj.control_hz)
            time.sleep(0.8)


if __name__ == "__main__":
    main()
